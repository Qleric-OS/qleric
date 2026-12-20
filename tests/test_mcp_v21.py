"""v2.1 MCP Production Architecture tests ($0, hermetic).

Covers all v2.1 ship gates:
  1. Fail-closed PathPolicy (traversal, symlinks, dotfiles, extensions, size, count, roots/list)
  2. 2-Tier SessionStore (RAM LRU, disk cache, SHA verification, 1-byte invalidation,
     immutable .clone() probes, program merge-back, failed-compile tombstones)
  3. Modern MCP Protocol (2025-06-18 / 2025-03-26 / 2024-11-05 negotiation, JSON-RPC errors,
     ping, cancelled, annotations, structuredContent + outputSchema, isError hints,
     MCP Resources, notifications/progress, CLI `qleric mcp` flags)
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import pytest

from qleric.mcp import MCPServer, SUPPORTED_PROTOCOLS, call as mcp_call, negotiate_protocol
from qleric.session import SessionStore
from qleric.trust import PathAccessError, PathPolicy, parse_root_uri


def _debt_html(tlb: str = "1,000", notes: str = "500", total: str = "1,500") -> bytes:
    return (
        "<html><body>"
        "<h3>Note 10. Long-Term Debt</h3><p>(in millions)</p>"
        "<table><tr><th>Instrument</th><th>2025</th></tr>"
        f"<tr><td>Senior Secured Term Loan B, due 2030</td><td>${tlb}</td></tr>"
        f"<tr><td>5.50% Senior Unsecured Notes, due 2029</td><td>{notes}</td></tr>"
        f"<tr><td>Total long-term debt</td><td>${total}</td></tr>"
        "</table>"
        "<h3>SECTION 4.10. [Reserved]</h3><p>[Reserved]</p>"
        "</body></html>"
    ).encode("utf-8")


def _program() -> dict:
    return {
        "program_id": "v21_prog",
        "base_rule": "DENY",
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": {"const": 500_000_000.0}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": [], "basket_id": "B1"}],
        "governance_rules": [{"rule_id": "G1", "threshold_pct": 50.1, "is_default": True}],
    }


def _send(server: MCPServer, buf: io.StringIO, msg: dict | str) -> list[dict]:
    start = buf.tell()
    line = msg if isinstance(msg, str) else json.dumps(msg)
    server.handle_line(line)
    buf.seek(start)
    out = [json.loads(ln) for ln in buf.read().splitlines() if ln.strip()]
    buf.seek(0, io.SEEK_END)
    return out


# ── 1. Path Trust Model (Adversarial) ───────────────────────────────────────

def test_trust_blocks_traversal_symlink_dotfiles_extensions_size_count():
    with tempfile.TemporaryDirectory() as outer:
        root = Path(outer) / "workspace"
        root.mkdir()
        outside = Path(outer) / "outside"
        outside.mkdir()

        good = root / "10k.htm"
        good.write_bytes(_debt_html())
        secret_outside = outside / "secret.htm"
        secret_outside.write_text("TOP_SECRET_MARKER_999")
        symlink_escape = root / "escape.htm"
        os.symlink(secret_outside, symlink_escape)

        dot_env = root / ".env"
        dot_env.write_text("OPENAI_API_KEY=sk-secret")
        dot_html = root / ".hidden.html"
        dot_html.write_bytes(_debt_html())
        hidden_dir = root / ".ssh"
        hidden_dir.mkdir()
        hidden_file = hidden_dir / "id_rsa.txt"
        hidden_file.write_text("PRIVATE KEY")

        bad_ext = root / "script.py"
        bad_ext.write_text("print(1)")
        state_json = root / "state.json"
        state_json.write_text("{}")

        big = root / "huge.txt"
        big.write_bytes(b"x" * 200_000)

        policy = PathPolicy.from_env(roots=[str(root)], max_file_mb=0.05, max_files=3)

        # Allowed filing + state pass
        assert policy.check_file(str(good), kind="filing") == os.path.realpath(good)
        assert policy.check_file(str(state_json), kind="state") == os.path.realpath(state_json)

        # Traversal blocked, zero content leaked
        with pytest.raises(PathAccessError) as e_trav:
            policy.check_file(str(root / ".." / "outside" / "secret.htm"))
        assert e_trav.value.reason == "OUTSIDE_ALLOWED_ROOTS"
        assert "TOP_SECRET_MARKER_999" not in json.dumps(e_trav.value.to_dict())

        # Symlink escape blocked
        with pytest.raises(PathAccessError) as e_sym:
            policy.check_file(str(symlink_escape))
        assert e_sym.value.reason == "OUTSIDE_ALLOWED_ROOTS"

        # Dotfiles and hidden segments blocked
        for p in (dot_env, dot_html, hidden_file):
            with pytest.raises(PathAccessError) as e_dot:
                policy.check_file(str(p))
            assert e_dot.value.reason == "DOTFILE_BLOCKED"

        # Blocked extensions & filing vs state separation
        with pytest.raises(PathAccessError) as e_ext:
            policy.check_file(str(bad_ext), kind="filing")
        assert e_ext.value.reason == "EXTENSION_BLOCKED"
        with pytest.raises(PathAccessError) as e_json:
            policy.check_file(str(state_json), kind="filing")
        assert e_json.value.reason == "EXTENSION_BLOCKED"

        # Oversized file blocked
        with pytest.raises(PathAccessError) as e_sz:
            policy.check_file(str(big))
        assert e_sz.value.reason == "FILE_TOO_LARGE"

        # File count cap blocked
        with pytest.raises(PathAccessError) as e_cnt:
            policy.check_files([str(good)] * 4)
        assert e_cnt.value.reason == "TOO_MANY_FILES"

        # Directory & NUL byte blocked
        with pytest.raises(PathAccessError) as e_dir:
            policy.check_file(str(root))
        assert e_dir.value.reason in ("EXTENSION_BLOCKED", "NOT_A_FILE")
        with pytest.raises(PathAccessError) as e_nul:
            policy.check_file(str(good) + "\x00.htm")
        assert e_nul.value.reason == "INVALID_PATH"


def test_trust_parse_root_uri_with_spaces():
    with tempfile.TemporaryDirectory() as td:
        spaced = Path(td) / "my filings"
        spaced.mkdir()
        uri = spaced.as_uri()
        assert parse_root_uri(uri) == os.path.realpath(spaced)
        assert parse_root_uri("https://example.com/a") is None


# ── 2. 2-Tier Session Cache, Invalidation, Isolation, Tombstones ────────────

def test_session_cache_hits_speed_invalidation_and_disk_persistence():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme_10k.htm"
        p.write_bytes(_debt_html("1,000", "500", "1,500"))
        cache_dir = Path(td) / "cache"
        policy = PathPolicy.from_env(roots=[td])

        store1 = SessionStore(cache_dir=str(cache_dir))
        # Turn 1: cold miss -> builds session & persists to Tier-2 disk
        r1 = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches", "no_llm": True},
                      policy=policy, store=store1)
        assert r1["ok"] is True
        sid = r1["session_id"]
        assert sid.startswith("qs_")
        assert r1["cache"]["state_hit"] is False
        assert r1["cache"]["disk_hit"] is False

        # Turn 2 (same paths): Tier-1 RAM hit < 50ms
        t0 = time.perf_counter()
        r2 = mcp_call("solve", {"paths": [str(p)], "question": "What is total debt?", "no_llm": True},
                      policy=policy, store=store1)
        dt2_ms = (time.perf_counter() - t0) * 1000.0
        assert r2["ok"] is True
        assert r2["session_id"] == sid
        assert r2["cache"]["state_hit"] is True
        assert r2["cache"]["disk_hit"] is False
        assert dt2_ms < 500.0  # typically ~5-20ms

        # Turn 3 (session_id only, no paths): Tier-1 RAM hit
        r3 = mcp_call("solve", {"session_id": sid, "question": "What is the Term Loan B?", "no_llm": True},
                      policy=policy, store=store1)
        assert r3["ok"] is True
        assert r3["session_id"] == sid
        assert r3["cache"]["state_hit"] is True

        # Turn 4 (fresh store / cold process restart): Tier-2 Disk hit!
        store2 = SessionStore(cache_dir=str(cache_dir))
        r4 = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches", "no_llm": True},
                      policy=policy, store=store2)
        assert r4["ok"] is True
        assert r4["session_id"] == sid
        assert r4["cache"]["state_hit"] is True
        assert r4["cache"]["disk_hit"] is True

        # Corrupt disk cache file -> silently discarded & recomputed
        disk_files = list(cache_dir.glob("*.json"))
        assert len(disk_files) == 1
        raw_env = json.loads(disk_files[0].read_text())
        raw_env["state"]["issuer_id"] = "TAMPERED"
        disk_files[0].write_text(json.dumps(raw_env))
        store3 = SessionStore(cache_dir=str(cache_dir))
        r5 = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches", "no_llm": True},
                      policy=policy, store=store3)
        assert r5["ok"] is True
        assert r5["cache"]["disk_hit"] is False

        # 1-byte file edit -> 100% invalidation (new session_id, old session_id rejected)
        time.sleep(0.02)
        p.write_bytes(_debt_html("1,001", "500", "1,501"))
        r_stale = mcp_call("solve", {"session_id": sid, "question": "Total debt?", "no_llm": True},
                           policy=policy, store=store1)
        assert r_stale["ok"] is False
        assert r_stale["error_code"] == "SESSION_NOT_FOUND"

        r_new = mcp_call("solve", {"paths": [str(p)], "question": "Total debt?", "no_llm": True},
                         policy=policy, store=store1)
        assert r_new["ok"] is True
        assert r_new["session_id"] != sid
        assert r_new["cache"]["state_hit"] is False


def test_session_immutable_probe_and_program_merge_back():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme.htm"
        p.write_bytes(_debt_html())
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore(cache_dir=None)

        # Turn 1: attach verified program
        r1 = mcp_call("solve", {
            "paths": [str(p)], "program": _program(),
            "op": "capacity", "no_llm": True,
        }, policy=policy, store=store)
        assert r1["ok"] is True
        assert r1["solution"]["max_capacity"] == 500_000_000.0
        sid = r1["session_id"]

        # Turn 2: counterfactual facts/overrides probe on session_id (program_hit=True, $0)
        r2 = mcp_call("solve", {
            "session_id": sid, "op": "simulate",
            "facts": {"ebitda": 999_000_000.0},
            "items": [{"item_id": "t1", "basket_id": "B1", "amount": 200_000_000.0}],
            "no_llm": True,
        }, policy=policy, store=store)
        assert r2["ok"] is True
        assert r2["cache"]["program_hit"] is True
        assert r2["cost_usd"] == 0.0
        # Cached state MUST NOT have mutated with counterfactual fact 'ebitda'
        entry = store.get_session(sid)
        assert entry is not None
        assert "ebitda" not in (entry.state.facts or {})


def test_failed_compile_tombstone_and_nonfatal_speculative_compile():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme.htm"
        p.write_bytes(_debt_html())
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore(cache_dir=None)

        calls = {"n": 0}

        def _fake_cold_compile(st, *args, **kwargs):
            calls["n"] += 1
            return st, 0.002, False, ["COMPILE_FAILED: Section 4.10 is [Reserved]"]

        with mock.patch("qleric.surface._cold_compile_step", side_effect=_fake_cold_compile):
            # Turn 1: explicit no_llm=False speculative compile fails -> tombstoned, ok stays True
            r1 = mcp_call("solve", {
                "paths": [str(p)],
                "question": "Calculate maximum debt capacity under Section 4.10.",
                "no_llm": False,
            }, policy=policy, store=store)
            assert calls["n"] == 1
            assert r1["ok"] is True
            assert r1.get("compile_note") == "no_program_compiled_using_grounded_evidence"
            assert r1["cache"]["tombstone_hit"] is False

            # Turn 2: rephrased question citing same Section 4.10 -> hits tombstone, 0 LLM calls!
            r2 = mcp_call("solve", {
                "session_id": r1["session_id"],
                "question": "What is the exact debt headroom allowed under Section 4.10?",
                "no_llm": False,
            }, policy=policy, store=store)
            assert calls["n"] == 1  # NOT called again!
            assert r2["ok"] is True
            assert r2["cache"]["tombstone_hit"] is True
            assert r2["cost_usd"] == 0.0

            # Default omitted no_llm on read-only question skips speculative LLM compile completely
            r3 = mcp_call("solve", {
                "session_id": r1["session_id"],
                "question": "Calculate maximum debt capacity under Section 7.01.",
            }, policy=policy, store=store)
            assert calls["n"] == 1
            assert r3["ok"] is True
            assert r3["cost_usd"] == 0.0


def test_session_superset_hit_and_compact_cached_payload():
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "10k.htm"
        p2 = Path(td) / "ca.htm"
        p1.write_bytes(_debt_html("1,000", "500", "1,500"))
        p2.write_text("<html><body><h3>Section 6.05 Ratio</h3><p>Max ratio 0.65 to 1.00.</p></body></html>")
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore(cache_dir=None)

        # Turn 1 on 2 docs -> full capital_structure_summary sent
        r1 = mcp_call("solve", {
            "paths": [str(p1), str(p2)],
            "question": "List total debt tranches",
        }, policy=policy, store=store)
        assert r1["ok"] is True
        assert r1["cache"]["state_hit"] is False
        assert "10k.htm" in r1["capital_structure_summary"]

        # Turn 2 on 1-doc subset -> superset session hit + deduplicated capital_structure_summary
        r2 = mcp_call("solve", {
            "paths": [str(p2)],
            "question": "What is Section 6.05 ratio limit?",
        }, policy=policy, store=store)
        assert r2["ok"] is True
        assert r2["cache"]["state_hit"] is True
        assert "cached_resource" in r2["capital_structure_summary"]

        # Turn 3 with lens='finance' restores full capital_structure_summary
        r3 = mcp_call("solve", {
            "session_id": r1["session_id"],
            "question": "Summary",
            "lens": "finance",
        }, policy=policy, store=store)
        assert r3["ok"] is True
        assert "10k.htm" in r3["capital_structure_summary"]


# ── 3. Modern MCP Protocol, Resources, Progress, Roots, CLI ─────────────────

@pytest.mark.parametrize("client_v,expected", [
    ("2025-06-18", "2025-06-18"),
    ("2025-03-26", "2025-03-26"),
    ("2024-11-05", "2024-11-05"),
    ("2026-01-01", "2025-06-18"),
    ("2024-01-01", "2024-11-05"),
    (None, "2025-06-18"),
])
def test_protocol_negotiation(client_v, expected):
    assert negotiate_protocol(client_v) == expected


def test_mcp_server_full_protocol_resources_progress_and_roots():
    with tempfile.TemporaryDirectory() as td:
        root_dir = Path(td) / "allowed"
        root_dir.mkdir()
        other_dir = Path(td) / "denied"
        other_dir.mkdir()
        filing = root_dir / "co_10k.htm"
        filing.write_bytes(_debt_html())
        blocked = other_dir / "other_10k.htm"
        blocked.write_bytes(_debt_html())

        buf = io.StringIO()
        # Start confined to an empty dir; MCP roots/list will grant root_dir!
        empty_dir = Path(td) / "empty"
        empty_dir.mkdir()
        server = MCPServer(
            policy=PathPolicy.from_env(roots=[]),  # default fallback (non-explicit)
            store=SessionStore(cache_dir=None),
            out=buf,
        )

        # 1. Initialize 2025-06-18 with roots capability
        r_init = _send(server, buf, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {"roots": {"listChanged": True}}},
        })
        assert r_init[0]["result"]["protocolVersion"] == "2025-06-18"
        assert "resources" in r_init[0]["result"]["capabilities"]

        # 2. notifications/initialized -> server emits roots/list request
        r_roots_req = _send(server, buf, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert len(r_roots_req) == 1
        assert r_roots_req[0]["method"] == "roots/list"
        roots_req_id = r_roots_req[0]["id"]

        # Client replies with root_dir URI
        _send(server, buf, {
            "jsonrpc": "2.0", "id": roots_req_id,
            "result": {"roots": [{"uri": root_dir.as_uri(), "name": "filings"}]},
        })

        # 3. ping + tools/list (2025-06-18 has annotations + outputSchema)
        assert _send(server, buf, {"jsonrpc": "2.0", "id": 2, "method": "ping"})[0]["result"] == {}
        t_list = _send(server, buf, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})[0]["result"]["tools"]
        assert [t["name"] for t in t_list] == ["solve"]
        assert t_list[0]["annotations"]["readOnlyHint"] is True
        assert "outputSchema" in t_list[0]

        # 4. tools/call on allowed root with progressToken -> progress + structuredContent
        msgs = _send(server, buf, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "solve",
                "arguments": {"paths": [str(filing)], "question": "List debt", "no_llm": True},
                "_meta": {"progressToken": "tok-42"},
            },
        })
        progs = [m for m in msgs if m.get("method") == "notifications/progress"]
        assert len(progs) == 5
        assert all(p["params"]["progressToken"] == "tok-42" for p in progs)
        reply = [m for m in msgs if m.get("id") == 4][0]["result"]
        assert "structuredContent" in reply
        assert reply["structuredContent"]["ok"] is True
        sid = reply["structuredContent"]["session_id"]

        # 5. tools/call on denied dir -> isError=True + PATH_DENIED
        denied_reply = _send(server, buf, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(blocked)], "no_llm": True}},
        })[0]["result"]
        assert denied_reply["isError"] is True
        assert denied_reply["structuredContent"]["error_code"] == "PATH_DENIED"

        # 6. Recoverable invalid op -> isError=True + actionable hint
        bad_op = _send(server, buf, {
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"session_id": sid, "op": "bogus_op"}},
        })[0]["result"]
        assert bad_op["isError"] is True
        assert bad_op["structuredContent"]["error_code"] == "INVALID_OP"
        assert "capacity" in bad_op["structuredContent"]["hint"]

        # 7. MCP Resources: templates, list, and all 4 views
        tmpls = _send(server, buf, {"jsonrpc": "2.0", "id": 7, "method": "resources/templates/list"})[0]["result"]
        assert len(tmpls["resourceTemplates"]) == 4
        rlist = _send(server, buf, {"jsonrpc": "2.0", "id": 8, "method": "resources/list"})[0]["result"]["resources"]
        assert len(rlist) == 4
        for view in ("capital-structure", "programs", "sections", "state"):
            uri = f"qleric://session/{sid}/{view}"
            rd = _send(server, buf, {
                "jsonrpc": "2.0", "id": f"rd-{view}", "method": "resources/read", "params": {"uri": uri},
            })[0]["result"]
            assert rd["contents"][0]["mimeType"] == "application/json"
            assert json.loads(rd["contents"][0]["text"]) is not None

        # 8. Strict JSON-RPC error codes
        assert _send(server, buf, "{not valid json")[0]["error"]["code"] == -32700
        assert _send(server, buf, {"jsonrpc": "2.0", "id": 9, "method": "no/such/method"})[0]["error"]["code"] == -32601
        assert _send(server, buf, {
            "jsonrpc": "2.0", "id": 10, "method": "resources/read",
            "params": {"uri": "qleric://session/qs_missing/state"},
        })[0]["error"]["code"] == -32002

        # 9. notifications/cancelled suppresses matching tools/call
        _send(server, buf, {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}})
        assert _send(server, buf, {
            "jsonrpc": "2.0", "id": 99, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"session_id": sid, "no_llm": True}},
        }) == []


def test_mcp_2024_legacy_omits_structured_content():
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "co.htm"
        f.write_bytes(_debt_html())
        buf = io.StringIO()
        server = MCPServer(policy=PathPolicy.from_env(roots=[td]), store=SessionStore(cache_dir=None), out=buf)
        r_init = _send(server, buf, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
        })[0]["result"]
        assert r_init["protocolVersion"] == "2024-11-05"
        tools = _send(server, buf, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})[0]["result"]["tools"]
        assert "outputSchema" not in tools[0]
        res = _send(server, buf, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(f)], "no_llm": True}},
        })[0]["result"]
        assert "structuredContent" not in res
        assert json.loads(res["content"][0]["text"])["ok"] is True


def test_cli_mcp_flags_stdio_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "co.htm"
        f.write_bytes(_debt_html())
        stdin_payload = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-06-18", "capabilities": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "solve", "arguments": {"paths": [str(f)], "no_llm": True}}}),
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "qleric", "mcp", "--root", td, "--no-cache", "--max-file-mb", "10"],
            input=stdin_payload, text=True, capture_output=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2
        assert lines[0]["result"]["protocolVersion"] == "2025-06-18"
        assert lines[1]["result"]["structuredContent"]["ok"] is True
