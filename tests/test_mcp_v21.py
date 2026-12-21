"""v2.1 MCP tests ($0, hermetic).

Covers the tightened v2.1 surface:
  1. Fail-closed PathPolicy (traversal, symlinks, dotfiles, extensions, size, count, roots/list)
  2. Tier-1 RAM SessionStore (SHA invalidation, superset reuse, immutable probes,
     verified-program merge-back, failed-compile tombstones, compact wire responses)
  3. Modern MCP Protocol (2025-06-18 / 2025-03-26 / 2024-11-05 negotiation, JSON-RPC errors,
     ping, cancelled, annotations, structuredContent + outputSchema, isError hints,
     lean 15-field `solve` schema, CLI `qleric mcp` flags)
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

from qleric.mcp import MCPServer, TOOLS, call as mcp_call, negotiate_protocol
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

        assert policy.check_file(str(good), kind="filing") == os.path.realpath(good)
        assert policy.check_file(str(state_json), kind="state") == os.path.realpath(state_json)

        with pytest.raises(PathAccessError) as e_trav:
            policy.check_file(str(root / ".." / "outside" / "secret.htm"))
        assert e_trav.value.reason == "OUTSIDE_ALLOWED_ROOTS"
        assert "TOP_SECRET_MARKER_999" not in json.dumps(e_trav.value.to_dict())

        with pytest.raises(PathAccessError) as e_sym:
            policy.check_file(str(symlink_escape))
        assert e_sym.value.reason == "OUTSIDE_ALLOWED_ROOTS"

        for p in (dot_env, dot_html, hidden_file):
            with pytest.raises(PathAccessError) as e_dot:
                policy.check_file(str(p))
            assert e_dot.value.reason == "DOTFILE_BLOCKED"

        with pytest.raises(PathAccessError) as e_ext:
            policy.check_file(str(bad_ext), kind="filing")
        assert e_ext.value.reason == "EXTENSION_BLOCKED"
        with pytest.raises(PathAccessError) as e_json:
            policy.check_file(str(state_json), kind="filing")
        assert e_json.value.reason == "EXTENSION_BLOCKED"

        with pytest.raises(PathAccessError) as e_sz:
            policy.check_file(str(big))
        assert e_sz.value.reason == "FILE_TOO_LARGE"

        with pytest.raises(PathAccessError) as e_cnt:
            policy.check_files([str(good)] * 4)
        assert e_cnt.value.reason == "TOO_MANY_FILES"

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
        assert parse_root_uri(spaced.as_uri()) == os.path.realpath(spaced)
        assert parse_root_uri("https://example.com/a") is None


# ── 2. Tier-1 RAM Cache, Invalidation, Isolation, Tombstones ────────────────

def test_session_cache_hits_invalidation_and_null_stripping():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme_10k.htm"
        p.write_bytes(_debt_html("1,000", "500", "1,500"))
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore()

        # Turn 1: cold miss -> caches state in RAM, strips null keys
        r1 = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches", "no_llm": True},
                      policy=policy, store=store)
        assert r1["ok"] is True
        assert r1["cache"]["state_hit"] is False
        assert "diff" not in r1 and "solution" not in r1 and "solver_op" not in r1

        # Turn 2 (same paths): Tier-1 RAM hit
        t0 = time.perf_counter()
        r2 = mcp_call("solve", {"paths": [str(p)], "question": "What is total debt?", "no_llm": True},
                      policy=policy, store=store)
        assert r2["ok"] is True
        assert r2["cache"]["state_hit"] is True
        assert (time.perf_counter() - t0) * 1000.0 < 500.0

        # 1-byte file edit -> automatic cache invalidation
        time.sleep(0.02)
        p.write_bytes(_debt_html("1,001", "500", "1,501"))
        r_new = mcp_call("solve", {"paths": [str(p)], "question": "Total debt?", "no_llm": True},
                         policy=policy, store=store)
        assert r_new["ok"] is True
        assert r_new["cache"]["state_hit"] is False


def test_session_immutable_probe_and_program_merge_back():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme.htm"
        p.write_bytes(_debt_html())
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore()

        r1 = mcp_call("solve", {
            "paths": [str(p)], "program": _program(),
            "op": "capacity", "no_llm": True,
        }, policy=policy, store=store)
        assert r1["ok"] is True
        assert r1["solution"]["max_capacity"] == 500_000_000.0

        r2 = mcp_call("solve", {
            "paths": [str(p)], "op": "simulate",
            "facts": {"ebitda": 999_000_000.0},
            "items": [{"item_id": "t1", "basket_id": "B1", "amount": 200_000_000.0}],
            "no_llm": True,
        }, policy=policy, store=store)
        assert r2["ok"] is True
        assert r2["cache"]["program_hit"] is True
        assert r2["cost_usd"] == 0.0
        entry = next(iter(store._sessions.values()))
        assert "ebitda" not in (entry.state.facts or {})


def test_failed_compile_tombstone_and_default_zero_cost():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "acme.htm"
        p.write_bytes(_debt_html())
        policy = PathPolicy.from_env(roots=[td])
        store = SessionStore()
        calls = {"n": 0}

        def _fake_cold_compile(st, *args, **kwargs):
            calls["n"] += 1
            return st, 0.002, False, ["COMPILE_FAILED: Section 4.10 is [Reserved]"]

        with mock.patch("qleric.surface._cold_compile_step", side_effect=_fake_cold_compile):
            r1 = mcp_call("solve", {
                "paths": [str(p)],
                "question": "Calculate maximum debt capacity under Section 4.10.",
                "no_llm": False,
            }, policy=policy, store=store)
            assert calls["n"] == 1
            assert r1["ok"] is True
            assert r1.get("compile_note") == "no_program_compiled_using_grounded_evidence"
            assert r1["cache"]["tombstone_hit"] is False

            r2 = mcp_call("solve", {
                "paths": [str(p)],
                "question": "What is the exact debt headroom allowed under Section 4.10?",
                "no_llm": False,
            }, policy=policy, store=store)
            assert calls["n"] == 1
            assert r2["ok"] is True
            assert r2["cache"]["tombstone_hit"] is True
            assert r2["cost_usd"] == 0.0

            # Omitted no_llm on read-only question stays $0 by default
            r3 = mcp_call("solve", {
                "paths": [str(p)],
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
        store = SessionStore()

        r1 = mcp_call("solve", {
            "paths": [str(p1), str(p2)],
            "question": "List total debt tranches",
        }, policy=policy, store=store)
        assert r1["ok"] is True
        assert r1["cache"]["state_hit"] is False
        assert "10k.htm" in r1["capital_structure_summary"]

        # Subset hits cache and omits already-sent capital_structure_summary
        r2 = mcp_call("solve", {
            "paths": [str(p2)],
            "question": "What is Section 6.05 ratio limit?",
        }, policy=policy, store=store)
        assert r2["ok"] is True
        assert r2["cache"]["state_hit"] is True
        assert "capital_structure_summary" not in r2

        # lens='finance' restores full capital_structure_summary
        r3 = mcp_call("solve", {
            "paths": [str(p1), str(p2)],
            "question": "Summary",
            "lens": "finance",
        }, policy=policy, store=store)
        assert r3["ok"] is True
        assert "10k.htm" in r3["capital_structure_summary"]


# ── 3. Modern MCP Protocol, Lean Schema, Roots, CLI ─────────────────────────

def test_advertised_schema_is_lean():
    assert [t["name"] for t in TOOLS] == ["solve"]
    props = TOOLS[0]["inputSchema"]["properties"]
    assert len(props) <= 15
    assert "session_id" not in props
    assert "state" not in props
    assert "include_state" not in props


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


def test_mcp_server_protocol_and_roots():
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
        server = MCPServer(policy=PathPolicy.from_env(roots=[]), store=SessionStore(), out=buf)

        r_init = _send(server, buf, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {"roots": {"listChanged": True}}},
        })
        assert r_init[0]["result"]["protocolVersion"] == "2025-06-18"
        assert r_init[0]["result"]["capabilities"] == {"tools": {}}

        r_roots_req = _send(server, buf, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert len(r_roots_req) == 1 and r_roots_req[0]["method"] == "roots/list"
        _send(server, buf, {
            "jsonrpc": "2.0", "id": r_roots_req[0]["id"],
            "result": {"roots": [{"uri": root_dir.as_uri(), "name": "filings"}]},
        })

        assert _send(server, buf, {"jsonrpc": "2.0", "id": 2, "method": "ping"})[0]["result"] == {}
        t_list = _send(server, buf, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})[0]["result"]["tools"]
        assert [t["name"] for t in t_list] == ["solve"]
        assert t_list[0]["annotations"]["readOnlyHint"] is True
        assert "outputSchema" in t_list[0]

        reply = _send(server, buf, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(filing)], "question": "List debt", "no_llm": True}},
        })[0]["result"]
        assert reply["structuredContent"]["ok"] is True

        denied_reply = _send(server, buf, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(blocked)], "no_llm": True}},
        })[0]["result"]
        assert denied_reply["isError"] is True
        assert denied_reply["structuredContent"]["error_code"] == "PATH_DENIED"

        bad_op = _send(server, buf, {
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(filing)], "op": "bogus_op"}},
        })[0]["result"]
        assert bad_op["isError"] is True
        assert bad_op["structuredContent"]["error_code"] == "INVALID_OP"
        assert "capacity" in bad_op["structuredContent"]["hint"]

        # Removed methods return standard JSON-RPC -32601
        assert _send(server, buf, "{not valid json")[0]["error"]["code"] == -32700
        assert _send(server, buf, {"jsonrpc": "2.0", "id": 9, "method": "resources/list"})[0]["error"]["code"] == -32601

        _send(server, buf, {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}})
        assert _send(server, buf, {
            "jsonrpc": "2.0", "id": 99, "method": "tools/call",
            "params": {"name": "solve", "arguments": {"paths": [str(filing)], "no_llm": True}},
        }) == []


def test_mcp_2024_legacy_omits_structured_content():
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "co.htm"
        f.write_bytes(_debt_html())
        buf = io.StringIO()
        server = MCPServer(policy=PathPolicy.from_env(roots=[td]), store=SessionStore(), out=buf)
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
            [sys.executable, "-m", "qleric", "mcp", "--root", td, "--max-file-mb", "10"],
            input=stdin_payload, text=True, capture_output=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2
        assert lines[0]["result"]["protocolVersion"] == "2025-06-18"
        assert lines[1]["result"]["structuredContent"]["ok"] is True
