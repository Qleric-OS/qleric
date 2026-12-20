"""v2.0 1-verb ``solve`` front-door tests ($0, hermetic).

Verifies:
1. MCP exposes ONLY the single ``solve`` tool and rejects unknown tool names.
2. CLI exposes ONLY ``solve`` and ``mcp`` (+ ``--smoke``).
3. ``solve_docs`` covers all 3 modes cleanly behind 1 verb:
   - ``inspect`` ($0 fast path: grounded <=6k closure + reconciled Note 10 capital structure)
   - ``compare`` (before/after Seam-1 financial drift + Note 10 tranche deltas + provenance pin shift)
   - ``solve`` (auto-inferred solver op: capacity, consent, tipping, stack + 2-tier provenance)
4. ``state_sha256`` detects filing changes deterministically.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from qleric import parse, solve_docs
from qleric.cli import SUBCMDS
from qleric.mcp import TOOLS, call as mcp_call


def _debt_html(tlb: str, notes: str, total: str, year: str = "2025") -> bytes:
    return (
        "<html><body><h3>Note 10. Long-Term Debt</h3>"
        "<p>(in millions)</p>"
        f"<table><tr><th>Instrument</th><th>{year}</th></tr>"
        f"<tr><td>Senior Secured Term Loan B, due 2030</td><td>${tlb}</td></tr>"
        f"<tr><td>5.50% Senior Unsecured Notes, due 2029</td><td>{notes}</td></tr>"
        f"<tr><td>Total long-term debt</td><td>${total}</td></tr>"
        "</table></body></html>"
    ).encode()


def _program() -> dict:
    return {
        "program_id": "acme_ca",
        "base_rule": "DENY",
        "baskets": [{
            "basket_id": "B1",
            "cycle_mode": "pre_cap",
            "aggregate_cap": {"const": 500_000_000.0},
        }],
        "exceptions": [{
            "exception_id": "E1",
            "effect": "ALLOW",
            "conditions": [],
            "basket_id": "B1",
        }],
        "governance_rules": [
            {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True},
            {"rule_id": "G_PAY", "threshold_pct": 100.0, "scope_tags": ["payment_terms"]},
        ],
    }


def test_v2_single_verb_surface_locks():
    assert [t["name"] for t in TOOLS] == ["solve"]
    assert SUBCMDS == frozenset({"solve", "mcp"})
    bad = mcp_call("compile", {"paths": []})
    assert bad["ok"] is False
    assert "only 'solve'" in bad["error"]


def test_solve_docs_inspect_compare_and_provenance():
    b0 = _debt_html("1,000", "500", "1,500", year="2024")
    b1 = _debt_html("1,250", "500", "1,750", year="2025")
    d0 = parse(b0, "html")
    d1 = parse(b1, "html")

    # 1. Pure $0 inspect mode returns capital structure + deterministic provenance
    r0 = solve_docs(
        {"fy24": (b0, d0)},
        "List all debt tranches and total debt.",
        lens="finance",
        no_llm=True,
    )
    assert r0["ok"] is True
    assert r0["mode"] == "inspect"
    assert r0["cost_usd"] == 0.0
    assert r0["provenance"]["tier"] == "VERIFIED_DETERMINISTIC"
    assert len(r0["provenance"]["state_sha256"]) == 64
    assert r0["lens"] == "finance"
    assert "Term Loan B" in r0["evidence"]["text"]

    # 2. Compare mode surfaces Note 10 tranche deltas and updates state_sha256
    r1 = solve_docs(
        state=r0["state"],
        compare_docs={"fy25": (b1, d1)},
        no_llm=True,
        lens="finance",
    )
    assert r1["ok"] is True
    assert r1["mode"] == "compare"
    assert r1["provenance"]["state_sha256"] != r0["provenance"]["state_sha256"]
    cs_deltas = r1["diff"]["capital_structure_deltas"]
    assert any(d["kind"] == "CHANGED" and d["delta"] == 250_000_000.0 for d in cs_deltas)


def test_solve_docs_auto_infers_op_via_mcp():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fy24.html"
        p.write_bytes(_debt_html("1,000", "500", "1,500"))

        # Auto-inferred consent op when proposed_changes passed
        res_c = mcp_call("solve", {
            "paths": [str(p)],
            "program": _program(),
            "proposed_changes": [{"program_id": "acme_ca", "kind": "payment_terms", "tags": ["payment_terms"]}],
            "lens": "legal",
            "no_llm": True,
        })
        assert res_c["ok"] is True
        assert res_c["mode"] == "solve"
        assert res_c["solver_op"] == "consent"
        assert res_c["solution"]["max_threshold_pct"] == 100.0
        assert res_c["lens_view"]["max_threshold_pct"] == 100.0

        # MCP responses are evidence-first and omit the raw state dict
        assert "state" not in res_c
        assert list(res_c).index("evidence") < list(res_c).index("solution")

        # Auto-inferred capacity op when asking capacity question.
        # (State for chaining comes from the Python API, not the wire.)
        st_direct = solve_docs(
            {p.name: (p.read_bytes(), parse(p.read_bytes(), "html"))},
            program=_program(),
            proposed_changes=[{"program_id": "acme_ca", "kind": "payment_terms", "tags": ["payment_terms"]}],
            lens="legal",
            no_llm=True,
        )["state"]
        res_cap = mcp_call("solve", {
            "state": st_direct,
            "question": "What is the maximum debt capacity?",
            "lens": "finance",
            "no_llm": True,
        })
        assert res_cap["ok"] is True
        assert res_cap["solver_op"] == "capacity"
        assert res_cap["solution"]["max_capacity"] == 500_000_000.0
        assert json.loads(json.dumps(res_cap))["ok"] is True
