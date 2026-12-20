"""Fix 1 hermetic tests ($0): solver routing, explicit section pinning,
evidence-first lean MCP/CLI payloads."""
from __future__ import annotations

import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from qleric import parse, solve_docs
from qleric.ingest.types import Document, Page
from qleric.surface import _has_solver_intent
from qleric.synth.context import pack_query_context


def test_bare_nouns_do_not_trigger_solver_intent():
    for q in (
        "what consent threshold is in Section 9.02?",
        "What is the sacred consent right in Section 9.02?",
        "what minimum coverage ratio is in Section 7.10?",
        "what maximum leverage ratio does Section 7.10 require?",
        "what is the basket in Section 7.02?",
        "does Section 7.02 permit the borrower to incur debt?",
        "how does Section 9.02 amend the agreement?",
        "is the borrower compliant under Section 7.10?",
    ):
        assert not _has_solver_intent(q), q


def test_compute_phrasing_triggers_solver_intent():
    for q in (
        "What is the total debt capacity headroom across the stack?",
        "What is the maximum debt capacity?",
        "How much additional debt can the borrower incur under Section 7.02 given EBITDA of $500 million?",
        "Can the borrower incur $600 million of additional debt?",
        "Would the borrower breach the leverage covenant if EBITDA falls?",
        "What is the tipping point for the coverage ratio?",
        "Calculate the maximum incurrence capacity.",
        "What is the pro forma leverage after the acquisition?",
        "Stack capacity across the two facilities.",
        "What is the remaining headroom?",
    ):
        assert _has_solver_intent(q), q


def test_medium_intent_suppressed_for_section_retrieval():
    assert not _has_solver_intent("what is the headroom in Section 7.02?")
    assert not _has_solver_intent("what does the pro forma covenant in Section 7.10 require?")


def _credit_doc() -> Document:
    text = (
        "Section 4.15. Limitation on Liens. The Borrower shall not create any Lien "
        "securing Indebtedness in excess of $900,000,000 outside the baskets.\n"
        "Section 4.16. [Reserved].\n"
        "Section 4.17. Limitation on Sale-Leaseback. The Borrower shall not enter "
        "into any Sale-Leaseback Transaction unless Consolidated Net Income is positive.\n"
        "Section 4.18. [Reserved].\n"
        "Section 4.20. Intentionally omitted.\n"
        "Section 9.02. Amendments and Waivers. No amendment shall be "
        "effective without consent of Lenders holding at least 66-2/3% of the Loans.\n"
    )
    return Document(format="html", pages=[Page(number=1, text=text)])


def test_loaded_program_bare_question_stays_inspect():
    html = (
        b"<html><body><h1>CREDIT AGREEMENT</h1>"
        b"<p>Section 9.02. Amendments and Waivers. No amendment shall be "
        b"effective without consent of Lenders holding at least 66-2/3% of the Loans.</p>"
        b"</body></html>"
    )
    program = {
        "program_id": "acme_ca", "base_rule": "DENY",
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"const": 500_000_000.0}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                        "conditions": [], "basket_id": "B1"}],
        "governance_rules": [
            {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True}],
    }
    doc = parse(html, "html")
    seeded = solve_docs({"credit": (html, doc)}, program=program, no_llm=True)
    assert seeded["state"]["programs"]
    out = solve_docs(state=seeded["state"],
                     question="what consent threshold is in Section 9.02?")
    assert out["mode"] == "inspect"
    assert out["solution"] is None
    assert out["cost_usd"] == 0.0


def test_capital_structure_summary_is_compact():
    from qleric.surface import _capital_structure_summary

    cs = {"fy25": {
        "periods": ["2025-12-31"],
        "rows": [{"label": "Term Loan B", "kind": "tranche", "amount": 1000.0,
                  "currency": "USD", "period": "2025-12-31", "due_year": 2030,
                  "bbox": [0, 0, 9, 9], "verbatim": "junk"}]
        + [{"label": f"T{i}", "amount": 1.0} for i in range(30)],
        "printed_totals": [{"label": "Total debt", "amount": 1500.0, "currency": "USD"}],
        "reconciliations": [{"period": "2025-12-31", "status": "EXACT", "delta": 0}],
    }}
    summary = _capital_structure_summary(cs)
    entry = summary["fy25"]
    assert entry["tranches"][0] == {"label": "Term Loan B", "kind": "tranche",
                                     "amount": 1000, "currency": "USD",
                                     "period": "2025-12-31", "due_year": 2030}
    assert len(entry["tranches"]) == 24
    assert entry["printed_totals"] == [{"label": "Total debt", "amount": 1500, "currency": "USD"}]
    assert entry["reconciliations"] == [{"period": "2025-12-31", "status": "EXACT"}]
    assert _capital_structure_summary({}) == {}


def test_pack_pins_every_cited_section_including_reserved():
    pkt = pack_query_context(
        {"credit": _credit_doc()},
        "Section 4.16, Section 4.17, and Section 4.18",
    )
    sids = [s["section_id"] for s in pkt["selected_sections"]]
    assert {"4.16", "4.17", "4.18"} <= set(sids), sids
    # Pinned order is preserved at the front of the selection.
    assert sids[:3] == ["4.16", "4.17", "4.18"], sids
    assert "[Reserved]" in pkt["text"]
    for sid in ("4.16", "4.17", "4.18"):
        assert f"§{sid}" in pkt["text"]


def test_pack_pins_intentionally_omitted_section():
    pkt = pack_query_context({"credit": _credit_doc()}, "Section 4.20")
    assert "4.20" in [s["section_id"] for s in pkt["selected_sections"]]
    assert "Intentionally omitted" in pkt["text"]


def test_pack_pins_section_cited_only_in_question_text():
    pkt = pack_query_context(
        {"credit": _credit_doc()},
        "what consent threshold is in Section 9.02?",
    )
    assert "9.02" in [s["section_id"] for s in pkt["selected_sections"]]
    assert "66-2/3%" in pkt["text"]


def test_solve_docs_bare_noun_question_is_zero_cost_inspect():
    html = (
        b"<html><body><h1>CREDIT AGREEMENT</h1>"
        b"<p>Section 9.02. Amendments and Waivers. No amendment shall be "
        b"effective without consent of Lenders holding at least 66-2/3% of the Loans.</p>"
        b"</body></html>"
    )
    calls: list = []

    def proposer(prompt):
        calls.append(prompt)
        raise AssertionError("proposer must not be called for verbatim retrieval")

    out = solve_docs(
        {"credit": (html, parse(html, "html"))},
        "what consent threshold is in Section 9.02?",
        proposer_fn=proposer,
    )
    assert calls == []
    assert out["cost_usd"] == 0.0
    assert out["mode"] == "inspect"
    assert out["solution"] is None
    assert "66-2/3%" in out["evidence"]["text"]
    assert list(out).index("evidence") < list(out).index("solution")


def test_mcp_and_cli_payloads_are_lean_and_evidence_first():
    html = (
        b"<html><body><h1>10-K</h1><p>Long-term debt, net $1,450,000</p>"
        b"<p>Term Loan B $1,000,000,000 due 2030</p></body></html>"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fy.html"
        p.write_bytes(html)

        from qleric.mcp import call as mcp_call

        res = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches", "no_llm": True})
        assert res["ok"] is True
        assert "state" not in res
        assert "capital_structure_summary" in res

        res_full = mcp_call("solve", {"paths": [str(p)], "question": "List debt tranches",
                                      "no_llm": True, "include_state": True})
        assert "state" in res_full
        wire = json.dumps(res)
        assert wire.index('"evidence"') < wire.index('"solution"')
        assert "Term Loan B" in wire[:12000]

        from qleric.cli import main

        state_out = Path(td) / "state.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["solve", str(p), "-q", "List debt tranches", "--no-llm",
                       "--save-state", str(state_out)])
        assert rc == 0
        cli = json.loads(buf.getvalue())
        assert "state" not in cli
        assert buf.getvalue().index('"evidence"') < buf.getvalue().index('"solution"')
        # --save-state still persists the full IssuerState.
        saved = json.loads(state_out.read_text())
        assert saved["schema_version"] == "7.1"


def test_capital_structure_summary_prioritizes_latest_period_and_totals():
    from qleric.surface import _capital_structure_summary

    rows = []
    for i in range(15):
        rows.append({"label": f"Notes {i}", "kind": "tranche", "amount": 100.0,
                     "currency": "USD", "period": "2025", "due_year": 2029,
                     "secured_hint": "unspecified"})
        rows.append({"label": f"Notes {i}", "kind": "tranche", "amount": 200.0,
                     "currency": "USD", "period": "2026", "due_year": 2031,
                     "secured_hint": "explicit_secured" if i == 0 else "unspecified"})
    cs = {"fy26": {
        "periods": ["2025", "2026"],
        "rows": rows,
        "printed_totals": [{"label": "Total debt", "amount": 3000.0, "currency": "USD", "period": "2026"}],
        "reconciliations": [{"period": "2026", "status": "EXACT_GROSS", "delta_usd": 0}],
    }}
    entry = _capital_structure_summary(cs)["fy26"]
    p26 = [r for r in entry["tranches"] if r["period"] == "2026"]
    assert len(p26) == 15  # none of the latest-period tranches dropped by [:24]
    assert sum(r["amount"] for r in p26) == 3000
    assert entry["summary"]["total_gross_usd"] == 3000.0
    assert entry["summary"]["maturity_wall_year"] == 2031
    assert entry["summary"]["maturity_wall_usd"] == 3000.0
    assert entry["summary"]["secured_usd"] == 200.0


def test_pinned_span_fallback_skips_toc_entry():
    from qleric.synth.context import _pinned_span_text

    toc = "TABLE OF CONTENTS\nSection 8.05 [Reserved] ............................ 42\n"
    body = "\n".join(["Filler paragraph line " + str(i) for i in range(12)])
    op = "\nSection 8.05 [Reserved].\nSection 8.06 Notices. All notices shall be in writing."
    doc = Document(format="html", pages=[
        Page(number=1, text=toc),
        Page(number=2, text=body + op),
    ])
    got = _pinned_span_text(doc, "8.05")
    assert got is not None
    pg, txt = got
    assert pg == 2
    assert "[Reserved]" in txt
    assert "42" not in txt


def test_compact_capital_schedule_drops_prior_period_before_shredding_labels():
    from qleric.state import compact_capital_schedule

    rows = []
    for p in ("2024", "2025"):
        for i in range(25):
            rows.append({
                "label": f"5.400% Senior Secured Notes Series {i:02d} due 2030",
                "kind": "tranche", "amount": 500_000_000, "currency": "USD",
                "period": p, "due_year": 2030, "secured_hint": "explicit_secured",
                "entity_group": "Operating Subsidiary Group",
            })
    sched = {
        "source": "debt_schedule",
        "periods": ["2025", "2024"],
        "rows": rows,
        "printed_totals": [
            {"label": "Total debt", "amount": 12_500_000_000, "currency": "USD", "period": "2025"},
            {"label": "Total debt", "amount": 12_500_000_000, "currency": "USD", "period": "2024"},
        ],
        "reconciliations": [
            {"period": "2025", "status": "EXACT_GROSS", "delta_usd": 0},
            {"period": "2024", "status": "EXACT_GROSS", "delta_usd": 0},
        ],
    }
    out = compact_capital_schedule(sched)
    assert len(json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")) <= 8192
    assert all(r["period"] == "2025" for r in out["rows"])
    assert all(len(r["label"]) >= 30 for r in out["rows"])
    assert len(out["reconciliations"]) == 2


def test_lean_wire_payload_puts_cs_before_evidence_and_dedups_arrays():
    from qleric.surface import _lean_solve_payload

    raw = {
        "ok": True, "op": "solve", "mode": "inspect", "solver_op": None,
        "evidence": {
            "text": "hello", "char_len": 5, "selected_sections": [],
            "capital_structure": [{"label": "dup"} for _ in range(10)],
            "statement_rows": [{"row": "dup"} for _ in range(10)],
        },
        "capital_structure_summary": {"doc1": {"summary": {"total_gross_usd": 1000}}},
        "solution": None,
        "state": {"big": "x" * 5000},
    }
    lean = _lean_solve_payload(raw)
    keys = list(lean)
    assert "state" not in lean
    assert keys.index("capital_structure_summary") < keys.index("evidence") < keys.index("solution")
    assert "capital_structure" not in lean["evidence"]
    assert "statement_rows" not in lean["evidence"]


def test_pack_query_context_includes_cover_header_for_legal_doc():
    doc = Document(format="html", pages=[
        Page(number=1, text="ACME CORP. $750,000,000 6.250% SENIOR NOTES DUE 2033\nTABLE OF CONTENTS\nSection 1.01 Definitions 1"),
        Page(number=2, text=(
            "Section 4.03 Limitation on Debt. The Company shall not, and shall not permit any "
            "Restricted Subsidiary to, incur any Indebtedness exceeding $500,000,000 in aggregate "
            "principal amount outstanding at any time except as expressly permitted under Section 4.03(b)."
        )),
    ])
    pkt = pack_query_context({"ind": doc}, "What are the note terms and debt limit?")
    assert "## Document Headers" in pkt["text"]
    assert "6.250%" in pkt["text"]
    assert "750,000,000" in pkt["text"]
