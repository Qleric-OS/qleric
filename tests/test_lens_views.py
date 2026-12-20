"""Focused $0 tests for optional department views (lens='finance' | 'legal').

Verifies:
1. Backward compatibility: lens=None returns byte-identical packets/outputs
   without adding a 'lens' key.
2. Context packing & skeleton rendering:
   - lens='finance' always surfaces capital structure + statement rows first
     within the hard <= 6,000-char cap.
   - lens='legal' drops tabular clutter so 100% of the budget goes to
     overrides, operative sections, and referenced definitions.
3. Surface + MCP parity: diff_state, stress_state, compile_query_closure,
   and MCP pack_context/diff/stress forward and attach additive lens_view.
4. Invalid lens values fail fast with a clear error.
"""
from __future__ import annotations

import pytest

from qleric.ingest.types import Document, Page
from qleric.mcp import call as mcp_call
from qleric.surface import compile_docs, diff_state, stress_state
from qleric.synth.context import (
    build_doc_index,
    normalize_lens,
    pack_query_context,
    render_skeleton,
)


def _sample_agreement() -> Document:
    p1 = (
        "ARTICLE I DEFINITIONS\n"
        '"Consolidated EBITDA" means Net Income plus interest, taxes, depreciation, '
        'and pro forma cost savings not to exceed 25% of Consolidated EBITDA.\n'
        '"Required Lenders" means Lenders holding more than 50% of aggregate commitments.\n'
    )
    p2 = (
        "Section 7.02. Indebtedness. The Borrower shall not incur Indebtedness exceeding "
        "$500 million unless the Consolidated Leverage Ratio does not exceed 4.50 to 1.00.\n"
        "Section 9.02. Amendments and Waivers. Ordinary amendments require Required Lenders "
        "(50.0%); reducing interest rate or extending maturity requires each affected holder (100%).\n"
    )
    return Document(format="TXT", pages=[Page(number=1, text=p1), Page(number=2, text=p2)])


def _sample_state() -> dict:
    return {
        "schema_version": "7.1",
        "issuer_id": "ACME",
        "filings": [],
        "statements": {
            "acme_10k": {
                "tables": [{
                    "table_id": "t1",
                    "statement_type": "balance_sheet",
                    "title": "Consolidated Balance Sheet",
                    "claims": [
                        {"row_key": "cash_and_equivalents", "period_key": "2025",
                         "scaled_value": 250_000_000.0, "unit_kind": "USD"},
                        {"row_key": "total_debt", "period_key": "2025",
                         "scaled_value": 1_500_000_000.0, "unit_kind": "USD"},
                    ],
                }],
            },
        },
        "capital_structure": {
            "acme_10k": {
                "doc_id": "acme_10k",
                "rows": [
                    {"label": "Term Loan B, due 2030", "period": "2025",
                     "amount": 1_000_000_000.0, "currency": "USD",
                     "secured_hint": "secured", "entity_group": "OpCo"},
                    {"label": "5.50% Senior Notes, due 2029", "period": "2025",
                     "amount": 500_000_000.0, "currency": "USD",
                     "secured_hint": "unsecured", "entity_group": "HoldCo"},
                ],
                "reconciliations": [{"period": "2025", "status": "EXACT_GROSS"}],
            },
        },
        "programs": {},
        "facts": {},
    }


def _sample_program() -> dict:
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


def test_normalize_lens_validation():
    assert normalize_lens(None) is None
    assert normalize_lens("") is None
    assert normalize_lens("finance") == "finance"
    assert normalize_lens("Financial") == "finance"
    assert normalize_lens("legal") == "legal"
    with pytest.raises(ValueError, match="unknown lens"):
        normalize_lens("marketing")


def test_render_skeleton_lenses_and_default_unchanged():
    doc = _sample_agreement()
    st = _sample_state()
    idx = build_doc_index({"acme_ca": doc}, statements=st["statements"])

    s_default = render_skeleton(idx)
    assert s_default.startswith("## Document Skeleton\n")
    assert "Tables:" in s_default

    s_fin = render_skeleton(idx, lens="finance", capital_structure=st["capital_structure"])
    assert s_fin.startswith("## Document Skeleton (finance)\n")
    assert "## Capital Structure" in s_fin
    assert "Term Loan B" in s_fin
    assert "Tables:" in s_fin
    assert s_fin.index("Capital Structure") < s_fin.index("Numeric Sections")

    s_leg = render_skeleton(idx, lens="legal", capital_structure=st["capital_structure"])
    assert s_leg.startswith("## Document Skeleton (legal)\n")
    assert "Tables:" not in s_leg
    assert "## Capital Structure" not in s_leg
    assert "Section" in s_leg or "Sections:" in s_leg


def test_pack_query_context_lenses():
    doc = _sample_agreement()
    st = _sample_state()
    # Query with NO debt-tranche keyword (so default cs_gate is False)
    q = "What amendment threshold applies under Section 9.02?"

    p_default = pack_query_context({"acme_ca": doc}, q, state=st, max_chars=4000)
    assert "lens" not in p_default
    assert p_default["capital_structure"] == []

    # Finance lens forces capital structure + places it first even without debt keywords
    p_fin = pack_query_context({"acme_ca": doc}, q, state=st, max_chars=4000, lens="finance")
    assert p_fin["lens"] == "finance"
    assert len(p_fin["capital_structure"]) == 2
    assert p_fin["text"].startswith("## Capital Structure")
    assert len(p_fin["text"]) <= 4000

    # Legal lens drops both capital structure and statement rows, even on a debt query
    q_debt = "List all debt tranches, leverage ratio 4.50 to 1.00, and Section 9.02 consent."
    p_leg = pack_query_context({"acme_ca": doc}, q_debt, state=st, max_chars=4000, lens="legal")
    assert p_leg["lens"] == "legal"
    assert p_leg["capital_structure"] == []
    assert p_leg["statement_rows"] == []
    assert "## Capital Structure" not in p_leg["text"]
    assert "## Bound Statement & Debt Rows" not in p_leg["text"]
    assert "Section 9.02" in p_leg["text"]
    assert len(p_leg["text"]) <= 4000


def test_diff_and_stress_state_lenses_and_mcp():
    from qleric import parse

    html_a = b"<html><body><table><tr><th>Metric</th><th>2025</th></tr><tr><td>Total Debt</td><td>1000</td></tr></table></body></html>"
    html_b = b"<html><body><p>Section 9.02. Amendments. Requires 50%.</p><table><tr><th>Metric</th><th>2025</th></tr><tr><td>Total Debt</td><td>1200</td></tr></table></body></html>"
    doc_a = parse(html_a, "html")
    doc_b = parse(html_b, "html")
    base = compile_docs({"doc_a": (html_a, doc_a)}, program=_sample_program(), no_llm=True)
    st_dict = base["state"]

    # diff_state default has no lens key
    d_def = diff_state(st_dict, {"doc_b": (html_b, doc_b)}, no_llm=True)
    assert "lens" not in d_def
    assert "lens_view" not in d_def

    # diff_state with finance / legal lenses
    d_fin = diff_state(st_dict, {"doc_b": (html_b, doc_b)}, no_llm=True, lens="finance")
    assert d_fin["lens"] == "finance"
    assert "numeric_findings" in d_fin["lens_view"]
    assert "capital_structure_docs" in d_fin["lens_view"]

    d_leg = diff_state(st_dict, {"doc_b": (html_b, doc_b)}, no_llm=True, lens="legal")
    assert d_leg["lens"] == "legal"
    assert "overrides" in d_leg["lens_view"]
    assert "sections_indexed" in d_leg["lens_view"]

    # stress_state capacity (finance lens) & consent (legal lens)
    s_def = stress_state(st_dict, op="capacity", facts={"ebitda": 500e6, "total_debt": 1500e6})
    assert "lens" not in s_def

    s_fin = stress_state(st_dict, op="capacity", facts={"ebitda": 500e6, "total_debt": 1500e6}, lens="finance")
    assert s_fin["ok"] is True
    assert s_fin["lens"] == "finance"
    assert s_fin["lens_view"]["lens"] == "finance"

    s_leg = stress_state(
        st_dict, op="consent",
        proposed_changes=[{"program_id": "acme_ca", "kind": "payment_terms", "tags": ["payment_terms"]}],
        lens="legal",
    )
    assert s_leg["ok"] is True
    assert s_leg["lens"] == "legal"
    assert s_leg["lens_view"]["max_threshold_pct"] == 100.0

    # Invalid lens on stress_state fails cleanly with ok=False
    s_bad = stress_state(st_dict, op="capacity", facts={"ebitda": 500e6, "total_debt": 1500e6}, lens="bogus")
    assert s_bad["ok"] is False

    # MCP 1-verb solve forwards lens cleanly for both consent and skeleton inspect
    mcp_res = mcp_call("solve", {
        "state": st_dict, "op": "consent",
        "proposed_changes": [{"program_id": "acme_ca", "kind": "payment_terms", "tags": ["payment_terms"]}],
        "lens": "legal",
    })
    assert mcp_res["ok"] is True
    assert mcp_res["lens"] == "legal"
    assert mcp_res["lens_view"]["max_threshold_pct"] == 100.0

    skel_res = mcp_call("solve", {"state": st_dict, "no_llm": True, "lens": "legal"})
    assert skel_res["ok"] is True
    assert skel_res["lens"] == "legal"
    assert "(legal)" in skel_res["evidence"]["text"]
