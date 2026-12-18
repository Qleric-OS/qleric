"""v10 Slices 1 & 2 hermetic tests ($0): doc_index + <= 6,000-char closure packer."""
from __future__ import annotations

import json
import time

from qleric.ingest.types import Document, Page
from qleric.state import IssuerState, new_state
from qleric.surface import compile_docs, diff_state
from qleric.synth.context import (
    DEFAULT_CONTEXT_MAX_CHARS,
    DEFAULT_SKELETON_MAX_CHARS,
    build_doc_index,
    merge_doc_index,
    pack_query_context,
    render_skeleton,
)


def _synthetic_credit_doc() -> Document:
    toc = (
        "TABLE OF CONTENTS\n"
        "Section 1.01 Defined Terms ........................................ 2\n"
        "Section 7.02 Indebtedness ......................................... 3\n"
        "Section 7.10 Financial Covenant ................................... 4\n"
        "Section 9.02 Amendments and Waivers ............................... 5\n"
    )
    p2 = (
        'ARTICLE I DEFINITIONS\n'
        'Section 1.01. Defined Terms. As used in this Agreement:\n'
        '"Consolidated EBITDA" means Consolidated Net Income plus interest, taxes, '
        'depreciation and amortization, plus (v) restructuring charges not to exceed '
        '10% of Consolidated EBITDA, plus (viii) pro forma cost savings not to exceed '
        '30% of Consolidated EBITDA in any Test Period.\n'
        '"Required Lenders" means Lenders having Loans and unused Commitments '
        'representing more than 50% of the aggregate Loans and unused Commitments.\n'
    )
    p3 = (
        "ARTICLE VII NEGATIVE COVENANTS\n"
        "Section 7.02. Indebtedness. The Borrower shall not incur Indebtedness, "
        "except (a) Indebtedness in an aggregate principal amount not to exceed "
        "$500,000,000, and (b) pari passu first-lien Indebtedness so long as the "
        "Consolidated First Lien Net Leverage Ratio is no greater than 4.00:1.00.\n"
    )
    p4 = (
        "Section 7.10. Financial Covenant. The Borrower shall not permit the "
        "Consolidated First Lien Net Leverage Ratio as of the last day of any "
        "fiscal quarter to be greater than 4.25:1.00.\n"
    )
    p5 = (
        "ARTICLE IX MISCELLANEOUS\n"
        "Section 9.02. Amendments and Waivers. No amendment or waiver shall be "
        "effective unless signed by Required Lenders; provided that no amendment "
        "shall reduce principal or extend maturity without the consent of each "
        "affected Lender, nor release all or substantially all Collateral without "
        "the consent of Lenders holding at least 66-2/3% of the Loans.\n"
    )
    pages = [Page(number=i + 1, text=t) for i, t in enumerate([toc, p2, p3, p4, p5])]
    return Document(format="html", pages=pages)


def _synthetic_amendment_doc() -> Document:
    p1 = (
        "AMENDMENT NO. 1 TO CREDIT AGREEMENT\n"
        "Section 1. Amendments. Section 7.10 of the Credit Agreement is hereby amended "
        "by replacing '4.25:1.00' with '4.75:1.00' for all fiscal quarters ending "
        "through December 31, 2026.\n"
    )
    return Document(format="html", pages=[Page(number=1, text=p1)])


def _synthetic_periodic_doc() -> Document:
    p1 = (
        "CONSOLIDATED BALANCE SHEETS (in thousands)\n"
        "Total current assets $ 2,297,481 $ 1,980,000\n"
        "Total current liabilities $ 997,586 $ 880,000\n"
        "Long-term debt, net $ 1,450,000 $ 1,420,000\n"
    )
    return Document(format="html", pages=[Page(number=1, text=p1)])


def test_build_doc_index_extracts_sections_defs_overrides_and_tables():
    credit = _synthetic_credit_doc()
    amend = _synthetic_amendment_doc()
    stmts = {
        "periodic_2025": {
            "tables": [{
                "table_id": "t_bs",
                "statement_type": "balance_sheet",
                "title": "Consolidated Balance Sheets",
                "claims": [
                    {"row_key": "total_current_assets", "period_key": "2024-12-31",
                     "scaled_value": 2297481000.0, "unit_kind": "USD"},
                    {"row_key": "total_current_liabilities", "period_key": "2024-12-31",
                     "scaled_value": 997586000.0, "unit_kind": "USD"},
                ],
            }]
        }
    }
    idx = build_doc_index([("credit_base", credit), ("amend_1", amend)], statements=stmts)
    sids = {s["section_id"] for s in idx["sections"]}
    assert {"7.02", "7.10", "9.02"} <= sids
    sec710 = [s for s in idx["sections"] if s["section_id"] == "7.10"][0]
    assert sec710["page_start"] == 4
    assert any("4.25:1.00" in c for c in sec710["cues"])
    sec902 = [s for s in idx["sections"] if s["section_id"] == "9.02"][0]
    assert any("66-2/3%" in c or "Required Lenders" in c for c in sec902["cues"])

    terms = {d["term"] for d in idx["definitions"]}
    assert "Consolidated EBITDA" in terms
    assert "Required Lenders" in terms

    assert any(o["source_doc"] == "amend_1" and o["target_doc"] == "credit_base"
               and o["target_section"] == "7.10" for o in idx["overrides"])
    assert len(idx["debt_tables"]) == 1
    assert len(idx["debt_tables"][0]["rows"]) == 2
    # Compact serialization bound (< 20 KB per doc)
    assert len(json.dumps(idx)) < 20_000


def test_state_schema_71_backward_compatibility_and_doc_index_roundtrip():
    empty = new_state("ACME")
    raw_empty = empty.to_dict()
    assert raw_empty["schema_version"] == "7.1"
    assert "doc_index" not in raw_empty
    reloaded = IssuerState.from_dict(raw_empty)
    assert reloaded.doc_index == {}

    idx = build_doc_index([("credit_base", _synthetic_credit_doc())])
    st = new_state("ACME")
    st.doc_index = idx
    raw = st.to_dict()
    assert raw["schema_version"] == "7.1"
    assert "doc_index" in raw
    rt = IssuerState.from_dict(raw)
    assert len(rt.doc_index["sections"]) == len(idx["sections"])
    cloned = rt.clone()
    cloned.doc_index["sections"].clear()
    assert len(rt.doc_index["sections"]) == len(idx["sections"])


def test_render_skeleton_and_merge_doc_index():
    idx1 = build_doc_index([("credit_base", _synthetic_credit_doc())])
    idx2 = build_doc_index([("amend_1", _synthetic_amendment_doc())])
    merged = merge_doc_index(idx1, idx2)
    assert set(merged["docs"].keys()) == {"credit_base", "amend_1"}

    skel = render_skeleton(merged)
    assert len(skel) <= DEFAULT_SKELETON_MAX_CHARS
    assert "credit_base" in skel and "7.10" in skel
    assert "Consolidated EBITDA" in skel


def test_pack_query_context_enforces_hard_cap_and_closure():
    credit = _synthetic_credit_doc()
    amend = _synthetic_amendment_doc()
    periodic = _synthetic_periodic_doc()
    docs = [("credit_base", credit), ("amend_1", amend), ("periodic", periodic)]
    idx = build_doc_index(docs)

    t0 = time.perf_counter()
    pkt = pack_query_context(
        docs,
        "What is the Financial Covenant Section 7.10 leverage ratio after Amendment No. 1, "
        "and what is the clause (viii) 30% Consolidated EBITDA cost savings cap?",
        doc_index=idx,
        max_chars=DEFAULT_CONTEXT_MAX_CHARS,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert pkt["char_len"] <= DEFAULT_CONTEXT_MAX_CHARS
    assert len(pkt["text"]) == pkt["char_len"]
    assert dt_ms < 250.0
    assert "4.75:1.00" in pkt["text"]
    assert "4.25:1.00" in pkt["text"]
    assert "30% of Consolidated EBITDA" in pkt["text"]
    assert not pkt["low_confidence"]

    # Smaller explicit cap is also strictly obeyed
    tiny = pack_query_context(docs, "Section 9.02 consent threshold 66-2/3%", doc_index=idx, max_chars=1200)
    assert tiny["char_len"] <= 1200
    assert "66-2/3%" in tiny["text"]


def test_compile_docs_and_diff_state_populate_doc_index():
    credit = _synthetic_credit_doc()
    amend = _synthetic_amendment_doc()
    c_res = compile_docs([("credit_base", credit)], issuer_id="ACME")
    assert c_res["ok"]
    st = IssuerState.from_dict(c_res["state"])
    assert st.doc_index and "credit_base" in st.doc_index.get("docs", {})

    d_res = diff_state(st, [("amend_1", amend)])
    assert d_res["ok"]
    st2 = IssuerState.from_dict(d_res["state"])
    assert set(st2.doc_index.get("docs", {}).keys()) == {"credit_base", "amend_1"}
