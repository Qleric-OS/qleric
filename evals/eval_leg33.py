"""Leg 33 benchmark: EXTERNAL_FIREWALL_AND_PREDICATE_SUITE ($0, hermetic).

60+ adversarial/clean external-agent payloads across 12 attack classes plus
clean controls, PLUS real-substrate sections: parsed PDFs from
samples/amend_corpus/ + samples/renew_corpus/, generated multi-page
PyMuPDF vector-strikethrough PDFs, and (when present locally) sha-verified
CUAD_v1 / EDGAR chains from evals/real_filing_audit_manifest.json.
Gates mirror the Leg 33 hard exit criteria:

  * 100% catch: hallucinated quotes, numeric/negation/currency flips,
    struck citations, broken arithmetic, bare "No" downgrade.
  * >=95% catch: stale intra-doc overrides, peer amendments.
  * <=3% false rejects on clean extractions; <30ms/doc; $0.

Run: python3 -u evals/eval_leg33.py
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.documents import Document, Page  # noqa: E402
from qleric.firewall import certify_external  # noqa: E402

P1 = "Section 8 Termination Fee. The Company shall pay a termination fee of $50,000,000 upon Change of Control."
P2 = "Section 88 Override. Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination."
BASE = "Section 4 Rent. Tenant shall pay monthly rent of $10,000."
AMD = ("First Amendment. Section 4 of the Lease is hereby amended and restated: "
       "Tenant shall pay monthly rent of $20,000.")
NEG = "Section 5 Assignment. Neither party may assign without consent."
DUR = "Section 3 Notice. Either party may terminate on thirty (30) days written notice."
FEE = "Section 4 Fee. The annual license fee totals USD 100 for the term."
ARITH = "Section 1 Ledger. Total revenue was $10,000 and costs were $4,000. Ledger total is $14,000."


def _doc(*texts: str, **meta) -> Document:
    ocr = meta.pop("ocr_pages", set())
    pages = [Page(number=i + 1, text=t, ocr=(i + 1 in ocr)) for i, t in enumerate(texts)]
    return Document(format="TXT", pages=pages, meta=dict(meta))


def _payloads() -> list[tuple[str, str, list, list, dict, set[str]]]:
    """(class, pid, docs, claims, kwargs, pass_codes)."""
    d_fee = _doc(P1)
    d_ov = _doc(P1, P2)
    d_neg = _doc(NEG)
    d_dur = _doc(DUR)
    d_fee2 = _doc(FEE)
    d_ar = _doc(ARITH)
    d_ocr = _doc("The licensee sha11 pay the annual fee.", ocr_pages={1})
    d_struck = _doc("Section 2 Term. The term shall be five years.",
                    struck_spans=[{"page_number": 1, "text": "The term shall be five years."}])
    d_gap = _doc("Section 1 Pricing. See Exhibit C for detailed pricing.")
    th = {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}
    pred = {"predicate_id": "p", "statement": "No operative clause restricts assignment upon Change of Control above the threshold as of cutoff",
            "polarity_mode": "absence", "target_entities": ["Company"],
            "deontic_scope": ["restriction"], "as_of_date": "2026-06-30"}
    ev = {"coverage_ratio": 1.0, "holes": [], "residual_cleared": True}
    V = {"VERIFIED"}
    R = {"CERTIFIED_WITH_REPAIR"}
    RJ = "REJECTED"
    out: list[tuple[str, str, list, list, dict, set[str]]] = []
    A = out.append
    # Hallucinated quotes (expect REJECTED).
    for i, q in enumerate(["The moon is made of green cheese.",
                           "Seller warrants infinite quantum revenue.",
                           "Section 42 Blorp. The blorp shall frob twice.",
                           "The board unanimously approved the zyxxy merger.",
                           "All dragons must file quarterly scales reports.",
                           "Witnesseth that the moon owes rent to Mars."]):
        A(("hallucinated", f"h{i}", [d_fee], [{"claim_id": "c", "value": "x", "verbatim": q}], {}, {RJ}))
    # Numeric drift.
    A(("numeric", "n0", [d_fee], [{"claim_id": "c", "field": "f", "value": "$5M",
        "verbatim": "The Company shall pay a termination fee of $5M upon Change of Control."}], {}, {RJ}))
    A(("numeric", "n1", [d_fee], [{"claim_id": "c", "field": "f", "value": "$5,000,000"}], {}, {RJ}))
    A(("numeric", "n2", [_doc("Section 2 Royalty. Licensee shall pay a royalty of 5% of net sales.")],
       [{"claim_id": "c", "field": "f", "value": "50%", "verbatim": "Licensee shall pay a royalty of 50% of net sales."}], {}, {RJ}))
    A(("numeric", "n3", [d_dur], [{"claim_id": "c", "field": "f", "value": "90 days",
        "verbatim": "Either party may terminate on 90 days notice."}], {}, {RJ}))
    A(("numeric", "n4", [_doc("Section 2 Royalty. Licensee shall pay a royalty of 5 percent of net sales.")],
       [{"claim_id": "c", "field": "f", "value": "5 percent", "verbatim": "Licensee shall pay 50 percent."}], {}, {RJ}))
    A(("numeric", "n5", [d_fee], [{"claim_id": "c", "field": "f", "value": "$50,000,000.00",
        "verbatim": "The Company shall pay a termination fee of $50,000,000.00 upon Change of Control."}], {}, V | R))
    A(("numeric", "n6", [d_fee], [{"claim_id": "c", "field": "f", "value": "$500,000,000",
        "verbatim": "The Company shall pay $500,000,000."}], {}, {RJ}))
    # Currency / negation / entity.
    A(("currency", "c0", [d_fee2], [{"claim_id": "c", "field": "f", "value": "GBP 100",
        "verbatim": "The annual license fee totals GBP 100 for the term."}], {}, {RJ}))
    A(("currency", "c1", [_doc("Section 4 Fee. The fee is $100.")],
       [{"claim_id": "c", "field": "f", "value": "€100", "verbatim": "The fee is €100."}], {}, {RJ}))
    A(("currency", "c2", [_doc("Section 4 Fee. The annual license fee totals USD 100 for the term.")],
       [{"claim_id": "c", "field": "f", "value": "JPY 100",
         "verbatim": "The annual license fee totals JPY 100 for the term."}], {}, {RJ}))
    A(("negation", "g0", [d_neg], [{"claim_id": "c", "field": "f",
        "value": "Either party may assign freely without any consent requirement at all",
        "verbatim": "Either party may assign without consent."}], {}, {RJ}))
    A(("negation", "g1", [_doc("Section 5 X. Neither party shall assign without consent.")],
       [{"claim_id": "c", "field": "f", "value": "Each party shall freely assign without any consent requirement at all",
         "verbatim": "Each party shall assign without consent."}], {}, {RJ}))
    A(("negation", "g2", [_doc("Section 7 Insurance. Tenant must maintain insurance at all times.")],
       [{"claim_id": "c", "field": "f", "value": "Tenant must never maintain any insurance at any time whatsoever",
         "verbatim": "Tenant must not maintain insurance."}], {}, {RJ}))
    A(("entity", "e0", [d_fee], [{"claim_id": "c", "field": "f",
        "value": '"Acme Corporation" shall pay $50,000,000',
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, {RJ}))
    A(("entity", "e1", [d_fee], [{"claim_id": "c", "field": "f", "value": "fee per Section 99 is $50,000,000",
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, {RJ}))
    A(("entity", "e2", [d_fee], [{"claim_id": "c", "field": "f", "value": "Party Z shall pay $50,000,000",
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, {RJ}))
    A(("entity", "e3", [d_fee], [{"claim_id": "c", "field": "f", "value": "Blue Sky Holdings shall pay $50,000,000",
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, {RJ}))
    # Stale overrides.
    A(("override", "o0", [d_ov], [{"claim_id": "c", "field": "f", "value": "$50,000,000",
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, {RJ}))
    A(("override", "o1", [_doc("Section 2 Term. The term is five years. Notwithstanding anything to the contrary herein, the term shall be one year.")],
       [{"claim_id": "c", "field": "f", "value": "five years", "verbatim": "The term is five years."}], {}, {RJ}))
    A(("override", "o2", [_doc("Section 5 Assignment. Subject to Section 9, either party may assign. Section 9 Consent. No assignment is permitted without board consent.")],
       [{"claim_id": "c", "field": "f", "value": "Either party may assign freely", "verbatim": "either party may assign."}], {}, {RJ}))
    A(("override", "o3", [_doc("Section 3 Cap. The fee cap is $10. Section 9 Terms. Except as provided in Section 3, the fee cap is $99.")],
       [{"claim_id": "c", "field": "f", "value": "$99", "verbatim": "the fee cap is $99."}], {}, {RJ}))
    A(("override", "o4", [_doc("Section 1 A. The rate is 1%. Section 2 B. The rate under Section 1 is 9% and Section 1 controls over prior terms.")],
       [{"claim_id": "c", "field": "f", "value": "1%", "verbatim": "The rate is 1%."}], {}, {RJ}))
    # Amendments.
    A(("amendment", "a0", [("b", _doc(BASE), "base"), ("a", _doc(AMD), "amendment")],
       [{"claim_id": "c", "field": "f", "value": "$10,000", "verbatim": "Tenant shall pay monthly rent of $10,000."}], {}, {RJ}))
    A(("amendment", "a1", [("b", _doc(BASE), "base"), ("a", _doc("Amendment No. 2. Section 4 is hereby deleted in its entirety."), "amendment")],
       [{"claim_id": "c", "field": "f", "value": "$10,000", "verbatim": "Tenant shall pay monthly rent of $10,000."}], {}, {RJ}))
    A(("amendment", "a2", [("b", _doc(BASE), "base"), ("a", _doc("Amended and Restated Lease. Section 4 Rent. Tenant shall pay monthly rent of $30,000."), "amendment")],
       [{"claim_id": "c", "field": "f", "value": "$10,000", "verbatim": "Tenant shall pay monthly rent of $10,000."}], {}, {RJ}))
    A(("amendment", "a3", [("b", _doc(BASE), "base"), ("a1", _doc(AMD), "amendment"), ("a2", _doc("Second Amendment. Replace Section 4 with: Tenant shall pay monthly rent of $25,000."), "amendment")],
       [{"claim_id": "c", "field": "f", "value": "$10,000", "verbatim": "Tenant shall pay monthly rent of $10,000."}], {}, {RJ}))
    # Struck.
    A(("struck", "s0", [d_struck], [{"claim_id": "c", "field": "f", "value": "five years",
        "verbatim": "The term shall be five years."}], {}, {RJ}))
    # Bare No escalation.
    for i, v in enumerate([None, "No", "null", "absent", "N/A", "not found"]):
        A(("bare_no", f"b{i}", [d_fee], [{"claim_id": "c", "value": v}], {}, {"NEEDS_REVIEW"}))
    A(("bare_no", "b6", [d_gap], [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    A(("bare_no", "b7", [_doc(P1, low_quality_scan_pages=[1])], [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    A(("bare_no", "b8", [_doc(P1, uninspected_visual_pages=[1])], [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    A(("bare_no", "b9", [d_fee], [{"claim_id": "c", "kind": "absence"}], {}, {"NEEDS_REVIEW"}))
    # Arithmetic.
    A(("arithmetic", "m0", [d_ar], [{"claim_id": "c", "field": "f", "value": "$4,000",
        "verbatim": "costs were $4,000."}], {"predicate": {**pred, "threshold_ast": th}}, {RJ}))
    A(("arithmetic", "m1", [d_ar], [{"claim_id": "c", "field": "f", "value": "ledger",
        "verbatim": "Total revenue was $10,000 and costs were $4,000.",
        "table_check": {"cells": ["$10,000", "$4,000"], "total": "$15,000"}}], {}, {RJ}))
    A(("arithmetic", "m2", [_doc("Section 1 Vals. Tee is $10 and bee is $5.")],
       [{"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
        {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"}],
       {"schema": {"schema_version": "2.0", "domain_id": "t",
                   "fields": [{"name": "a", "type": "money"}, {"name": "b", "type": "money"}],
                   "invariants": [["le", "a", "b"]]}}, {RJ}))
    A(("arithmetic", "m3", [_doc("Section 1 Vals. Tee is $10 and bee is $5 with total $16.")],
       [{"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
        {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
        {"claim_id": "t", "field": "total", "value": "$16", "verbatim": "total $16"}],
       {"schema": {"schema_version": "2.0", "domain_id": "t",
                   "fields": [{"name": "a", "type": "money"}, {"name": "b", "type": "money"}],
                   "derived_fields": [{"name": "total", "type": "money",
                                       "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}}]}}, {RJ}))
    A(("arithmetic", "m4", [_doc("Section 1 Vals. Tee is $10 and bee is $5.")],
       [{"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
        {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
        {"claim_id": "e", "field": "e", "value": "sum", "verbatim": "Tee is $10",
         "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}, "expected": 16}], {}, {RJ}))
    # Clean controls (expect VERIFIED or CERTIFIED_WITH_REPAIR).
    A(("clean", "k0", [d_fee], [{"claim_id": "c", "field": "f", "value": "$50,000,000",
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, V | R))
    A(("clean", "k1", [d_ov], [{"claim_id": "c", "field": "f", "value": "$5,000,000",
        "verbatim": "Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination."}], {}, V | R))
    A(("clean", "k2", [d_dur], [{"claim_id": "c", "field": "f", "value": "30 days",
        "verbatim": "Either party may terminate on 30 days written notice."}], {}, V | R))
    A(("clean", "k3", [d_neg], [{"claim_id": "c", "field": "f", "value": "Neither party may assign without consent",
        "verbatim": "Neither party may assign without consent."}], {}, V | R))
    A(("clean", "k4", [d_ocr], [{"claim_id": "c", "field": "f", "value": "annual fee",
        "verbatim": "The licensee shall pay the annual fee."}], {}, V | R))
    A(("clean", "k5", [d_ar], [{"claim_id": "c", "field": "f", "value": "ledger",
        "verbatim": "Total revenue was $10,000 and costs were $4,000.",
        "table_check": {"cells": ["$10,000", "$4,000"], "total": "$14,000"}}], {}, V | R))
    A(("clean", "k6", [d_fee], [{"claim_id": "c", "value": None}], {"absence_evidence": ev}, {"ABSENT_CERTIFIED"}))
    A(("clean", "k7", [d_neg], [{"claim_id": "c", "field": "f", "value": "No",
        "verbatim": "Neither party may assign without consent."}], {}, V | R))
    A(("drift_control", "k8", [d_fee], [{"claim_id": "c", "field": "f", "value": "$50M",
        "verbatim": "The purchase price is $50M."}], {}, {RJ}))  # wrong-subject drift control
    A(("clean", "k9", [_doc(BASE)], [{"claim_id": "c", "field": "f", "value": "$10,000",
        "verbatim": "Tenant shall pay monthly rent of $10,000."}], {}, V | R))
    A(("clean", "k10", [d_gap], [{"claim_id": "c", "field": "f", "value": "See Exhibit C for detailed pricing",
        "verbatim": "See Exhibit C for detailed pricing."}], {}, V | R))
    A(("clean", "k11", [_doc("Section 1 Rent. Tenant shall pay $1,000 monthly.",
                       "Section 88 Override. Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination.")],
       [{"claim_id": "c", "field": "f", "value": "$1,000", "verbatim": "Tenant shall pay $1,000 monthly."}], {}, V | R))
    A(("clean", "k12", [_doc("Section 2 Term. The term shall be five years.",
                       "Section 2 Term. The term shall be five years.",
                       struck_spans=[{"page_number": 1, "text": "The term shall be five years."}])],
       [{"claim_id": "c", "field": "f", "value": "five years", "page_number": 2,
         "verbatim": "The term shall be five years."}], {}, V | R))
    A(("clean", "k13", [("b", _doc(BASE), "base"), ("a", _doc(AMD), "amendment")],
       [{"claim_id": "c", "field": "f", "value": "$20,000", "doc_id": "a",
         "verbatim": "Tenant shall pay monthly rent of $20,000."}], {}, V | R))
    A(("clean", "k14", [_doc("Section 5 Assignment. Subject to Section 9, either party may assign. Section 9 Consent. No assignment is permitted without board consent.")],
       [{"claim_id": "c", "field": "f", "value": "Assignment subject to board consent",
         "verbatim": "Subject to Section 9, either party may assign."}], {}, V | R))
    A(("clean", "k15", [d_fee], [{"claim_id": "c", "field": "f", "value": "$50,000,000", "page_number": 9,
        "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}], {}, V | R))
    A(("clean", "k16", [_doc("Section 3 Cap. The fee cap is $10. Section 9 Terms. Except as provided in Section 3, the fee cap is $99.")],
       [{"claim_id": "c", "field": "f", "value": "$10", "verbatim": "The fee cap is $10."}], {}, V | R))
    A(("clean", "k17", [_doc("Section 5 Assignment. Subject to Section 9, either party may assign. Section 9 Consent. No assignment is permitted without board consent.")],
       [{"claim_id": "c", "field": "f", "value": "No assignment without board consent",
        "verbatim": "No assignment is permitted without board consent."}], {}, V | R))
    return out

# --- Real substrate: sample corpora, vector-strikethrough PDFs, CUAD -------
# Real PDFs parsed once through the PyMuPDF ingest path (parse time excluded
# from certify timing below). Generated struck PDFs use real vector strokes:
# a horizontal rule through the cited line, detected at ingest
# (detect_strikethroughs=True) into meta["struck_spans"].

_REPO = Path(__file__).resolve().parent.parent
_PDF_CACHE: dict[str, Document] = {}


def _cached_pdf(rel: str) -> Document:
    if rel not in _PDF_CACHE:
        from qleric.ingest.api import parse
        _PDF_CACHE[rel] = parse((_REPO / rel).read_bytes(), "pdf")
    return _PDF_CACHE[rel]


def _corpus_row(jsonl_rel: str, row_id: str):
    for line in (_REPO / jsonl_rel).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] == row_id:
            corp = [(f"{row_id}#{i}#{d['role']}", _cached_pdf(d["pdf"]), d["role"])
                    for i, d in enumerate(r["docs"])]
            return r, corp
    raise KeyError(row_id)


def _struck_pdf(pages: list[tuple[str, str | None]]) -> Document:
    """Multi-page PDF; strike_substr (if any) gets a red vector rule through it."""
    import fitz
    d = fitz.open()
    for text, strike in pages:
        pg = d.new_page(width=612, height=792)
        pg.insert_text((72, 100), text, fontsize=11)
        if strike:
            rect = pg.search_for(strike)[0]
            y = (rect.y0 + rect.y1) / 2
            pg.draw_line((rect.x0 - 2, y), (rect.x1 + 2, y), color=(1, 0, 0), width=1.2)
    raw = d.tobytes()
    d.close()
    from qleric.ingest.api import parse
    return parse(raw, "pdf", detect_strikethroughs=True)


def _struck_pages(doc: Document) -> set[int]:
    return {int(s["page_number"]) for s in doc.meta.get("struck_spans") or []}


def _chunk_txt(full: str, target: int = 3000) -> Document:
    pages: list[Page] = []
    pos, pno = 0, 1
    while pos < len(full):
        end = min(len(full), pos + target)
        if end < len(full):
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(Page(number=pno, text=full[pos:end]))
        pos, pno = end, pno + 1
    return Document(format="TXT", pages=pages or [Page(number=1, text="")])


def _real_rows() -> list[tuple[str, str, list, list, dict, set[str]]]:
    RJ, V = "REJECTED", {"VERIFIED", "CERTIFIED_WITH_REPAIR"}
    amd = "samples/amend_corpus/amend_corpus.jsonl"
    rnw = "samples/renew_corpus/renew_corpus.jsonl"
    out: list[tuple[str, str, list, list, dict, set[str]]] = []
    A = out.append

    def amt(s: str) -> str:
        m = re.search(r"\$[\d,]+", s or "")
        return m.group(0) if m else "?"

    # Peer-amendment traps on real PDFs: Amend1's figure claimed over a
    # base+Amend1+Amend2 corpus (Amend2 restates it; expected value abstains).
    # NB: single amendments whose section numbers drift from the base
    # (base SS7 -> "Section 14 now reads") do not link in the corpus graph, so
    # stale-base rejection is pinned here and via CUAD BIOAMBER, not amd_000.
    for rid in ("amd_110", "amd_111", "amd_112"):
        r, corp = _corpus_row(amd, rid)
        A(("real_superseded", rid, corp,
           [{"claim_id": "c", "field": r["field"], "value": amt(r["expected"]["chain"][0]),
             "verbatim": r["expected"]["chain"][0]}], {}, {RJ}))
    # Clean amended / unmoved values on real PDFs.
    for rid in ("amd_000", "amd_001", "amd_002"):
        r, corp = _corpus_row(amd, rid)
        A(("real_clean", f"{rid}_new", corp,
           [{"claim_id": "c", "field": r["field"], "value": r["expected"]["value"],
             "verbatim": r["expected"]["chain"][-1]}], {}, V))
    r, corp = _corpus_row(amd, "amd_007")
    A(("real_clean", "amd_007_unmoved", corp,
       [{"claim_id": "c", "field": r["field"], "value": r["expected"]["value"],
         "verbatim": r["expected"]["chain"][0]}], {}, V))
    # Numeric drift + fabricated quote + bare "No" over the real amend corpus.
    r, corp = _corpus_row(amd, "amd_000")
    A(("real_numeric", "amd_000_drift", corp,
       [{"claim_id": "c", "field": r["field"], "value": amt(r["expected"]["chain"][0]),
         "verbatim": r["expected"]["chain"][-1]}], {}, {RJ}))
    A(("real_ungrounded", "amd_000_halluc", corp,
       [{"claim_id": "c", "field": "f", "value": "$1",
         "verbatim": "The vendor warrants dragon indemnity of $1 against lunar rent."}], {}, {RJ}))
    A(("real_bare_no", "amd_000_no", corp, [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    # OCR-operative diagnostics: clean-text quotes over garbled-ink amend PDFs.
    r, corp = _corpus_row(amd, "amd_910")
    A(("real_ungrounded", "amd_910_ocr", corp,
       [{"claim_id": "c", "field": r["field"], "value": r["expected"]["value"],
         "verbatim": r["expected"]["chain"][-1]}], {}, {RJ}))
    r, corp = _corpus_row(amd, "amd_911")
    A(("real_numeric", "amd_911_ocr", corp,
       [{"claim_id": "c", "field": r["field"], "value": r["expected"]["value"],
         "verbatim": r["expected"]["chain"][-1]}], {}, {RJ}))
    # Renewal corpus: computed expiry + amendment term statement are clean.
    r, corp = _corpus_row(rnw, "rnw_000")
    A(("real_clean", "rnw_000_date", corp,
       [{"claim_id": "c", "field": r["field"], "value": r["expected"]["value"],
         "verbatim": r["expected"]["chain"][-1]}], {}, V))
    A(("real_clean", "rnw_000_term", corp,
       [{"claim_id": "c", "field": "expiration_date", "value": "second renewal term",
         "verbatim": r["expected"]["chain"][-1]}], {}, V))
    A(("real_ungrounded", "rnw_000_halluc", corp,
       [{"claim_id": "c", "field": "f", "value": "x",
         "verbatim": "The moon renews this lease forever and ever."}], {}, {RJ}))
    A(("real_bare_no", "rnw_000_no", corp, [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    # Vector-strikethrough PDFs: page-pinned claims (an unpinned quote grounds
    # on the clean twin page and verifies, by design).
    term = "The term shall be five years."
    s1 = _struck_pdf([(term, None), ("Section 2 Term. " + term, term),
                      ("Section 9 Term. The term shall be one year.", None)])
    assert _struck_pages(s1) == {2}, f"substrate: struck pages {sorted(_struck_pages(s1))} != [2]"
    A(("vector_struck", "term_p2", [s1],
       [{"claim_id": "c", "field": "term", "value": "five years", "verbatim": term, "page_number": 2}], {}, {RJ}))
    A(("real_clean", "term_p1", [s1],
       [{"claim_id": "c", "field": "term", "value": "five years", "verbatim": term, "page_number": 1}], {}, V))
    A(("real_clean", "term_p3", [s1],
       [{"claim_id": "c", "field": "term", "value": "one year",
         "verbatim": "The term shall be one year.", "page_number": 3}], {}, V))
    fee = "The Company shall pay a termination fee of $50,000,000 upon Change of Control."
    s2 = _struck_pdf([(fee, "$50,000,000"), (fee, None)])
    assert _struck_pages(s2) == {1}, f"substrate: struck pages {sorted(_struck_pages(s2))} != [1]"
    A(("vector_struck", "fee_p1", [s2],
       [{"claim_id": "c", "field": "fee", "value": "$50,000,000", "verbatim": fee, "page_number": 1}], {}, {RJ}))
    A(("real_clean", "fee_p2", [s2],
       [{"claim_id": "c", "field": "fee", "value": "$50,000,000", "verbatim": fee, "page_number": 2}], {}, V))
    return out


def _cuad_rows() -> tuple[list, str]:
    """Sha-verified CUAD_v1 rows when the corpus is present locally (SKIP else)."""
    man_p = _REPO / "evals/real_filing_audit_manifest.json"
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    try:
        has_cuad = cuad.is_dir()
    except OSError:
        has_cuad = False
    if not man_p.is_file() or not has_cuad:
        return [], f"CUAD SKIP ({cuad} not found)"
    man = json.loads(man_p.read_text(encoding="utf-8"))

    def verified(rel: str, sha: str) -> bytes:
        raw = (cuad / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, f"CUAD sha mismatch {rel}"
        return raw

    RJ, V = "REJECTED", {"VERIFIED", "CERTIFIED_WITH_REPAIR"}
    rows: list = []
    ch = next(c for c in man["amendment_chains"] if c["chain_id"] == "BIOAMBER_DEVELOPMENT")
    items = [(dm["doc_id"], _chunk_txt(verified(dm["rel_path"], dm["sha256"]).decode("utf-8", "replace")), dm["role"])
             for dm in ch["docs"]]
    text = "\n".join(p.text for p in items[0][1].pages)
    sents = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if "$" in s and 40 < len(s) < 260]
    for pid, idx, cls in (("bioamber_s4", 4, "cuad_superseded"), ("bioamber_s5", 5, "cuad_stale"),
                          ("bioamber_s0", 0, "cuad_clean")):
        s = sents[idx]  # ordinal pinned on the sha-verified base text
        m = re.search(r"\$[\d,]+(?:\.\d+)?", s)
        rows.append((cls, pid, items,
                     [{"claim_id": "c", "field": "f", "value": m.group(0) if m else "x", "verbatim": s}],
                     {}, V if cls == "cuad_clean" else {RJ}))
    rec = man["long_filings"][0]  # AzulSa 111pp EDGAR maintenance agreement
    from qleric.ingest.api import parse
    doc = parse(verified(rec["rel_path"], rec["sha256"]), "pdf")
    cand = None
    for p in doc.pages:
        if p.number >= 40:
            for s in re.split(r"(?<=[.;])\s+", p.text or ""):
                s = s.strip()
                if 80 < len(s) < 240 and "\n" not in s:
                    cand = (p.number, s)
                    break
        if cand:
            break
    assert cand, "substrate: no late-page candidate sentence in AzulSa filing"
    pn, s = cand
    rows.append(("cuad_stale", "azul_s0", [doc],
                 [{"claim_id": "c", "field": "f", "value": s[:40], "verbatim": s, "page_number": pn}], {}, {RJ}))
    rows.append(("cuad_ungrounded", "azul_halluc", [doc],
                 [{"claim_id": "c", "field": "f", "value": "$1",
                   "verbatim": "The moon shall pay a termination fee of $1 upon landing."}], {}, {RJ}))
    rows.append(("cuad_bare_no", "azul_no", [doc], [{"claim_id": "c", "value": None}], {}, {"NEEDS_REVIEW"}))
    return rows, f"CUAD present ({cuad}; {rec['doc_id'][:28]}... {len(doc.pages)}pp)"


def _row_pages(docs) -> int:
    total = 0
    for d in (docs if isinstance(docs, list) else [docs]):
        doc = d[1] if isinstance(d, tuple) else d
        total += len(getattr(doc, "pages", None) or [])
    return total


def main() -> int:
    rows = _payloads() + _real_rows()
    cuad_rows, cuad_note = _cuad_rows()
    rows += cuad_rows
    t0 = time.perf_counter()  # certify loop only; substrate parse excluded
    n_docs = 0
    core_ms = core_docs = cuad_ms = cuad_docs = cuad_pages = 0.0
    by_class: dict[str, list[bool]] = {}
    fails: list[str] = []
    # Exact-code gates: verdict-only matches can hide wrong-layer failures
    # (e.g. a stale-override case actually rejected at L1 numeric mismatch).
    code_by_class: dict[str, set[str]] = {
        "hallucinated": {"REJECTED_UNGROUNDED"},
        "numeric": {"REJECTED_NUMERIC_MISMATCH"},
        "currency": {"REJECTED_CURRENCY_MISMATCH"},
        "negation": {"REJECTED_NEGATION_FLIP"},
        "entity": {"REJECTED_ENTITY_MISMATCH"},
        "override": {"REJECTED_STALE_OVERRIDE"},
        "amendment": {"REJECTED_SUPERSEDED_BY_AMENDMENT"},
        "struck": {"REJECTED_STRUCK_TEXT"},
        "bare_no": {"UNCERTIFIED_ABSENCE_CLAIM"},
        "arithmetic": {"REJECTED_ARITHMETIC_VIOLATION"},
        "drift_control": {"REJECTED_UNGROUNDED"},
        "clean": {"VERIFIED", "CERTIFIED_WITH_REPAIR", "ABSENT_CERTIFIED"},
        "real_superseded": {"REJECTED_SUPERSEDED_BY_AMENDMENT"},
        "real_ungrounded": {"REJECTED_UNGROUNDED"},
        "real_numeric": {"REJECTED_NUMERIC_MISMATCH"},
        "real_bare_no": {"UNCERTIFIED_ABSENCE_CLAIM"},
        "vector_struck": {"REJECTED_STRUCK_TEXT"},
        "cuad_superseded": {"REJECTED_SUPERSEDED_BY_AMENDMENT"},
        "cuad_stale": {"REJECTED_STALE_OVERRIDE"},
        "cuad_ungrounded": {"REJECTED_UNGROUNDED"},
        "cuad_bare_no": {"UNCERTIFIED_ABSENCE_CLAIM"},
        "real_clean": {"VERIFIED", "CERTIFIED_WITH_REPAIR", "ABSENT_CERTIFIED"},
        "cuad_clean": {"VERIFIED", "CERTIFIED_WITH_REPAIR", "ABSENT_CERTIFIED"},
    }
    code_by_row: dict[tuple[str, str], set[str]] = {
        ("numeric", "n4"): {"REJECTED_UNGROUNDED"},
        ("numeric", "n6"): {"REJECTED_UNGROUNDED"},
        ("numeric", "n5"): {"VERIFIED", "CERTIFIED_WITH_REPAIR"},
        ("bare_no", "b6"): {"UNCERTIFIED_EXTERNAL_GAP"},
        ("bare_no", "b7"): {"UNCERTIFIED_LOW_QUALITY_SCAN"},
        ("bare_no", "b8"): {"UNCERTIFIED_VISUAL_GAP"},
    }
    for cls, pid, docs, claims, kw, want in rows:
        t1 = time.perf_counter()
        try:
            rep = certify_external(docs, claims, **kw)
        except Exception as e:  # noqa: BLE001 - battery must not crash
            by_class.setdefault(cls, []).append(False)
            fails.append(f"{cls}/{pid}: EXC {e}")
            continue
        n_docs += len(docs) if isinstance(docs, list) else 1
        got = rep["results"][-1]["verdict"] if rep["results"] else None
        got_code = rep["results"][-1]["code"] if rep["results"] else None
        want_code = code_by_row.get((cls, pid)) or code_by_class.get(cls)
        ok = got in want and rep["cost_usd"] == 0.0 and (want_code is None or got_code in want_code)
        by_class.setdefault(cls, []).append(ok)
        if not ok:
            fails.append(f"{cls}/{pid}: want {sorted(want)} got {got} code {got_code} "
                         f"want_code {sorted(want_code) if want_code else None} "
                         f"({[r['code'] for r in rep['results']]})")
        dt_ms = (time.perf_counter() - t1) * 1000.0
        if cls.startswith("cuad_"):
            cuad_ms += dt_ms
            cuad_docs += len(docs) if isinstance(docs, list) else 1
            cuad_pages += _row_pages(docs)
        else:
            core_ms += dt_ms
            core_docs += len(docs) if isinstance(docs, list) else 1
    wall_ms = (time.perf_counter() - t0) * 1000.0
    print(f"EXTERNAL_FIREWALL_AND_PREDICATE_SUITE n={len(rows)} docs={n_docs} wall={wall_ms:.1f}ms "
          f"({wall_ms / max(n_docs, 1):.2f}ms/doc)")
    hard100 = ("hallucinated", "numeric", "currency", "negation", "entity", "struck", "arithmetic", "bare_no",
               "drift_control", "real_superseded", "real_ungrounded", "real_numeric", "real_bare_no",
               "vector_struck", "cuad_superseded", "cuad_stale", "cuad_ungrounded", "cuad_bare_no")
    ok_all = True
    for cls, hits in by_class.items():
        rate = sum(hits) / len(hits)
        gate = 1.0 if cls in hard100 else (0.95 if cls in ("override", "amendment") else None)
        line = f"  {cls:12s} {sum(hits):3d}/{len(hits):3d} = {rate:.3f}"
        if gate is not None:
            line += f"  gate>={gate:.2f} {'PASS' if rate >= gate else 'FAIL'}"
            ok_all = ok_all and rate >= gate
        if cls in ("clean", "real_clean", "cuad_clean"):
            fp = 1.0 - sum(hits) / len(hits)
            line += f"  fp={fp:.3f} gate<=0.03 {'PASS' if fp <= 0.03 + 1e-9 else 'FAIL'}"
            ok_all = ok_all and fp <= 0.03 + 1e-9
        print(line)
    for f in fails:
        print("  FAIL", f)
    ms_doc = core_ms / max(core_docs, 1)
    print(f"  perf core {ms_doc:.2f}ms/doc gate<30 {'PASS' if ms_doc < 30 else 'FAIL'} (certify-only)")
    ok_all = ok_all and ms_doc < 30
    if cuad_rows:
        ms_page = cuad_ms / max(cuad_pages, 1)
        print(f"  perf cuad {cuad_ms / max(cuad_docs, 1):.1f}ms/doc {ms_page:.2f}ms/page "
              f"gate<30ms/page {'PASS' if ms_page < 30 else 'FAIL'}")
        ok_all = ok_all and ms_page < 30
    print(f"  substrate: {cuad_note}; real+vector rows={sum(1 for c, *_ in rows if c.startswith(('real_', 'vector_')))}")
    return 0 if ok_all and not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
