"""Leg 45 DEFINITION_DRIFT_SUITE: formula & definition drift miner ($0 core).

Recount method (exact, from this file's bodies; each pair counted once):
- 45.1 ``diff_reconciliation_formulas``: 29 planted consecutive transitions
  (21 named pairs incl. both transitions of the 3-filing chain graded as
  separate a->b / b->c runs, a dash-zero comparative bridge pair, plus
  8 distinct sweep add-back pairs).
  Config/latency probes from unit tests are excluded (same pair re-run
  under alternate floors counts zero extra).
- 45.2 ``diff_defined_terms``: 33 planted cases (22 substantive + 11 decoys;
  incl. an empty-atom exclusion pair whose atoms read equal).
- 45.3 gate: 6 assembled producer->gate pairs with inputs distinct from
  the DRIFT/DIFF bodies above (Leg44 aligned-rename scan output; a fresh
  partial-shared-bounds rename; cited-by-2 vs cited-by-3 boilerplate
  boundary; single-xref twin; empty-empty rename), counted once here only.
  Reviewer seam replays of already-counted DRIFT cases add zero n.
Hermetic n = 29 + 33 + 6 = 68. Gate pairs are graded on triage outcome
only and excluded from P/R denominators (ambiguous middle is neither TP
nor FP at $0 disabled).

Grading: substantive TP iff expected kinds subset of emitted kinds;
FN otherwise. FP = decoy case emitting any finding/mutation. Precision
= TP/(TP+FP_cases), recall = TP/(TP+FN). Trap ledger graded separately:
cosmetic-rename, immaterial, formatting/renumber, and period-duration
traps must not emit their forbidden output (<=5% FP per stated denominator).

Real section has NO oracle: load/run/checked-counts/no-crash + latency
only (leg44-real precedent). Credit = first consecutive same-type pair
(agreement -> amendment) per manifest package via 45.2. Periodic =
manifest same-issuer sequential 10-K -> 10-K/A pairs via 45.1 (exact
period/headline/unit pairing first; comparative columns block rolled
pairing by design). Credit-package 10-Q periodic reports are parsed and
counted but never cross-paired with 8-K exhibits (cross-type excluded).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

from qleric import diff_defined_terms, diff_reconciliation_formulas, parse  # noqa: E402
from qleric.confirm import ConfirmConfig, confirm_ambiguous_findings, is_ambiguous_finding, triage_finding  # noqa: E402
from qleric.discover import rank_findings_report  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402

RESULTS: list[tuple[str, str, bool, str]] = []
STATS: dict = {"hermetic": {}, "real": {}}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as e:  # keep going: later checks still report
        ok, detail = False, f"EXC {type(e).__name__}: {e}"
    RESULTS.append((group, name, bool(ok), str(detail)))


# ============================================================ 45.1 builders
_HEAD = "Reconciliation of Net Income to Adjusted EBITDA"


def _fdoc(rows, headers=("2024", "2023"), *, heading=_HEAD, caption="(in millions)"):
    ncol = 1 + len(headers)
    cap = f'<tr><td colspan="{ncol}">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr><th></th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        trs.append("<tr><td>" + "</td><td>".join(map(str, r)) + "</td></tr>")
    h = f"<h2>{heading}</h2>" if heading else ""
    return parse(("<html><body>" + h + "<table>" + "".join(trs)
                  + "</table></body></html>").encode(), "html")


def _a(**kw):
    return _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                  ("Adjusted EBITDA", "135", "121")], headers=("2023", "2022"), **kw)


def _b(rows23, **kw):
    return _fdoc(rows23, headers=("2024", "2023"), **kw)


_ADDED_ROWS = [("Net income", "110", "100"), ("Interest expense", "9", "10"),
               ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
               ("Stock-based compensation", "15", "12"), ("Adjusted EBITDA", "162", "147")]
_CLEAN_ROWS = [("Net income", "110", "100"), ("Interest expense", "9", "10"),
               ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
               ("Adjusted EBITDA", "147", "135")]


def _drift_cases():
    """(name, category, expected_kinds, forbidden_kinds, docs) — 28 transitions."""
    out = []
    out.append(("added_material", "injection", {"ADDED_ADJUSTMENT"}, set(),
                {"a": _a(), "b": _b(_ADDED_ROWS)}))
    a_drop = _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                    ("Stock-based compensation", "12", "10"), ("Adjusted EBITDA", "147", "131")],
                   headers=("2023", "2022"))
    out.append(("dropped_material", "injection", {"DROPPED_ADJUSTMENT"}, set(),
                {"a": a_drop, "b": _b(_CLEAN_ROWS)}))
    out.append(("unchanged_clean", "clean", set(), set(), {"a": _a(), "b": _b(_CLEAN_ROWS)}))
    c_doc = _fdoc([("Net income", "120", "110"), ("Interest expense", "8", "9"),
                   ("Income tax expense", "7", "6"), ("Depreciation and amortization", "24", "22"),
                   ("Adjusted EBITDA", "170", "147")], headers=("2025", "2024"))
    out.append(("chain_added", "injection", {"ADDED_ADJUSTMENT"}, set(), {"a": _a(), "b": _b(_ADDED_ROWS)}))
    out.append(("chain_dropped", "injection", {"DROPPED_ADJUSTMENT"}, set(),
                {"b": _b(_ADDED_ROWS), "c": c_doc}))
    out.append(("rolled_single_added", "injection", {"ADDED_ADJUSTMENT"}, set(), {
        "a": _fdoc([("Net income", "100"), ("Interest expense", "10"), ("Income tax expense", "5"),
                    ("Depreciation and amortization", "20"), ("Adjusted EBITDA", "135")], headers=("2023",)),
        "b": _fdoc([("Net income", "110"), ("Interest expense", "9"), ("Income tax expense", "6"),
                    ("Depreciation and amortization", "22"), ("Restructuring charges", "18"),
                    ("Adjusted EBITDA", "165")], headers=("2024",))}))
    out.append(("sign_flip", "injection", {"SIGN_FLIP"}, set(), {
        "a": _fdoc([("Net income", "1,000", "900"), ("Interest expense", "100", "90"),
                    ("Fair value adjustment", "100", "80"), ("Adjusted EBITDA", "1,200", "1,070")],
                   headers=("2023", "2022")),
        "b": _b([("Net income", "1,100", "1,000"), ("Interest expense", "90", "100"),
                 ("Fair value adjustment", "120", "(100)"), ("Adjusted EBITDA", "1,310", "1,000")])}))
    out.append(("magnitude_surge_fy", "injection", {"ADJUSTMENT_MAGNITUDE_SURGE"}, set(), {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                    ("Restructuring charges", "5", "4"), ("Adjusted EBITDA", "140", "126")],
                   headers=("2023", "2022")),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                 ("Restructuring charges", "18", "20"), ("Adjusted EBITDA", "165", "155")])}))
    out.append(("cap_widened_pct", "cap_widening", {"CAP_WIDENED"}, set(), {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                    ("Stock-based compensation (capped at 15% of Adjusted EBITDA)", "12", "10"),
                    ("Adjusted EBITDA", "147", "131")], headers=("2023", "2022")),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                 ("Stock-based compensation (capped at 25% of Adjusted EBITDA)", "15", "12"),
                 ("Adjusted EBITDA", "162", "147")])}))
    out.append(("cap_removed", "cap_widening", {"CAP_WIDENED"}, set(), {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Stock-based compensation (capped at 15% of Adjusted EBITDA)", "12", "10"),
                    ("Adjusted EBITDA", "122", "109")], headers=("2023", "2022")),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Stock-based compensation", "15", "12"), ("Adjusted EBITDA", "134", "122")])}))
    out.append(("cosmetic_identical", "cosmetic_decoy", set(), {"ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"}, {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                    ("Restructuring costs", "14", "10"), ("Adjusted EBITDA", "149", "133")],
                   headers=("2023", "2022")),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                 ("Restructuring and related charges", "25", "14"), ("Adjusted EBITDA", "172", "149")])}))
    out.append(("cosmetic_ambiguous_multi", "cosmetic_decoy", set(), {"ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"}, {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Merger costs", "10", "8"), ("Integration costs", "10", "8"),
                    ("Adjusted EBITDA", "130", "115")], headers=("2023", "2022")),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Transaction expenses", "12", "10"), ("Deal-related charges", "12", "10"),
                 ("Adjusted EBITDA", "143", "130")])}))
    out.append(("cosmetic_fuzzy_cross_period", "cosmetic_decoy", set(), {"ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"}, {
        "a": _fdoc([("Net income", "100"), ("Interest expense", "10"),
                    ("Restructuring costs", "14"), ("Adjusted EBITDA", "124")], headers=("2023",)),
        "b": _fdoc([("Net income", "110"), ("Interest expense", "9"),
                    ("Restructuring and related charges", "30"), ("Adjusted EBITDA", "149")],
                   headers=("2024",))}))
    out.append(("immaterial_tiny", "immaterial_decoy", set(), {"ADDED_ADJUSTMENT"}, {
        "a": _fdoc([("Net income", "400", "380"), ("Interest expense", "50", "45"),
                    ("Income tax expense", "25", "22"), ("Depreciation and amortization", "25", "23"),
                    ("Adjusted EBITDA", "500", "470")], headers=("2023", "2022")),
        "b": _b([("Net income", "420", "400"), ("Interest expense", "48", "50"),
                 ("Income tax expense", "26", "25"), ("Depreciation and amortization", "26", "25"),
                 ("Other income adjustment", "0.05", "0.05"), ("Adjusted EBITDA", "520.05", "500.05")])}))
    out.append(("cross_duration_3m9m", "period_trap", {"ADDED_ADJUSTMENT"}, {"ADJUSTMENT_MAGNITUDE_SURGE"}, {
        "a": _fdoc([("Net income", "50"), ("Interest expense", "15"),
                    ("Restructuring charges", "5"), ("Adjusted EBITDA", "70")],
                   headers=("Three months ended March 31, 2024",)),
        "b": _fdoc([("Net income", "180"), ("Interest expense", "15"),
                    ("Restructuring charges", "15"), ("Stock-based compensation", "30"),
                    ("Adjusted EBITDA", "240")], headers=("Nine months ended September 30, 2024",))}))
    out.append(("cross_duration_6m9m", "period_trap", {"ADDED_ADJUSTMENT"}, {"ADJUSTMENT_MAGNITUDE_SURGE"}, {
        "a": _fdoc([("Net income", "100"), ("Interest expense", "20"),
                    ("Restructuring charges", "10"), ("Adjusted EBITDA", "130")],
                   headers=("Six months ended June 30, 2024",)),
        "b": _fdoc([("Net income", "200"), ("Interest expense", "25"),
                    ("Restructuring charges", "45"), ("Stock-based compensation", "30"),
                    ("Adjusted EBITDA", "300")], headers=("Nine months ended September 30, 2024",))}))
    out.append(("unknown_duration_no_surge", "period_trap", set(), {"ADJUSTMENT_MAGNITUDE_SURGE"}, {
        "a": _fdoc([("Net income", "100"), ("Restructuring charges", "5"),
                    ("Adjusted EBITDA", "105")], headers=("March 31, 2024",)),
        "b": _fdoc([("Net income", "110"), ("Restructuring charges", "20"),
                    ("Adjusted EBITDA", "130")], headers=("September 30, 2024",))}))
    out.append(("total_headline_added", "injection", {"ADDED_ADJUSTMENT"}, set(), {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("Total Adjusted EBITDA", "110", "99")], headers=("2023", "2022"), heading=""),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Stock-based compensation", "15", "12"), ("Total Adjusted EBITDA", "134", "122")],
                heading="")}))
    out.append(("recon_heading_added", "injection", {"ADDED_ADJUSTMENT"}, set(), {
        "a": _fdoc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                    ("EBITDA", "110", "99")], headers=("2023", "2022"),
                   heading="Reconciliation of Net Income to EBITDA"),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Stock-based compensation", "15", "12"), ("EBITDA", "134", "122")],
                heading="Reconciliation of Net Income to EBITDA")}))
    out.append(("dash_zero_bridge", "clean", set(), {"ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"}, {
        "a": _a(),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                 ("Stock-based compensation", "15", "—"), ("Adjusted EBITDA", "162", "135")])}))
    out.append(("unverified_bridge_failclosed", "clean", set(), {"ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"}, {
        "a": _a(),
        "b": _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                 ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                 ("Adjusted EBITDA", "147", "999")])}))
    for amt in (4, 6, 8, 10, 12, 15, 18, 22):
        out.append((f"sweep_added_{amt}", "injection", {"ADDED_ADJUSTMENT"}, set(), {
            "a": _fdoc([("Net income", "100"), ("Interest expense", "10"),
                        ("Adjusted EBITDA", "110")], headers=("2023",)),
            "b": _fdoc([("Net income", "110"), ("Interest expense", "9"),
                        ("New add-back line", str(amt)), ("Adjusted EBITDA", str(119 + amt))],
                       headers=("2024",))}))
    return out


# ============================================================ 45.2 bodies
_HDR = "Section 1.1 Definitions.\n"


def _tdoc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(1, text)])


_TCASES = [
    ("pct_5_to_7", "numeric", _HDR + '"Basket" means 5% of EBITDA.', _HDR + '"Basket" means 7% of EBITDA.', {"NUMERIC_CHANGED"}),
    ("money_cap_widened", "numeric", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.', _HDR + '"Permitted Indebtedness" means obligations not exceeding $40,000,000.', {"NUMERIC_CHANGED"}),
    ("money_and_pct_both_move", "numeric", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.', _HDR + '"Permitted Indebtedness" means obligations not exceeding $40,000,000 or 25% of EBITDA.', {"NUMERIC_CHANGED"}),
    ("days_count_change", "numeric", _HDR + '"Notice Period" means 30 days.', _HDR + '"Notice Period" means 45 days.', {"NUMERIC_CHANGED"}),
    ("ratio_multiple_change", "numeric", _HDR + '"Ratio Test" means a ratio of 2.0x.', _HDR + '"Ratio Test" means a ratio of 3.5x.', {"NUMERIC_CHANGED"}),
    ("spelled_percent_change", "numeric", _HDR + '"Basket" means obligations up to fifteen percent of EBITDA.', _HDR + '"Basket" means obligations up to twenty-five percent of EBITDA.', {"NUMERIC_CHANGED"}),
    ("bound_added", "numeric", _HDR + '"Basket" means obligations up to $5,000,000.', _HDR + '"Basket" means obligations between $1,000,000 and $5,000,000.', {"NUMERIC_ADDED"}),
    ("bound_removed", "numeric", _HDR + '"Basket" means obligations between $1,000,000 and $5,000,000.', _HDR + '"Basket" means obligations up to $5,000,000.', {"NUMERIC_REMOVED"}),
    ("operator_symbol_ge_to_gt", "operator", _HDR + '"Ratio Test" means a ratio of >= 2.0x.', _HDR + '"Ratio Test" means a ratio of > 2.0x.', {"OPERATOR_CHANGED"}),
    ("operator_words_at_least_to_more_than", "operator", _HDR + '"Cap Amount" means at least $5,000,000.', _HDR + '"Cap Amount" means more than $5,000,000.', {"OPERATOR_CHANGED"}),
    ("formula_greater_to_lesser_flip", "operator", _HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.', _HDR + '"Basket" means the lesser of $10,000,000 or 20% of EBITDA.', {"FORMULA_OPERATOR_FLIPPED"}),
    ("formula_wrapper_dropped", "operator", _HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.', _HDR + '"Basket" means $10,000,000 or 20% of EBITDA.', {"FORMULA_CHANGED"}),
    ("formula_operand_value_change", "operator", _HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.', _HDR + '"Basket" means the greater of $12,000,000 or 20% of EBITDA.', {"NUMERIC_CHANGED"}),
    ("excluded_item_added", "exclusion", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, excluding Capital Leases.', _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, excluding Capital Leases and Sale-Leaseback Obligations.', {"EXCLUSION_COUNT_CHANGED"}),
    ("exclusion_clause_added", "exclusion", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.', _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, other than Contingent Obligations.', {"EXCLUSION_COUNT_CHANGED"}),
    ("enumerated_prong_added", "exclusion", _HDR + '"Basket" means: (a) cash obligations; and (b) equipment obligations.', _HDR + '"Basket" means: (a) cash obligations; (b) equipment obligations; and (c) lease obligations.', {"ENUMERATED_ITEM_COUNT_CHANGED"}),
    ("xref_added", "xref", _HDR + '"Basket" means obligations permitted under Section 4.1.', _HDR + '"Basket" means obligations permitted under Sections 4.1 and 4.9.', {"XREF_ADDED"}),
    ("xref_removed", "xref", _HDR + '"Basket" means obligations permitted under Sections 4.1 and 4.9.', _HDR + '"Basket" means obligations permitted under Section 4.1.', {"XREF_REMOVED"}),
    ("term_removed", "definition", _HDR + '"Basket" means obligations up to $5,000,000.\n"Gone Term" means $1,000,000 of fees.', _HDR + '"Basket" means obligations up to $5,000,000.', {"DEFINITION_REMOVED"}),
    ("term_added", "definition", _HDR + '"Basket" means obligations up to $5,000,000.', _HDR + '"Basket" means obligations up to $5,000,000.\n"New Term" means $2,000,000 of fees.', {"DEFINITION_ADDED"}),
    ("term_renamed_different_atoms", "definition", _HDR + '"Old Basket" means obligations up to $5,000,000 or 15% of EBITDA.', _HDR + '"New Basket" means obligations up to $5,000,000 or 25% of EBITDA.', {"DEFINITION_REMOVED", "DEFINITION_ADDED"}),
    ("clause_renumber_alpha_to_roman", "decoy", _HDR + '"Permitted Indebtedness" means: (a) obligations under the facility not exceeding $25,000,000; (b) obligations not exceeding 15% of EBITDA; and (c) purchase money obligations.', _HDR + '"Permitted Indebtedness" means: (i) obligations under the facility not exceeding $25,000,000; (ii) obligations not exceeding 15% of EBITDA; and (iii) purchase money obligations.', set()),
    ("typo_fix_only", "decoy", _HDR + '"Permitted Indebtedness" means obligatons under the facility not exceeding $25,000,000.', _HDR + '"Permitted Indebtedness" means obligations under the facility not exceeding $25,000,000.', set()),
    ("punctuation_churn", "decoy", _HDR + '"Permitted Indebtedness" means: (a) obligations under the facility, not exceeding $25,000,000; (b) purchase money obligations.', _HDR + '"Permitted Indebtedness" means:  (a)   obligations under the facility not exceeding $25,000,000; (b) purchase-money obligations.', set()),
    ("recase_upper_term", "decoy", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.', _HDR + '"PERMITTED INDEBTEDNESS" means obligations not exceeding $25,000,000.', set()),
    ("recase_lower_term", "decoy", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.', _HDR + '"permitted indebtedness" means obligations not exceeding $25,000,000.', set()),
    ("scale_respelling_equiv", "decoy", _HDR + '"Basket" means $25m of loans.', _HDR + '"Basket" means $25,000,000 of loans.', set()),
    ("ratio_colon_vs_x_equiv", "decoy", _HDR + '"Ratio Test" means a ratio of 2.0:1.0.', _HDR + '"Ratio Test" means a ratio of 2.0x.', set()),
    ("xref_renumbered_only", "decoy", _HDR + '"Basket" means obligations permitted under Section 4.1.\n\nSection 4.1 Baskets.\nThis section governs baskets.', _HDR + '"Basket" means obligations permitted under Section 4.2.\n\nSection 4.2 Baskets.\nThis section governs baskets.', set()),
    ("term_rename_identical_atoms", "decoy", _HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.', _HDR + '"Allowed Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.', set()),
    ("prose_reword_same_atoms", "decoy", _HDR + '"Basket" means obligations under the facility not exceeding $5,000,000.', _HDR + '"Basket" means amounts under the facility not exceeding $5,000,000.', set()),
    ("spelled_vs_digit_equiv", "decoy", _HDR + '"Notice Period" means thirty days.', _HDR + '"Notice Period" means 30 days.', set()),
    ("empty_atom_exclusion", "exclusion", _HDR + '"Basket" means obligations up to $5,000,000 under the facility.', _HDR + '"Basket" means obligations up to $5,000,000 under the facility, excluding Capital Leases.', {"EXCLUSION_COUNT_CHANGED"}),
]


class _OracleChat:
    """Counting transport stand-in for the genuine-confirm seam (no network)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, system, user, schema_hint=None, model=None):
        self.calls += 1
        return {"verdict": "GENUINE_DRIFT", "reason": "oracle on planted injection"}


# ============================================================ hermetic run
def _run_hermetic():
    if STATS["hermetic"]:
        return STATS["hermetic"]
    from unittest.mock import patch
    lat_ms: list[float] = []
    tp = fn = fp = 0
    traps: dict[str, list[bool]] = {"cosmetic": [], "immaterial": [], "formatting": [], "period": []}
    cats: dict[str, int] = {}
    misses: list[str] = []
    drift_results: dict[str, dict] = {}
    with patch("qleric.lm.chat") as mock_chat:
        for name, cat, expected, forbidden, docs in _drift_cases():
            cats[cat] = cats.get(cat, 0) + 1
            t0 = time.perf_counter()
            res = diff_reconciliation_formulas(docs)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            drift_results[name] = res
            kinds = {f["kind"] for f in res["findings"]}
            if expected:
                if expected <= kinds:
                    tp += 1
                else:
                    fn += 1
                    misses.append(f"FN:{name} want={sorted(expected)} got={sorted(kinds)}")
            elif cat in ("cosmetic_decoy", "immaterial_decoy", "clean"):
                if res["findings"]:
                    fp += 1
                    misses.append(f"FP:{name} got={sorted(kinds)}")
            if cat == "cosmetic_decoy":
                traps["cosmetic"].append(not (kinds & forbidden))
            elif cat == "immaterial_decoy":
                traps["immaterial"].append(not (kinds & forbidden))
            elif cat == "period_trap":
                traps["period"].append(not (kinds & forbidden))
        for name, cls, v1, v2, expected in _TCASES:
            cats["diff_" + cls] = cats.get("diff_" + cls, 0) + 1
            t0 = time.perf_counter()
            res = diff_defined_terms(_tdoc(v1), _tdoc(v2))
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            kinds = {m["kind"] for m in res["mutations"]}
            if expected:
                if expected <= kinds:
                    tp += 1
                else:
                    fn += 1
                    misses.append(f"FN:{name} want={sorted(expected)} got={sorted(kinds)}")
            else:
                if res["mutations"]:
                    fp += 1
                    misses.append(f"FP:{name} got={sorted(kinds)}")
                traps["cosmetic" if name == "term_rename_identical_atoms" else "formatting"].append(
                    not res["mutations"])
        # 45.3 assembled producer->gate pairs (distinct inputs, counted once here).
        from qleric import scan_comparative_drift
        sa = _fdoc([("Revenue", "1,000,000,000", "900,000,000"),
                    ("Restructuring costs", "14,200,000", "12,000,000")], headers=("2023", "2022"))
        sb = _fdoc([("Revenue", "1,200,000,000", "1,100,000,000"),
                    ("Restructuring and related charges", "20,000,000", "22,000,000")],
                   headers=("2024", "2023"))
        scan = scan_comparative_drift([sa, sb], align_renamed=True)
        renamed = [f for f in scan["findings"] if f["new"]["row_label"] != f["old"]["row_label"]]
        gate1_escalates = bool(renamed) and all(is_ambiguous_finding(f) for f in renamed)
        gate1 = confirm_ambiguous_findings(renamed)["findings"] if renamed else []
        dres = diff_defined_terms(
            _tdoc(_HDR + '"Legacy Cap" means obligations up to $7,000,000 or 12% of EBITDA.'),
            _tdoc(_HDR + '"Modern Cap" means obligations up to $7,000,000 or 22% of EBITDA.'))
        amb = [c for c in dres["rename_candidates"] if c.get("classification") == "AMBIGUOUS_RENAME"]
        gate2_input = ([{**dres["mutations"][0], "rename_candidates": dres["rename_candidates"]}]
                       if dres["mutations"] else [])
        gate2_escalates = bool(amb) and bool(gate2_input) and is_ambiguous_finding(gate2_input[0])
        gate2 = confirm_ambiguous_findings(gate2_input)["findings"] if gate2_input else []
        gate_ok = bool(gate1_escalates and gate2_escalates
                       and all(g.get("gate_outcome") == "UNCONFIRMED" for g in gate1 + gate2))
        # --- E2E seams (reviewer replays of counted cases: zero new n) ---
        seam_fails: list[str] = []

        def _seam(cond, label):
            if not cond:
                seam_fails.append(label)

        for nm in ("added_material", "dropped_material", "magnitude_surge_fy"):
            for f in drift_results[nm]["findings"]:
                _seam(triage_finding(f)["outcome"] != "SUPPRESS_FORMATTING", f"reviewer:{nm}:{f['kind']}")
        for nm in ("cosmetic_fuzzy_cross_period", "cosmetic_ambiguous_multi"):
            for s in drift_results[nm]["suppressed"]:
                if s.get("status") == "GATE":
                    _seam(triage_finding(s)["outcome"] != "SUPPRESS_FORMATTING", f"reviewer:{nm}:GATE")
        oracle = _OracleChat()
        conf = confirm_ambiguous_findings(drift_results["added_material"]["findings"],
                                          config=ConfirmConfig(enabled=True), chat_fn=oracle)
        _seam(all(g.get("gate_outcome") == "CONFIRMED_GENUINE_DRIFT" for g in conf["findings"]),
              "seam:genuine_confirm")
        _seam(oracle.calls == len(conf["findings"]) and oracle.calls >= 1, "seam:genuine_calls")
        rank_in = (confirm_ambiguous_findings(drift_results["sign_flip"]["findings"]
                                              + drift_results["cap_widened_pct"]["findings"])["findings"])
        kept_kinds = {f.get("canonical_kind") for f in rank_findings_report(rank_in)["findings"]}
        _seam({"SIGN_FLIP", "CAP_WIDENED"} <= kept_kinds, f"seam:ranker_keeps:{sorted(kept_kinds)}")
        dz = drift_results["dash_zero_bridge"]
        _seam(dz["findings"] == [] and (dz["unverified_count"] >= 1 or len(dz["suppressed_immaterial"]) >= 1),
              "seam:dash_zero_failclosed")
        ea = diff_defined_terms(
            _tdoc(_HDR + '"Basket" means obligations up to $5,000,000 under the facility.'),
            _tdoc(_HDR + '"Basket" means obligations up to $5,000,000 under the facility, excluding Capital Leases.'))
        _seam(bool(ea["mutations"]) and all(
            triage_finding(m)["outcome"] != "SUPPRESS_FORMATTING" for m in ea["mutations"]),
            "seam:empty_atom_exclusion_not_formatting")
        # --- #4 boilerplate boundary fixtures (new gate pairs, counted) ---
        def _gate_out(records):
            return [g.get("gate_outcome") for g in confirm_ambiguous_findings(records)["findings"]]

        r_c2 = diff_defined_terms(_tdoc(_HDR + '"Alpha" means obligations under Section 4.1 up to $5,000,000.\n"Beta" means obligations under Section 4.1 up to $6,000,000.'),
                                  _tdoc(_HDR + '"Alpha" means obligations under Section 4.1 up to $5,000,000.\n"Beta Renamed" means obligations under Section 4.1 up to $6,000,000.'))
        _seam(len(r_c2["cosmetic_renames"]) == 1 and r_c2["cosmetic_renames"][0]["gate_confirmed"] is False,
              "f1:cited2_producer_cosmetic")
        _seam(_gate_out([{**r_c2["cosmetic_renames"][0], "rename_candidates": r_c2["rename_candidates"]}])
              == ["SUPPRESS_COSMETIC"], "f1:cited2_gate_suppress_cosmetic")
        r_c3 = diff_defined_terms(_tdoc(_HDR + '"Alpha" means obligations under Section 4.1 up to $5,000,000.\n"Beta" means obligations under Section 4.1 up to $6,000,000.\n"Gamma" means obligations under Section 4.1.'),
                                  _tdoc(_HDR + '"Alpha" means obligations under Section 4.1 up to $5,000,000.\n"Beta" means obligations under Section 4.1 up to $6,000,000.\n"Delta" means obligations under Section 4.1.'))
        amb3 = [c for c in r_c3["rename_candidates"] if c.get("classification") == "AMBIGUOUS_RENAME"]
        _seam(len(amb3) == 1 and amb3[0].get("reason") == "insufficient_atoms", "f2:cited3_insufficient")
        _seam(_gate_out([{**r_c3["mutations"][0], "rename_candidates": r_c3["rename_candidates"]}])
              == ["UNCONFIRMED"], "f2:cited3_gate_escalates")
        r_s1 = diff_defined_terms(_tdoc(_HDR + '"Basket" means obligations permitted under Section 4.1.'),
                                  _tdoc(_HDR + '"Basket Renamed" means obligations permitted under Section 4.1.'))
        _seam(len(r_s1["cosmetic_renames"]) == 1 and r_s1["cosmetic_renames"][0]["gate_confirmed"] is False,
              "f3:single_xref_producer_cosmetic")
        _seam(_gate_out([{**r_s1["cosmetic_renames"][0], "rename_candidates": r_s1["rename_candidates"]}])
              == ["SUPPRESS_COSMETIC"], "f3:single_xref_gate_suppress_cosmetic")
        r_ee = diff_defined_terms(_tdoc(_HDR + '"Engagement" means the project described in this agreement.'),
                                  _tdoc(_HDR + '"Project" means the project described in this agreement.'))
        ambee = [c for c in r_ee["rename_candidates"] if c.get("classification") == "AMBIGUOUS_RENAME"]
        _seam(len(ambee) == 1 and ambee[0].get("reason") == "insufficient_atoms", "f4:empty_empty_insufficient")
        _seam(_gate_out([{**r_ee["mutations"][0], "rename_candidates": r_ee["rename_candidates"]}])
              == ["UNCONFIRMED"], "f4:empty_empty_gate_escalates_not_cosmetic")
        lm_calls = mock_chat.call_count
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    def _rate(key):
        v = traps[key]
        return (len(v) - sum(v)) / max(len(v), 1)
    STATS["hermetic"] = {
        "n_drift": len(_drift_cases()), "n_diff": len(_TCASES), "n_gate": 6,
        "n": len(_drift_cases()) + len(_TCASES) + 6,
        "seam_fails": seam_fails,
        "tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4),
        "cats": dict(cats), "misses": misses,
        "trap_fp": {k: round(_rate(k), 4) for k in traps},
        "trap_n": {k: len(v) for k, v in traps.items()},
        "gate_ok": gate_ok, "lm_calls": lm_calls,
        "lat_median_ms": round(statistics.median(lat_ms), 2), "lat_max_ms": round(max(lat_ms), 2),
    }
    return STATS["hermetic"]


def _h_counts():
    h = _run_hermetic()
    ok = h["n"] >= 40 and h["n_drift"] == 29 and h["n_diff"] == 33
    return ok, (f"n={h['n']} (drift={h['n_drift']} diff={h['n_diff']} gate={h['n_gate']}) "
                f"tp={h['tp']} fp={h['fp']} fn={h['fn']} cats={h['cats']} misses={h['misses']}")


def _h_pr():
    h = _run_hermetic()
    ok = h["precision"] >= 0.92 and h["recall"] >= 0.90
    return ok, f"P={h['precision']} (>=0.92) R={h['recall']} (>=0.90)"


def _h_traps():
    h = _run_hermetic()
    ok = all(v <= 0.05 for v in h["trap_fp"].values())
    return ok, f"trap_fp={h['trap_fp']} trap_n={h['trap_n']} (each <=0.05)"


def _h_gate_lat():
    h = _run_hermetic()
    ok = h["gate_ok"] and h["lm_calls"] == 0 and h["lat_median_ms"] < 100
    return ok, (f"gate_assembled_ok={h['gate_ok']} lm_calls={h['lm_calls']} "
                f"diff_ms median={h['lat_median_ms']} max={h['lat_max_ms']} (<100, parse excluded)")


check("45.H", "hermetic_n40_counts", _h_counts)
check("45.H", "hermetic_precision_recall", _h_pr)
check("45.H", "hermetic_trap_fp_le5", _h_traps)
check("45.H", "hermetic_gate_latency_zero_calls", _h_gate_lat)


def _h_seams():
    h = _run_hermetic()
    ok = not h["seam_fails"]
    return ok, f"seam_fails={h['seam_fails']} (reviewer5+genuine-confirm+ranker-keeps+dash-zero+empty-atom+F1-F4)"


check("45.H", "gate_e2e_seams", _h_seams)


# ============================================================== real ====
def _real_env():
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    if not mpath.exists() or not cache.is_dir() or not any(cache.iterdir()):
        return None, None
    return json.loads(mpath.read_text(encoding="utf-8")), cache


def _real_path(cache, url):
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _run_real():
    if STATS["real"]:
        return STATS["real"]
    man, cache = _real_env()
    if man is None:
        STATS["real"] = {"skip": True}
        return STATS["real"]
    # Credit: first consecutive same-type pair (agreement -> amendment) per package.
    credit_loaded = credit_missing = defs_checked = 0
    credit_mut = credit_supp = credit_cos = 0
    credit_ms: list[float] = []
    per10q_parsed = 0
    for pkg in man["credit_packages"]:
        docs_meta = pkg["documents"]
        pa = _real_path(cache, docs_meta[0]["url"])
        pb = _real_path(cache, docs_meta[1]["url"])
        pq = _real_path(cache, docs_meta[2]["url"]) if len(docs_meta) > 2 and docs_meta[2].get("role") == "periodic_report" else None
        if pq is not None and pq.exists():
            parse(pq.read_bytes(), "html")  # 10-Q parsed+counted; cross-type pairing excluded
            per10q_parsed += 1
        if not pa.exists() or not pb.exists():
            credit_missing += 1
            continue
        credit_loaded += 1
        da, db = parse(pa.read_bytes(), "html"), parse(pb.read_bytes(), "html")
        t0 = time.perf_counter()
        res = diff_defined_terms(da, db)
        credit_ms.append((time.perf_counter() - t0) * 1000.0)
        defs_checked += int(res["definitions_checked"])
        credit_mut += len(res["mutations"])
        credit_supp += len(res["suppressed"])
        credit_cos += len(res["cosmetic_renames"])
    # Periodic: manifest same-issuer sequential 10-K -> 10-K/A pairs via 45.1.
    pairs = man["restatement_pairs"]
    per_loaded = per_missing = formulas_checked = paired_tot = 0
    per_ms: list[float] = []
    per_e2e_ms: list[float] = []
    kind_tot: dict[str, int] = {}
    for pair in pairs:
        pa = _real_path(cache, pair["original"]["url"])
        pb = _real_path(cache, pair["amended"]["url"])
        if not pa.exists() or not pb.exists():
            per_missing += 1
            continue
        per_loaded += 1
        t_e2e = time.perf_counter()
        da, db = parse(pa.read_bytes(), "html"), parse(pb.read_bytes(), "html")
        filed = [pair["original"]["filed_date"], pair["amended"]["filed_date"]]
        t0 = time.perf_counter()
        res = diff_reconciliation_formulas({"orig": da, "amd": db}, filed_as_of=filed)
        per_ms.append((time.perf_counter() - t0) * 1000.0)
        per_e2e_ms.append((time.perf_counter() - t_e2e) * 1000.0)
        formulas_checked += int(res["checked"]["formulas_extracted"])
        paired_tot += int(res["paired_count"])
        for k, v in res["kind_counts"].items():
            kind_tot[k] = kind_tot.get(k, 0) + int(v)
    STATS["real"] = {
        "skip": False,
        "credit_packages": len(man["credit_packages"]), "credit_loaded": credit_loaded,
        "credit_missing": credit_missing, "defs_checked": defs_checked,
        "credit_mutations": credit_mut, "credit_suppressed": credit_supp,
        "credit_cosmetic": credit_cos, "periodic_10q_parsed": per10q_parsed,
        "pairs": len(pairs), "periodic_loaded": per_loaded, "periodic_missing": per_missing,
        "formulas_checked": formulas_checked, "paired_total": paired_tot,
        "kind_totals": dict(kind_tot),
        "credit_ms_median": round(statistics.median(credit_ms), 1) if credit_ms else None,
        "periodic_ms_median": round(statistics.median(per_ms), 1) if per_ms else None,
        "periodic_ms_max": round(max(per_ms), 1) if per_ms else None,
        "periodic_e2e_ms_median": round(statistics.median(per_e2e_ms), 1) if per_e2e_ms else None,
    }
    return STATS["real"]


def _r_credit():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent (run evals/fetch_edgar_corpus.py)"
    ok = r["credit_loaded"] == r["credit_packages"] and r["defs_checked"] > 0
    return ok, (f"credit_loaded={r['credit_loaded']}/{r['credit_packages']} missing={r['credit_missing']} "
                f"defs_checked={r['defs_checked']} mutations={r['credit_mutations']} "
                f"suppressed={r['credit_suppressed']} cosmetic={r['credit_cosmetic']} "
                f"10q_parsed_no_crosspair={r['periodic_10q_parsed']}")


def _r_periodic():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    ok = r["periodic_loaded"] >= 15 and r["pairs"] >= 18
    return ok, (f"periodic_loaded={r['periodic_loaded']}/{r['pairs']} missing={r['periodic_missing']} "
                f"formulas_checked={r['formulas_checked']} paired={r['paired_total']} "
                f"kinds={r['kind_totals']} (no oracle P/R)")


def _r_latency():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    ok = (r["periodic_ms_median"] is not None and r["periodic_ms_median"] < 100
          and r["credit_ms_median"] is not None and r["credit_ms_median"] < 100)
    return ok, (f"core_ms(periodic median={r['periodic_ms_median']} max={r['periodic_ms_max']}, "
                f"credit median={r['credit_ms_median']}) <100 parse-excluded; "
                f"periodic_e2e_incl_parse_median={r['periodic_e2e_ms_median']}")


check("45.R", "real_credit_loaded_checked", _r_credit)
check("45.R", "real_periodic_loaded_checked", _r_periodic)
check("45.R", "real_latency_core_lt100", _r_latency)


def main() -> int:
    print("Leg 45 DEFINITION_DRIFT_SUITE")
    h = _run_hermetic()
    print(f"  hermetic n={h['n']} drift={h['n_drift']} diff={h['n_diff']} gate={h['n_gate']} "
          f"P={h['precision']} R={h['recall']} trap_fp={h['trap_fp']}")
    r = _run_real()
    if not r["skip"]:
        print(f"  real credit={r['credit_loaded']}/{r['credit_packages']} defs={r['defs_checked']} "
              f"periodic={r['periodic_loaded']}/{r['pairs']} formulas={r['formulas_checked']} paired={r['paired_total']}")
    failed = 0
    for group, name, ok, detail in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {group} {name}: {detail}")
        if not ok:
            failed += 1
    print(f"Leg45: {len(RESULTS) - failed}/{len(RESULTS)} PASS")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
