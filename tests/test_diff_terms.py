"""Hermetic $0 tests for Leg 45.2: defined-term & structural clause diff.

Fixtures are sectioned plain-text documents through the real layout graph.
The case matrix counts planted pairs by class (numeric / operator /
exclusion / xref / definition changes vs formatting decoys) and reports
aggregate precision/recall plus per-pair latency. Decoys cover the edge
brief: clause renumbering (a)(b)(c)->(i)(ii)(iii), typo/punctuation/case
churn, xref renumbering, scale respelling, and identical-atom term renames
must all yield zero structural drift.
"""
from __future__ import annotations

import statistics
import time
import unittest

from qleric import diff_defined_terms, grounding
from qleric.documents import Document, Page

HDR = "Section 1.1 Definitions.\n"


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(1, text)])


def _diff(v1: str, v2: str):
    return diff_defined_terms(_doc(v1), _doc(v2))


def _kinds(res):
    return {m["kind"] for m in res["mutations"]}


# (name, class, v1, v2, expected mutation kinds; empty set = decoy)
CASES = [
    # --- numeric bound changes
    ("pct_5_to_7", "numeric",
     HDR + '"Basket" means 5% of EBITDA.',
     HDR + '"Basket" means 7% of EBITDA.',
     {"NUMERIC_CHANGED"}),
    ("money_cap_widened", "numeric",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.',
     HDR + '"Permitted Indebtedness" means obligations not exceeding $40,000,000.',
     {"NUMERIC_CHANGED"}),
    ("money_and_pct_both_move", "numeric",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.',
     HDR + '"Permitted Indebtedness" means obligations not exceeding $40,000,000 or 25% of EBITDA.',
     {"NUMERIC_CHANGED"}),
    ("days_count_change", "numeric",
     HDR + '"Notice Period" means 30 days.',
     HDR + '"Notice Period" means 45 days.',
     {"NUMERIC_CHANGED"}),
    ("ratio_multiple_change", "numeric",
     HDR + '"Ratio Test" means a ratio of 2.0x.',
     HDR + '"Ratio Test" means a ratio of 3.5x.',
     {"NUMERIC_CHANGED"}),
    ("spelled_percent_change", "numeric",
     HDR + '"Basket" means obligations up to fifteen percent of EBITDA.',
     HDR + '"Basket" means obligations up to twenty-five percent of EBITDA.',
     {"NUMERIC_CHANGED"}),
    ("bound_added", "numeric",
     HDR + '"Basket" means obligations up to $5,000,000.',
     HDR + '"Basket" means obligations between $1,000,000 and $5,000,000.',
     {"NUMERIC_ADDED"}),
    ("bound_removed", "numeric",
     HDR + '"Basket" means obligations between $1,000,000 and $5,000,000.',
     HDR + '"Basket" means obligations up to $5,000,000.',
     {"NUMERIC_REMOVED"}),
    # --- operator / formula changes
    ("operator_symbol_ge_to_gt", "operator",
     HDR + '"Ratio Test" means a ratio of >= 2.0x.',
     HDR + '"Ratio Test" means a ratio of > 2.0x.',
     {"OPERATOR_CHANGED"}),
    ("operator_words_at_least_to_more_than", "operator",
     HDR + '"Cap Amount" means at least $5,000,000.',
     HDR + '"Cap Amount" means more than $5,000,000.',
     {"OPERATOR_CHANGED"}),
    ("formula_greater_to_lesser_flip", "operator",
     HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.',
     HDR + '"Basket" means the lesser of $10,000,000 or 20% of EBITDA.',
     {"FORMULA_OPERATOR_FLIPPED"}),
    ("formula_wrapper_dropped", "operator",
     HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.',
     HDR + '"Basket" means $10,000,000 or 20% of EBITDA.',
     {"FORMULA_CHANGED"}),
    ("formula_operand_value_change", "operator",
     HDR + '"Basket" means the greater of $10,000,000 or 20% of EBITDA.',
     HDR + '"Basket" means the greater of $12,000,000 or 20% of EBITDA.',
     {"NUMERIC_CHANGED"}),
    # --- exclusion / enumeration changes
    ("excluded_item_added", "exclusion",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, excluding Capital Leases.',
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, excluding Capital Leases and Sale-Leaseback Obligations.',
     {"EXCLUSION_COUNT_CHANGED"}),
    ("exclusion_clause_added", "exclusion",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.',
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000, other than Contingent Obligations.',
     {"EXCLUSION_COUNT_CHANGED"}),
    ("enumerated_prong_added", "exclusion",
     HDR + '"Basket" means: (a) cash obligations; and (b) equipment obligations.',
     HDR + '"Basket" means: (a) cash obligations; (b) equipment obligations; and (c) lease obligations.',
     {"ENUMERATED_ITEM_COUNT_CHANGED"}),
    # --- cross-reference changes
    ("xref_added", "xref",
     HDR + '"Basket" means obligations permitted under Section 4.1.',
     HDR + '"Basket" means obligations permitted under Sections 4.1 and 4.9.',
     {"XREF_ADDED"}),
    ("xref_removed", "xref",
     HDR + '"Basket" means obligations permitted under Sections 4.1 and 4.9.',
     HDR + '"Basket" means obligations permitted under Section 4.1.',
     {"XREF_REMOVED"}),
    # --- definition add/remove/rename-with-different-atoms
    ("term_removed", "definition",
     HDR + '"Basket" means obligations up to $5,000,000.\n"Gone Term" means $1,000,000 of fees.',
     HDR + '"Basket" means obligations up to $5,000,000.',
     {"DEFINITION_REMOVED"}),
    ("term_added", "definition",
     HDR + '"Basket" means obligations up to $5,000,000.',
     HDR + '"Basket" means obligations up to $5,000,000.\n"New Term" means $2,000,000 of fees.',
     {"DEFINITION_ADDED"}),
    ("term_renamed_different_atoms", "definition",
     HDR + '"Old Basket" means obligations up to $5,000,000 or 15% of EBITDA.',
     HDR + '"New Basket" means obligations up to $5,000,000 or 25% of EBITDA.',
     {"DEFINITION_REMOVED", "DEFINITION_ADDED"}),
    # --- decoys: zero structural drift expected
    ("clause_renumber_alpha_to_roman", "decoy",
     HDR + '"Permitted Indebtedness" means: (a) obligations under the facility not exceeding $25,000,000; (b) obligations not exceeding 15% of EBITDA; and (c) purchase money obligations.',
     HDR + '"Permitted Indebtedness" means: (i) obligations under the facility not exceeding $25,000,000; (ii) obligations not exceeding 15% of EBITDA; and (iii) purchase money obligations.',
     set()),
    ("typo_fix_only", "decoy",
     HDR + '"Permitted Indebtedness" means obligatons under the facility not exceeding $25,000,000.',
     HDR + '"Permitted Indebtedness" means obligations under the facility not exceeding $25,000,000.',
     set()),
    ("punctuation_churn", "decoy",
     HDR + '"Permitted Indebtedness" means: (a) obligations under the facility, not exceeding $25,000,000; (b) purchase money obligations.',
     HDR + '"Permitted Indebtedness" means:  (a)   obligations under the facility not exceeding $25,000,000; (b) purchase-money obligations.',
     set()),
    ("recase_upper_term", "decoy",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.',
     HDR + '"PERMITTED INDEBTEDNESS" means obligations not exceeding $25,000,000.',
     set()),
    ("recase_lower_term", "decoy",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000.',
     HDR + '"permitted indebtedness" means obligations not exceeding $25,000,000.',
     set()),
    ("scale_respelling_equiv", "decoy",
     HDR + '"Basket" means $25m of loans.',
     HDR + '"Basket" means $25,000,000 of loans.',
     set()),
    ("ratio_colon_vs_x_equiv", "decoy",
     HDR + '"Ratio Test" means a ratio of 2.0:1.0.',
     HDR + '"Ratio Test" means a ratio of 2.0x.',
     set()),
    ("xref_renumbered_only", "decoy",
     HDR + '"Basket" means obligations permitted under Section 4.1.\n\nSection 4.1 Baskets.\nThis section governs baskets.',
     HDR + '"Basket" means obligations permitted under Section 4.2.\n\nSection 4.2 Baskets.\nThis section governs baskets.',
     set()),
    ("term_rename_identical_atoms", "decoy",
     HDR + '"Permitted Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.',
     HDR + '"Allowed Indebtedness" means obligations not exceeding $25,000,000 or 15% of EBITDA.',
     set()),
    ("prose_reword_same_atoms", "decoy",
     HDR + '"Basket" means obligations under the facility not exceeding $5,000,000.',
     HDR + '"Basket" means amounts under the facility not exceeding $5,000,000.',
     set()),
    ("spelled_vs_digit_equiv", "decoy",
     HDR + '"Notice Period" means thirty days.',
     HDR + '"Notice Period" means 30 days.',
     set()),
]

_BY_NAME = {c[0]: c for c in CASES}


def _case(name: str):
    _n, _cls, v1, v2, _exp = _BY_NAME[name]
    return _diff(v1, v2)


class TestEdgeBrief(unittest.TestCase):
    def test_clause_renumber_alpha_to_roman_zero_drift(self):
        res = _case("clause_renumber_alpha_to_roman")
        self.assertEqual(res["mutations"], [])
        self.assertEqual(res["decision"], "VERIFIED")

    def test_typo_fix_only_zero_drift(self):
        self.assertEqual(_case("typo_fix_only")["mutations"], [])

    def test_recasing_term_only_zero_drift(self):
        self.assertEqual(_case("recase_upper_term")["mutations"], [])
        self.assertEqual(_case("recase_lower_term")["mutations"], [])

    def test_percent_bound_change_drift(self):
        res = _case("pct_5_to_7")
        hits = [m for m in res["mutations"] if m["kind"] == "NUMERIC_CHANGED"]
        self.assertEqual(len(hits), 1)
        self.assertEqual((hits[0]["old_value"], hits[0]["new_value"]), (5.0, 7.0))
        self.assertEqual(hits[0]["unit"], "percent")

    def test_operator_flip_ge_to_gt_drift(self):
        res = _case("operator_symbol_ge_to_gt")
        hits = [m for m in res["mutations"] if m["kind"] == "OPERATOR_CHANGED"]
        self.assertEqual(len(hits), 1)
        self.assertEqual((hits[0]["old_operator"], hits[0]["new_operator"]), (">=", ">"))

    def test_xref_added_and_removed_drift(self):
        added = _case("xref_added")
        self.assertEqual(_kinds(added), {"XREF_ADDED"})
        self.assertEqual(added["mutations"][0]["ref"], "section 4.9")
        removed = _case("xref_removed")
        self.assertEqual(_kinds(removed), {"XREF_REMOVED"})
        self.assertEqual(removed["mutations"][0]["ref"], "section 4.9")

    def test_xref_renumbered_only_zero_drift(self):
        self.assertEqual(_case("xref_renumbered_only")["mutations"], [])

    def test_term_rename_identical_atoms_cosmetic_no_pair(self):
        res = _case("term_rename_identical_atoms")
        self.assertEqual(res["mutations"], [])
        self.assertEqual(len(res["cosmetic_renames"]), 1)
        rec = res["cosmetic_renames"][0]
        self.assertEqual(rec["kind"], "COSMETIC_RENAME")
        self.assertEqual((rec["old_term"], rec["new_term"]),
                         ("Permitted Indebtedness", "Allowed Indebtedness"))
        # Producer record only: it must not claim downstream gate confirmation.
        self.assertFalse(rec["gate_confirmed"])
        self.assertEqual(rec["suggested_gate_outcome"], "SUPPRESS_COSMETIC")
        self.assertTrue(rec["shared_bounds"])

    def test_empty_atoms_distinct_terms_not_cosmetic_rename(self):
        # Regression (reviewer case): two bounds-free definitions share the
        # empty fingerprint; that collision must not certify a rename. The
        # pair escalates as REMOVED+ADDED with AMBIGUOUS_RENAME evidence.
        res = _diff(
            HDR + '"Engagement Party" means the Person engaging the engineers for the project.',
            HDR + '"Effective Date" means the day on which these obligations become operative.',
        )
        self.assertEqual(res["cosmetic_renames"], [])
        self.assertEqual(_kinds(res), {"DEFINITION_REMOVED", "DEFINITION_ADDED"})
        amb = [c for c in res["rename_candidates"] if c["classification"] == "AMBIGUOUS_RENAME"]
        self.assertEqual(len(amb), 1)
        self.assertEqual(amb[0]["reason"], "insufficient_atoms")

    def test_xref_only_atoms_cosmetic_rename(self):
        # One matched substantive atom suffices: identical cross-refs with
        # no numeric bound are positive identity (not GATE-empty), so the
        # rename certifies as a single COSMETIC_RENAME.
        v1 = (HDR + '"Old Basket" means obligations permitted under Section 4.1.\n\n'
              'Section 4.1 Baskets.\nThis section governs baskets.')
        v2 = (HDR + '"New Basket" means obligations permitted under Section 4.1.\n\n'
              'Section 4.1 Baskets.\nThis section governs baskets.')
        res = _diff(v1, v2)
        self.assertEqual(res["mutations"], [])
        self.assertEqual(len(res["cosmetic_renames"]), 1)
        self.assertEqual(res["cosmetic_renames"][0]["new_term"], "New Basket")

    def test_boilerplate_xref_only_shared_not_cosmetic_rename(self):
        # Arbitration (2): the only shared atom is a boilerplate ref cited
        # by >=3 definitions per version (Exhibit 10.1 incorporation), so
        # identity is not term-specific and the pair must not certify.
        fillers = (
            '"Filler One" means matters incorporated by reference to Exhibit 10.1.\n'
            '"Filler Two" means rights incorporated by reference to Exhibit 10.1.\n'
            '"Filler Three" means duties incorporated by reference to Exhibit 10.1.\n'
        )
        v1 = HDR + fillers + '"Old Basket" means obligations permitted under Exhibit 10.1.'
        v2 = HDR + fillers + '"New Basket" means obligations permitted under Exhibit 10.1.'
        res = _diff(v1, v2)
        self.assertEqual(res["cosmetic_renames"], [])
        self.assertEqual(_kinds(res), {"DEFINITION_REMOVED", "DEFINITION_ADDED"})
        amb = [c for c in res["rename_candidates"] if c["classification"] == "AMBIGUOUS_RENAME"]
        self.assertTrue(any(c["reason"] == "insufficient_atoms" for c in amb))

    def test_matched_formula_only_cosmetic_rename(self):
        # Arbitration (4): a matched greater-of formula is substantive
        # identity even with non-numeric operands and no numeric bound.
        res = _diff(
            HDR + '"Old Basket" means the greater of the Cost or the Value.',
            HDR + '"New Basket" means the greater of the Cost or the Value.',
        )
        self.assertEqual(res["mutations"], [])
        self.assertEqual(len(res["cosmetic_renames"]), 1)
        self.assertEqual(res["cosmetic_renames"][0]["new_term"], "New Basket")

    def test_atoms_on_one_side_only_not_cosmetic_rename(self):
        # Atoms only on the old side: fingerprints differ, never cosmetic;
        # the pair escalates as REMOVED+ADDED.
        res = _diff(
            HDR + '"Old Basket" means obligations up to $5,000,000.',
            HDR + '"New Basket" means the Person acquiring the equipment for the project.',
        )
        self.assertEqual(res["cosmetic_renames"], [])
        self.assertEqual(_kinds(res), {"DEFINITION_REMOVED", "DEFINITION_ADDED"})


class TestMatrixMetrics(unittest.TestCase):
    def test_case_matrix_precision_recall_and_latency(self):
        self.assertGreaterEqual(len(CASES), 20)
        change_cases = [c for c in CASES if c[1] != "decoy"]
        decoy_cases = [c for c in CASES if c[1] == "decoy"]
        latencies_ms: list[float] = []
        tp = 0
        for name, cls, v1, v2, expected in change_cases:
            t0 = time.perf_counter()
            res = _diff(v1, v2)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            found = _kinds(res)
            self.assertTrue(expected <= found,
                            f"{name} ({cls}): expected {expected}, found {found}")
            tp += 1
        fp = 0
        for name, _cls, v1, v2, _exp in decoy_cases:
            t0 = time.perf_counter()
            res = _diff(v1, v2)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if res["mutations"]:
                fp += 1
                self.fail(f"decoy {name} emitted drift: {_kinds(res)}")
        recall = tp / max(len(change_cases), 1)
        precision = tp / max(tp + fp, 1)
        self.assertGreaterEqual(recall, 0.90)
        self.assertGreaterEqual(precision, 0.92)
        median_ms = statistics.median(latencies_ms)
        self.assertLess(median_ms, 100.0, f"median latency {median_ms:.1f}ms/pair")


class TestGroundingAndGateShape(unittest.TestCase):
    def test_every_mutation_verbatim_locates(self):
        for name, _cls, v1, v2, _exp in CASES:
            if _cls == "decoy":
                continue
            d1, d2 = _doc(v1), _doc(v2)
            res = diff_defined_terms(d1, d2)
            self.assertEqual(res["false_grounds"], 0, name)
            for m in res["mutations"]:
                if m["old_verbatim"]:
                    self.assertIsNotNone(
                        grounding.locate(m["old_verbatim"], d1.pages, exact=True), (name, m["kind"]))
                if m["new_verbatim"]:
                    self.assertIsNotNone(
                        grounding.locate(m["new_verbatim"], d2.pages, exact=True), (name, m["kind"]))

    def test_atoms_shape_for_gate(self):
        res = _case("money_and_pct_both_move")
        self.assertTrue(res["mutations"])
        for m in res["mutations"]:
            for side in ("atoms_old", "atoms_new"):
                self.assertEqual(set(m[side]), {"bounds", "operators", "crossrefs"})
                for b in m[side]["bounds"]:
                    self.assertEqual(set(b), {"value", "unit", "currency", "raw", "operator"})
        money = [m for m in res["mutations"] if m.get("unit") == "money"]
        self.assertEqual(len(money), 1)
        self.assertEqual(money[0]["impact_usd"], 15_000_000.0)
        self.assertAlmostEqual(money[0]["rel_delta"], 0.6)

    def test_money_cap_widening_direction(self):
        res = _case("money_cap_widened")
        hit = res["mutations"][0]
        self.assertEqual(hit["kind"], "NUMERIC_CHANGED")
        self.assertGreater(hit["new_value"], hit["old_value"])
        self.assertEqual(res["decision"], "NEEDS_REVIEW")


class TestApiModes(unittest.TestCase):
    def test_single_document_pair(self):
        res = _diff(HDR + '"Basket" means $5,000,000.', HDR + '"Basket" means $6,000,000.')
        self.assertEqual(res["counts"]["transitions"], 1)
        self.assertEqual(_kinds(res), {"NUMERIC_CHANGED"})

    def test_dict_room_pair_matches_by_doc_id(self):
        d1 = _doc(HDR + '"Basket" means $5,000,000.')
        d2 = _doc(HDR + '"Basket" means $6,000,000.')
        res = diff_defined_terms({"agreement": d1}, {"agreement": d2})
        self.assertEqual(res["transitions"][0]["old_doc_id"], "agreement")
        self.assertEqual(_kinds(res), {"NUMERIC_CHANGED"})

    def test_ordered_sequence_three_versions(self):
        s1 = 'Dated January 1, 2024.\n' + HDR + '"Basket" means obligations up to $5,000,000.'
        s2 = 'Dated January 1, 2025.\n' + HDR + '"Basket" means obligations up to $9,000,000.'
        s3 = 'Dated January 1, 2026.\n' + HDR + '"Basket" means obligations up to $9,000,000.'
        res = diff_defined_terms([("s1", _doc(s1)), ("s2", _doc(s2)), ("s3", _doc(s3))])
        self.assertEqual(res["counts"]["transitions"], 2)
        self.assertEqual(res["counts"]["by_kind"], {"NUMERIC_CHANGED": 1})
        self.assertIn("basket", res["unchanged_terms"])

    def test_unordered_sequence_reorders_by_filed_date(self):
        s1 = 'Dated January 1, 2024.\n' + HDR + '"Basket" means obligations up to $5,000,000.'
        s2 = 'Dated January 1, 2025.\n' + HDR + '"Basket" means obligations up to $9,000,000.'
        s3 = 'Dated January 1, 2026.\n' + HDR + '"Basket" means obligations up to $9,000,000.'
        res = diff_defined_terms([("s2", _doc(s2)), ("s1", _doc(s1)), ("s3", _doc(s3))])
        self.assertTrue(res["order_corrected"])
        self.assertEqual([(t["old_doc_id"], t["new_doc_id"]) for t in res["transitions"]],
                         [("s1", "s2"), ("s2", "s3")])

    def test_plain_document_without_headings(self):
        res = _diff('"Basket" means obligations not exceeding $5,000,000.',
                    '"Basket" means obligations not exceeding $9,000,000.')
        self.assertEqual(_kinds(res), {"NUMERIC_CHANGED"})

    def test_ambiguous_rename_carries_candidate_evidence(self):
        res = _case("term_renamed_different_atoms")
        self.assertEqual(_kinds(res), {"DEFINITION_REMOVED", "DEFINITION_ADDED"})
        amb = [c for c in res["rename_candidates"] if c["classification"] == "AMBIGUOUS_RENAME"]
        self.assertEqual(len(amb), 1)
        self.assertTrue(amb[0]["shared_bounds"])


if __name__ == "__main__":
    unittest.main()
