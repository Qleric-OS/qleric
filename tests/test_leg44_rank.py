"""Leg 44 slice 44.3: precision-first suppression & materiality ranker ($0).

Covers the edge-design brief: half-ULP interval overlap -> suppressed,
disjoint gap is materiality, point-only candidates demoted (low-trust),
explicit scope incompatibility gated while low-Jaccard-with-assertion
rollup pairs survive, EXPLAINED_* suppressed at any magnitude with reason
preserved, sign-flip-only suppressed but genuine sign-crossing kept.
"""
from __future__ import annotations

import copy
import time
import unittest

from qleric.discover import Finding, RankConfig, rank_findings, rank_findings_report, score_finding


def _drift(row="total revenues", old=100_000_000.0, new=120_000_000.0, **kw):
    """Interval-backed silent drift: gap = |new-old| - 1k, scope verified."""
    d = {
        "kind": "SILENT_DRIFT",
        "row_key": row,
        "period_key": "2024",
        "doc_id": "filing-b",
        "issuer": "acme",
        "old_interval": [old - 500.0, old + 500.0],
        "new_interval": [new - 500.0, new + 500.0],
        "table_scope": "consolidated statements of operations",
        "scope_match": True,
        "silence_score": 1.0,
        "verbatim": "Total revenues",
    }
    d.update(kw)
    return d


class TestOrderingAndScoring(unittest.TestCase):
    def test_big_silent_corroborated_ranks_first(self):
        big = _drift(corroborating_count=3)
        mid = _drift(row="cost of revenue", new=105_000_000.0, silence_score=0.9)
        small = _drift(row="interest expense", new=101_000_000.0, silence_score=0.8)
        out = rank_findings([small, big, mid])
        self.assertEqual([o["row_key"] for o in out],
                         ["total revenues", "cost of revenue", "interest expense"])
        self.assertEqual([o["rank"] for o in out], [1, 2, 3])
        scores = [o["score"] for o in out]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(out[0]["tier"], "HIGH")
        self.assertGreater(out[0]["corroboration"], out[1]["corroboration"])
        self.assertAlmostEqual(out[0]["materiality_usd"], 19_999_000.0, places=6)
        self.assertAlmostEqual(out[0]["rel_delta"], 19_999_000.0 / 120_000_000.0, places=9)

    def test_deterministic_under_shuffle(self):
        cands = [_drift(row=f"row {i}", new=100_000_000.0 + 1_000_000.0 * (i + 1))
                 for i in range(6)]
        a = [o["row_key"] for o in rank_findings(cands)]
        b = [o["row_key"] for o in rank_findings(list(reversed(cands)))]
        self.assertEqual(a, b)

    def test_top_k_and_include_suppressed(self):
        cands = [_drift(row=f"row {i}", new=100_000_000.0 + 5_000_000.0 * (i + 1))
                 for i in range(5)]
        cands.append(_drift(row="explained", kind="EXPLAINED_RECLASS",
                            new=200_000_000.0))
        self.assertEqual(len(rank_findings(cands, top_k=2)), 2)
        full = rank_findings(cands, top_k=2, include_suppressed=True)
        self.assertEqual(len(full), 3)
        self.assertTrue(full[-1]["suppressed"])
        self.assertIsNone(full[-1]["rank"])
        self.assertEqual(full[-1]["suppression_reason"], "EXPLAINED_DISCLOSURE")

    def test_inputs_not_mutated(self):
        cands = [_drift(), _drift(row="other", new=130_000_000.0)]
        snapshot = copy.deepcopy(cands)
        rank_findings(cands)
        self.assertEqual(cands, snapshot)


class TestIntervalPrecision(unittest.TestCase):
    def test_overlapping_intervals_rounding_illusion_suppressed(self):
        # $412.8M prose vs 412,847 (in thousands): point gap $47k is rounding.
        f = _drift(
            old_interval=[412_750_000.0, 412_850_000.0],
            new_interval=[412_846_500.0, 412_847_500.0],
            materiality_usd=47_000.0,
        )
        out = rank_findings([f], include_suppressed=True)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["suppressed"])
        self.assertEqual(out[0]["suppression_reason"], "ROUNDING_HALF_ULP")
        self.assertEqual(out[0]["materiality_usd"], 0.0)
        self.assertEqual(out[0]["interval_gap_usd"], 0.0)
        self.assertTrue(out[0]["intervals_overlap"])
        self.assertEqual(rank_findings([f]), [])  # never promoted

    def test_ulp_widths_build_intervals(self):
        f = _drift(old_interval=None, new_interval=None)
        del f["old_interval"], f["new_interval"]
        f.update(old_value=412_800_000.0, new_value=412_847_000.0,
                 old_ulp=100_000.0, new_ulp=1_000.0)
        out = rank_findings([f], include_suppressed=True)
        self.assertEqual(out[0]["suppression_reason"], "ROUNDING_HALF_ULP")

    def test_disjoint_gap_is_materiality_and_rel(self):
        f = _drift(old_interval=[0.0, 100.0], new_interval=[150.0, 200.0])
        out = rank_findings([f])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["materiality_usd"], 50.0)
        self.assertAlmostEqual(out[0]["rel_delta"], 50.0 / 175.0, places=9)
        self.assertFalse(out[0]["low_trust"])

    def test_point_only_candidate_is_low_trust_demoted(self):
        point = {"kind": "SILENT_DRIFT", "row_key": "revenue", "period_key": "2024",
                 "old_value": 100_000_000.0, "new_value": 120_000_000.0,
                 "silence_score": 1.0}
        backed = _drift()
        p, b = score_finding(point), score_finding(backed)
        self.assertTrue(p["low_trust"])
        self.assertEqual(p["tier"], "LOW")
        self.assertFalse(b["low_trust"])
        self.assertLess(p["score"], b["score"] * 0.6)
        out = rank_findings([point, backed])
        self.assertEqual(out[0]["row_key"], "total revenues")

    def test_tolerance_only_candidate_trusted_but_gap_adjusted(self):
        f = {"kind": "SILENT_DRIFT", "row_key": "revenue", "period_key": "2024",
             "old_value": 100_000_000.0, "new_value": 120_000_000.0,
             "half_ulp_tol": 1_000_000.0, "scope_match": True, "silence_score": 1.0}
        out = rank_findings([f])
        self.assertEqual(out[0]["materiality_usd"], 19_000_000.0)
        self.assertFalse(out[0]["low_trust"])


class TestSuppressionClasses(unittest.TestCase):
    def _reason(self, f):
        out = rank_findings([f], include_suppressed=True)
        return out[0]["suppression_reason"]

    def test_explained_kinds_suppressed_at_any_magnitude(self):
        for kind in ("EXPLAINED_RESTATEMENT", "EXPLAINED_RECLASS", "EXPLAINED_SPLIT",
                     "DISCONTINUED_OPS"):
            f = _drift(kind=kind, new=500_000_000.0)
            self.assertEqual(self._reason(f), "EXPLAINED_DISCLOSURE", kind)
            self.assertEqual(rank_findings([f]), [])

    def test_disclosure_text_derives_low_silence_and_suppresses_drift(self):
        f = _drift()
        del f["silence_score"]
        f["explanation_verbatim"] = "Certain prior period amounts have been reclassified."
        scored = score_finding(f)
        self.assertEqual(scored["silence_score"], 0.1)
        self.assertEqual(scored["suppression_reason"], "EXPLAINED_DISCLOSURE")

    def test_math_break_not_suppressed_by_disclosure(self):
        f = _drift(kind="SUBTOTAL_MATH_BREAK", silence_score=0.1)
        self.assertIsNone(self._reason(f))

    def test_segment_collision_explicit_gates(self):
        self.assertEqual(self._reason(_drift(scope_match=False)), "SEGMENT_COLLISION")
        f = _drift()
        del f["scope_match"]
        f.update(scope_a="consolidated", scope_b="segment: north america")
        self.assertEqual(self._reason(f), "SEGMENT_COLLISION")

    def test_dict_fingerprints_defer_to_producer_verdict(self):
        # Real-pair regression: producer scope_a/scope_b are dicts whose
        # scope_id hashes title+row_keys, so IDs legitimately differ across
        # filings while scope_match=True asserts the pairing. The verdict
        # governs for dict fingerprints; plain string match-keys that
        # contradict each other still gate.
        fa = {"scope_id": "stmt-a1", "row_keys": ["revenue"], "magnitude_class": 9}
        fb = {"scope_id": "stmt-a2", "row_keys": ["revenue", "other income"], "magnitude_class": 9}
        asserted = _drift(scope_a=fa, scope_b=fb, scope_match=True)
        self.assertIsNone(score_finding(asserted)["suppression_reason"])
        unasserted = _drift(scope_a=fa, scope_b=fb)
        del unasserted["scope_match"]
        self.assertEqual(score_finding(unasserted)["suppression_reason"], "SEGMENT_COLLISION")
        strings = _drift(scope_a="consolidated", scope_b="segment", scope_match=True)
        self.assertEqual(score_finding(strings)["suppression_reason"], "SEGMENT_COLLISION")

    def test_low_jaccard_with_assertion_survives_rollup(self):
        # Statement-vs-breakdown pair: row sets differ by design, producer
        # asserts compatibility -> demoted at most, never gated.
        f = _drift(kind="FOOTNOTE_ROLLUP_BREAK", scope_jaccard=0.2, scope_compatible=True)
        scored = score_finding(f)
        self.assertIsNone(scored["suppression_reason"])
        self.assertTrue(scored["scope_verified"])
        self.assertFalse(scored["low_trust"])
        # Without assertion: unverified scope -> low-trust, still kept.
        g = _drift(kind="FOOTNOTE_ROLLUP_BREAK", scope_jaccard=0.2)
        del g["scope_match"], g["table_scope"]
        scored_g = score_finding(g)
        self.assertIsNone(scored_g["suppression_reason"])
        self.assertIsNone(scored_g["scope_verified"])
        self.assertTrue(scored_g["low_trust"])

    def test_sign_flip_only_suppressed_genuine_crossing_kept(self):
        self.assertEqual(self._reason(_drift(sign_flip_only=True)), "SIGN_CONVENTION")
        crossing = _drift(old_value=100_000_000.0, new_value=-120_000_000.0,
                          old_interval=[99_999_500.0, 100_000_500.0],
                          new_interval=[-120_000_500.0, -119_999_500.0])
        self.assertIsNone(self._reason(crossing))

    def test_normalized_values_win_over_raw_signs(self):
        f = _drift(normalized_old_value=12_400_000.0, normalized_new_value=12_400_000.0,
                   old_interval=[12_399_500.0, 12_400_500.0],
                   new_interval=[12_399_500.0, 12_400_500.0])
        self.assertEqual(self._reason(f), "ROUNDING_HALF_ULP")

    def test_scale_presentation_and_unchanged_and_ungrounded(self):
        self.assertEqual(self._reason(_drift(pure_scale_same=True)), "SCALE_PRESENTATION")
        self.assertEqual(self._reason(_drift(kind="UNCHANGED", new=100_000_000.0)),
                         "NO_DRIFT")
        self.assertEqual(self._reason(_drift(grounded=False, new=900_000_000.0)),
                         "UNGROUNDED")

    def test_immaterial_below_both_floors(self):
        tiny = _drift(new=100_000_500.0, materiality_usd=500.0, rel_delta=0.0001,
                      new_interval=[100_001_000.0, 100_002_000.0])
        self.assertEqual(self._reason(tiny), "IMMATERIAL")
        # Tiny line, huge rel: clears the relative floor, so the AND-gate
        # keeps it (documented tradeoff; interval gap still wins materiality).
        doubling = _drift(old_value=1_000.0, new_value=1_500.0,
                          old_interval=[900.0, 1100.0], new_interval=[1400.0, 1600.0])
        out = score_finding(doubling)
        self.assertEqual(out["materiality_usd"], 300.0)  # interval gap wins
        self.assertIsNone(out["suppression_reason"])

    def test_zero_base_appearance_kept_on_absolute(self):
        f = {"kind": "SILENT_DRIFT", "row_key": "new segment revenue",
             "period_key": "2024", "old_value": 0.0, "new_value": 5_000_000.0,
             "materiality_usd": 5_000_000.0, "scope_match": True, "silence_score": 1.0}
        out = rank_findings([f])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0]["rel_delta"])


class TestStructuralKinds(unittest.TestCase):
    """Leg45 seam: producer structural kinds are not rounding/sign noise.

    Exempt kinds {CAP_WIDENED, ADDED_ADJUSTMENT, DROPPED_ADJUSTMENT,
    SIGN_FLIP, ADJUSTMENT_MAGNITUDE_SURGE} + cap_removed=True field.
    """

    def _reason(self, f):
        out = rank_findings([f], include_suppressed=True)
        self.assertEqual(len(out), 1)
        return out[0]["suppression_reason"]

    def test_sign_flip_kind_kept_but_flag_still_suppressed(self):
        crossing = _drift(kind="SIGN_FLIP", old_value=100_000_000.0,
                          new_value=-120_000_000.0,
                          old_interval=[99_999_500.0, 100_000_500.0],
                          new_interval=[-120_000_500.0, -119_999_500.0])
        self.assertIsNone(self._reason(crossing))
        flagged = _drift(kind="SIGN_FLIP", sign_flip_only=True)
        self.assertEqual(self._reason(flagged), "SIGN_CONVENTION")

    def test_structural_kinds_exempt_from_rounding_overlap(self):
        # Overlapping component intervals (gap=0) must never alone suppress
        # a structural kind; rel_delta clears the immaterial AND-gate.
        for kind in ("CAP_WIDENED", "ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT",
                     "SIGN_FLIP", "ADJUSTMENT_MAGNITUDE_SURGE"):
            f = _drift(kind=kind, old=12_000_000.0, new=12_000_000.0,
                       rel_delta=0.5)
            self.assertIsNone(self._reason(f), kind)
            self.assertEqual(len(rank_findings([f])), 1, kind)

    def test_surge_overlap_and_tol_cue_kept(self):
        f = _drift(kind="ADJUSTMENT_MAGNITUDE_SURGE", old=5_000_000.0,
                   new=18_000_000.0,
                   old_interval=[4_999_500.0, 5_000_500.0],
                   new_interval=[4_999_500.0, 5_000_500.0],
                   rel_delta=2.6, half_ulp_tol=1_000_000.0)
        out = rank_findings([f], include_suppressed=True)
        self.assertTrue(out[0]["intervals_overlap"])
        self.assertNotEqual(out[0]["suppression_reason"], "ROUNDING_HALF_ULP")
        self.assertIsNone(out[0]["suppression_reason"])

    def test_cap_widened_explicit_materiality_wins_over_gap_zero(self):
        f = _drift(kind="CAP_WIDENED", old=12_000_000.0, new=12_000_000.0,
                   materiality_usd=14_700_000.0)
        out = rank_findings([f])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["materiality_usd"], 14_700_000.0)

    def test_cap_removed_field_shapes(self):
        # Producer shape: kind stays CAP_WIDENED, cap_removed is a field.
        removed = _drift(kind="CAP_WIDENED", old=12_000_000.0,
                         new=12_000_000.0, cap_removed=True)
        self.assertIsNone(self._reason(removed))
        # Field-true alone exempts a non-structural kind from rounding.
        field_only = _drift(old=12_000_000.0, new=12_000_000.0,
                            rel_delta=0.5, cap_removed=True)
        self.assertIsNone(self._reason(field_only))
        # Kind path without the field (widened bound, explicit impact).
        widened = _drift(kind="CAP_WIDENED", old=12_000_000.0,
                         new=12_000_000.0, materiality_usd=14_700_000.0,
                         cap_removed=False)
        self.assertIsNone(self._reason(widened))

    def test_producer_suppressed_cap_not_resurrected(self):
        f = _drift(kind="CAP_WIDENED", old=12_000_000.0, new=12_000_000.0,
                   materiality_usd=500.0, rel_delta=0.0001,
                   status="SUPPRESSED", decision="SUPPRESSED")
        self.assertEqual(self._reason(f), "IMMATERIAL")

    def test_unverified_formula_not_exempt(self):
        # UNVERIFIED/UNPAIRED records are not producer findings; no exemption.
        f = _drift(kind="UNVERIFIED_FORMULA", old=12_000_000.0,
                   new=12_000_000.0, rel_delta=0.5)
        self.assertEqual(self._reason(f), "ROUNDING_HALF_ULP")


class TestUnitsAndMerge(unittest.TestCase):
    def test_per_share_uses_rel_only_no_fabricated_usd(self):
        f = {"kind": "SILENT_DRIFT", "row_key": "diluted eps", "period_key": "2024",
             "unit_kind": "per_share", "old_value": 2.01, "new_value": 1.85,
             "rel_delta": 0.08, "scope_match": True, "silence_score": 1.0}
        out = rank_findings([f])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0]["materiality_usd"])
        self.assertAlmostEqual(out[0]["rel_delta"], 0.08)

    def test_pct_field_read_as_percent(self):
        f = {"kind": "TABLE_PROSE_CONFLICT", "row_key": "gross margin",
             "period_key": "2024", "unit_kind": "percent", "rel_delta_pct": 8.0,
             "scope_match": True, "silence_score": 0.9}
        out = rank_findings([f])
        self.assertAlmostEqual(out[0]["rel_delta"], 0.08)

    def test_duplicates_merge_and_boost_corroboration(self):
        members = [_drift(doc_id=f"filing-{i}") for i in range(3)]
        single = _drift()
        merged = rank_findings(members)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["merged_count"], 3)
        self.assertGreaterEqual(merged[0]["corroboration_count"], 3)
        self.assertGreaterEqual(merged[0]["corroboration"], 0.66)
        self.assertGreater(merged[0]["score"], score_finding(single)["score"])

    def test_distinct_kinds_same_cell_not_merged(self):
        out = rank_findings([_drift(), _drift(kind="TABLE_PROSE_CONFLICT")])
        self.assertEqual(len(out), 2)

    def test_finding_dataclass_input_and_lazy_export(self):
        import qleric
        f = Finding(kind="SILENT_DRIFT", row_key="revenue", period_key="2024",
                    materiality_usd=5_000_000.0, rel_delta=0.1, silence_score=1.0,
                    corroboration=0.5, extras={"scope_match": True})
        out = qleric.rank_findings([f])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["canonical_kind"], "SILENT_DRIFT")


class TestReportConfigPerf(unittest.TestCase):
    def test_report_counts_and_reasons(self):
        cands = [_drift(row="a"), _drift(row="b", kind="EXPLAINED_SPLIT"),
                 _drift(row="c", scope_match=False),
                 _drift(row="a", doc_id="filing-c")]  # duplicate of first
        rep = rank_findings_report(cands, top_k=5)
        self.assertEqual(rep["counts"]["raw"], 4)
        self.assertEqual(rep["counts"]["duplicates_merged"], 1)
        self.assertEqual(rep["counts"]["suppressed"], 2)
        self.assertEqual(rep["suppressed_by_reason"],
                         {"EXPLAINED_DISCLOSURE": 1, "SEGMENT_COLLISION": 1})
        self.assertEqual(rep["counts"]["returned"], 1)

    def test_config_override_and_validation(self):
        f = _drift(new=101_000_000.0)  # ~$1M gap
        self.assertEqual(len(rank_findings([f])), 1)
        self.assertEqual(rank_findings([f], min_abs_usd=10_000_000.0, min_rel_delta=0.5), [])
        with self.assertRaises(TypeError):
            rank_findings([f], bogus_knob=1)
        with self.assertRaises(ValueError):
            RankConfig(w_materiality=-1.0)

    def test_empty_input(self):
        self.assertEqual(rank_findings([]), [])
        rep = rank_findings_report([])
        self.assertEqual(rep["counts"]["raw"], 0)
        self.assertEqual(rep["suppressed_by_reason"], {})

    def test_rank_scales_one_pass(self):
        cands = [_drift(row=f"row {i % 50}", period_key=str(2000 + i // 50),
                        new=100_000_000.0 + (i % 97) * 1_000_000.0)
                 for i in range(2000)]
        t0 = time.perf_counter()
        out = rank_findings(cands)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertTrue(out)


class TestProducerIntegration(unittest.TestCase):
    """End-to-end: real 44.1 scanner candidates -> ranker (no re-derivation)."""

    def test_scan_comparative_drift_candidates_ranked(self):
        from qleric import parse, scan_comparative_drift

        def doc(rows, headers, cue=""):
            head = f"<h2>{cue}</h2>" if cue else ""
            trs = ["<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
            for row in rows:
                trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
            html = ("<html><body>" + head + "<table>" + "".join(trs)
                    + "</table></body></html>").encode()
            return parse(html, "html")

        a = doc([("Revenue", "100,000,000", "90,000,000")], ("2023", "2022"))
        b = doc([("Revenue", "130,000,000", "110,000,000")], ("2024", "2023"),
                cue="Restatement of Previously Issued Financial Statements")
        c = doc([("Revenue", "140,000,000", "120,000,000")], ("2025", "2023"))
        scan = scan_comparative_drift({"a": a, "b": b, "c": c})
        self.assertEqual([f["classification"] for f in scan["findings"]],
                         ["EXPLAINED_RESTATEMENT", "SILENT_DRIFT"])
        rep = rank_findings_report(scan["findings"])
        self.assertEqual(rep["counts"]["raw"], 2)
        self.assertEqual(rep["counts"]["suppressed"], 1)
        self.assertEqual(rep["suppressed_by_reason"], {"EXPLAINED_DISCLOSURE": 1})
        kept = rep["findings"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["canonical_kind"], "SILENT_DRIFT")
        self.assertEqual(kept[0]["row_key"], "revenue")
        # Producer now emits half-ULP intervals + scope fingerprints:
        # disjoint gap = 10M delta - 2x0.5 half-ULPs; low-trust lifts.
        self.assertAlmostEqual(kept[0]["materiality_usd"], 9_999_999.0, places=3)
        self.assertEqual(rep["counts"]["low_trust"], 0)
        self.assertFalse(kept[0]["low_trust"])
        self.assertTrue(kept[0]["scope_verified"])
        self.assertEqual(kept[0]["tier"], "HIGH")

    def test_split_adjusted_candidate_suppressed_with_reason(self):
        from qleric import parse, scan_comparative_drift

        def doc(rows, headers):
            trs = ["<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
            for row in rows:
                trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
            return parse(("<html><body><table>" + "".join(trs)
                          + "</table></body></html>").encode(), "html")

        a = doc([("Revenue", "100,000,000", "90,000,000")], ("2023", "2022"))
        b = doc([("Revenue", "260,000,000", "200,000,000")],
                ("2024", "2023 (Stock Split Adjusted)"))
        scan = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual([f["classification"] for f in scan["findings"]], ["EXPLAINED_SPLIT"])
        rep = rank_findings_report(scan["findings"])
        self.assertEqual(rep["findings"], [])
        self.assertEqual(rep["suppressed_by_reason"], {"EXPLAINED_DISCLOSURE": 1})
        self.assertEqual(rep["counts"]["low_trust"], 0)


if __name__ == "__main__":
    unittest.main()
