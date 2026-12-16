"""Hermetic $0 tests for Leg 45.1: reconciliation-formula drift miner.

Fixtures are EDGAR-shaped HTML bridges (Base + adjustments = Headline)
parsed through the real ingest stack. Covers planted add-back injection,
cap widening, cosmetic renames (exact comparative-$ identity), immaterial
zero-value noise under AND materiality floors, 3M-vs-9M period traps,
same-duration magnitude surges, and the fail-closed unverified path.
No network.
"""
from __future__ import annotations

import statistics
import time
import unittest

from qleric import diff_reconciliation_formulas, parse

_HEAD = "Reconciliation of Net Income to Adjusted EBITDA"


def _doc(rows, headers=("2024", "2023"), *, heading=_HEAD, caption="(in millions)"):
    ncol = 1 + len(headers)
    cap = f'<tr><td colspan="{ncol}">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr><th></th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        trs.append("<tr><td>" + "</td><td>".join(map(str, r)) + "</td></tr>")
    h = f"<h2>{heading}</h2>" if heading else ""
    return parse(("<html><body>" + h + "<table>" + "".join(trs)
                  + "</table></body></html>").encode(), "html")


def _a(**kw):
    """2023 filing: comparative columns 2023/2022, plain bridge."""
    return _doc([("Net income", "100", "90"),
                 ("Interest expense", "10", "9"),
                 ("Income tax expense", "5", "4"),
                 ("Depreciation and amortization", "20", "18"),
                 ("Adjusted EBITDA", "135", "121")],
                headers=("2023", "2022"), **kw)


def _b(rows23, **kw):
    """2024 filing whose 2023 comparative column carries ``rows23`` labels."""
    return _doc(rows23, headers=("2024", "2023"), **kw)


def _kinds(res):
    return [f["kind"] for f in res["findings"]]


class TestAddedDropped(unittest.TestCase):
    def test_added_adjustment_material(self):
        b = _b([("Net income", "110", "100"),
                ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"),
                ("Depreciation and amortization", "22", "20"),
                ("Stock-based compensation", "15", "12"),
                ("Adjusted EBITDA", "162", "147")])
        r = diff_reconciliation_formulas({"a": _a(), "b": b})
        self.assertEqual(_kinds(r), ["ADDED_ADJUSTMENT"])
        f = r["findings"][0]
        self.assertEqual(f["component_label_new"], "Stock-based compensation")
        self.assertEqual(f["old_value"], 0.0)
        self.assertEqual(f["new_value"], 12_000_000.0)
        self.assertEqual(f["impact_usd"], 12_000_000.0)
        self.assertEqual(f["impact_usd_abs"], 12_000_000.0)
        self.assertAlmostEqual(f["pct_of_headline"], 100.0 * 12 / 147)
        self.assertEqual(f["headline_value"], 147_000_000.0)
        self.assertEqual(f["headline_value_old"], 135_000_000.0)
        self.assertEqual(f["prior_period_value"], None)
        self.assertEqual(f["period_key_old"], "2023")
        self.assertEqual(f["period_key_new"], "2023")
        self.assertTrue(f["period_match"])
        self.assertEqual(f["overlapping_periods"], ["2023"])
        self.assertEqual((f["period_duration_old"], f["period_duration_new"]), ("FY", "FY"))
        self.assertEqual(f["floors_failed"], [])
        self.assertEqual(f["thresholds"]["semantics"], "AND")
        self.assertEqual(r["added_count"], 1)
        self.assertEqual(r["decision"], "NEEDS_REVIEW")
        self.assertGreaterEqual(r["paired_count"], 1)
        # Every extracted formula verifies its bridge at $0.
        for fs in r["formulas_by_doc"].values():
            for fm in fs:
                self.assertTrue(fm["sum_eq"])
                self.assertLessEqual(abs(fm["residual"]), 1_000_000.0)

    def test_dropped_adjustment_material(self):
        a = _doc([("Net income", "100", "90"),
                  ("Interest expense", "10", "9"),
                  ("Income tax expense", "5", "4"),
                  ("Depreciation and amortization", "20", "18"),
                  ("Stock-based compensation", "12", "10"),
                  ("Adjusted EBITDA", "147", "131")],
                 headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"),
                ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"),
                ("Depreciation and amortization", "22", "20"),
                ("Adjusted EBITDA", "147", "135")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(_kinds(r), ["DROPPED_ADJUSTMENT"])
        f = r["findings"][0]
        self.assertEqual(f["component_label_old"], "Stock-based compensation")
        self.assertEqual(f["impact_usd"], -12_000_000.0)
        self.assertAlmostEqual(f["pct_of_headline"], -100.0 * 12 / 147)
        self.assertEqual(f["prior_period_value"], 12_000_000.0)

    def test_unchanged_bridge_clean(self):
        b = _b([("Net income", "110", "100"),
                ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"),
                ("Depreciation and amortization", "22", "20"),
                ("Adjusted EBITDA", "147", "135")])
        r = diff_reconciliation_formulas({"a": _a(), "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["cosmetic_rename_count"], 0)
        self.assertEqual(r["decision"], "VERIFIED")
        self.assertGreaterEqual(r["paired_count"], 1)

    def test_every_transition_reported(self):
        b = _b([("Net income", "110", "100"),
                ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"),
                ("Depreciation and amortization", "22", "20"),
                ("Stock-based compensation", "15", "12"),
                ("Adjusted EBITDA", "162", "147")])
        c = _doc([("Net income", "120", "110"),
                  ("Interest expense", "8", "9"),
                  ("Income tax expense", "7", "6"),
                  ("Depreciation and amortization", "24", "22"),
                  ("Adjusted EBITDA", "170", "147")],
                 headers=("2025", "2024"))
        r = diff_reconciliation_formulas({"a": _a(), "b": b, "c": c})
        self.assertEqual(_kinds(r), ["ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT"])
        self.assertEqual(r["doc_ids"], ["a", "b", "c"])

    def test_rolled_single_bridge_pairs_next_period(self):
        a = _doc([("Net income", "100"), ("Interest expense", "10"),
                  ("Income tax expense", "5"), ("Depreciation and amortization", "20"),
                  ("Adjusted EBITDA", "135")], headers=("2023",))
        b = _doc([("Net income", "110"), ("Interest expense", "9"),
                  ("Income tax expense", "6"), ("Depreciation and amortization", "22"),
                  ("Restructuring charges", "18"), ("Adjusted EBITDA", "165")],
                 headers=("2024",))
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(_kinds(r), ["ADDED_ADJUSTMENT"])
        f = r["findings"][0]
        self.assertFalse(f["period_match"])
        self.assertEqual(f["overlapping_periods"], [])
        self.assertEqual((f["period_key_old"], f["period_key_new"]), ("2023", "2024"))


class TestSignSurgeCap(unittest.TestCase):
    def test_sign_flip_adjustment(self):
        a = _doc([("Net income", "1,000", "900"), ("Interest expense", "100", "90"),
                  ("Fair value adjustment", "100", "80"), ("Adjusted EBITDA", "1,200", "1,070")],
                 headers=("2023", "2022"))
        b = _b([("Net income", "1,100", "1,000"), ("Interest expense", "90", "100"),
                ("Fair value adjustment", "120", "(100)"), ("Adjusted EBITDA", "1,310", "1,000")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        flips = [f for f in r["findings"] if f["kind"] == "SIGN_FLIP"]
        self.assertEqual(len(flips), 1)
        f = flips[0]
        self.assertEqual((f["sign_old"], f["sign_new"]), ("+", "-"))
        self.assertEqual(f["old_value"], 100_000_000.0)
        self.assertEqual(f["new_value"], -100_000_000.0)
        self.assertEqual(f["impact_usd"], -200_000_000.0)

    def test_same_duration_magnitude_surge_detected(self):
        # Brief (d): equal FY durations, restructuring 5 -> 20 comparative.
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                  ("Restructuring charges", "5", "4"), ("Adjusted EBITDA", "140", "126")],
                 headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                ("Restructuring charges", "18", "20"), ("Adjusted EBITDA", "165", "155")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(_kinds(r), ["ADJUSTMENT_MAGNITUDE_SURGE"])
        f = r["findings"][0]
        self.assertEqual(f["component_label_new"], "Restructuring charges")
        self.assertAlmostEqual(f["surge_ratio_actual"], 4.0)
        self.assertEqual(f["impact_usd"], 15_000_000.0)
        self.assertEqual((f["period_duration_old"], f["period_duration_new"]), ("FY", "FY"))

    def test_cap_widened_percent(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                  ("Stock-based compensation (capped at 15% of Adjusted EBITDA)", "12", "10"),
                  ("Adjusted EBITDA", "147", "131")], headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                ("Stock-based compensation (capped at 25% of Adjusted EBITDA)", "15", "12"),
                ("Adjusted EBITDA", "162", "147")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        caps = [f for f in r["findings"] if f["kind"] == "CAP_WIDENED"]
        self.assertEqual(len(caps), 1)
        f = caps[0]
        self.assertEqual(f["cap_old"]["value"], 15.0)
        self.assertEqual(f["cap_new"]["value"], 25.0)
        self.assertEqual(f["cap_delta"], 10.0)
        self.assertAlmostEqual(f["impact_usd"], 0.10 * 147_000_000.0)
        self.assertAlmostEqual(f["pct_of_headline_abs"], 10.0)

    def test_cap_removed_is_widened(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Stock-based compensation (capped at 15% of Adjusted EBITDA)", "12", "10"),
                  ("Adjusted EBITDA", "122", "109")], headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Stock-based compensation", "15", "12"), ("Adjusted EBITDA", "134", "122")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        caps = [f for f in r["findings"] if f["kind"] == "CAP_WIDENED"]
        # Label change also gates fuzzy-only? No: numeric identity matched
        # the pair first (same comparative $12m), cap widening still fires.
        self.assertEqual(len(caps), 1)
        self.assertTrue(caps[0]["cap_removed"])
        self.assertIsNone(caps[0]["cap_new"])

    def test_less_row_enters_bridge_negatively(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Less: gains on sale", "8", "6"), ("Adjusted EBITDA", "102", "93")],
                 headers=("2023", "2022"))
        r = diff_reconciliation_formulas({"a": a})
        fs = [f for f in r["formulas"] if f["period_key"] == "2023"]
        self.assertEqual(len(fs), 1)
        comp = [c for c in fs[0]["components"] if "gains" in c["row_label"]][0]
        self.assertEqual(comp["signed_value"], -8_000_000.0)
        self.assertTrue(fs[0]["sum_eq"])


class TestCosmeticRename(unittest.TestCase):
    def test_cosmetic_rename_identical_comparative_suppresses_both(self):
        # Brief (a): exact prior-year comparative $14m under a new label.
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
                  ("Restructuring costs", "14", "10"), ("Adjusted EBITDA", "149", "133")],
                 headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                ("Restructuring and related charges", "25", "14"),
                ("Adjusted EBITDA", "172", "149")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["cosmetic_rename_count"], 1)
        c = r["cosmetic_renames"][0]
        self.assertEqual(c["kind"], "COSMETIC_RENAME")
        self.assertEqual(c["old_label"], "Restructuring costs")
        self.assertEqual(c["new_label"], "Restructuring and related charges")
        self.assertEqual(c["prior_period_value"], 14_000_000.0)
        self.assertEqual(c["overlapping_periods"], ["2023"])
        self.assertEqual(len(c["rename_candidates"]), 2)
        self.assertEqual(r["decision"], "VERIFIED")

    def test_cosmetic_ambiguous_multiple_candidates_gated(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Merger costs", "10", "8"), ("Integration costs", "10", "8"),
                  ("Adjusted EBITDA", "130", "115")], headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Transaction expenses", "12", "10"), ("Deal-related charges", "12", "10"),
                ("Adjusted EBITDA", "143", "130")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["cosmetic_rename_count"], 0)
        gated = [s for s in r["suppressed"] if s.get("status") == "GATE"]
        self.assertGreaterEqual(len(gated), 2)
        for g in gated:
            self.assertEqual(g["reason"], "AMBIGUOUS_COSMETIC_RENAME")
            self.assertGreaterEqual(g["rename_candidate_count"], 1)
            self.assertIn("value", g["rename_candidates"][0])
            self.assertIn("period", g["rename_candidates"][0])
        self.assertGreaterEqual(r["gated_count"], 2)
        self.assertEqual(r["decision"], "NEEDS_REVIEW")

    def test_fuzzy_only_cross_period_ambiguous_gated(self):
        a = _doc([("Net income", "100"), ("Interest expense", "10"),
                  ("Restructuring costs", "14"), ("Adjusted EBITDA", "124")],
                 headers=("2023",))
        b = _doc([("Net income", "110"), ("Interest expense", "9"),
                  ("Restructuring and related charges", "30"), ("Adjusted EBITDA", "149")],
                 headers=("2024",))
        r = diff_reconciliation_formulas({"a": a, "b": b})
        labels = {f.get("component_label_new") or f.get("component_label_old")
                  for f in r["findings"]}
        self.assertNotIn("Restructuring and related charges", labels)
        self.assertNotIn("Restructuring costs", labels)
        gated = [s for s in r["suppressed"] if s.get("status") == "GATE"]
        self.assertTrue(gated)
        self.assertTrue(all(g["reason"] == "AMBIGUOUS_COSMETIC_RENAME" for g in gated))
        self.assertTrue(all(g["rename_candidates"] for g in gated))


class TestMaterialityFloors(unittest.TestCase):
    def _tiny_pair(self):
        a = _doc([("Net income", "400", "380"), ("Interest expense", "50", "45"),
                  ("Income tax expense", "25", "22"), ("Depreciation and amortization", "25", "23"),
                  ("Adjusted EBITDA", "500", "470")], headers=("2023", "2022"))
        b = _b([("Net income", "420", "400"), ("Interest expense", "48", "50"),
                ("Income tax expense", "26", "25"), ("Depreciation and amortization", "26", "25"),
                ("Other income adjustment", "0.05", "0.05"),
                ("Adjusted EBITDA", "520.05", "500.05")])
        return a, b

    def test_immaterial_added_adjustment_suppressed(self):
        # Brief (b): $50k on a $500m headline = 0.01% -> noise, not drift.
        a, b = self._tiny_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(len(r["suppressed_immaterial"]), 1)
        s = r["suppressed_immaterial"][0]
        self.assertEqual(s["kind"], "ADDED_ADJUSTMENT")
        self.assertEqual(s["reason"], "IMMATERIAL")
        self.assertIn("min_rel_impact_pct", s["floors_failed"])
        self.assertEqual(s["thresholds"]["min_abs_usd"], 100_000.0)
        self.assertEqual(s["thresholds"]["min_rel_impact_pct"], 1.0)
        self.assertEqual(s["impact_usd"], 50_000.0)
        self.assertAlmostEqual(s["pct_of_headline_abs"], 0.01, places=4)
        self.assertEqual(r["materiality_floors"]["semantics"], "AND")

    def test_min_abs_floor_and_semantics(self):
        # Rel floor lowered so the rel leg passes; abs leg still fails.
        a, b = self._tiny_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b},
                                         min_abs_usd=1_000_000.0, min_rel_impact_pct=0.001)
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["suppressed_immaterial"][0]["floors_failed"], ["min_abs_usd"])
        # Both floors met (explicit 0 disables producer-side abs floor) ->
        # the same line becomes a finding producer-side.
        r2 = diff_reconciliation_formulas({"a": a, "b": b}, min_abs_usd=0.0, min_rel_impact_pct=0.001)
        self.assertEqual(_kinds(r2), ["ADDED_ADJUSTMENT"])


class TestPeriodDuration(unittest.TestCase):
    def test_cross_duration_no_surge_but_material_added(self):
        # Brief (c): 3M vs 9M, restructuring triples, new material line.
        a = _doc([("Net income", "50"), ("Interest expense", "15"),
                  ("Restructuring charges", "5"), ("Adjusted EBITDA", "70")],
                 headers=("Three months ended March 31, 2024",))
        b = _doc([("Net income", "180"), ("Interest expense", "15"),
                  ("Restructuring charges", "15"), ("Stock-based compensation", "30"),
                  ("Adjusted EBITDA", "240")],
                 headers=("Nine months ended September 30, 2024",),
                 heading=_HEAD)
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertNotIn("ADJUSTMENT_MAGNITUDE_SURGE", _kinds(r))
        self.assertIn("ADDED_ADJUSTMENT", _kinds(r))
        added = [f for f in r["findings"] if f["kind"] == "ADDED_ADJUSTMENT"][0]
        self.assertEqual(added["impact_usd"], 30_000_000.0)
        self.assertEqual((added["period_duration_old"], added["period_duration_new"]),
                         ("3M", "9M"))
        dur_sup = [s for s in r["suppressed"] if s.get("reason") == "PERIOD_DURATION_MISMATCH"]
        self.assertEqual(len(dur_sup), 1)
        self.assertIsNone(dur_sup[0]["magnitude_delta_usd"])
        self.assertIsNone(dur_sup[0]["surge_ratio"])
        self.assertIsNone(dur_sup[0]["pct_of_headline"])

    def test_unknown_duration_suppresses_surge(self):
        a = _doc([("Net income", "100"), ("Restructuring charges", "5"),
                  ("Adjusted EBITDA", "105")], headers=("March 31, 2024",))
        b = _doc([("Net income", "110"), ("Restructuring charges", "20"),
                  ("Adjusted EBITDA", "130")], headers=("September 30, 2024",))
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertNotIn("ADJUSTMENT_MAGNITUDE_SURGE", _kinds(r))
        reasons = {s.get("reason") for s in r["suppressed"]}
        self.assertIn("PERIOD_DURATION_UNKNOWN", reasons)


class TestHeadlineTiersAndFailClosed(unittest.TestCase):
    def test_total_headline_tier(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Total Adjusted EBITDA", "110", "99")], headers=("2023", "2022"),
                 heading="")
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Stock-based compensation", "15", "12"), ("Total Adjusted EBITDA", "134", "122")],
               heading="")
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertIn("ADDED_ADJUSTMENT", _kinds(r))

    def test_recon_heading_plain_headline_tier(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("EBITDA", "110", "99")], headers=("2023", "2022"),
                 heading="Reconciliation of Net Income to EBITDA")
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Stock-based compensation", "15", "12"), ("EBITDA", "134", "122")],
               heading="Reconciliation of Net Income to EBITDA")
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertIn("ADDED_ADJUSTMENT", _kinds(r))

    def test_unverified_bridge_never_diffed(self):
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                ("Adjusted EBITDA", "147", "999")])
        r = diff_reconciliation_formulas({"a": _a(), "b": b})
        self.assertEqual(r["findings"], [])
        self.assertGreaterEqual(r["unverified_count"], 1)
        self.assertTrue(any(u.get("detail") == "sum_disagrees"
                            for u in r["unverified_formulas"]))
        self.assertEqual(r["paired_count"], 0)
        self.assertEqual(r["decision"], "NEEDS_REVIEW")

    def test_single_doc_and_empty(self):
        r = diff_reconciliation_formulas({"a": _a()})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["paired_count"], 0)
        self.assertEqual(r["decision"], "NEEDS_REVIEW")
        r0 = diff_reconciliation_formulas({})
        self.assertEqual(r0["formula_count"], 0)
        self.assertTrue(callable(diff_reconciliation_formulas))

    def test_invalid_thresholds_raise(self):
        with self.assertRaises(ValueError):
            diff_reconciliation_formulas({"a": _a()}, surge_ratio=0.5)
        with self.assertRaises(ValueError):
            diff_reconciliation_formulas({"a": _a()}, min_abs_usd=-1.0)
        with self.assertRaises(ValueError):
            diff_reconciliation_formulas({"a": _a()}, min_rel_impact_pct=-1.0)


class TestPlantedSweepAndLatency(unittest.TestCase):
    def test_planted_added_sweep(self):
        # Eight planted add-back pairs at distinct magnitudes: each must
        # surface exactly one ADDED_ADJUSTMENT with exact $ impact.
        for amt in (4, 6, 8, 10, 12, 15, 18, 22):
            a = _doc([("Net income", "100"), ("Interest expense", "10"),
                      ("Adjusted EBITDA", "110")], headers=("2023",))
            total = 119 + amt
            b = _doc([("Net income", "110"), ("Interest expense", "9"),
                      ("New add-back line", str(amt)), ("Adjusted EBITDA", str(total))],
                     headers=("2024",))
            r = diff_reconciliation_formulas({"a": a, "b": b})
            self.assertEqual(_kinds(r), ["ADDED_ADJUSTMENT"], f"amt={amt}")
            self.assertEqual(r["findings"][0]["impact_usd"], amt * 1_000_000.0)

    def test_latency_median_under_100ms_per_pair(self):
        a, b = _a(), _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                         ("Income tax expense", "6", "5"),
                         ("Depreciation and amortization", "22", "20"),
                         ("Stock-based compensation", "15", "12"),
                         ("Adjusted EBITDA", "162", "147")])
        diff_reconciliation_formulas({"a": a, "b": b})  # warm
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            diff_reconciliation_formulas({"a": a, "b": b})
            times.append((time.perf_counter() - t0) * 1000.0)
        self.assertLess(statistics.median(times), 100.0)


if __name__ == "__main__":
    unittest.main()
