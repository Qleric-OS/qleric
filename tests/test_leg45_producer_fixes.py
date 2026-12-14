"""Red->green regression tests for the Leg45 producer fixes (#1b/#5/#6/#3).

#1b: _formula_atoms must carry component identity (row_key/sign/value)
     so added/dropped/renamed/sign-flipped/surged components differ.
#5:  explicit dash cells (-/—/–/--/nil) count as 0.0 only when >=2
     non-zero components remain and the strict sum gate still passes;
     truly blank cells stay fail-closed.
#6:  both-default min_abs_usd = 100_000 (Option A: gate effective =
     max(producer_stamped, cfg); producer explicit 0 disables only the
     producer-side floor).
#3:  reviewer spec for the ranker exemptions (owner: 58455; skipped
     until their discover.py fix lands, then unskipped by reviewer).
"""
from __future__ import annotations

import unittest

from qleric import diff_reconciliation_formulas
from tests.test_leg45_formula_drift import _a, _b, _doc


def _pair_atoms(res):
    p = res["pairs"][0]
    return p["atoms_old"], p["atoms_new"]


def _added_pair():
    b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
            ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
            ("Stock-based compensation", "15", "12"), ("Adjusted EBITDA", "162", "147")])
    return diff_reconciliation_formulas({"a": _a(), "b": b})


def _dropped_pair():
    a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
              ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
              ("Stock-based compensation", "12", "10"), ("Adjusted EBITDA", "147", "131")],
             headers=("2023", "2022"))
    b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
            ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
            ("Adjusted EBITDA", "147", "135")])
    return diff_reconciliation_formulas({"a": a, "b": b})


def _surge_pair():
    a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
              ("Income tax expense", "5", "4"), ("Depreciation and amortization", "20", "18"),
              ("Restructuring charges", "5", "4"), ("Adjusted EBITDA", "140", "126")],
             headers=("2023", "2022"))
    b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
            ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
            ("Restructuring charges", "18", "20"), ("Adjusted EBITDA", "165", "155")])
    return diff_reconciliation_formulas({"a": a, "b": b})


def _sign_pair():
    a = _doc([("Net income", "1,000", "900"), ("Interest expense", "100", "90"),
              ("Fair value adjustment", "100", "80"), ("Adjusted EBITDA", "1,200", "1,070")],
             headers=("2023", "2022"))
    b = _b([("Net income", "1,100", "1,000"), ("Interest expense", "90", "100"),
            ("Fair value adjustment", "120", "(100)"), ("Adjusted EBITDA", "1,310", "1,000")])
    return diff_reconciliation_formulas({"a": a, "b": b})


class TestAtomsIdentity(unittest.TestCase):
    """#1b producer level: atoms must differ on every structural change."""

    def test_atoms_differ_on_added(self):
        ao, an = _pair_atoms(_added_pair())
        self.assertNotEqual(ao, an)
        self.assertTrue(an["components"])

    def test_atoms_differ_on_dropped(self):
        ao, an = _pair_atoms(_dropped_pair())
        self.assertNotEqual(ao, an)

    def test_atoms_differ_on_surge(self):
        ao, an = _pair_atoms(_surge_pair())
        self.assertNotEqual(ao, an)

    def test_atoms_differ_on_sign_flip(self):
        ao, an = _pair_atoms(_sign_pair())
        self.assertNotEqual(ao, an)

    def test_atoms_equal_on_identical_bridge(self):
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Income tax expense", "6", "5"), ("Depreciation and amortization", "22", "20"),
                ("Adjusted EBITDA", "147", "135")])
        ao, an = _pair_atoms(diff_reconciliation_formulas({"a": _a(), "b": b}))
        self.assertEqual(ao, an)
        self.assertTrue(ao["components"])  # never empty-as-match


class TestDashZero(unittest.TestCase):
    """#5: explicit dashes are 0.0 components under strict conditions."""

    def _dash_pair(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Restructuring charges", "—", "15"), ("Adjusted EBITDA", "110", "114")],
                 headers=("2023", "2022"))
        b = _b([("Net income", "120", "100"), ("Interest expense", "12", "10"),
                ("Restructuring charges", "20", "—"), ("Adjusted EBITDA", "152", "110")])
        return diff_reconciliation_formulas({"a": a, "b": b})

    def test_dash_restructuring_pairs_no_spurious_roll(self):
        r = self._dash_pair()
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["decision"], "VERIFIED")
        for did in ("a", "b"):
            f23 = [f for f in r["formulas_by_doc"][did] if f["period_key"] == "2023"]
            self.assertEqual(len(f23), 1, did)
            comp = [c for c in f23[0]["components"]
                    if c["row_label"] == "Restructuring charges"][0]
            self.assertEqual(comp["signed_value"], 0.0)
            self.assertTrue(f23[0]["sum_eq"])
        pairs = [p for p in r["pairs"] if p["period_match"]]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["overlapping_periods"], ["2023"])

    def test_dash_variants_all_zero(self):
        for dash in ("—", "–", "-", "--", "nil"):
            a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                      ("Restructuring charges", dash, "0"), ("Adjusted EBITDA", "110", "99")],
                     headers=("2023", "2022"))
            r = diff_reconciliation_formulas({"a": a})
            f23 = [f for f in r["formulas_by_doc"]["a"] if f["period_key"] == "2023"]
            self.assertEqual(len(f23), 1, dash)
            comp = [c for c in f23[0]["components"]
                    if c["row_label"] == "Restructuring charges"][0]
            self.assertEqual(comp["signed_value"], 0.0, dash)

    def test_truly_blank_stays_fail_closed(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "", "9"),
                  ("Restructuring charges", "10", "8"), ("Adjusted EBITDA", "110", "107")],
                 headers=("2023", "2022"))
        r = diff_reconciliation_formulas({"a": a})
        self.assertFalse([f for f in r["formulas"] if f["period_key"] == "2023"])
        self.assertTrue(any(u["detail"] == "blank_component" and u["period_key"] == "2023"
                            for u in r["unverified_formulas"]))

    def test_dash_with_too_few_nonzero_stays_unverified(self):
        a = _doc([("Net income", "—", "90"), ("Interest expense", "—", "9"),
                  ("Restructuring charges", "10", "8"), ("Adjusted EBITDA", "10", "107")],
                 headers=("2023", "2022"))
        r = diff_reconciliation_formulas({"a": a})
        self.assertFalse([f for f in r["formulas"] if f["period_key"] == "2023"])
        self.assertTrue(any(u["detail"] == "blank_component" and u["period_key"] == "2023"
                            for u in r["unverified_formulas"]))

    def test_dash_headline_never_manufactured(self):
        # Dash-zero is component-only: a dash headline is a missing
        # headline, never a 0.0 bridge target.
        a = _doc([("Net income", "100"), ("Interest expense", "10"),
                  ("Adjusted EBITDA", "—")], headers=("2023",))
        r = diff_reconciliation_formulas({"a": a})
        self.assertFalse(any(f["headline_label"] == "Adjusted EBITDA"
                             for f in r["formulas"]))


class TestDefaultFloor(unittest.TestCase):
    """#6 Option A: both-default 100k; explicit 0 producer-side only."""

    def _boundary_pair(self):
        a = _doc([("Net income", "900", "850"), ("Interest expense", "100", "95"),
                  ("Income tax expense", "65", "60"), ("Depreciation and amortization", "65", "60"),
                  ("Adjusted EBITDA", "1,130", "1,065")],
                 headers=("2023", "2022"), caption="(in thousands)")
        b = _doc([("Net income", "950", "900"), ("Interest expense", "98", "100"),
                  ("Income tax expense", "66", "65"), ("Depreciation and amortization", "66", "65"),
                  ("Other income adjustment", "40", "30"),
                  ("Adjusted EBITDA", "1,220", "1,160")],
                 headers=("2024", "2023"), caption="(in thousands)")
        return a, b

    def test_both_defaults_suppress_30k(self):
        a, b = self._boundary_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(len(r["suppressed_immaterial"]), 1)
        s = r["suppressed_immaterial"][0]
        self.assertEqual(s["floors_failed"], ["min_abs_usd"])
        self.assertEqual(s["thresholds"]["min_abs_usd"], 100_000.0)
        self.assertEqual(s["impact_usd"], 30_000.0)
        self.assertGreaterEqual(s["pct_of_headline_abs"], 1.0)  # rel leg passes

    def test_explicit_zero_disables_producer_floor_only(self):
        a, b = self._boundary_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b}, min_abs_usd=0.0)
        self.assertEqual([f["kind"] for f in r["findings"]], ["ADDED_ADJUSTMENT"])
        self.assertEqual(r["findings"][0]["thresholds"]["min_abs_usd"], 0.0)

    def test_explicit_200k_stamped(self):
        a, b = self._boundary_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b}, min_abs_usd=200_000.0)
        self.assertEqual(r["materiality_floors"]["min_abs_usd"], 200_000.0)


class TestProducerGatePipe(unittest.TestCase):
    """#1b/#6 piped producer->gate: no SUPPRESS_FORMATTING on structural kinds."""

    def _gate_outcome(self, finding, **kw):
        from qleric.confirm import triage_finding
        return triage_finding(finding, **kw)["outcome"]

    def test_added_material_not_formatting(self):
        f = _added_pair()["findings"][0]
        self.assertNotEqual(self._gate_outcome(f), "SUPPRESS_FORMATTING")

    def test_dropped_material_not_formatting(self):
        f = _dropped_pair()["findings"][0]
        self.assertNotEqual(self._gate_outcome(f), "SUPPRESS_FORMATTING")

    def test_magnitude_surge_fy_not_formatting(self):
        f = _surge_pair()["findings"][0]
        self.assertEqual(f["kind"], "ADJUSTMENT_MAGNITUDE_SURGE")
        self.assertNotEqual(self._gate_outcome(f), "SUPPRESS_FORMATTING")

    def test_cosmetic_fuzzy_cross_period_not_formatting(self):
        a = _doc([("Net income", "100"), ("Interest expense", "10"),
                  ("Restructuring costs", "14"), ("Adjusted EBITDA", "124")],
                 headers=("2023",))
        b = _doc([("Net income", "110"), ("Interest expense", "9"),
                  ("Restructuring and related charges", "30"), ("Adjusted EBITDA", "149")],
                 headers=("2024",))
        r = diff_reconciliation_formulas({"a": a, "b": b})
        gated = [s for s in r["suppressed"] if s.get("status") == "GATE"]
        self.assertTrue(gated)
        for g in gated:
            self.assertNotEqual(self._gate_outcome(g), "SUPPRESS_FORMATTING")

    def test_cosmetic_ambiguous_multi_not_formatting(self):
        a = _doc([("Net income", "100", "90"), ("Interest expense", "10", "9"),
                  ("Merger costs", "10", "8"), ("Integration costs", "10", "8"),
                  ("Adjusted EBITDA", "130", "115")], headers=("2023", "2022"))
        b = _b([("Net income", "110", "100"), ("Interest expense", "9", "10"),
                ("Transaction expenses", "12", "10"), ("Deal-related charges", "12", "10"),
                ("Adjusted EBITDA", "143", "130")])
        r = diff_reconciliation_formulas({"a": a, "b": b})
        gated = [s for s in r["suppressed"] if s.get("status") == "GATE"]
        self.assertTrue(gated)
        for g in gated:
            self.assertNotEqual(self._gate_outcome(g), "SUPPRESS_FORMATTING")

    def test_gate_default_floor_suppresses_explicit_zero_finding(self):
        # Option A: producer explicit-0 emits; gate max(0, cfg=100k) suppresses $30k.
        a, b = TestDefaultFloor()._boundary_pair()
        r = diff_reconciliation_formulas({"a": a, "b": b}, min_abs_usd=0.0)
        f = r["findings"][0]
        self.assertEqual(self._gate_outcome(f), "SUPPRESS_IMMATERIAL")
        self.assertNotEqual(self._gate_outcome(f, min_abs_usd=0.0), "SUPPRESS_IMMATERIAL")


class TestRankerReviewerSpec(unittest.TestCase):
    """#3: structural 45.1 kinds must rank kept (58455 fix; reviewer verify)."""

    def test_sign_flip_kept(self):
        from qleric import rank_findings_report
        f = _sign_pair()["findings"]
        rep = rank_findings_report(f + _surge_pair()["findings"] + _added_pair()["findings"])
        kept_kinds = {x["canonical_kind"] for x in rep["findings"]}
        self.assertIn("SIGN_FLIP", kept_kinds)
        self.assertIn("ADJUSTMENT_MAGNITUDE_SURGE", kept_kinds)
        self.assertIn("ADDED_ADJUSTMENT", kept_kinds)


if __name__ == "__main__":
    unittest.main()
