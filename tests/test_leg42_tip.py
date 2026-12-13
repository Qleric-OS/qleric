"""Hermetic $0 tests for Leg 42.2: exact tipping-point solver.

Covers the three-regime acceptance case (compliant / breached /
compliant with cliffs at both boundaries), a monotone greater-of cap
cliff at the exact crossing, an eq width-0 point spike, gt/ge
boundary inclusivity, a no-flip scan, a NEEDS_REVIEW error region
(reported unverified, never certified), and derived / struck /
unknown target abstention.

Run: python3 -m unittest tests.test_leg42_tip -v
"""
from __future__ import annotations

import unittest

from qleric.solve import solve_tipping_point

PRED = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}


def _g(value, **kw):
    rec = {"value": value, "grounded": True, "verbatim": str(value),
           "page_number": 1, "doc_id": "d1"}
    rec.update(kw)
    return rec


def _prog(**over):
    raw = {"program_id": "prog1", "predicate": dict(PRED), "base_rule": "DENY"}
    raw.update(over)
    return raw


THREE_REGIME_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"op": "if_else", "args": [
                  {"op": "and", "args": [
                      {"op": "gt", "args": [{"field": "x"}, {"const": 80}]},
                      {"op": "lt", "args": [{"field": "x"}, {"const": 90}]}]},
                  {"const": 5}, {"const": 20}]}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])
THREE_REGIME_ITEMS = [{"item_id": "i1", "amount": 10}]

CAP_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"greater_of": [
                  {"const": "$5M"},
                  {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])
CAP_ITEMS = [{"item_id": "i1", "amount": "$6M"}, {"item_id": "i2", "amount": "$3M"}]


def _cond_prog(op):
    return _prog(
        conditions=[{"condition_id": "C1", "expr": {
            "op": op, "args": [{"field": "x"}, {"const": 80}]}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])


class TestThreeRegimeAcceptance(unittest.TestCase):
    def test_exactly_two_cliffs_at_80_and_90(self):
        res = solve_tipping_point(THREE_REGIME_PROG, {"x": 75}, "x",
                                  lo=0, hi=200, items=THREE_REGIME_ITEMS)
        self.assertIsInstance(res, dict)
        self.assertIs(res["cliffs"], res["tipping_points"])
        self.assertTrue(res["ok"], res["errors"])
        cliffs = res["tipping_points"]
        self.assertEqual(len(cliffs), 2, cliffs)
        self.assertAlmostEqual(cliffs[0]["value"], 80.0, places=6)
        self.assertAlmostEqual(cliffs[1]["value"], 90.0, places=6)
        for c in cliffs:
            self.assertEqual(c["kind"], "step")
            self.assertTrue(c["verified"], c)
            self.assertTrue(c["certified"], c)
            self.assertGreater(c["epsilon"], 0)
            self.assertIn("bracket", c)
            self.assertIn("bracket_width", c)
            self.assertIn("sources", c)
        # compliant | breached | compliant, inclusivity at both ends.
        self.assertEqual(cliffs[0]["left"], {"outcome": "ALLOW", "verdict": "COMPLIANT_CERTIFIED"})
        self.assertEqual(cliffs[0]["at"], cliffs[0]["left"])       # gt: at == left
        self.assertEqual(cliffs[0]["right"]["verdict"], "BREACHED")
        self.assertEqual(cliffs[1]["left"]["verdict"], "BREACHED")
        self.assertEqual(cliffs[1]["at"], cliffs[1]["right"])     # lt: at == right
        self.assertEqual(cliffs[1]["right"], {"outcome": "ALLOW", "verdict": "COMPLIANT_CERTIFIED"})
        # Nearest cliff to the baseline (75) is flagged, others are not dropped.
        self.assertIs(res["nearest_to_baseline"], cliffs[0])
        self.assertTrue(cliffs[0]["nearest_to_baseline"])
        self.assertFalse(cliffs[1]["nearest_to_baseline"])
        self.assertEqual(res["baseline_value"], 75.0)
        self.assertEqual(res["baseline"], {"outcome": "ALLOW", "verdict": "COMPLIANT_CERTIFIED"})
        self.assertGreater(res["evaluations"], 0)
        self.assertIn("elapsed_ms", res)


class TestCapKinkAndCrossing(unittest.TestCase):
    def test_greater_of_crossing_at_90m_kink_not_a_cliff(self):
        res = solve_tipping_point(CAP_PROG, {"metric": _g("$100,000,000")}, "metric",
                                  lo=0, hi=200_000_000, items=CAP_ITEMS)
        self.assertTrue(res["ok"], res["errors"])
        cliffs = res["tipping_points"]
        self.assertEqual(len(cliffs), 1, cliffs)
        cliff = cliffs[0]
        self.assertAlmostEqual(cliff["value"], 90_000_000.0, delta=1.0)
        self.assertEqual(cliff["left"]["verdict"], "BREACHED")
        self.assertEqual(cliff["right"]["verdict"], "COMPLIANT_CERTIFIED")
        # amount == cap is within at the crossing itself.
        self.assertEqual(cliff["at"]["verdict"], "COMPLIANT_CERTIFIED")
        self.assertTrue(cliff["verified"], cliff)
        # The $5M / 10% kink at $50M is an analytic candidate, not a cliff.
        self.assertTrue(any(abs(v - 50_000_000.0) < 1.0
                            for v in res["analytic_candidates"]), res["analytic_candidates"])
        self.assertFalse(any(abs(c["value"] - 50_000_000.0) < 1.0 for c in cliffs))

    def test_no_flip_range_scans_clean(self):
        res = solve_tipping_point(CAP_PROG, {"metric": _g("$100,000,000")}, "metric",
                                  lo=95_000_000, hi=200_000_000, items=CAP_ITEMS)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["tipping_points"], [])
        self.assertEqual(res["nearest_to_baseline"], None)
        self.assertTrue(res["regimes"], "scanned evidence must be reported")
        self.assertGreater(res["scanned"]["probe_count"], 0)


class TestPointAndInclusivity(unittest.TestCase):
    def test_eq_spike_is_point_cliff(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {
                "op": "eq", "args": [{"field": "x"}, {"const": 90}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        res = solve_tipping_point(prog, {"x": 0}, "x", lo=0, hi=200)
        self.assertTrue(res["ok"], res["errors"])
        cliffs = res["tipping_points"]
        self.assertEqual(len(cliffs), 1, cliffs)
        cliff = cliffs[0]
        self.assertEqual(cliff["kind"], "point")
        self.assertAlmostEqual(cliff["value"], 90.0, places=6)
        self.assertEqual(cliff["left"]["outcome"], "DENY")
        self.assertEqual(cliff["right"]["outcome"], "DENY")
        self.assertEqual(cliff["at"]["outcome"], "ALLOW")
        self.assertTrue(cliff["verified"], cliff)

    def test_gt_at_equals_left_ge_at_equals_right(self):
        res_gt = solve_tipping_point(_cond_prog("gt"), {"x": 100}, "x", lo=0, hi=200)
        self.assertEqual(len(res_gt["tipping_points"]), 1, res_gt["tipping_points"])
        c = res_gt["tipping_points"][0]
        self.assertAlmostEqual(c["value"], 80.0, places=6)
        self.assertEqual(c["at"], c["left"])
        self.assertEqual(c["left"]["outcome"], "DENY")
        self.assertEqual(c["right"]["outcome"], "ALLOW")

        res_ge = solve_tipping_point(_cond_prog("ge"), {"x": 100}, "x", lo=0, hi=200)
        self.assertEqual(len(res_ge["tipping_points"]), 1, res_ge["tipping_points"])
        c = res_ge["tipping_points"][0]
        self.assertAlmostEqual(c["value"], 80.0, places=6)
        self.assertEqual(c["at"], c["right"])
        self.assertEqual(c["right"]["outcome"], "ALLOW")


class TestErrorRegionAndAbstention(unittest.TestCase):
    def test_needs_review_region_is_error_boundary_not_certified(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"op": "and", "args": [
                {"op": "gt", "args": [{"field": "x"}, {"const": 80}]},
                {"op": "if_else", "args": [
                    {"op": "gt", "args": [{"field": "x"}, {"const": 80}]},
                    {"field": "missing_flag"}, {"const": True}]}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        res = solve_tipping_point(prog, {"x": 50}, "x", lo=0, hi=200)
        cliffs = res["tipping_points"]
        self.assertEqual(len(cliffs), 1, cliffs)
        cliff = cliffs[0]
        self.assertAlmostEqual(cliff["value"], 80.0, places=6)
        self.assertEqual(cliff["right"]["verdict"], "NEEDS_REVIEW")
        self.assertEqual(cliff["category"], "error_boundary")
        self.assertFalse(cliff["verified"])
        self.assertFalse(cliff["certified"])
        self.assertEqual(res["error_boundaries"], cliffs)
        self.assertEqual(res["certified_tipping_points"], [])

    def test_derived_target_abstains(self):
        res = solve_tipping_point(
            _cond_prog("gt"), {"x": 100}, "y", lo=0, hi=200,
            derived_specs=[{"name": "y", "expr": {"field": "x"}}])
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "needs_review")
        self.assertEqual(res["verdict"], "NEEDS_REVIEW")
        self.assertEqual(res["tipping_points"], [])
        self.assertTrue(any("derived" in e for e in res["errors"]), res["errors"])

    def test_struck_target_abstains(self):
        res = solve_tipping_point(_cond_prog("gt"),
                                  {"x": _g(100, struck=True)}, "x", lo=0, hi=200)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "needs_review")
        self.assertEqual(res["tipping_points"], [])
        self.assertTrue(any("struck" in e for e in res["errors"]), res["errors"])

    def test_unknown_target_abstains(self):
        res = solve_tipping_point(_cond_prog("gt"), {"x": 100}, "nope", lo=0, hi=200)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "needs_review")
        self.assertEqual(res["tipping_points"], [])
        self.assertTrue(any("unknown" in e for e in res["errors"]), res["errors"])


if __name__ == "__main__":
    unittest.main()
