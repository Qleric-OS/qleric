"""Hermetic $0 tests for Leg 42.1: counterfactual simulation, sweeps, cliffs.

Covers simulate_program overrides/deltas (relative-fraction ruling:
deltas={"metric": -0.15} is -15%, not -$0.15), atomic NEEDS_REVIEW
perturbation refusal (currency/kind/unknown/derived/struck/overlap),
canonical leaves preserving currency/unit with stale provenance
dropped, item-amount canonicalization, sensitivity_sweep frontier /
min-headroom / first-trip / measured wall_ms+eval_count parity with
simulate_program, per-point ProgramCycleError capture, and
find_temporal_cliffs exact-day boundaries incl. snap-back
(valid_to+1), filed_as_of tracking, triplet probes, and boundaries
from temporal_rules.

Run: python3 -m unittest tests.test_leg42_sim -v
"""
from __future__ import annotations

import copy
import unittest

from qleric import find_temporal_cliffs, sensitivity_sweep, simulate_program
from qleric.solve import (
    SolveError,
    _apply_override,
    _apply_perturbations,
    _canonical_leaf,
    _eval_signature,
    _typed_of_scalar,
)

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


CAP_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"greater_of": [
                  {"const": "$5M"},
                  {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])
FACTS = {"metric": _g("$100,000,000", verbatim="Metric $100,000,000")}
ITEMS = [{"item_id": "i1", "amount": "$6M"}, {"item_id": "i2", "amount": "$3M"}]

AGG5_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$5M"}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])

SNAP_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2025-03-01",
                       "valid_from": "2025-01-01", "valid_to": "2025-06-30",
                       "filed_as_of": "2025-04-15"}],
    exceptions=[{"exception_id": "Ebase", "effect": "ALLOW", "conditions": ["C1"]},
                {"exception_id": "Ewaiver", "effect": "DENY", "conditions": ["C1"],
                 "temporal_window_id": "W1"}])

CYC_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "post_cap",
              "aggregate_cap": {"op": "mul", "args": [
                  {"const": "10%"}, {"field": "metric"}]}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])
CYC_FACTS = {"metric": {"value": "$100M", "grounded": True, "depends_on": ["items"]},
             "x": _g(1)}


class TestSimulateCore(unittest.TestCase):
    def test_baseline_compliant(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS)
        self.assertEqual(r["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(r["outcome"], "ALLOW")
        self.assertEqual(r["headrooms"]["B1"]["value"], 1000000.0)
        self.assertEqual(r["min_headroom"]["value"], 1000000.0)
        self.assertEqual(r["perturbation_errors"], [])
        self.assertEqual(r["cost_usd"], 0.0)
        self.assertIsNotNone(r["trace"])

    def test_bare_numeric_override_inherits_currency(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"metric": 80000000})
        self.assertEqual(r["applied"]["fields"]["metric"],
                         {"value": 80000000.0, "kind": "money",
                          "currency": "USD", "unit": "USD"})
        # cap = max($5M, 10% of $80M) = $8M; total $9M -> breached
        self.assertEqual(r["headrooms"]["B1"]["cap_value"], 8000000.0)
        self.assertEqual(r["verdict"], "BREACHED")

    def test_override_drops_stale_provenance(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"metric": "$80M"})
        snap = r["trace"]["inputs"]["fields"]["metric"]
        self.assertEqual(snap["source"], "counterfactual")
        self.assertTrue(snap["grounded"])
        for k in ("verbatim", "doc_id", "page_number", "unit_id"):
            self.assertNotIn(k, snap)

    def test_caller_facts_never_mutated(self):
        facts = copy.deepcopy(FACTS)
        items = copy.deepcopy(ITEMS)
        simulate_program(CAP_PROG, facts, items=items,
                         overrides={"metric": "$1M"}, deltas={})
        sensitivity_sweep(CAP_PROG, facts, items=items, grid={"metric": ["$1M"]})
        self.assertEqual(facts, FACTS)
        self.assertEqual(items, ITEMS)

    def test_compare_baseline(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"metric": "$50M"}, compare_baseline=True)
        self.assertEqual(r["verdict"], "BREACHED")
        self.assertEqual(r["baseline"]["verdict"], "COMPLIANT_CERTIFIED")
        self.assertTrue(r["delta_vs_baseline"]["verdict_changed"])
        self.assertTrue(r["delta_vs_baseline"]["outcome_changed"])


class TestDeltas(unittest.TestCase):
    def test_bare_delta_is_relative_fraction(self):
        # Edge-spec ruling: -0.15 is -15% (cap $8.5M), NOT -$0.15.
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS, deltas={"metric": -0.15})
        self.assertEqual(r["applied"]["fields"]["metric"]["value"], 85000000.0)
        self.assertEqual(r["headrooms"]["B1"]["cap_value"], 8500000.0)
        self.assertEqual(r["verdict"], "BREACHED")
        self.assertEqual(r["first_trip"]["kind"], "basket")

    def test_pct_string_and_pct_key_are_relative_percent(self):
        a = simulate_program(CAP_PROG, FACTS, items=ITEMS, deltas={"metric": "-15%"})
        b = simulate_program(CAP_PROG, FACTS, items=ITEMS, deltas={"metric": {"pct": -15}})
        self.assertEqual(a["applied"]["fields"]["metric"]["value"], 85000000.0)
        self.assertEqual(b["applied"]["fields"]["metric"]["value"], 85000000.0)

    def test_add_form_is_absolute(self):
        # NOTE: algebra's money parser drops a leading '-' (only "(...)"
        # negates), so negative absolute adds use a bare number or parens.
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             deltas={"metric": {"add": -15000000}})
        self.assertEqual(r["applied"]["fields"]["metric"]["value"], 85000000.0)
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             deltas={"metric": {"add": "$15M"}})
        self.assertEqual(r["applied"]["fields"]["metric"]["value"], 115000000.0)
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             deltas={"metric": {"add": "($15M)"}})
        self.assertEqual(r["applied"]["fields"]["metric"]["value"], 85000000.0)

    def test_pct_base_bare_is_points_pct_key_is_relative(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {
                "op": "ge", "args": [{"field": "rate"}, {"const": "10%"}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        facts = {"rate": _g("20%")}
        r = simulate_program(prog, facts, deltas={"rate": -0.5})
        self.assertEqual(r["applied"]["fields"]["rate"]["value"], 19.5)  # points
        self.assertEqual(r["outcome"], "ALLOW")
        r = simulate_program(prog, facts, deltas={"rate": {"pct": -75}})
        self.assertEqual(r["applied"]["fields"]["rate"]["value"], 5.0)  # relative
        self.assertEqual(r["outcome"], "DENY")
        r = simulate_program(prog, facts, overrides={"rate": "5%"})
        self.assertEqual(r["outcome"], "DENY")

    def test_date_delta_is_days(self):
        recs, audit = _apply_perturbations({"d": _g("2025-01-01")}, deltas={"d": 30})
        self.assertEqual(audit["errors"], [])
        self.assertEqual(recs["d"]["value"], "2025-01-31")

    def test_typed_parsing_parity(self):
        # algebra._typed_value parity: pct / dur / scaled money strings
        self.assertEqual(_typed_of_scalar("10%")["kind"], "pct")
        self.assertEqual(_typed_of_scalar("90 days")["kind"], "dur")
        self.assertEqual(_typed_of_scalar("90 days")["value"], 90.0)
        m = _typed_of_scalar("$5 million")
        self.assertEqual((m["kind"], m["value"], m["currency"]), ("money", 5000000.0, "USD"))
        self.assertEqual(_typed_of_scalar("42 units")["unit"], "unit")


class TestPerturbationRefusal(unittest.TestCase):
    def _assert_refused(self, r, code):
        self.assertEqual(r["verdict"], "NEEDS_REVIEW")
        self.assertIsNone(r["trace"])
        codes = [e["code"] for e in r["perturbation_errors"]]
        self.assertIn(code, codes)

    def test_eur_on_usd(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"metric": "€90M"})
        self._assert_refused(r, "CURRENCY_MISMATCH")

    def test_unknown_field(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"nope": "$1M"})
        self._assert_refused(r, "UNKNOWN_FIELD")

    def test_overlap(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             overrides={"metric": "$1M"}, deltas={"metric": -0.1})
        self._assert_refused(r, "OVERLAP")

    def test_derived_and_struck_fields(self):
        facts = {"metric": _g("$100M", derived=True,
                              derivation={"kind": "money", "currency": "USD"})}
        r = simulate_program(CAP_PROG, facts, items=ITEMS, overrides={"metric": "$1M"})
        self._assert_refused(r, "DERIVED_FIELD")
        facts = {"metric": _g("$100M", struck=True)}
        r = simulate_program(CAP_PROG, facts, items=ITEMS, overrides={"metric": "$1M"})
        self._assert_refused(r, "STRUCK_FIELD")

    def test_delta_on_bool_refused_atomically(self):
        facts = {"metric": _g("$100M"), "flag": _g(True)}
        r = simulate_program(CAP_PROG, facts, items=ITEMS,
                             overrides={"metric": "$90M"}, deltas={"flag": 0.1})
        self._assert_refused(r, "DELTA_KIND")
        # atomic: even the valid override is not applied anywhere
        self.assertEqual(r["applied"]["fields"], {})

    def test_bare_number_on_unknown_currency_base(self):
        base_t = {"kind": "money", "value": 100.0, "currency": "UNKNOWN", "unit": "UNKNOWN"}
        with self.assertRaises(SolveError):
            _apply_override("m", 50, None, base_t)

    def test_non_finite_delta_refused(self):
        r = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                             deltas={"metric": float("inf")})
        self.assertEqual(r["verdict"], "NEEDS_REVIEW")
        self.assertIn("NON_FINITE", [e["code"] for e in r["perturbation_errors"]])

    def test_structural_misuse_raises(self):
        with self.assertRaises(SolveError):
            simulate_program(CAP_PROG, FACTS, items=ITEMS, overrides=["metric"])


class TestItems(unittest.TestCase):
    def test_bare_numeric_item_override_inherits_money(self):
        r = simulate_program(AGG5_PROG, {}, items=[{"item_id": "i1", "amount": "$10M"}],
                             item_overrides={"i1": 1000000})
        self.assertEqual(r["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(r["outcome"], "ALLOW")
        self.assertEqual(r["applied"]["items"]["i1"]["kind"], "money")
        self.assertEqual(r["applied"]["items"]["i1"]["currency"], "USD")
        self.assertEqual(r["headrooms"]["B1"]["value"], 4000000.0)

    def test_item_eur_override_refused(self):
        r = simulate_program(AGG5_PROG, {}, items=[{"item_id": "i1", "amount": "$10M"}],
                             item_overrides={"i1": "€1M"})
        self.assertEqual(r["verdict"], "NEEDS_REVIEW")
        self.assertIsNone(r["trace"])
        self.assertIn("CURRENCY_MISMATCH",
                      [e["code"] for e in r["perturbation_errors"]])

    def test_item_delta_relative(self):
        r = simulate_program(AGG5_PROG, {}, items=[{"item_id": "i1", "amount": "$4M"}],
                             item_deltas={"i1": -0.5})
        self.assertEqual(r["applied"]["items"]["i1"]["value"], 2000000.0)
        self.assertEqual(r["verdict"], "COMPLIANT_CERTIFIED")


class TestSweep(unittest.TestCase):
    def test_frontier_and_min_headroom(self):
        sw = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                               grid={"metric": ["$50M", "$90M", "$110M"]})
        self.assertEqual([p["verdict"] for p in sw["points"]],
                         ["BREACHED", "COMPLIANT_CERTIFIED", "COMPLIANT_CERTIFIED"])
        self.assertEqual(len(sw["frontier"]), 1)
        self.assertEqual(sw["frontier"][0]["index"], 1)
        self.assertEqual(sw["min_headroom"]["value"], -4000000.0)
        self.assertEqual(sw["min_headroom"]["point_index"], 0)
        self.assertEqual(sw["first_trip_point"]["index"], 0)
        self.assertEqual(sw["first_trip_point"]["first_trip"]["kind"], "basket")
        self.assertEqual(sw["eval_count"], 3)
        self.assertGreater(sw["wall_ms"], 0.0)
        self.assertGreater(sw["ms_per_point"], 0.0)
        self.assertNotIn("ERROR", sw["by_verdict"])

    def test_ill_typed_point_is_needs_review_not_error(self):
        sw = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                               grid={"metric": ["$90M", "€90M"]})
        self.assertEqual([p["verdict"] for p in sw["points"]],
                         ["COMPLIANT_CERTIFIED", "NEEDS_REVIEW"])
        self.assertEqual(sw["points"][1]["perturbation_errors"][0]["code"],
                         "CURRENCY_MISMATCH")
        self.assertEqual(sw["by_verdict"], {"COMPLIANT_CERTIFIED": 1, "NEEDS_REVIEW": 1})

    def test_items_numeric_range_frontier(self):
        sw = sensitivity_sweep(AGG5_PROG, {}, items=[{"item_id": "i1", "amount": "$10M"}],
                               grid={"items.i1": {"min": 1000000, "max": 9000000, "num": 5}})
        self.assertEqual([p["verdict"] for p in sw["points"]],
                         ["COMPLIANT_CERTIFIED"] * 3 + ["BREACHED"] * 2)
        self.assertEqual(len(sw["frontier"]), 1)
        self.assertEqual(sw["frontier"][0]["index"], 3)

    def test_delta_grid(self):
        sw = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                               grid={"metric": {"deltas": [0.0, -0.15, -0.5]}})
        self.assertEqual(sw["modes"], {"metric": "delta"})
        self.assertEqual([p["verdict"] for p in sw["points"]],
                         ["COMPLIANT_CERTIFIED", "BREACHED", "BREACHED"])

    def test_cycle_points_needs_review_and_sweep_continues(self):
        sw = sensitivity_sweep(CYC_PROG, CYC_FACTS,
                               items=[{"item_id": "i1", "amount": "$1M"}],
                               grid={"x": [1, 2, 3]})
        self.assertEqual([p["verdict"] for p in sw["points"]], ["NEEDS_REVIEW"] * 3)
        self.assertEqual({p["first_trip"]["code"] for p in sw["points"]}, {"PROGRAM_CYCLE"})
        self.assertEqual(sw["eval_count"], 3)

    def test_parity_with_simulate_per_point(self):
        grid = {"metric": ["$50M", "$90M", "€90M", "$120M"]}
        sw = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS, grid=grid)
        for p in sw["points"]:
            sim = simulate_program(CAP_PROG, FACTS, items=ITEMS,
                                   overrides={"metric": p["params"]["metric"]})
            self.assertEqual(p["verdict"], sim["verdict"], p["params"])
            self.assertEqual(p["outcome"], sim["outcome"], p["params"])

    def test_lazy_hash_and_summary_parity(self):
        # default: no SHA ceremony, trace_sha256 None
        sw = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                               grid={"metric": ["$50M", "$90M"]})
        self.assertEqual([p["trace_sha256"] for p in sw["points"]], [None, None])
        self.assertNotIn("trace", sw["points"][0])
        # include_traces: full traces with hashes; verdicts still parity
        sw2 = sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                                grid={"metric": ["$50M", "$90M"]}, include_traces=True)
        for p in sw2["points"]:
            self.assertIsNotNone(p["trace_sha256"])
            self.assertEqual(p["trace"]["trace_sha256"], p["trace_sha256"])
            self.assertEqual(p["trace"]["verdict"], p["verdict"])
            self.assertEqual(p["trace"]["baskets"][0]["headroom"],
                             p["headrooms"]["B1"]["value"])

    def test_summary_evaluator_matches_full(self):
        from qleric.certify.logic import compile_rule_program, evaluate_program
        prog = compile_rule_program(CAP_PROG)
        full = evaluate_program(prog, FACTS, items=ITEMS)
        summ = evaluate_program(prog, FACTS, items=ITEMS, summary_only=True)
        for key in ("verdict", "outcome", "winning_node_id", "winning_basket_id",
                    "breached_any", "baskets", "branches", "conditions", "errors"):
            self.assertEqual(summ.payload[key], full.payload[key], key)
        self.assertEqual(summ.payload["leaves"], [])

    def test_grid_cap_enforced_before_eval(self):
        with self.assertRaises(SolveError):
            sensitivity_sweep(CAP_PROG, FACTS, items=ITEMS,
                              grid={"metric": list(range(20000))}, max_points=100)

    def test_two_axis_cartesian_count(self):
        facts = {**FACTS, "x": _g(1)}
        sw = sensitivity_sweep(CAP_PROG, facts, items=ITEMS,
                               grid={"metric": ["$90M", "$110M"], "x": [1, 2]})
        self.assertEqual(sw["point_count"], 4)
        self.assertEqual(sw["eval_count"], 4)
        self.assertEqual(set(sw["axes"]), {"metric", "x"})


class TestCliffs(unittest.TestCase):
    def test_snapback_and_filed_cliffs_exact_days(self):
        cl = find_temporal_cliffs(SNAP_PROG, {})
        by_date = {p["date"]: p for p in cl["points"]}
        # triplet probes around every endpoint
        for d in ("2024-12-31", "2025-01-01", "2025-01-02",
                  "2025-04-14", "2025-04-15", "2025-04-16",
                  "2025-06-29", "2025-06-30", "2025-07-01"):
            self.assertIn(d, by_date)
        cliff_dates = {c["date"] for c in cl["cliffs"]}
        self.assertIn("2025-04-15", cliff_dates)   # filed_as_of tracking
        self.assertIn("2025-07-01", cliff_dates)   # valid_to + 1 snap-back
        c15 = next(c for c in cl["cliffs"] if c["date"] == "2025-04-15")
        fields = {ch["field"]: ch for ch in c15["changes"]}
        self.assertEqual((fields["outcome"]["from"], fields["outcome"]["to"]),
                         ("ALLOW", "DENY"))
        c01 = next(c for c in cl["cliffs"] if c["date"] == "2025-07-01")
        fields = {ch["field"]: ch for ch in c01["changes"]}
        self.assertEqual((fields["outcome"]["from"], fields["outcome"]["to"]),
                         ("DENY", "ALLOW"))
        self.assertEqual(by_date["2025-06-30"]["outcome"], "DENY")
        self.assertEqual(by_date["2025-07-01"]["outcome"], "ALLOW")
        self.assertEqual(by_date["2025-04-14"]["outcome"], "ALLOW")
        self.assertEqual(by_date["2025-04-15"]["outcome"], "DENY")

    def test_boundaries_extracted(self):
        cl = find_temporal_cliffs(SNAP_PROG, {})
        kinds = {(b["date"], b["kind"]) for b in cl["boundaries"]}
        self.assertIn(("2025-01-01", "valid_from"), kinds)
        self.assertIn(("2025-06-30", "valid_to"), kinds)
        self.assertIn(("2025-07-01", "valid_to_plus_1"), kinds)
        self.assertIn(("2025-04-15", "filed_as_of"), kinds)

    def test_temporal_rules_boundaries(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            exceptions=[{"exception_id": "Ebase", "effect": "ALLOW", "conditions": ["C1"]},
                        {"exception_id": "Ewaiver", "effect": "DENY", "conditions": ["C1"]}])
        rules = [{"node_id": "Ewaiver", "candidate_id": "WX",
                  "valid_from": "2025-01-01", "valid_to": "2025-06-30",
                  "filed_at": "2025-01-01", "as_of": "2025-03-01"}]
        cl = find_temporal_cliffs(prog, {}, temporal_rules=rules)
        dates = {c["date"] for c in cl["cliffs"]}
        self.assertEqual(dates, {"2025-01-01", "2025-07-01"})

    def test_cycle_regime_needs_review_points_continue(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2025-03-01",
                               "valid_from": "2025-01-01", "valid_to": "2025-06-30",
                               "filed_as_of": "2025-01-01"}],
            baskets=[{"basket_id": "B1", "cycle_mode": "post_cap",
                      "aggregate_cap": {"op": "mul", "args": [
                          {"const": "10%"}, {"field": "metric"}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                         "basket_id": "B1", "temporal_window_id": "W1"}])
        cl = find_temporal_cliffs(prog, CYC_FACTS,
                                  items=[{"item_id": "i1", "amount": "$1M"}])
        self.assertGreater(cl["point_count"], 1)
        self.assertTrue(all(p["verdict"] == "NEEDS_REVIEW" for p in cl["points"]))

    def test_date_range_clips_probes(self):
        cl = find_temporal_cliffs(SNAP_PROG, {}, date_range=("2025-06-01", "2025-08-01"))
        dates = [p["date"] for p in cl["points"]]
        self.assertTrue(all("2025-06-01" <= d <= "2025-08-01" for d in dates))
        self.assertIn("2025-07-01", {c["date"] for c in cl["cliffs"]})


class TestHelpers(unittest.TestCase):
    def test_canonical_leaf(self):
        rec = _canonical_leaf({"kind": "money", "currency": "USD", "unit": "USD"}, 42)
        self.assertEqual(rec["value"], 42.0)
        self.assertEqual(rec["source"], "counterfactual")
        self.assertEqual(rec["derivation"]["kind"], "money")
        self.assertEqual(rec["derivation"]["currency"], "USD")

    def test_eval_signature_distinguishes_temporal_meta(self):
        a = simulate_program(SNAP_PROG, {}, valid_as_of="2025-06-30",
                             filed_as_of="2025-06-30")
        b = simulate_program(SNAP_PROG, {}, valid_as_of="2025-07-01",
                             filed_as_of="2025-07-01")
        self.assertNotEqual(_eval_signature(a), _eval_signature(b))
        self.assertNotEqual(_eval_signature(a["trace"]), _eval_signature(b["trace"]))


if __name__ == "__main__":
    unittest.main()
