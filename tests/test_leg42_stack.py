"""Hermetic $0 tests for Leg 42.3: basket stacking & loophole capacity.

Covers qleric.solve.solve_max_capacity / find_stacking_paths:
single+stacked caps, chunked witnesses, winner-takes-all strong
verification, shared-basket dedup, contradictory/uncertified guards,
mixed currencies, uncapped paths, fail-closed caps/holes, and
temporal window leakage alerts.
"""
from __future__ import annotations

import unittest

from qleric.certify.logic import evaluate_program
from qleric.solve import find_stacking_paths, solve_max_capacity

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


def _allow_exc(eid, basket_id, conditions=("C1",), **kw):
    exc = {"exception_id": eid, "effect": "ALLOW", "conditions": list(conditions)}
    if basket_id is not None:
        exc["basket_id"] = basket_id
    exc.update(kw)
    return exc


def _basket(bid, per=None, agg=None, mode="pre_cap", **kw):
    b = {"basket_id": bid, "cycle_mode": mode}
    if per is not None:
        b["per_item_cap"] = per
    if agg is not None:
        b["aggregate_cap"] = agg
    b.update(kw)
    return b


COND_TRUE = [{"condition_id": "C1", "expr": {"const": True}}]

CAP_PROG = _prog(
    conditions=COND_TRUE,
    baskets=[_basket("B1", agg={"greater_of": [
        {"const": "$5M"},
        {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]})],
    exceptions=[_allow_exc("E1", "B1")])
CAP_FACTS = {"metric": _g("$100,000,000", verbatim="Metric $100,000,000")}

STACK_PROG = _prog(
    conditions=COND_TRUE,
    baskets=[_basket("B1", agg={"const": "$6M"}),
             _basket("B2", agg={"const": "$7M"})],
    exceptions=[_allow_exc("E1", "B1"), _allow_exc("E2", "B2")])

TEMPORAL_PROG = _prog(
    conditions=COND_TRUE,
    temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2026-03-01",
                       "valid_from": "2026-01-01", "valid_to": "2026-06-30",
                       "filed_as_of": "2026-01-01"}],
    baskets=[_basket("Bbase", agg={"const": "$5M"}),
             _basket("Btemp", agg={"const": "$9M"})],
    exceptions=[_allow_exc("Ebase", "Bbase"),
                _allow_exc("Etemp", "Btemp", temporal_window_id="W1")])


def _amount_num(s):
    return float(str(s).split()[-1].replace(",", ""))


class TestSingleBasket(unittest.TestCase):
    def test_aggregate_greater_of(self):
        res = solve_max_capacity(CAP_PROG, CAP_FACTS)
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["max_capacity"], 10000000.0)
        self.assertEqual(res["capacity"], 10000000.0)
        self.assertEqual(res["per_item_max"], 10000000.0)
        self.assertEqual(res["baskets"], ["B1"])
        wit = res["witness_items"]
        self.assertEqual(len(wit), 1)
        self.assertEqual(wit[0]["basket_id"], "B1")
        # Independent strong re-verification by the caller.
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=wit)
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))
        self.assertEqual(tr.payload["baskets"][0]["status"], "ok")
        self.assertFalse(tr.payload["baskets"][0]["breached"])

    def test_find_paths_singleton(self):
        paths = find_stacking_paths(CAP_PROG, CAP_FACTS)
        self.assertEqual([p["basket_ids"] for p in paths], [["B1"]])
        self.assertTrue(paths[0]["verified"])
        self.assertEqual(paths[0]["witness_mode"], "single_call_strong")

    def test_bare_fact_values(self):
        res = solve_max_capacity(CAP_PROG, {"metric": "$100,000,000"})
        self.assertEqual(res["max_capacity"], 10000000.0)

    def test_per_item_chunking_to_aggregate(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", per={"const": "$5M"}, agg={"const": "$12M"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["per_item_max"], 5000000.0)
        self.assertEqual(res["max_capacity"], 12000000.0)
        amounts = sorted(_amount_num(i["amount"]) for i in res["witness_items"])
        self.assertEqual(amounts, [2000000.0, 5000000.0, 5000000.0])
        self.assertTrue(all(i["basket_id"] == "B1" for i in res["witness_items"]))
        tr = evaluate_program(prog, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))


class TestStacking(unittest.TestCase):
    def test_two_basket_stack(self):
        res = solve_max_capacity(STACK_PROG, {})
        self.assertEqual(res["max_capacity"], 13000000.0)
        self.assertEqual(res["baskets"], ["B1", "B2"])
        self.assertEqual(res["anchor_threshold"], None)
        codes = [a["code"] for a in res["loophole_alerts"]]
        self.assertIn("STACKING_EXCEEDS_ANCHOR", codes)
        alert = res["loophole_alerts"][0]
        self.assertEqual(alert["anchor_threshold"], 7000000.0)
        self.assertEqual(alert["excess"], 6000000.0)
        # Strong property: non-winning basket B1 also ok in the same trace.
        tr = evaluate_program(STACK_PROG, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))
        by_id = {b["basket_id"]: b for b in tr.payload["baskets"]}
        self.assertEqual(by_id["B1"]["status"], "ok")
        self.assertEqual(by_id["B2"]["status"], "ok")
        self.assertFalse(by_id["B1"]["breached"])
        # Per-basket heads at the witness max.
        self.assertEqual(res["headrooms"], {"B1": 0.0, "B2": 0.0})
        self.assertEqual(res["components"][0]["witness_total"], 6000000.0)

    def test_explicit_anchor(self):
        res = solve_max_capacity(STACK_PROG, {}, anchor_threshold="$10M")
        self.assertEqual(res["anchor_threshold"], 10000000.0)
        self.assertTrue(any(a["code"] == "STACKING_EXCEEDS_ANCHOR"
                            and a.get("excess") == 3000000.0
                            for a in res["loophole_alerts"]))

    def test_paths_include_singles_and_stack(self):
        paths = find_stacking_paths(STACK_PROG, {})
        sets = {tuple(p["basket_ids"]) for p in paths}
        self.assertEqual(sets, {("B1",), ("B2",), ("B1", "B2")})
        self.assertEqual(paths[0]["basket_ids"], ["B1", "B2"])  # ordered by capacity
        maximal = find_stacking_paths(STACK_PROG, {}, only_maximal=True)
        self.assertEqual([p["basket_ids"] for p in maximal], [["B1", "B2"]])

    def test_shared_basket_counted_once(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("Bshared", agg={"const": "$5M"})],
                     exceptions=[_allow_exc("E1", "Bshared"),
                                 _allow_exc("E2", "Bshared")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["max_capacity"], 5000000.0)
        self.assertEqual(res["baskets"], ["Bshared"])
        self.assertEqual(sorted(res["path"]["exception_ids"]), ["E1", "E2"])

    def test_mixed_currencies_never_summed(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("Busd", agg={"const": "$5M"}),
                              _basket("Beur", agg={"const": "€6M"})],
                     exceptions=[_allow_exc("E1", "Busd"), _allow_exc("E2", "Beur")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["max_capacity"], 6000000.0)
        self.assertEqual(res["currency"], "EUR")
        for p in res["paths"]:
            self.assertEqual(len(p["basket_ids"]), 1)

    def test_contradictory_guards_never_stack(self):
        prog = _prog(
            conditions=[{"condition_id": "Cpos", "expr": {"field": "flag"}},
                        {"condition_id": "Cneg",
                         "expr": {"op": "not", "args": [{"field": "flag"}]}}],
            baskets=[_basket("B1", agg={"const": "$5M"}),
                     _basket("B2", agg={"const": "$7M"})],
            exceptions=[_allow_exc("E1", "B1", conditions=("Cpos",)),
                        _allow_exc("E2", "B2", conditions=("Cneg",))])
        res = solve_max_capacity(prog, {"flag": _g(True)})
        self.assertEqual(res["baskets"], ["B1"])
        excl = {e["exception_id"]: e for e in res["excluded"]}
        self.assertIn("E2", excl)
        self.assertEqual(excl["E2"]["status"], "INACTIVE")

    def test_uncertified_guard_distinct_from_false(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"field": "missing_flag"}}],
            baskets=[_basket("B1", agg={"const": "$5M"})],
            exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["status"], "NEEDS_REVIEW")
        self.assertIsNone(res["max_capacity"])
        self.assertEqual(res["excluded"][0]["status"], "NEEDS_REVIEW")
        self.assertIn("guard_uncertified", res["excluded"][0]["reason"])

    def test_nested_deny_child_kills_parent_allow(self):
        prog = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("Bp", agg={"const": "$5M"})],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                         "basket_id": "Bp",
                         "exceptions": [{"exception_id": "E1a", "effect": "DENY",
                                         "conditions": ["C1"]}]}])
        res = solve_max_capacity(prog, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["max_capacity"], 0.0)
        reasons = {e["reason"] for e in res["excluded"]}
        self.assertTrue(any("descendant_overrides" in r for r in reasons))

    def test_nested_child_stack_exceeds_ancestor_alert(self):
        prog = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("Bp", agg={"const": "$5M"}),
                     _basket("Bc", agg={"const": "$8M"})],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                         "basket_id": "Bp",
                         "exceptions": [_allow_exc("E1a", "Bc")]}])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["max_capacity"], 13000000.0)
        self.assertTrue(any(a.get("anchor_basket_id") == "Bp"
                            for a in res["loophole_alerts"]))


class TestUncappedAndFailClosed(unittest.TestCase):
    def test_per_item_only_aggregate_unbounded(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", per={"const": "$5M"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["per_item_max"], 5000000.0)
        self.assertIsNone(res["max_capacity"])
        self.assertEqual(res["capacity"], "UNBOUNDED")
        self.assertTrue(res["unbounded"])
        comp = res["components"][0]
        self.assertTrue(comp["unbounded"])
        self.assertEqual(comp["capacity_status"], "UNBOUNDED")
        self.assertEqual(len(res["witness_items"]), 1)
        tr = evaluate_program(prog, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))

    def test_basketless_allow_unbounded_no_finite_witness(self):
        prog = _prog(conditions=COND_TRUE,
                     exceptions=[_allow_exc("E1", None)])
        res = solve_max_capacity(prog, {})
        self.assertTrue(res["ok"])
        self.assertEqual(res["capacity"], "UNBOUNDED")
        self.assertTrue(res["unbounded"])
        self.assertEqual(res["witness_items"], [])
        self.assertEqual(res["path"]["witness_mode"], "uncapped_no_items")
        tr = evaluate_program(prog, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))

    def test_unresolved_cap_needs_review_not_zero(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", agg={"field": "missing_metric"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["status"], "NEEDS_REVIEW")
        self.assertIsNone(res["max_capacity"])
        self.assertEqual(res["capacity_status"], "NEEDS_REVIEW")
        self.assertTrue(any(e["reason"] == "aggregate_cap_unresolved"
                            for e in res["excluded"]))

    def test_blocking_hole_at_capacity_fails_closed(self):
        res = solve_max_capacity(CAP_PROG, CAP_FACTS,
                                 holes=[{"id": "h1", "kind": "BLOCKING_HOLE"}])
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "NEEDS_REVIEW")
        self.assertEqual(res["paths"], [])

    def test_no_allow_path_is_genuine_zero(self):
        prog = _prog(conditions=[{"condition_id": "C1", "expr": {"const": False}}],
                     baskets=[_basket("B1", agg={"const": "$5M"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "NO_ALLOW_PATH")
        self.assertEqual(res["max_capacity"], 0.0)

    def test_bare_no_exception_program_no_path(self):
        res = solve_max_capacity(_prog(), {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "NO_ALLOW_PATH")
        self.assertEqual(res["max_capacity"], 0.0)
        self.assertEqual(res["paths"], [])
        self.assertEqual(res["witness_items"], [])
        self.assertEqual(res["baskets"], [])

    def test_base_rule_allow_unbounded(self):
        prog = _prog(base_rule="ALLOW")
        res = solve_max_capacity(prog, {})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["capacity"], "UNBOUNDED")
        self.assertTrue(res["unbounded"])
        self.assertIsNone(res["max_capacity"])
        self.assertEqual(res["witness_items"], [])
        self.assertEqual(res["path"]["witness_mode"], "uncapped_no_items")
        tr = evaluate_program(prog, {}, items=[{"item_id": "i1",
                                                 "amount": "$999,999,999"}])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))

    def test_base_rule_allow_overridden_by_active_deny(self):
        prog = _prog(base_rule="ALLOW", conditions=COND_TRUE,
                     exceptions=[{"exception_id": "E1", "effect": "DENY",
                                  "conditions": ["C1"]}])
        res = solve_max_capacity(prog, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "NO_ALLOW_PATH")
        self.assertEqual(res["max_capacity"], 0.0)
        self.assertEqual(res["paths"], [])

    def test_base_rule_allow_inactive_deny_still_unbounded(self):
        prog = _prog(base_rule="ALLOW",
                     conditions=[{"condition_id": "C1", "expr": {"const": False}}],
                     exceptions=[{"exception_id": "E1", "effect": "DENY",
                                  "conditions": ["C1"]}])
        res = solve_max_capacity(prog, {})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["capacity"], "UNBOUNDED")
        self.assertTrue(res["unbounded"])

    def test_base_rule_allow_with_winning_basket_is_finite(self):
        prog = _prog(base_rule="ALLOW", conditions=COND_TRUE,
                     baskets=[_basket("B1", agg={"const": "$5M"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["capacity"], 5000000.0)
        self.assertFalse(res["unbounded"])
        self.assertEqual(res["baskets"], ["B1"])

    def test_unrelated_error_rejects_stack_deliberately(self):
        # Strong verification requires an empty trace error list: an
        # unrelated uncertified guard elsewhere in the program rejects
        # an otherwise-valid basket stack (conservative, deliberate).
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}},
                        {"condition_id": "Cbad", "expr": {"field": "missing_flag"}}],
            baskets=[_basket("B1", agg={"const": "$5M"})],
            exceptions=[_allow_exc("E1", "B1"),
                        _allow_exc("Ebad", None, conditions=("Cbad",))])
        res = solve_max_capacity(prog, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "NEEDS_REVIEW")
        self.assertEqual(res["paths"], [])
        self.assertTrue(res["rejected"])

    def test_later_deny_winner_zeroes_stack(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", agg={"const": "$5M"})],
                     exceptions=[_allow_exc("E1", "B1"),
                                 {"exception_id": "E2", "effect": "DENY",
                                  "conditions": ["C1"]}])
        res = solve_max_capacity(prog, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["paths"], [])


class TestTemporal(unittest.TestCase):
    def test_in_window_stack_and_snapback(self):
        inside = solve_max_capacity(TEMPORAL_PROG, {}, valid_as_of="2026-06-30")
        self.assertEqual(inside["max_capacity"], 14000000.0)
        self.assertEqual(sorted(inside["baskets"]), ["Bbase", "Btemp"])
        after = solve_max_capacity(TEMPORAL_PROG, {}, valid_as_of="2026-07-01")
        self.assertEqual(after["max_capacity"], 5000000.0)
        self.assertEqual(after["baskets"], ["Bbase"])
        # Witness re-verified per regime date, never reused across dates.
        tr = evaluate_program(TEMPORAL_PROG, {}, items=after["witness_items"],
                              valid_as_of="2026-07-01")
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))
        tr_bad = evaluate_program(TEMPORAL_PROG, {}, items=inside["witness_items"],
                                  valid_as_of="2026-07-01")
        # Btemp branch is inactive post-window; its basket is superseded.
        self.assertNotEqual(tr_bad.payload["winning_basket_id"], "Btemp")

    def test_temporal_arbitrage_alert_across_regimes(self):
        res = solve_max_capacity(TEMPORAL_PROG, {})
        self.assertEqual(res["max_capacity"], 14000000.0)
        self.assertIn(res["valid_as_of"],
                      {r["valid_as_of"] for r in res["regimes"]})
        # Default regime is the highest-capacity regime date, echoed back.
        self.assertEqual(res["valid_as_of"], "2026-01-01")
        alerts = [a for a in res["temporal_alerts"] if a["code"] == "TEMPORAL_ARBITRAGE"]
        self.assertEqual(len(alerts), 1)
        a = alerts[0]
        self.assertEqual(a["window_id"], "W1")
        self.assertEqual(a["date_in_window"], "2026-06-30")
        self.assertEqual(a["post_snapback_date"], "2026-07-01")
        self.assertEqual(a["capacity_in_window"], 14000000.0)
        self.assertEqual(a["capacity_post_snapback"], 5000000.0)
        self.assertEqual(a["delta"], 9000000.0)

    def test_explicit_dates_best_regime(self):
        paths = find_stacking_paths(
            TEMPORAL_PROG, {}, dates=["2026-07-01", "2026-03-01"])
        self.assertEqual(sorted(paths[0]["basket_ids"]), ["Bbase", "Btemp"])
        self.assertEqual(paths[0]["valid_as_of"], "2026-03-01")


class TestEdges(unittest.TestCase):
    def test_post_cap_cycle_fail_closed_not_crash(self):
        prog = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("B1", agg={"op": "mul", "args": [
                {"const": "10%"}, {"field": "metric"}]}, mode="post_cap")],
            exceptions=[_allow_exc("E1", "B1")])
        facts = {"metric": {"value": "$100M", "grounded": True,
                            "depends_on": ["items"]}}
        res = solve_max_capacity(prog, facts)
        self.assertEqual(res["status"], "NEEDS_REVIEW")
        self.assertEqual(res["paths"], [])
        text = " ".join(str(e.get("reason")) for e in res["excluded"])
        self.assertIn("ProgramCycleError", text)

    def test_zero_cap_zero_capacity_verified(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", agg={"const": "$0"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertTrue(res["ok"])
        self.assertEqual(res["max_capacity"], 0.0)
        self.assertEqual(len(res["witness_items"]), 1)
        tr = evaluate_program(prog, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))

    def test_number_kind_basket(self):
        prog = _prog(conditions=COND_TRUE,
                     baskets=[_basket("B1", per={"const": "42 units"})],
                     exceptions=[_allow_exc("E1", "B1")])
        res = solve_max_capacity(prog, {})
        self.assertEqual(res["per_item_max"], 42.0)
        self.assertEqual(res["capacity"], "UNBOUNDED")
        tr = evaluate_program(prog, {}, items=res["witness_items"])
        self.assertEqual((tr.outcome, tr.verdict), ("ALLOW", "COMPLIANT_CERTIFIED"))

    def test_compiled_program_and_fields_kwarg(self):
        from qleric.certify.logic import compile_rule_program

        compiled = compile_rule_program(CAP_PROG)
        res = solve_max_capacity(compiled, fields=CAP_FACTS)
        self.assertEqual(res["max_capacity"], 10000000.0)
        paths = find_stacking_paths(compiled, CAP_FACTS, as_of="2026-01-01")
        self.assertEqual(paths[0]["valid_as_of"], "2026-01-01")


if __name__ == "__main__":
    unittest.main()
