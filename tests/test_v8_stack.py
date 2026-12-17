"""v8 Slice 1: per-program derived fields + multi-instrument stack solver."""
from __future__ import annotations

import time
import unittest

from qleric.program import (
    DerivedFieldSpec,
    LogicError,
    compile_rule_program,
    evaluate_program,
)
from qleric.solve import solve_multi_instrument_stack
from qleric.state import IssuerState
from qleric.surface import stress_state


def _allow(bid, when=None):
    exc = {"exception_id": f"E_{bid}", "effect": "ALLOW",
           "conditions": ["C1"], "basket_id": bid}
    if when:
        exc["when_assumption"] = when
    return exc


def _prog(pid, baskets, *, derived=None, triggers=None, meta=None,
          assumptions=None, mode="pre_cap"):
    raw = {
        "program_id": pid,
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": baskets,
        "exceptions": [_allow(b["basket_id"], b.get("when_assumption")) for b in baskets],
    }
    if derived is not None:
        raw["derived_fields"] = derived
    if triggers is not None:
        raw["cross_triggers"] = triggers
    if meta is not None:
        raw["instrument_meta"] = meta
    if assumptions is not None:
        raw["assumptions"] = assumptions
    return raw


def _basket(bid, cap, *, mode="pre_cap", when=None):
    b = {"basket_id": bid, "cycle_mode": mode,
         "aggregate_cap": cap}
    if when:
        b["when_assumption"] = when
    return b


def _adj_expr(pct):
    return {"op": "add", "args": [
        {"field": "ebitda"},
        {"op": "mul", "args": [{"const": pct}, {"field": "synergy"}]}]}


def _conflict_progs():
    p1 = _prog("p1", [_basket("B_P1", {"op": "mul", "args": [
        {"const": 2.0}, {"field": "adj_metric"}]}, mode="post_cap")],
        derived=[{"name": "adj_metric", "expr": _adj_expr(0.25)}],
        meta={"priority": 1, "doc_id": "doc-p1", "label": "first lien"})
    p2 = _prog("p2", [_basket("B_P2", {"op": "mul", "args": [
        {"const": 2.0}, {"field": "adj_metric"}]}, mode="post_cap")],
        derived=[{"name": "adj_metric", "expr": _adj_expr(0.15)}],
        meta={"priority": 2, "doc_id": "doc-p2"})
    return {"p1": p1, "p2": p2}


class TestDerivedIR(unittest.TestCase):
    def test_cycle_and_self_reference_rejected(self):
        bad = _prog("x", [_basket("B", {"const": 1.0})], derived=[
            {"name": "a_metric", "expr": {"field": "b_metric"}},
            {"name": "b_metric", "expr": {"field": "a_metric"}},
        ])
        with self.assertRaises(LogicError):
            compile_rule_program(bad)
        bad2 = _prog("x", [_basket("B", {"const": 1.0})], derived=[
            {"name": "a_metric", "expr": {"field": "a_metric"}},
        ])
        with self.assertRaises(LogicError):
            compile_rule_program(bad2)

    def test_duplicate_and_bad_cross_trigger_rejected(self):
        dup = _prog("x", [_basket("B", {"const": 1.0})], derived=[
            {"name": "a_metric", "expr": {"field": "ebitda"}},
            {"name": "a_metric", "expr": {"field": "ebitda"}},
        ])
        with self.assertRaises(LogicError):
            compile_rule_program(dup)
        bad_trig = _prog("x", [_basket("B", {"const": 1.0})], triggers=[
            {"trigger_id": "T1", "source_program_id": "y",
             "on_event": "wobble", "effect": "breach"},
        ])
        with self.assertRaises(LogicError):
            compile_rule_program(bad_trig)
        bad_cure = _prog("x", [_basket("B", {"const": 1.0})], triggers=[
            {"trigger_id": "T1", "source_program_id": "y",
             "on_event": "breach", "effect": "accelerate", "cure_days": -3},
        ])
        with self.assertRaises(LogicError):
            compile_rule_program(bad_cure)

    def test_roundtrip_and_omit_empty(self):
        plain = compile_rule_program(_prog("plain", [_basket("B", {"const": 5.0})]))
        out = plain.to_dict()
        self.assertNotIn("derived_fields", out)
        self.assertNotIn("cross_triggers", out)
        self.assertNotIn("instrument_meta", out)

        raw = _prog("full", [_basket("B", {"field": "adj_metric"}, mode="post_cap")],
                    derived=[{"name": "adj_metric", "expr": _adj_expr(0.25),
                              "label": "adjusted metric"}],
                    triggers=[{"trigger_id": "T1", "source_program_id": "other",
                               "on_event": "accelerate", "effect": "breach",
                               "threshold_expr": {"op": "gt", "args": [
                                   {"field": "accel_amt"}, {"const": 75.0}]},
                               "cure_days": 15}],
                    meta={"priority": 3, "doc_id": "doc-full"})
        prog = compile_rule_program(raw)
        self.assertIsInstance(prog.derived_fields[0], DerivedFieldSpec)
        self.assertEqual(prog.instrument_meta["priority"], 3.0)
        self.assertEqual(prog.cross_triggers[0].cure_days, 15)
        self.assertEqual(compile_rule_program(prog.to_dict()).to_dict(), prog.to_dict())

    def test_evaluate_program_uses_prog_derived_and_caller_wins(self):
        progs = _conflict_progs()
        facts = {"ebitda": 100.0, "synergy": 100.0}
        tr1 = evaluate_program(progs["p1"], facts).payload
        self.assertNotIn("error", tr1)
        # Caller-supplied value under the derived name beats the definition.
        facts2 = {**facts, "adj_metric": 999.0}
        res = solve_multi_instrument_stack(progs, facts2)
        self.assertEqual(res["per_instrument"]["p1"]["derived_values"]["adj_metric"], 999.0)
        self.assertEqual(res["per_instrument"]["p2"]["derived_values"]["adj_metric"], 999.0)

    def test_pre_cap_basket_reads_prog_derived_everywhere(self):
        # Regression: pre_cap caps referencing prog-derived metrics must
        # resolve identically in evaluate_program and the stack solver.
        prog = _prog("pc", [_basket("B_PC", {"op": "mul", "args": [
            {"const": 2.0}, {"field": "adj_metric"}]}, mode="pre_cap")],
            derived=[{"name": "adj_metric", "expr": _adj_expr(0.25)}])
        facts = {"ebitda": 100.0, "synergy": 100.0}
        under = evaluate_program(
            prog, facts,
            items=[{"item_id": "i1", "basket_id": "B_PC", "amount": 200.0}]).payload
        self.assertEqual(under["baskets"][0]["cap_value"], 250.0)
        self.assertEqual(under["verdict"], "COMPLIANT_CERTIFIED")
        over = evaluate_program(
            prog, facts,
            items=[{"item_id": "i1", "basket_id": "B_PC", "amount": 300.0}]).payload
        self.assertEqual(over["verdict"], "BREACHED")
        res = solve_multi_instrument_stack({"pc": prog}, facts)
        self.assertEqual(res["stack_max_capacity"], 250.0)
        self.assertEqual(res["binding_basket_id"], "B_PC")


class TestStackSolver(unittest.TestCase):
    def test_conflicting_definitions_bottleneck(self):
        res = solve_multi_instrument_stack(
            _conflict_progs(), {"ebitda": 100.0, "synergy": 100.0})
        self.assertTrue(res["ok"])
        self.assertEqual(res["per_instrument"]["p1"]["capacity"], 250.0)
        self.assertEqual(res["per_instrument"]["p2"]["capacity"], 230.0)
        self.assertEqual(res["per_instrument"]["p1"]["derived_values"]["adj_metric"], 125.0)
        self.assertEqual(res["per_instrument"]["p2"]["derived_values"]["adj_metric"], 115.0)
        self.assertEqual(res["stack_max_capacity"], 230.0)
        self.assertEqual(res["binding_instrument_id"], "p2")
        self.assertEqual(res["binding_basket_id"], "B_P2")
        self.assertEqual(res["per_instrument"]["p1"]["slack_above_binding"], 20.0)
        self.assertEqual(res["per_instrument"]["p2"]["slack_above_binding"], 0.0)
        self.assertEqual(res["per_instrument"]["p1"]["instrument_meta"]["doc_id"], "doc-p1")
        self.assertIsNone(res["stack_spread"])

    def test_tightest_bottleneck_three_instruments(self):
        progs = {
            "pa": _prog("pa", [_basket("B_A", {"const": 500.0})]),
            "pb": _prog("pb", [_basket("B_B", {"const": 300.0})]),
            "pc": _prog("pc", [_basket("B_C", {"const": 900.0})]),
        }
        res = solve_multi_instrument_stack(progs, {})
        self.assertEqual(res["stack_max_capacity"], 300.0)
        self.assertEqual(res["binding_instrument_id"], "pb")
        self.assertEqual(res["binding_basket_id"], "B_B")
        self.assertEqual(res["per_instrument"]["pa"]["slack_above_binding"], 200.0)
        self.assertEqual(res["per_instrument"]["pc"]["slack_above_binding"], 600.0)
        self.assertFalse(res["unbounded"])

    def test_target_blocker_only_binding_instrument_fails(self):
        progs = {
            "credit": _prog("credit", [_basket("B_CREDIT", {"const": 400.0})]),
            "notes": _prog("notes", [_basket("B_NOTES", {"const": 100.0})]),
        }
        res = solve_multi_instrument_stack(progs, {}, target_amount=250.0)
        self.assertFalse(res["target_feasible"])
        self.assertEqual(res["shortfall_by_instrument"], {"notes": 150.0})
        self.assertEqual(res["target_amount"], 250.0)
        ok = solve_multi_instrument_stack(progs, {}, target_amount=50.0)
        self.assertTrue(ok["target_feasible"])
        self.assertEqual(ok["shortfall_by_instrument"], {})

    def test_unknown_program_ids_fail_closed(self):
        with self.assertRaises(Exception):
            solve_multi_instrument_stack(_conflict_progs(), {}, program_ids=["nope"])

    def test_state_bound_value_does_not_override_derived(self):
        # Regression: a state-bound value under a derived name must not
        # silently defeat the program's derived definition.
        state = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {},
            "facts": {"ebitda": 100.0, "synergy": 100.0, "adj_metric": 999.0}})
        res = solve_multi_instrument_stack(
            _conflict_progs(), {"ebitda": 100.0, "synergy": 100.0}, state=state)
        self.assertEqual(res["per_instrument"]["p1"]["derived_values"]["adj_metric"], 125.0)
        self.assertEqual(res["stack_max_capacity"], 230.0)


class TestCascade(unittest.TestCase):
    def _cascade_progs(self):
        return {
            "src": _prog("src", [_basket("B_SRC", {"const": 10.0})]),
            "mid": _prog("mid", [_basket("B_MID", {"const": 1000.0})], triggers=[
                {"trigger_id": "T1", "source_program_id": "src",
                 "on_event": "breach", "effect": "breach"}]),
            "leaf": _prog("leaf", [_basket("B_LEAF", {"const": 1000.0})], triggers=[
                {"trigger_id": "T2", "source_program_id": "mid",
                 "on_event": "breach", "effect": "accelerate", "cure_days": 10}]),
            "watch": _prog("watch", [_basket("B_WATCH", {"const": 1000.0})], triggers=[
                {"trigger_id": "T3", "source_program_id": "leaf",
                 "on_event": "accelerate", "effect": "breach",
                 "threshold_expr": {"field": "gate_amount"}}]),
        }

    def test_breach_then_gated_acceleration_cascade(self):
        items = [{"item_id": "i1", "basket_id": "B_SRC", "amount": 50.0}]
        res = solve_multi_instrument_stack(
            self._cascade_progs(), {"gate_amount": 5.0}, items=items)
        cas = res["cascade"]
        self.assertEqual(cas["baseline_breached"], ["src"])
        self.assertEqual([t["trigger_id"] for t in cas["trace"]], ["T1", "T2", "T3"])
        self.assertEqual([t["day"] for t in cas["trace"]], [0, 0, 10])
        t2 = cas["trace"][1]
        self.assertEqual(t2["effect"], "accelerate")
        self.assertEqual(t2["cure_deadline_day"], 10)
        t3 = cas["trace"][2]
        self.assertEqual(t3["on_event"], "accelerate")
        self.assertTrue(t3["threshold_met"])
        self.assertEqual(t3["threshold_value"], 5.0)
        self.assertEqual(cas["accelerated_programs"], {"leaf": 10})
        self.assertEqual(cas["breached_programs"], ["src", "mid", "watch"])

    def test_accelerate_watcher_dormant_on_plain_breach(self):
        # Regression: on_event="accelerate" must not fire on a plain breach.
        progs = {
            "src": _prog("src", [_basket("B_SRC", {"const": 10.0})]),
            "watch_breach": _prog("watch_breach", [_basket("B_WB", {"const": 1000.0})],
                                  triggers=[{"trigger_id": "TB",
                                             "source_program_id": "src",
                                             "on_event": "breach", "effect": "breach"}]),
            "watch_accel": _prog("watch_accel", [_basket("B_WA", {"const": 1000.0})],
                                 triggers=[{"trigger_id": "TA",
                                            "source_program_id": "src",
                                            "on_event": "accelerate",
                                            "effect": "breach"}]),
        }
        items = [{"item_id": "i1", "basket_id": "B_SRC", "amount": 50.0}]
        res = solve_multi_instrument_stack(progs, {}, items=items)
        cas = res["cascade"]
        self.assertEqual(cas["baseline_breached"], ["src"])
        self.assertEqual([t["trigger_id"] for t in cas["trace"]], ["TB"])
        self.assertIn("watch_breach", cas["breached_programs"])
        self.assertNotIn("watch_accel", cas["breached_programs"])
        self.assertEqual(cas["accelerated_programs"], {})

    def test_threshold_evaluated_in_owner_view(self):
        # Regression: threshold_expr is drafted on the affected program;
        # a gate field derived only on the owner must resolve there.
        progs = self._cascade_progs()
        progs["watch"] = _prog(
            "watch", [_basket("B_WATCH", {"const": 1000.0})],
            derived=[{"name": "gate_amt", "expr": {"field": "gate_base"}}],
            triggers=[{"trigger_id": "T3", "source_program_id": "leaf",
                       "on_event": "accelerate", "effect": "breach",
                       "threshold_expr": {"field": "gate_amt"}}])
        items = [{"item_id": "i1", "basket_id": "B_SRC", "amount": 50.0}]
        res = solve_multi_instrument_stack(progs, {"gate_base": 5.0}, items=items)
        cas = res["cascade"]
        t3 = [t for t in cas["trace"] if t["trigger_id"] == "T3"]
        self.assertEqual(len(t3), 1)
        self.assertEqual(t3[0]["threshold_value"], 5.0)
        self.assertEqual(t3[0]["day"], 10)
        self.assertIn("watch", cas["breached_programs"])

    def test_threshold_gate_blocks_propagation(self):
        items = [{"item_id": "i1", "basket_id": "B_SRC", "amount": 50.0}]
        res = solve_multi_instrument_stack(
            self._cascade_progs(), {"gate_amount": 0.0}, items=items)
        cas = res["cascade"]
        self.assertEqual([t["trigger_id"] for t in cas["trace"]], ["T1", "T2"])
        self.assertNotIn("watch", cas["breached_programs"])
        self.assertEqual(cas["accelerated_programs"], {"leaf": 10})


class TestJointSpread(unittest.TestCase):
    def _spread_progs(self):
        def mk(pid, aid, lo, hi):
            return _prog(pid, [
                _basket(f"B_{pid}_LO", {"const": lo}, when=f"!{aid}"),
                _basket(f"B_{pid}_HI", {"const": hi}, when=aid),
            ], assumptions=[{"assumption_id": aid, "default": False,
                             "branches": [False, True]}])
        return {"p1": mk("p1", "A1", 100.0, 300.0),
                "p2": mk("p2", "A2", 200.0, 50.0)}

    def test_joint_four_corner_spread(self):
        res = solve_multi_instrument_stack(self._spread_progs(), {})
        spread = res["stack_spread"]
        self.assertIsNotNone(spread)
        self.assertTrue(spread["exhaustive"])
        self.assertEqual(spread["corners_evaluated"], 4)
        self.assertEqual(spread["default_value"], 100.0)
        self.assertEqual(spread["min_value"], 50.0)
        self.assertEqual(spread["max_value"], 200.0)
        self.assertEqual(spread["total_spread"], 150.0)
        self.assertEqual(spread["max_assignment"],
                         {"p1": {"A1": True}, "p2": {"A2": False}})
        self.assertFalse(spread["unbounded_any"])

    def test_state_registry_assumption_is_one_shared_variable(self):
        # Regression: an assumption in the state registry is a single
        # joint variable across programs — no off-diagonal corners.
        def mk(pid, lo, hi):
            return _prog(pid, [
                _basket(f"B_{pid}_LO", {"const": lo}, when="!AX"),
                _basket(f"B_{pid}_HI", {"const": hi}, when="AX"),
            ], assumptions=[{"assumption_id": "AX", "default": False,
                             "branches": [False, True]}])
        progs = {"p1": mk("p1", 100.0, 300.0), "p2": mk("p2", 200.0, 50.0)}
        shared = solve_multi_instrument_stack(
            progs, {}, state={"assumptions": {
                "AX": {"default": False, "branches": [False, True]}}})
        spread = shared["stack_spread"]
        self.assertEqual(spread["corners_evaluated"], 2)
        self.assertEqual(spread["min_value"], 50.0)
        self.assertEqual(spread["max_value"], 100.0)
        self.assertEqual(spread["max_assignment"],
                         {"p1": {"AX": False}, "p2": {"AX": False}})
        # Without the registry entry the same declared ids stay per-program.
        per_pid = solve_multi_instrument_stack(progs, {})
        self.assertEqual(per_pid["stack_spread"]["corners_evaluated"], 4)
        self.assertEqual(per_pid["stack_spread"]["max_value"], 200.0)


class TestSurfaceAndPerf(unittest.TestCase):
    def test_stress_state_stack_op(self):
        progs = _conflict_progs()
        state = IssuerState.from_dict({
            "schema_version": "7.1",
            "programs": progs,
            "facts": {"ebitda": 100.0, "synergy": 100.0},
        })
        out = stress_state(state, op="stack", target_amount=200.0)
        self.assertTrue(out["ok"])
        self.assertEqual(out["op"], "stack")
        self.assertEqual(out["stack_max_capacity"], 230.0)
        self.assertEqual(out["binding_instrument_id"], "p2")
        self.assertTrue(out["target_feasible"])
        self.assertNotIn("wall_ms", out)
        sub = stress_state(state, op="stack", program_ids=["p1"])
        self.assertEqual(sub["program_ids"], ["p1"])
        self.assertEqual(sub["stack_max_capacity"], 250.0)
        bad = stress_state(state, op="stack", program_ids=["nope"])
        self.assertFalse(bad["ok"])

    def test_stress_stack_forwards_assumptions(self):
        # Regression: stress_state assumptions must reach the stack solver.
        gated = _prog("gated", [
            _basket("B_LO", {"const": 100.0}, when="!A1"),
            _basket("B_HI", {"const": 300.0}, when="A1"),
        ], assumptions=[{"assumption_id": "A1", "default": False,
                         "branches": [False, True]}])
        state = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {"gated": gated}, "facts": {}})
        self.assertEqual(stress_state(state, op="stack")["stack_max_capacity"], 100.0)
        on = stress_state(state, op="stack", assumptions={"A1": True})
        self.assertEqual(on["stack_max_capacity"], 300.0)

    def test_stress_stack_collects_state_assumptions(self):
        # Regression: state.assumptions must reach the solver (spread pairs).
        plain = _prog("plain", [
            _basket("B_LO", {"const": 100.0}, when="!AX"),
            _basket("B_HI", {"const": 300.0}, when="AX"),
        ], assumptions=[{"assumption_id": "AX", "default": False,
                         "branches": [False, True]}])
        state = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {"plain": plain}, "facts": {},
            "assumptions": {"AX": {"default": False, "branches": [False, True]}}})
        out = stress_state(state, op="stack", include_spread=True)
        self.assertEqual(out["stack_spread"]["corners_evaluated"], 2)
        self.assertTrue(out["stack_spread"]["exhaustive"])
        self.assertEqual(out["stack_spread"]["min_value"], 100.0)
        self.assertEqual(out["stack_spread"]["max_value"], 300.0)
        self.assertEqual(out["stack_spread"]["min_assignment"],
                         {"plain": {"AX": False}})

    def test_stress_stack_derived_not_clobbered_by_state_facts(self):
        # Regression: state facts under a derived name lose to the
        # program definition; explicit caller facts still win.
        state = IssuerState.from_dict({
            "schema_version": "7.1", "programs": _conflict_progs(),
            "facts": {"ebitda": 100.0, "synergy": 100.0, "adj_metric": 999.0}})
        out = stress_state(state, op="stack")
        self.assertEqual(out["stack_max_capacity"], 230.0)
        self.assertEqual(out["per_instrument"]["p1"]["derived_values"]["adj_metric"], 125.0)
        explicit = stress_state(state, op="stack", facts={"adj_metric": 999.0})
        self.assertEqual(explicit["stack_max_capacity"], 1998.0)

    def test_stack_under_15ms(self):
        progs = _conflict_progs()
        facts = {"ebitda": 100.0, "synergy": 100.0}
        best = None
        for _ in range(5):
            t0 = time.perf_counter()
            solve_multi_instrument_stack(progs, facts)
            elapsed = (time.perf_counter() - t0) * 1000.0
            best = elapsed if best is None else min(best, elapsed)
        self.assertLess(best, 15.0, f"stack solve best={best:.2f}ms")


if __name__ == "__main__":
    unittest.main()
