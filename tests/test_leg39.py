"""Hermetic $0 tests for Leg 39.1: RuleProgram pure-data AST & compiler.

Covers PredicateSpec extension (embedded ``rule_program``), nested
exception trees, basket caps (greater_of/lesser_of/pct_of sugar over
algebra, explicit cycle_mode), boolean/comparison conditions,
bitemporal windows normalized via temporal.normalize_as_of and wired
to resolve_as_of, fail-closed compilation, and JSON round-trip.
"""
from __future__ import annotations

import json
import unittest

from qleric import LogicError, RuleProgram, compile_predicate, compile_rule_program, validate_rule_program
from qleric.algebra import compile_expr, evaluate
from qleric.certify import (
    RULE_UNDERSPECIFIED,
    BasketSpec,
    ConditionSpec,
    ExceptionSpec,
    PredicateSpec,
    TemporalWindowSpec,
    resolve_temporal_window,
)

PRED = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}


def _program(**over):
    raw = {"program_id": "prog1", "predicate": dict(PRED), "base_rule": "DENY"}
    raw.update(over)
    return raw


def _g(value, verbatim=None):
    return {"value": value, "grounded": True, "decision": "VERIFIED_FAST",
            "verbatim": verbatim or str(value), "page_number": 1}


NESTED = [{
    "exception_id": "E1", "effect": "ALLOW",
    "exceptions": [{
        "exception_id": "E1a", "effect": "DENY",
        "exceptions": [{"exception_id": "E1a1", "effect": "ALLOW"}],
    }],
}, {"exception_id": "E2", "effect": "REQUIRE"}]

GREATER_CAP = {"greater_of": [{"const": "$5M"},
                               {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}


class TestRuleProgramCompile(unittest.TestCase):
    def test_minimal_program_embeds_in_predicate(self):
        prog = compile_rule_program(_program())
        self.assertIsInstance(prog, RuleProgram)
        self.assertIsInstance(prog.predicate, PredicateSpec)
        self.assertEqual(prog.base_rule, "DENY")
        self.assertEqual(prog.program_id, "prog1")
        self.assertEqual(prog.exceptions, ())
        embedded = prog.predicate.rule_program
        self.assertIsInstance(embedded, dict)
        self.assertEqual(embedded["program_id"], "prog1")
        self.assertEqual(embedded["base_rule"], "DENY")
        self.assertIsNone(embedded["predicate"]["rule_program"])

    def test_program_id_defaults_to_predicate_id(self):
        raw = _program()
        del raw["program_id"]
        self.assertEqual(compile_rule_program(raw).program_id, "p1")

    def test_passthrough_compiled(self):
        prog = compile_rule_program(_program())
        self.assertIs(compile_rule_program(prog), prog)

    def test_flat_shape_via_compile_predicate(self):
        spec = compile_predicate({**PRED, "rule_program": {
            "program_id": "prog_flat", "base_rule": "REQUIRE",
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW"}]}})
        self.assertIsInstance(spec, PredicateSpec)
        self.assertEqual(spec.rule_program["program_id"], "prog_flat")
        self.assertEqual(spec.rule_program["base_rule"], "REQUIRE")
        self.assertEqual(spec.rule_program["exceptions"][0]["exception_id"], "E1")

    def test_predicate_without_program_unchanged(self):
        spec = compile_predicate(dict(PRED))
        self.assertIsNone(spec.rule_program)
        self.assertIsNone(spec.to_dict()["rule_program"])

    def test_json_round_trip_idempotent(self):
        prog = compile_rule_program(_program(
            exceptions=NESTED,
            baskets=[{"basket_id": "B1", "per_item_cap": GREATER_CAP,
                      "cycle_mode": "pre_cap"}]))
        blob = json.dumps(prog.to_dict())
        again = compile_rule_program(json.loads(blob))
        self.assertEqual(again.to_dict(), prog.to_dict())
        # Recompiling the embedded predicate dict lands on the same program.
        spec2 = compile_predicate(prog.predicate.to_dict())
        self.assertEqual(spec2.rule_program, prog.predicate.rule_program)

    def test_validate_shape(self):
        ok = validate_rule_program(_program())
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["code"], "RULE_OK")
        self.assertEqual(ok["program"]["program_id"], "prog1")
        bad = validate_rule_program(_program(base_rule="MAYBE"))
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["code"], RULE_UNDERSPECIFIED)

    def test_bad_embedded_predicate_surfaces_predicate_error(self):
        res = validate_rule_program(_program(
            predicate={**PRED, "statement": "any bad clauses?"}))
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], RULE_UNDERSPECIFIED)


class TestExceptions(unittest.TestCase):
    def test_nested_order_and_lookup(self):
        prog = compile_rule_program(_program(exceptions=NESTED))
        self.assertEqual([e.exception_id for e in prog.exceptions], ["E1", "E2"])
        depths = [(d, e.exception_id) for d, e in prog.iter_exceptions()]
        self.assertEqual(depths, [(1, "E1"), (2, "E1a"), (3, "E1a1"), (1, "E2")])
        self.assertEqual(prog.find_exception("E1a1").effect, "ALLOW")
        self.assertIsNone(prog.find_exception("NOPE"))

    def test_missing_or_bad_effect_rejected(self):
        for exc in ({"exception_id": "E1"},
                    {"exception_id": "E1", "effect": "PERMIT"}):
            with self.assertRaises(LogicError, msg=repr(exc)):
                compile_rule_program(_program(exceptions=[exc]))

    def test_duplicate_ids_across_nesting_rejected(self):
        dup = [{"exception_id": "E1", "effect": "ALLOW",
                "exceptions": [{"exception_id": "E1", "effect": "DENY"}]}]
        with self.assertRaises(LogicError):
            compile_rule_program(_program(exceptions=dup))

    def test_depth_limit(self):
        node = {"exception_id": "E9", "effect": "ALLOW"}
        for i in range(8, 0, -1):
            node = {"exception_id": f"E{i}", "effect": "ALLOW", "exceptions": [node]}
        with self.assertRaises(LogicError):
            compile_rule_program(_program(exceptions=[node]))

    def test_unknown_keys_and_refs_rejected(self):
        cases = [
            _program(exceptions=[{"exception_id": "E1", "effect": "ALLOW", "wat": 1}]),
            _program(exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                                  "basket_id": "B_MISSING"}]),
            _program(exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                                  "conditions": ["C_MISSING"]}]),
            _program(exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                                  "temporal_window_id": "W_MISSING"}]),
            _program(bogus_key=1),
        ]
        for raw in cases:
            with self.assertRaises(LogicError, msg=repr(raw.get("exceptions"))):
                compile_rule_program(raw)


class TestBaskets(unittest.TestCase):
    def test_greater_of_pct_of_sugar_compiles_to_max_mul(self):
        prog = compile_rule_program(_program(baskets=[{
            "basket_id": "B1", "aggregate_cap": GREATER_CAP, "cycle_mode": "pre_cap"}]))
        basket = prog.baskets[0]
        self.assertIsInstance(basket, BasketSpec)
        self.assertEqual(basket.aggregate_cap, {
            "op": "max", "args": [{"const": "$5M"},
                                  {"op": "mul", "args": [{"const": "10%"},
                                                         {"field": "metric"}]}]})
        self.assertEqual(basket.cycle_mode, "pre_cap")
        self.assertIs(prog.basket_by_id("B1"), basket)

    def test_lesser_of_and_object_pct_of(self):
        prog = compile_rule_program(_program(baskets=[{
            "basket_id": "B1", "cycle_mode": "post_cap",
            "per_item_cap": {"lesser_of": [{"const": "$2M"},
                                           {"pct_of": {"pct": "5%", "of": {"field": "metric"}}}]}}]))
        cap = prog.baskets[0].per_item_cap
        self.assertEqual(cap["op"], "min")
        self.assertEqual(cap["args"][1],
                         {"op": "mul", "args": [{"const": "5%"}, {"field": "metric"}]})

    def test_compiled_cap_evaluates_via_algebra(self):
        prog = compile_rule_program(_program(baskets=[{
            "basket_id": "B1", "aggregate_cap": GREATER_CAP, "cycle_mode": "pre_cap"}]))
        fields = {"metric": _g("$100,000,000", "Metric $100,000,000")}
        out = evaluate(prog.baskets[0].aggregate_cap, fields)
        # max($5M, 10% of $100M) = $10M
        self.assertEqual(out["value"], 10000000.0)

    def test_cycle_mode_required_and_valid(self):
        for basket in (
                {"basket_id": "B1", "per_item_cap": {"const": "$1M"}},
                {"basket_id": "B1", "per_item_cap": {"const": "$1M"}, "cycle_mode": "mid_cap"}):
            with self.assertRaises(LogicError, msg=repr(basket)):
                compile_rule_program(_program(baskets=[basket]))

    def test_at_least_one_cap_required(self):
        with self.assertRaises(LogicError):
            compile_rule_program(_program(baskets=[{
                "basket_id": "B1", "cycle_mode": "pre_cap"}]))

    def test_boolean_cap_and_duplicate_basket_rejected(self):
        with self.assertRaises(LogicError):
            compile_rule_program(_program(baskets=[{
                "basket_id": "B1", "cycle_mode": "pre_cap",
                "per_item_cap": {"op": "gt", "args": [{"field": "x"}, {"const": 1}]}}]))
        dup = {"basket_id": "B1", "cycle_mode": "pre_cap", "per_item_cap": {"const": "$1M"}}
        with self.assertRaises(LogicError):
            compile_rule_program(_program(baskets=[dup, dict(dup)]))


class TestConditions(unittest.TestCase):
    def _prog(self, cond):
        return compile_rule_program(_program(conditions=[cond]))

    def test_comparison_guard(self):
        prog = self._prog({"condition_id": "C1", "expr": {
            "op": "ge", "args": [{"field": "metric"}, {"const": "$10M"}]}})
        cond = prog.conditions[0]
        self.assertIsInstance(cond, ConditionSpec)
        self.assertEqual(prog.condition_by_id("C1"), cond)
        # Dict form with logic root + greater_of alias also compiles.
        prog2 = self._prog({"condition_id": "C2", "expr": {"and": [
            {"ge": [{"field": "a"}, {"field": "b"}]},
            {"op": "gt", "args": [{"greater_of": [{"field": "a"}, {"const": 0}]},
                                  {"const": 0}]}]}})
        self.assertEqual(prog2.conditions[0].expr["op"], "and")

    def test_arithmetic_guard_rejected(self):
        with self.assertRaises(LogicError):
            self._prog({"condition_id": "C1", "expr": {
                "op": "add", "args": [{"field": "a"}, {"field": "b"}]}})

    def test_missing_expr_and_duplicate_rejected(self):
        with self.assertRaises(LogicError):
            self._prog({"condition_id": "C1"})
        cond = {"condition_id": "C1", "expr": {"const": True}}
        with self.assertRaises(LogicError):
            compile_rule_program(_program(conditions=[cond, dict(cond)]))

    def test_condition_refs_from_exception_and_basket(self):
        prog = compile_rule_program(_program(
            conditions=[{"condition_id": "C1", "expr": {
                "op": "lt", "args": [{"field": "amount"}, {"const": "$5M"}]}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"const": "$5M"}, "conditions": ["C1"]}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}]))
        self.assertEqual(prog.exceptions[0].condition_ids, ("C1",))
        self.assertEqual(prog.baskets[0].condition_ids, ("C1",))
        self.assertIsInstance(prog.exceptions[0], ExceptionSpec)


class TestTemporalWindows(unittest.TestCase):
    def test_window_normalization_and_lookup(self):
        prog = compile_rule_program(_program(temporal_windows=[{
            "window_id": "W1", "field": "cutoff_metric",
            "as_of": "January 15, 2026", "filed_as_of": "2026-02-01",
            "valid_from": "2026-01-01", "valid_to": "2026-12-31"}]))
        win = prog.temporal_windows[0]
        self.assertIsInstance(win, TemporalWindowSpec)
        self.assertEqual(win.as_of, "2026-01-15")
        self.assertEqual(win.field, {"name": "cutoff_metric"})
        self.assertEqual(prog.window_by_id("W1"), win)
        self.assertIsNone(prog.window_by_id("NOPE"))

    def test_inverted_bounds_and_duplicates_rejected(self):
        with self.assertRaises(LogicError):
            compile_rule_program(_program(temporal_windows=[{
                "window_id": "W1", "field": {"name": "m"}, "as_of": "2026-01-01",
                "valid_from": "2026-06-01", "valid_to": "2026-01-01"}]))
        win = {"window_id": "W1", "field": {"name": "m"}, "as_of": "2026-01-01"}
        with self.assertRaises(LogicError):
            compile_rule_program(_program(temporal_windows=[win, dict(win)]))

    def test_condition_window_ref(self):
        prog = compile_rule_program(_program(
            temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2026-01-01"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True},
                         "temporal_window_id": "W1"}]))
        self.assertEqual(prog.conditions[0].temporal_window_id, "W1")
        with self.assertRaises(LogicError):
            compile_rule_program(_program(conditions=[{
                "condition_id": "C1", "expr": {"const": True},
                "temporal_window_id": "W_MISSING"}]))

    def test_resolve_temporal_window_wires_resolve_as_of(self):
        prog = compile_rule_program(_program(temporal_windows=[{
            "window_id": "W1", "field": {"name": "cutoff_metric"},
            "as_of": "2026-01-15"}]))
        out = resolve_temporal_window(prog.window_by_id("W1"), {})
        self.assertEqual(out["as_of"], "2026-01-15")
        self.assertIsNone(out["value"])
        self.assertFalse(out["grounded"])
        self.assertIn("bitemporal-no-operative", out["mechanisms"])


class TestBaseRuleAndAlgebraAliases(unittest.TestCase):
    def test_base_rule_required_and_valid(self):
        raw = _program()
        del raw["base_rule"]
        with self.assertRaises(LogicError):
            compile_rule_program(raw)
        for bad in ("DENIED", "", 3):
            with self.assertRaises(LogicError, msg=repr(bad)):
                compile_rule_program(_program(base_rule=bad))
        for good in ("ALLOW", "deny", "Require"):
            self.assertEqual(
                compile_rule_program(_program(base_rule=good)).base_rule, good.upper())

    def test_error_code_prefix(self):
        with self.assertRaises(LogicError) as cm:
            compile_rule_program(_program(base_rule="MAYBE"))
        self.assertEqual(cm.exception.code, RULE_UNDERSPECIFIED)
        self.assertTrue(str(cm.exception).startswith(RULE_UNDERSPECIFIED))

    def test_algebra_greater_lesser_aliases(self):
        self.assertEqual(
            compile_expr({"greater_of": [{"const": 1}, {"const": 2}]})["op"], "max")
        self.assertEqual(
            compile_expr({"op": "lesser_of", "args": [{"const": 1}, {"const": 2}]})["op"],
            "min")
        # Algebra pct_of keeps its ratio meaning (cap sugar lives in logic.py).
        self.assertEqual(
            compile_expr({"op": "pct_of", "args": [{"const": 1}, {"const": 4}]})["op"],
            "pct_of")
        out = evaluate({"greater_of": [{"const": "$5M"}, {"const": "$1M"}]}, {})
        self.assertEqual(out["value"], 5000000.0)



# ---------------------------------------------------------------------------
# Leg 39 edge designs (evaluator): cycles, double-negation, aggregate
# completeness, bitemporal snap-back, scale/currency, replay tamper.
# ---------------------------------------------------------------------------

def _ev_program(**over):
    return _program(**over)

def eq(field):
    return {"op": "eq", "args": [{"field": field}, {"const": 1}]}


def _eval(program, fields=None, **kw):
    from qleric.certify.logic import evaluate_program

    trace = evaluate_program(program, fields or {}, **kw)
    return trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)


def _basket_program(cap_kind="aggregate_cap", cap=None, cycle_mode="pre_cap", **over):
    basket = {"basket_id": "B1", "cycle_mode": cycle_mode,
              cap_kind: cap or {"const": "$25M"}}
    over.setdefault("baskets", [basket])
    over.setdefault("exceptions", [{
        "exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
    return _ev_program(**over)


class TestEdgeCycle(unittest.TestCase):
    def test_post_cap_metric_derived_from_own_items_fails_closed(self):
        from qleric.certify.logic import ProgramCycleError

        prog = _basket_program(
            cap={"op": "mul", "args": [{"const": "10%"}, {"field": "metric"}]},
            cycle_mode="post_cap")
        fields = {"metric": {"value": "$100M", "grounded": True,
                             "depends_on": ["items"],
                             "derivation": {"expr": {"field": "items"}}}}
        try:
            out = _eval(prog, fields, items=[{"item_id": "i1", "amount": "$3M"}])
        except ProgramCycleError:
            return  # fail-closed by raise: acceptable surface
        self.assertNotEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        codes = {str(e.get("code")) for e in out.get("errors") or []}
        self.assertTrue("PROGRAM_CYCLE" in codes or out["verdict"] == "NEEDS_REVIEW",
                        f"cycle must surface as PROGRAM_CYCLE/NEEDS_REVIEW, got {out.get('verdict')} {codes}")

    def test_pre_cap_plain_metric_cap_evaluates(self):
        prog = _basket_program(
            cap={"op": "mul", "args": [{"const": "10%"}, {"field": "metric"}]},
            cycle_mode="pre_cap")
        out = _eval(prog, {"metric": _g("$100,000,000")},
                    items=[{"item_id": "i1", "amount": "$9M"}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(out["baskets"][0]["cap"]["value"], 10000000.0)


class TestEdgeDoubleNegative(unittest.TestCase):
    def _prog(self):
        return _ev_program(
            conditions=[
                {"condition_id": "CA", "expr": eq("a")},
                {"condition_id": "CB", "expr": eq("b")},
                {"condition_id": "CC", "expr": eq("c")},
            ],
            exceptions=[{
                "exception_id": "E1", "effect": "ALLOW", "conditions": ["CA"],
                "exceptions": [{
                    "exception_id": "E1a", "effect": "DENY", "conditions": ["CB"],
                    "exceptions": [{
                        "exception_id": "E1a1", "effect": "ALLOW", "conditions": ["CC"]}],
                }],
            }])

    def test_inner_deny_off(self):
        out = _eval(self._prog(), {"a": _g(1), "b": _g(0), "c": _g(0)})
        self.assertEqual(out["outcome"], "ALLOW")

    def test_inner_deny_reinstated(self):
        out = _eval(self._prog(), {"a": _g(1), "b": _g(1), "c": _g(0)})
        self.assertEqual(out["outcome"], "DENY")

    def test_third_level_carveout_flips_back(self):
        out = _eval(self._prog(), {"a": _g(1), "b": _g(1), "c": _g(1)})
        self.assertEqual(out["outcome"], "ALLOW")

    def test_parent_guard_gates_subtree(self):
        out = _eval(self._prog(), {"a": _g(0), "b": _g(1), "c": _g(1)})
        self.assertEqual(out["outcome"], "DENY")


class TestEdgeAggregateCompleteness(unittest.TestCase):
    ITEMS = [{"item_id": "i1", "amount": "$20M"}, {"item_id": "i2", "amount": "$4M"}]

    def test_complete_aggregate_compliant(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS)
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(out["baskets"][0]["total"], 24000000.0)
        self.assertEqual(out["baskets"][0]["headroom"], 1000000.0)

    def test_unbounded_hole_blocks_certification(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "missing exhibit"}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_bounded_hole_within_headroom_absorbed(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "missing exhibit", "max_amount": 500000}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")

    def test_amount_expr_hole_above_headroom_blocks(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "missing exhibit",
                            "amount_expr": {"const": "$2M"}}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_amount_expr_hole_within_headroom_absorbed(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "missing exhibit",
                            "amount_expr": {"const": "$500K"}}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")

    def test_aggregate_breach(self):
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$26M"}])
        self.assertEqual(out["verdict"], "BREACHED")
        self.assertTrue(out["baskets"][0]["breached"])

    def test_per_item_breach_and_pass(self):
        prog = _basket_program(cap_kind="per_item_cap")
        over = _eval(prog, {}, items=[{"item_id": "i1", "amount": "$26M"}])
        self.assertEqual(over["verdict"], "BREACHED")
        under = _eval(prog, {}, items=[{"item_id": "i1", "amount": "$24M"},
                                       {"item_id": "i2", "amount": "$24M"}])
        self.assertEqual(under["verdict"], "COMPLIANT_CERTIFIED")

    def test_struck_item_excluded_from_aggregate(self):
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$20M"},
                           {"item_id": "i2", "amount": "$30M", "struck": True}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(out["baskets"][0]["total"], 20000000.0)


class TestEdgeSnapBack(unittest.TestCase):
    def _prog(self):
        return _ev_program(
            temporal_windows=[{
                "window_id": "W2025", "field": "m", "as_of": "2025-06-01",
                "valid_from": "2025-01-01", "valid_to": "2025-12-31"}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "temporal_window_id": "W2025"}])

    def test_window_active_in_2025(self):
        out = _eval(self._prog(), {}, valid_as_of="2025-06-01")
        self.assertEqual(out["outcome"], "ALLOW")

    def test_snap_back_after_window_lapses(self):
        out = _eval(self._prog(), {}, valid_as_of="2026-06-01")
        self.assertEqual(out["outcome"], "DENY")


class TestEdgeScaleCurrency(unittest.TestCase):
    def test_item_scale_rate_applies(self):
        prog = _basket_program(cap={"const": "$1M"})
        out = _eval(prog, {}, items=[{
            "item_id": "i1",
            "amount": {"field": "amt", "as": "money", "currency": "USD",
                       "rate": 1000},
            "amt": 24500}])
        # 24,500 (in thousands) = $24.5M > $1M cap: breach, not silent pass.
        self.assertEqual(out["verdict"], "BREACHED")

    def test_currency_mismatch_fails_closed(self):
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "€20M"}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_ungrounded_cap_leaf_needs_review(self):
        prog = _basket_program(cap={"field": "missing_metric"})
        out = _eval(prog, {}, items=[{"item_id": "i1", "amount": "$1M"}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")


class TestEdgeReplayTamper(unittest.TestCase):
    def _trace(self):
        return _eval(_basket_program(), {},
                     items=[{"item_id": "i1", "amount": "$20M"}])

    def test_clean_replay_ok(self):
        from qleric.certify.logic import replay_program_trace

        rep = replay_program_trace(self._trace())
        self.assertTrue(rep["ok"], rep.get("errors"))

    def test_tampered_verdict_caught(self):
        from qleric.certify.logic import replay_program_trace

        trace = self._trace()
        trace["verdict"] = "BREACHED"
        self.assertFalse(replay_program_trace(trace)["ok"])

    def test_tampered_cap_caught(self):
        from qleric.certify.logic import replay_program_trace

        trace = self._trace()
        trace["baskets"][0]["cap"]["value"] = 999.0
        self.assertFalse(replay_program_trace(trace)["ok"])

    def test_dropped_item_caught(self):
        from qleric.certify.logic import replay_program_trace

        trace = self._trace()
        trace["baskets"][0]["items"] = []
        self.assertFalse(replay_program_trace(trace)["ok"])


# ---------------------------------------------------------------------------
# Winning-basket gate: an exception cannot win through a lapsed or
# condition_false basket; COMPLIANT_CERTIFIED requires winning status ok.
# ---------------------------------------------------------------------------

def _gated_prog(basket_extra=None, exc=None, conditions=None, windows=None, exceptions=None):
    basket = {"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$25M"}}
    basket.update(basket_extra or {})
    exc = exc or {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}
    return _ev_program(baskets=[basket], exceptions=exceptions or [exc],
                       conditions=conditions or [], temporal_windows=windows or [])


_LAPSED_W = [{"window_id": "W1", "field": "m", "as_of": "2026-06-01",
              "valid_from": "2026-01-01", "valid_to": "2026-01-31"}]
_ITEMS = [{"item_id": "i1", "amount": "$1M"}]


def _branches(out):
    return {b["node_id"]: b for b in out["branches"]}


class TestWinningBasketGate(unittest.TestCase):
    def test_lapsed_basket_window_blocks_exception(self):
        from qleric.certify.logic import validate_program_trace

        prog = _gated_prog(basket_extra={"temporal_window_id": "W1"}, windows=_LAPSED_W)
        out = _eval(prog, {}, items=_ITEMS, valid_as_of="2026-06-01")
        self.assertEqual(out["outcome"], "DENY")  # base rule, not E1's ALLOW
        self.assertIsNone(out["winning_node_id"])
        branch = _branches(out)["E1"]
        self.assertEqual(branch["status"], "inactive")
        self.assertEqual(branch["reason"], "basket_temporal_inactive")
        self.assertTrue(any(s.get("node_id") == "B1" for s in out["superseded"]),
                        out["superseded"])
        self.assertEqual(out["baskets"][0]["status"], "superseded")
        self.assertFalse(out["outcome"] == "ALLOW"
                         and out["verdict"] == "COMPLIANT_CERTIFIED")
        self.assertEqual(validate_program_trace(out), [])

    def test_false_basket_condition_blocks_exception(self):
        prog = _gated_prog(
            basket_extra={"conditions": ["CB"]},
            conditions=[{"condition_id": "CB", "expr": eq("b")}])
        out = _eval(prog, {"b": _g(0)}, items=_ITEMS)
        self.assertEqual(out["outcome"], "DENY")
        self.assertIsNone(out["winning_node_id"])
        branch = _branches(out)["E1"]
        self.assertEqual(branch["status"], "inactive")
        self.assertEqual(branch["reason"], "basket_condition_false:CB")
        self.assertEqual(out["baskets"][0]["status"], "condition_false")

    def test_uncertified_basket_condition_needs_review(self):
        prog = _gated_prog(
            basket_extra={"conditions": ["CB"]},
            conditions=[{"condition_id": "CB", "expr": eq("b")}])
        out = _eval(prog, {}, items=_ITEMS)
        self.assertEqual(out["outcome"], "DENY")
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")
        branch = _branches(out)["E1"]
        self.assertEqual(branch["status"], "needs_review")
        self.assertEqual(branch["reason"], "basket_condition_uncertified:CB")

    def test_fallback_to_prior_active_exception(self):
        prog = _gated_prog(
            basket_extra={"temporal_window_id": "W1"}, windows=_LAPSED_W,
            exceptions=[{"exception_id": "E0", "effect": "ALLOW"},
                        {"exception_id": "E1", "effect": "REQUIRE", "basket_id": "B1"}])
        out = _eval(prog, {}, items=_ITEMS, valid_as_of="2026-06-01")
        self.assertEqual(out["outcome"], "ALLOW")
        self.assertEqual(out["winning_node_id"], "E0")

    def test_nested_child_gated_by_parent_basket(self):
        prog = _gated_prog(
            basket_extra={"temporal_window_id": "W1"}, windows=_LAPSED_W,
            exc={"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1",
                 "exceptions": [{"exception_id": "E1a", "effect": "REQUIRE"}]})
        out = _eval(prog, {}, items=_ITEMS, valid_as_of="2026-06-01")
        self.assertEqual(out["outcome"], "DENY")
        self.assertEqual(_branches(out)["E1a"]["reason"], "parent_basket_inactive")

    def test_active_basket_still_wins_and_validates(self):
        from qleric.certify.logic import validate_program_trace

        win = [{"window_id": "W1", "field": "m", "as_of": "2026-06-01",
                "valid_from": "2026-01-01", "valid_to": "2026-12-31"}]
        prog = _gated_prog(
            basket_extra={"temporal_window_id": "W1", "conditions": ["CB"]},
            conditions=[{"condition_id": "CB", "expr": eq("b")}], windows=win)
        out = _eval(prog, {"b": _g(1)}, items=_ITEMS, valid_as_of="2026-06-01")
        self.assertEqual(out["outcome"], "ALLOW")
        self.assertEqual(out["winning_basket_id"], "B1")
        self.assertEqual(out["baskets"][0]["status"], "ok")
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(validate_program_trace(out), [])

    def test_validate_rejects_compliant_with_non_ok_winning_basket(self):
        from qleric.certify.logic import program_trace_sha256, validate_program_trace

        prog = _gated_prog()
        good = _eval(prog, {}, items=_ITEMS)
        self.assertEqual(good["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(good["baskets"][0]["status"], "ok")
        for mutate in (
                lambda t: t["baskets"][0].update(status="condition_false"),
                lambda t: t["baskets"][0].update(status="superseded"),
                lambda t: t.update(baskets=[])):
            tampered = json.loads(json.dumps(good))
            mutate(tampered)
            tampered["trace_sha256"] = program_trace_sha256(tampered)
            errs = validate_program_trace(tampered)
            self.assertTrue(any("winning basket" in e for e in errs), errs)


# ---------------------------------------------------------------------------
# HIGH bugfix regressions: transitive cycle screen, negative/currency
# hole bounds, non-positive item scale, basket-item doc grounding.
# ---------------------------------------------------------------------------

class TestEdgeCycleTransitive(unittest.TestCase):
    def test_two_hop_cycle_raises(self):
        from qleric.certify.logic import ProgramCycleError

        prog = _basket_program(
            cap={"op": "mul", "args": [{"const": "10%"}, {"field": "metric_b"}]},
            cycle_mode="post_cap")
        fields = {
            "metric_b": {"value": "$100M", "grounded": True, "depends_on": ["metric_a"]},
            "metric_a": {"value": "$100M", "grounded": True, "depends_on": ["items"]},
        }
        with self.assertRaises(ProgramCycleError):
            _eval(prog, fields, items=[{"item_id": "i1", "amount": "$3M"}])

    def test_direct_post_cap_item_ref_raises(self):
        from qleric.certify.logic import ProgramCycleError

        prog = _basket_program(
            cap={"op": "mul", "args": [{"const": "10%"}, {"field": "amount"}]},
            cycle_mode="post_cap")
        with self.assertRaises(ProgramCycleError):
            _eval(prog, {}, items=[{"item_id": "i1", "amount": "$3M"}])

    def test_metadata_keys_do_not_false_positive(self):
        prog = _basket_program(
            cap={"op": "mul", "args": [{"const": "10%"}, {"field": "metric"}]},
            cycle_mode="post_cap")
        fields = {"metric": {"value": "$100M", "grounded": True,
                             "depends_on": ["doc_id", "page_number", "item_id"]}}
        out = _eval(prog, fields, items=[{"item_id": "i1", "amount": "$3M",
                                          "doc_id": "d1", "page_number": 1}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")


class TestEdgeHoleBounds(unittest.TestCase):
    ITEMS = [{"item_id": "i1", "amount": "$20M"}, {"item_id": "i2", "amount": "$4M"}]

    def test_negative_hole_cannot_cancel_positive(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "h", "max_amount": -5000000},
                           {"reason": "h2", "max_amount": 6000000}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_negative_amount_expr_hole_blocks(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "h", "amount_expr": {
                        "op": "mul", "args": [{"const": -1}, {"const": "$1M"}]}}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_hole_currency_mismatch_blocks(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "h", "max_amount": 100, "currency": "EUR"}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")

    def test_hole_currency_match_absorbed(self):
        out = _eval(_basket_program(), {}, items=self.ITEMS,
                    holes=[{"reason": "h", "max_amount": 100, "currency": "USD"}])
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")


class TestEdgeItemScaleInvalid(unittest.TestCase):
    def test_zero_scale_fails_closed(self):
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$2M", "scale": 0}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")
        self.assertTrue(any(e.get("code") == "ITEM_SCALE_INVALID"
                            for e in out.get("errors") or []))

    def test_negative_scale_fails_closed(self):
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$2M", "scale": -1000}])
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")


class TestEdgeItemDocGrounding(unittest.TestCase):
    def _docs(self, text, struck_text=None):
        from qleric.documents import Document, Page

        meta = {}
        if struck_text:
            meta["struck_spans"] = [{"page_number": 1, "text": struck_text}]
        doc = Document(format="TXT", pages=[Page(number=1, text=text)], meta=meta)
        return [("d1", doc, "base")]

    def test_unlocated_item_verbatim_blocks(self):
        docs = self._docs("Item $20M recorded here.")
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$20M", "doc_id": "d1",
                            "verbatim": "Item $20M recorded here"},
                           {"item_id": "i2", "amount": "$30M", "doc_id": "d1",
                            "verbatim": "Fabricated $30M not in doc"}],
                    docs=docs)
        self.assertEqual(out["verdict"], "NEEDS_REVIEW")
        self.assertTrue(any(e.get("code") == "UNGROUNDED_ITEM"
                            for e in out.get("errors") or []))
        self.assertEqual(out["baskets"][0]["total"], 20000000.0)

    def test_struck_item_excluded_by_prescan(self):
        docs = self._docs("Item $20M recorded here. Item $30M recorded here.",
                          struck_text="Item $30M recorded here")
        out = _eval(_basket_program(), {},
                    items=[{"item_id": "i1", "amount": "$20M", "doc_id": "d1",
                            "verbatim": "Item $20M recorded here"},
                           {"item_id": "i2", "amount": "$30M", "doc_id": "d1",
                            "verbatim": "Item $30M recorded here"}],
                    docs=docs)
        self.assertEqual(out["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(out["baskets"][0]["total"], 20000000.0)
        self.assertTrue(any(s.get("ref") == "i2" and s.get("source") == "docs_struck_scan_item"
                            for s in out.get("excluded_struck_spans") or []))


if __name__ == "__main__":
    unittest.main()
