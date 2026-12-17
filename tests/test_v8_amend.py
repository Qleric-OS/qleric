"""v8 Slice 3: inverse redline / minimal surgical amendment synthesis."""
from __future__ import annotations

import time
import unittest

from qleric.solve import solve_minimal_amendment, solve_multi_instrument_stack
from qleric.state import IssuerState
from qleric.surface import stress_state
from qleric.synth.redline import render_redline


def _prog(pid, baskets, **kw):
    raw = {"program_id": pid, "base_rule": "DENY",
           "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
           "baskets": baskets,
           "exceptions": [{"exception_id": f"E_{b['basket_id']}", "effect": "ALLOW",
                           "conditions": ["C1"], "basket_id": b["basket_id"],
                           **({"when_assumption": b["when_assumption"]} if b.get("when_assumption") else {})}
                          for b in baskets]}
    raw.update(kw)
    return raw


def _cap_prog(pid, bid, cap, **kw):
    return _prog(pid, [{"basket_id": bid, "cycle_mode": "pre_cap",
                        "aggregate_cap": {"const": cap}}], **kw)


_LEV = {"op": "le", "args": [{"op": "div", "args": [
    {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
    {"field": "ebitda"}]}, {"const": 4.5}]}
_FACTS = {"debt": "$40", "ebitda": "$10"}


def _two_blocked():
    credit = _cap_prog(
        "credit", "B_CAP", 100.0,
        governance_rules=[{"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                           "section_id": "9.10", "verbatim": "majority lenders"}])
    notes = _prog(
        "notes", [{"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                   "pro_forma": {"var": "x", "currency": "USD", "expr": _LEV}}],
        governance_rules=[{"rule_id": "N_DEF", "threshold_pct": 50.1, "is_default": True,
                           "section_id": "9.02", "verbatim": "majority holders"}])
    return {"credit": credit, "notes": notes}


def _ceiling(limit):
    return {"label": "hard_ceiling", "expr": {"op": "le", "args": [
        {"op": "div", "args": [{"op": "add", "args": [
            {"field": "debt"}, {"field": "target_amount"}]}, {"field": "ebitda"}]},
        {"const": limit}]}}


class TestAmendTwoInstrument(unittest.TestCase):
    def test_cap_bump_plus_ratio_tweak_verified(self):
        progs = _two_blocked()
        before = solve_multi_instrument_stack(progs, _FACTS, target_amount=150.0)
        self.assertFalse(before["target_feasible"])
        res = solve_minimal_amendment(progs, _FACTS, target_amount=150.0)
        self.assertTrue(res["ok"])
        self.assertTrue(res["verified"])
        self.assertTrue(res["feasible"])
        self.assertFalse(res["already_feasible"])
        self.assertEqual(res["max_threshold_pct"], 50.1)
        self.assertGreaterEqual(res["new_stack_capacity"], 150.0)
        by_kind = {e["kind"]: e for e in res["edits"]}
        self.assertEqual(set(by_kind), {"cap_increase", "ratio_relaxation"})
        cap = by_kind["cap_increase"]
        self.assertEqual((cap["program_id"], cap["target_id"]), ("credit", "B_CAP"))
        self.assertEqual((cap["old_value"], cap["new_value"], cap["delta"]), (100.0, 150.0, 50.0))
        ratio = by_kind["ratio_relaxation"]
        self.assertEqual((ratio["program_id"], ratio["target_id"]), ("notes", "B_RATIO"))
        # lhs(150) = (40 + 150) / 10 = 19.0 exactly.
        self.assertEqual(ratio["old_value"], 4.5)
        self.assertAlmostEqual(ratio["new_value"], 19.0)
        # Closed loop: re-solving the amended stack clears the target.
        after = solve_multi_instrument_stack(
            res["amended_programs"], _FACTS, target_amount=150.0)
        self.assertTrue(after["target_feasible"])
        self.assertAlmostEqual(after["stack_max_capacity"], res["new_stack_capacity"], places=3)

    def test_headroom_is_exact(self):
        res = solve_minimal_amendment(
            {"credit": _two_blocked()["credit"]}, {}, target_amount=100.0, min_headroom=25.0)
        self.assertTrue(res["verified"])
        self.assertEqual(res["required_amount"], 125.0)
        self.assertEqual(len(res["edits"]), 1)
        edit = res["edits"][0]
        self.assertEqual(edit["kind"], "cap_increase")
        self.assertEqual(edit["delta"], 25.0)
        self.assertEqual(edit["new_value"], 125.0)
        self.assertEqual(res["new_stack_capacity"], 125.0)

    def test_already_feasible(self):
        res = solve_minimal_amendment(
            {"credit": _cap_prog("credit", "B_CAP", 500.0)}, {}, target_amount=200.0)
        self.assertTrue(res["already_feasible"])
        self.assertTrue(res["verified"])
        self.assertEqual(res["edits"], [])
        self.assertEqual(res["new_stack_capacity"], 500.0)


class TestGovernancePreference(unittest.TestCase):
    def _gov_prog(self):
        return _prog(
            "gov",
            [{"basket_id": "B_OK", "cycle_mode": "pre_cap", "aggregate_cap": {"const": 100.0}},
             {"basket_id": "B_SACRED", "cycle_mode": "pre_cap", "aggregate_cap": {"const": 100.0}}],
            governance_rules=[
                {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                 "section_id": "9.10", "verbatim": "majority lenders"},
                {"rule_id": "G_SACRED", "threshold_pct": 100.0, "scope_tags": ["cap_edit"],
                 "target_ids": ["B_SACRED"], "section_id": "9.10(b)(ii)",
                 "verbatim": "without consent of each lender affected"},
            ])

    def test_majority_cap_bump_beats_sacred_edit(self):
        # Either basket bumped by +50 clears 250 (100+100=200); the sacred
        # basket's 100% gate must lose to the 50.1% default gate.
        res = solve_minimal_amendment({"gov": self._gov_prog()}, {}, target_amount=250.0)
        self.assertTrue(res["verified"])
        self.assertEqual(res["max_threshold_pct"], 50.1)
        self.assertEqual(len(res["edits"]), 1)
        edit = res["edits"][0]
        self.assertEqual(edit["kind"], "cap_increase")
        self.assertEqual(edit["target_id"], "B_OK")
        self.assertEqual(edit["required_threshold_pct"], 50.1)
        self.assertEqual(edit["new_value"], 150.0)


class TestProtectedInvariants(unittest.TestCase):
    def test_hard_leverage_ceiling_refuses(self):
        # (40 + 150) / 10 = 19.0 > 4.5 ceiling: no capacity-clearing edit
        # set may be emitted even though a ratio relaxation could clear.
        res = solve_minimal_amendment(
            {"notes": _two_blocked()["notes"]}, _FACTS, target_amount=150.0,
            protected_invariants=[_ceiling(4.5)])
        self.assertFalse(res["verified"])
        self.assertFalse(res["feasible"])
        self.assertEqual(res["edits"], [])
        self.assertIsNone(res["new_stack_capacity"])
        self.assertFalse(res["protected_invariants_ok"])
        self.assertIn("hard_ceiling", res["impossibility_reason"])

    def test_ceiling_with_room_allows(self):
        res = solve_minimal_amendment(
            {"notes": _two_blocked()["notes"]}, _FACTS, target_amount=15.0,
            protected_invariants=[_ceiling(20.0)])
        self.assertTrue(res["verified"])
        self.assertTrue(res["protected_invariants_ok"])
        self.assertGreaterEqual(res["new_stack_capacity"], 15.0)


class TestWindowAndAssumptionEdits(unittest.TestCase):
    def test_window_extend(self):
        prog = {
            "program_id": "winp", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "temporal_windows": [{"window_id": "W1", "field": "m", "as_of": "2024-01-01",
                                  "valid_from": "2024-01-01", "valid_to": "2024-12-31",
                                  "label": "availability window"}],
            "baskets": [{"basket_id": "B_W", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"const": 300.0}, "temporal_window_id": "W1"}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B_W"}],
        }
        res = solve_minimal_amendment({"winp": prog}, {}, target_amount=200.0,
                                      valid_as_of="2025-06-01")
        self.assertTrue(res["verified"])
        self.assertEqual(res["new_stack_capacity"], 300.0)
        self.assertEqual(len(res["edits"]), 1)
        edit = res["edits"][0]
        self.assertEqual(edit["kind"], "window_extend")
        self.assertEqual(edit["target_id"], "W1")
        self.assertEqual(edit["old_value"], "2024-12-31")
        self.assertGreater(edit["new_value"], "2025-06-01")

    def test_assumption_confirm(self):
        prog = _prog(
            "asmp",
            [{"basket_id": "B_LO", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": 100.0}, "when_assumption": "!A1"},
             {"basket_id": "B_HI", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": 300.0}, "when_assumption": "A1"}],
            assumptions=[{"assumption_id": "A1", "default": False, "branches": [False, True],
                          "section_id": "1.01", "verbatim": "interpretation branch"}])
        res = solve_minimal_amendment({"asmp": prog}, {}, target_amount=250.0)
        self.assertTrue(res["verified"])
        self.assertEqual(res["new_stack_capacity"], 300.0)
        edits = [e for e in res["edits"] if e["kind"] == "assumption_confirm"]
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["target_id"], "A1")
        self.assertEqual((edits[0]["old_value"], edits[0]["new_value"]), (False, True))


class TestEdgeKinds(unittest.TestCase):
    def test_coverage_ratio_relaxation_lowers_threshold(self):
        fccr = {"op": "ge", "args": [{"op": "div", "args": [
            {"field": "ebitda"},
            {"op": "add", "args": [{"field": "interest"},
                                   {"op": "mul", "args": [{"const": 0.08}, {"field": "x"}]}]}]},
            {"const": 2.0}]}
        prog = _prog("f", [{"basket_id": "B_FCCR", "cycle_mode": "pre_cap",
                            "pro_forma": {"var": "x", "currency": "USD", "expr": fccr}}])
        res = solve_minimal_amendment(
            {"f": prog}, {"ebitda": "$100", "interest": "$30"}, target_amount=400.0)
        self.assertTrue(res["verified"])
        self.assertGreaterEqual(res["new_stack_capacity"], 400.0)
        self.assertEqual(len(res["edits"]), 1)
        edit = res["edits"][0]
        self.assertEqual(edit["kind"], "ratio_relaxation")
        self.assertAlmostEqual(edit["new_value"], 100.0 / 62.0, places=5)

    def test_nonconstant_cap_wrapped_exactly(self):
        prog = _prog("m", [{"basket_id": "B_M", "cycle_mode": "post_cap",
                            "aggregate_cap": {"op": "mul", "args": [
                                {"const": 2.0}, {"field": "adj"}]}}])
        res = solve_minimal_amendment({"m": prog}, {"adj": 100.0}, target_amount=250.0)
        self.assertTrue(res["verified"])
        self.assertEqual(res["new_stack_capacity"], 250.0)
        edit = res["edits"][0]
        self.assertEqual((edit["old_value"], edit["new_value"], edit["delta"]), (200.0, 250.0, 50.0))

    def test_bad_targets_fail_closed(self):
        from qleric.solve import SolveError

        prog = _cap_prog("m", "B_M", 100.0)
        for bad in (None, -1.0, "x", True):
            with self.assertRaises(SolveError):
                solve_minimal_amendment({"m": prog}, {}, target_amount=bad)


class TestSurfaceRedlinePerf(unittest.TestCase):
    def test_stress_state_amend_op(self):
        state = IssuerState.from_dict({
            "schema_version": "7.1", "programs": _two_blocked(), "facts": _FACTS})
        out = stress_state(state, op="amend", target_amount=150.0)
        self.assertTrue(out["ok"])
        self.assertEqual(out["op"], "amend")
        self.assertTrue(out["verified"])
        self.assertGreaterEqual(out["new_stack_capacity"], 150.0)
        self.assertNotIn("wall_ms", out)
        missing = stress_state(state, op="amend")
        self.assertFalse(missing["ok"])
        bad = stress_state(state, op="amend", target_amount=10.0, program_ids=["nope"])
        self.assertFalse(bad["ok"])

    def test_redline_renders_verified_and_refuses_unverified(self):
        progs = _two_blocked()
        res = solve_minimal_amendment(progs, _FACTS, target_amount=150.0)
        self.assertTrue(res["verified"])
        line = render_redline(res, programs=progs)
        self.assertTrue(line["ok"])
        self.assertTrue(line["fidelity"]["ok"])
        self.assertEqual(line["edit_count"], 2)
        self.assertIn("150", line["text"])
        self.assertIn("19", line["text"])
        refused = render_redline(
            {"verified": False, "edits": res["edits"]}, programs=progs)
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["redlines"], [])

    def test_amend_under_20ms(self):
        progs = _two_blocked()
        best = None
        for _ in range(5):
            t0 = time.perf_counter()
            solve_minimal_amendment(progs, _FACTS, target_amount=150.0)
            elapsed = (time.perf_counter() - t0) * 1000.0
            best = elapsed if best is None else min(best, elapsed)
        self.assertLess(best, 20.0, f"amend solve best={best:.2f}ms")


if __name__ == "__main__":
    unittest.main()
