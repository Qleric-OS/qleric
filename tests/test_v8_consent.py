"""v8 Slice 2: governance & consent-threshold solver."""
from __future__ import annotations

import time
import unittest

from qleric.program import GovernanceRuleSpec, LogicError, compile_rule_program
from qleric.solve import SolveError, solve_consent_requirements
from qleric.state import IssuerState
from qleric.surface import stress_state


def _two_programs():
    credit = {
        "program_id": "credit_fac",
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{"basket_id": "B_LIEN", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"const": 250.0}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                        "conditions": ["C1"], "basket_id": "B_LIEN"}],
        "assumptions": [
            {"assumption_id": "A_OMP", "default": False, "branches": [False, True]},
        ],
        "governance_rules": [
            {"rule_id": "G_DEFAULT", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.10", "verbatim": "amendments require Required Lenders"},
            {"rule_id": "G_TIER", "threshold_pct": 100.0,
             "scope_tags": ["tier_subordination", "maturity_extension"],
             "bypass_assumption": "A_OMP",
             "section_id": "9.10(b)(ii)",
             "verbatim": "no amendment may subordinate liens without each lender"},
            {"rule_id": "G_LIEN", "threshold_pct": 66.7,
             "scope_tags": ["lien_release"], "target_ids": ["B_LIEN"],
             "section_id": "9.10(b)(v)", "verbatim": "release of all collateral"},
        ],
    }
    notes = {
        "program_id": "notes_ind",
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{"basket_id": "B_RP", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"const": 180.0}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                        "conditions": ["C1"], "basket_id": "B_RP"}],
        "governance_rules": [
            {"rule_id": "N_DEFAULT", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.02", "verbatim": "majority in principal amount"},
            {"rule_id": "N_PAY", "threshold_pct": 100.0,
             "scope_tags": ["payment_terms"],
             "section_id": "9.02(2)",
             "verbatim": "without consent of each holder affected"},
        ],
    }
    return {"credit_fac": credit, "notes_ind": notes}


MIXED_CHANGES = [
    {"program_id": "credit_fac", "kind": "cap_edit", "target_id": "B_LIEN",
     "tags": ["cap_edit"]},
    {"program_id": "credit_fac", "kind": "structure",
     "tags": ["tier_subordination", "maturity_extension"]},
    {"program_id": "notes_ind", "kind": "payment_terms", "tags": ["payment_terms"]},
    {"program_id": "notes_ind", "kind": "cap_edit", "target_id": "B_RP",
     "tags": ["cap_edit"]},
]


class TestGovernanceIR(unittest.TestCase):
    def test_compile_rejects_bad_rules(self):
        def raw(rules):
            return {"program_id": "x", "base_rule": "DENY", "governance_rules": rules}
        with self.assertRaises(LogicError):  # threshold out of range
            compile_rule_program(raw([{"rule_id": "G", "threshold_pct": 101.0}]))
        with self.assertRaises(LogicError):  # two defaults
            compile_rule_program(raw([
                {"rule_id": "G1", "threshold_pct": 50.1, "is_default": True},
                {"rule_id": "G2", "threshold_pct": 50.1, "is_default": True}]))
        with self.assertRaises(LogicError):  # default with scope tags
            compile_rule_program(raw([
                {"rule_id": "G", "threshold_pct": 50.1, "is_default": True,
                 "scope_tags": ["cap_edit"]}]))
        with self.assertRaises(LogicError):  # bypass names undeclared assumption
            compile_rule_program(raw([
                {"rule_id": "G", "threshold_pct": 100.0,
                 "bypass_assumption": "A_MISSING"}]))

    def test_roundtrip_and_omit_empty(self):
        plain = compile_rule_program({"program_id": "p", "base_rule": "DENY"})
        self.assertNotIn("governance_rules", plain.to_dict())
        prog = compile_rule_program(_two_programs()["credit_fac"])
        self.assertIsInstance(prog.governance_rules[1], GovernanceRuleSpec)
        self.assertEqual(prog.governance_rules[0].threshold_pct, 50.1)
        self.assertEqual(compile_rule_program(prog.to_dict()).to_dict(), prog.to_dict())


class TestConsentSolver(unittest.TestCase):
    def test_mixed_transaction_elevated_gates(self):
        res = solve_consent_requirements(_two_programs(), MIXED_CHANGES)
        self.assertTrue(res["ok"])
        self.assertEqual(res["max_threshold_pct"], 100.0)
        credit = res["per_instrument"]["credit_fac"]
        notes = res["per_instrument"]["notes_ind"]
        self.assertEqual(credit["required_threshold_pct"], 100.0)
        self.assertEqual(notes["required_threshold_pct"], 100.0)
        self.assertEqual([c["rule_id"] for c in credit["changes"]],
                         ["G_DEFAULT", "G_TIER"])
        self.assertEqual(credit["changes"][0]["required_threshold_pct"], 50.1)
        self.assertEqual(credit["changes"][0]["is_default_fallback"], True)
        self.assertEqual([c["rule_id"] for c in notes["changes"]],
                         ["N_PAY", "N_DEFAULT"])
        gates = {(g["program_id"], g["rule_id"]) for g in res["elevated_gates"]}
        self.assertEqual(gates, {("credit_fac", "G_TIER"), ("notes_ind", "N_PAY")})
        tier = next(g for g in res["elevated_gates"] if g["rule_id"] == "G_TIER")
        self.assertEqual(tier["section_id"], "9.10(b)(ii)")
        self.assertIn("each lender", tier["verbatim"])
        self.assertEqual(res["unresolved_changes"], [])

    def test_bypass_sensitivity_both_directions(self):
        progs = _two_programs()
        changes = [MIXED_CHANGES[1]]
        off = solve_consent_requirements(progs, changes, assumptions={"A_OMP": False})
        self.assertEqual(off["per_instrument"]["credit_fac"]["changes"][0]
                         ["required_threshold_pct"], 100.0)
        sens = off["bypass_sensitivity"][0]
        self.assertEqual(sens["rule_id"], "G_TIER")
        self.assertEqual(sens["current_value"], False)
        self.assertEqual(sens["threshold_now"], 100.0)
        self.assertEqual(sens["threshold_if_toggled"], 50.1)
        self.assertTrue(sens["drops_gate"])

        on = solve_consent_requirements(progs, changes, assumptions={"A_OMP": True})
        self.assertEqual(on["per_instrument"]["credit_fac"]["changes"][0]
                         ["required_threshold_pct"], 50.1)
        gate = on["elevated_gates"][0]
        self.assertEqual(gate["threshold_pct"], 100.0)
        self.assertEqual(gate["eff_threshold_pct"], 50.1)
        self.assertTrue(gate["bypass_active"])
        sens_on = on["bypass_sensitivity"][0]
        self.assertEqual(sens_on["threshold_now"], 50.1)
        self.assertEqual(sens_on["threshold_if_toggled"], 100.0)
        self.assertFalse(sens_on["drops_gate"])

    def test_target_specific_rule(self):
        progs = _two_programs()
        hit = solve_consent_requirements(progs, [
            {"program_id": "credit_fac", "kind": "lien_release",
             "target_id": "B_LIEN", "tags": ["lien_release"]}])
        change = hit["per_instrument"]["credit_fac"]["changes"][0]
        self.assertEqual(change["rule_id"], "G_LIEN")
        self.assertEqual(change["required_threshold_pct"], 66.7)
        miss = solve_consent_requirements(progs, [
            {"program_id": "credit_fac", "kind": "lien_release",
             "target_id": "B_OTHER", "tags": ["lien_release"]}])
        miss_change = miss["per_instrument"]["credit_fac"]["changes"][0]
        self.assertEqual(miss_change["rule_id"], "G_DEFAULT")
        self.assertEqual(miss_change["required_threshold_pct"], 50.1)

    def test_bypassed_100_loses_to_unbypassed_667(self):
        # Regression: winner is picked by effective threshold; a bypassed
        # 100% rule must not discard an un-bypassed 66.7% rule.
        progs = {"stacked": {
            "program_id": "stacked", "base_rule": "DENY",
            "assumptions": [{"assumption_id": "A_BYP", "default": False,
                             "branches": [False, True]}],
            "governance_rules": [
                {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True},
                {"rule_id": "G_100", "threshold_pct": 100.0,
                 "scope_tags": ["structure_change"], "bypass_assumption": "A_BYP",
                 "section_id": "9.10(b)", "verbatim": "each lender consent"},
                {"rule_id": "G_667", "threshold_pct": 66.7,
                 "scope_tags": ["structure_change"],
                 "section_id": "9.10(c)", "verbatim": "two thirds consent"},
            ]}}
        changes = [{"program_id": "stacked", "kind": "structure_change",
                    "tags": ["structure_change"]}]
        on = solve_consent_requirements(progs, changes, assumptions={"A_BYP": True})
        res = on["per_instrument"]["stacked"]["changes"][0]
        self.assertEqual(res["required_threshold_pct"], 66.7)
        self.assertEqual(res["rule_id"], "G_667")
        self.assertEqual({g["rule_id"] for g in on["elevated_gates"]},
                         {"G_100", "G_667"})
        gate100 = next(g for g in on["elevated_gates"] if g["rule_id"] == "G_100")
        self.assertEqual(gate100["eff_threshold_pct"], 50.1)
        self.assertTrue(gate100["bypass_active"])
        sens = on["bypass_sensitivity"][0]
        self.assertEqual((sens["threshold_now"], sens["threshold_if_toggled"]),
                         (50.1, 100.0))
        self.assertFalse(sens["drops_gate"])
        off = solve_consent_requirements(progs, changes, assumptions={"A_BYP": False})
        res_off = off["per_instrument"]["stacked"]["changes"][0]
        self.assertEqual(res_off["required_threshold_pct"], 100.0)
        self.assertEqual(res_off["rule_id"], "G_100")
        self.assertTrue(off["bypass_sensitivity"][0]["drops_gate"])

    def test_bypass_without_default_does_not_lower(self):
        # Regression: with no default rule, an active bypass branch lowers
        # nothing and must not be reported as bypass_active.
        progs = {"nodef": {
            "program_id": "nodef", "base_rule": "DENY",
            "assumptions": [{"assumption_id": "A_BYP", "default": False,
                             "branches": [False, True]}],
            "governance_rules": [
                {"rule_id": "G_100", "threshold_pct": 100.0,
                 "scope_tags": ["special"], "bypass_assumption": "A_BYP"}]}}
        changes = [{"program_id": "nodef", "kind": "special", "tags": ["special"]}]
        res = solve_consent_requirements(progs, changes, assumptions={"A_BYP": True})
        change = res["per_instrument"]["nodef"]["changes"][0]
        self.assertEqual(change["required_threshold_pct"], 100.0)
        gate = res["elevated_gates"][0]
        self.assertEqual(gate["eff_threshold_pct"], 100.0)
        self.assertFalse(gate["bypass_active"])
        sens = res["bypass_sensitivity"][0]
        self.assertEqual((sens["threshold_now"], sens["threshold_if_toggled"]),
                         (100.0, 100.0))
        self.assertFalse(sens["drops_gate"])

    def test_strict_fail_closed_and_lenient_unresolved(self):
        progs = {"bare": {"program_id": "bare", "base_rule": "DENY",
                          "governance_rules": [
                              {"rule_id": "G_SPEC", "threshold_pct": 66.7,
                               "scope_tags": ["special_edit"]}]}}
        changes = [{"program_id": "bare", "kind": "cap_edit", "tags": ["cap_edit"]}]
        with self.assertRaises(SolveError):
            solve_consent_requirements(progs, changes)
        lenient = solve_consent_requirements(progs, changes, strict=False)
        self.assertEqual(lenient["unresolved_changes"], [0])
        res = lenient["per_instrument"]["bare"]["changes"][0]
        self.assertIsNone(res["rule_id"])
        self.assertIsNone(res["required_threshold_pct"])
        self.assertIsNone(lenient["max_threshold_pct"])

    def test_unknown_program_in_change_fails(self):
        with self.assertRaises(SolveError):
            solve_consent_requirements(_two_programs(), [
                {"program_id": "nope", "kind": "cap_edit", "tags": []}])


class TestConsentSurfaceAndPerf(unittest.TestCase):
    def test_stress_state_consent_op(self):
        state = IssuerState.from_dict({
            "schema_version": "7.1",
            "programs": _two_programs(),
            "facts": {},
        })
        out = stress_state(state, op="consent", proposed_changes=MIXED_CHANGES)
        self.assertTrue(out["ok"])
        self.assertEqual(out["op"], "consent")
        self.assertEqual(out["max_threshold_pct"], 100.0)
        self.assertEqual(out["per_instrument"]["credit_fac"]
                         ["required_threshold_pct"], 100.0)
        self.assertNotIn("wall_ms", out)
        bypassed = stress_state(state, op="consent", proposed_changes=MIXED_CHANGES,
                                assumptions={"A_OMP": True})
        self.assertEqual(bypassed["per_instrument"]["credit_fac"]
                         ["required_threshold_pct"], 50.1)
        missing = stress_state(state, op="consent")
        self.assertFalse(missing["ok"])

    def test_consent_under_5ms(self):
        progs = _two_programs()
        best = None
        for _ in range(5):
            t0 = time.perf_counter()
            solve_consent_requirements(progs, MIXED_CHANGES)
            elapsed = (time.perf_counter() - t0) * 1000.0
            best = elapsed if best is None else min(best, elapsed)
        self.assertLess(best, 5.0, f"consent solve best={best:.2f}ms")


if __name__ == "__main__":
    unittest.main()
