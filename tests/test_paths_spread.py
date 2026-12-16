"""Unit tests for Leg 49: Final-Form Credit IR, coupled/path/spread solvers & L5 CEGIS."""
from __future__ import annotations

import unittest

from qleric.documents import Document, Page
from qleric.program import (
    AssumptionSpec,
    LogicError,
    ProgramCycleError,
    apply_assumptions,
    bind_state_facts,
    compile_rule_program,
    evaluate_program,
)
from qleric.solve import (
    solve_interpretation_spread,
    solve_max_capacity,
    solve_optimal_path,
    solve_pro_forma_capacity,
)
from qleric.synth import compile_from_docs


def _doc(text: str) -> Document:
    return Document(format="text", pages=[Page(number=1, text=text)])


class TestFinalFormIR(unittest.TestCase):
    def test_parent_basket_id_alias_and_conflict(self):
        raw = {
            "program_id": "sub1",
            "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_REV", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$700M"}},
                {"basket_id": "B_LC", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$250M"},
                 "parent_basket_id": "B_REV"},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
            ],
        }
        prog = compile_rule_program(raw)
        self.assertEqual(prog.basket_by_id("B_LC").sublimit_of, "B_REV")
        # Idempotent round-trip
        prog2 = compile_rule_program(prog.to_dict())
        self.assertEqual(prog2.to_dict(), prog.to_dict())

        # Conflicting alias raises LogicError
        bad = dict(raw)
        bad["baskets"] = [
            raw["baskets"][0],
            {**raw["baskets"][1], "sublimit_of": "B_REV", "parent_basket_id": "B_OTHER"},
        ]
        with self.assertRaises(LogicError):
            compile_rule_program(bad)

    def test_scopes_tiers_reclassifiable_pro_forma_and_assumptions_roundtrip(self):
        raw = {
            "program_id": "ir49",
            "base_rule": "DENY",
            "assumptions": [
                {"assumption_id": "A1", "default": False, "branches": [False, True],
                 "section_id": "6.04(f)", "verbatim": "may reclassify baskets"},
            ],
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_INV", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$200M"},
                 "from_scope": "core_obligor", "to_scope": "unrestricted",
                 "action_kind": "transfer", "tier": 1, "reclassifiable": True},
                {"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                 "pro_forma": {
                     "var": "x", "currency": "USD",
                     "expr": {"op": "le", "args": [
                         {"op": "div", "args": [
                             {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                             {"field": "ebitda"}]},
                         {"const": 4.5}]},
                 },
                 "when_assumption": "A1"},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_INV"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
                 "basket_id": "B_RATIO", "when_assumption": "A1"},
            ],
        }
        prog = compile_rule_program(raw)
        self.assertEqual(len(prog.assumptions), 1)
        self.assertIsInstance(prog.assumptions[0], AssumptionSpec)
        self.assertEqual(prog.basket_by_id("B_INV").from_scope, "core_obligor")
        self.assertEqual(prog.basket_by_id("B_INV").to_scope, "unrestricted")
        self.assertEqual(prog.basket_by_id("B_INV").tier, 1)
        self.assertTrue(prog.basket_by_id("B_INV").reclassifiable)
        self.assertEqual(compile_rule_program(prog.to_dict()).to_dict(), prog.to_dict())

        # apply_assumptions default (A1=False) prunes B_RATIO & E2
        p_false = apply_assumptions(prog, {"A1": False})
        self.assertIsNone(p_false.basket_by_id("B_RATIO"))
        self.assertEqual(len(p_false.exceptions), 1)
        # A1=True keeps both
        p_true = apply_assumptions(prog, {"A1": True})
        self.assertIsNotNone(p_true.basket_by_id("B_RATIO"))
        self.assertEqual(len(p_true.exceptions), 2)

    def test_unknown_assumption_and_bad_pro_forma_fail_closed(self):
        with self.assertRaises(LogicError):
            compile_rule_program({
                "program_id": "bad_a", "base_rule": "DENY",
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "aggregate_cap": {"const": "$10M"},
                             "when_assumption": "A_MISSING"}],
            })
        with self.assertRaises(LogicError):
            compile_rule_program({
                "program_id": "bad_pf", "base_rule": "DENY",
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "pro_forma": {"var": "x", "expr": {"const": 42}}}],
            })

    def test_bind_state_facts_cross_doc(self):
        state = {
            "schema_version": "7.0",
            "filings": [{"doc_id": "q3.html"}, {"doc_id": "8k.html"}],
            "statements": {
                "q3.html": [{
                    "statement_type": "income_statement",
                    "claims": [
                        {"row_key": "ltm ebitda", "period_key": "2025-09-30",
                         "scaled_value": 100_000_000.0, "currency": "USD",
                         "unit_kind": "currency", "doc_id": "q3.html",
                         "verbatim": "LTM EBITDA $100M", "grounded": True},
                        {"row_key": "drawn revolver", "period_key": "2025-09-30",
                         "scaled_value": 300_000_000.0, "currency": "USD",
                         "unit_kind": "currency", "doc_id": "q3.html",
                         "verbatim": "Drawn Revolver $300M", "grounded": True},
                    ],
                }],
            },
            "facts": {"revolver_cap": {"value": "$700M", "grounded": True}},
        }
        prog = compile_rule_program({
            "program_id": "cd1", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"op": "sub", "args": [
                             {"field": "revolver_cap"}, {"field": "drawn_revolver"}]}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1"}],
        })
        bound = bind_state_facts(prog, state)
        self.assertIn("ltm_ebitda", bound)
        self.assertEqual(bound["drawn_revolver"]["doc_id"], "q3.html")
        sol = solve_max_capacity(prog, bound)
        self.assertAlmostEqual(sol["max_capacity"], 400_000_000.0, delta=1.0)


class TestCoupledPathAndSpreadSolvers(unittest.TestCase):
    def test_coupled_leverage_and_fccr(self):
        prog_lev = compile_rule_program({
            "program_id": "pf_lev", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{
                "basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                "pro_forma": {
                    "var": "x", "currency": "USD",
                    "expr": {"op": "le", "args": [
                        {"op": "div", "args": [
                            {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                            {"field": "ebitda"}]},
                        {"const": 4.5}]},
                },
            }],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B_RATIO"}],
        })
        res = solve_pro_forma_capacity(
            prog_lev, {"debt": "$400M", "ebitda": "$100M"}, "B_RATIO")
        self.assertTrue(res["ok"] and res["verified"] and res["feasible"])
        self.assertAlmostEqual(res["binding_cap"], 50_000_000.0, delta=1e4)

        # Already breached -> 0
        res0 = solve_pro_forma_capacity(
            prog_lev, {"debt": "$500M", "ebitda": "$100M"}, "B_RATIO")
        self.assertFalse(res0["feasible"])
        self.assertEqual(res0["binding_cap"], 0.0)

        # FCCR: ebitda / (interest + 0.08 * x) >= 2.0 => 100 / (30 + 0.08x) >= 2 => x <= 250M
        prog_fccr = compile_rule_program({
            "program_id": "pf_fccr", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{
                "basket_id": "B_FCCR", "cycle_mode": "pre_cap",
                "pro_forma": {
                    "var": "x", "currency": "USD",
                    "expr": {"op": "ge", "args": [
                        {"op": "div", "args": [
                            {"field": "ebitda"},
                            {"op": "add", "args": [
                                {"field": "interest"},
                                {"op": "mul", "args": [{"const": 0.08}, {"field": "x"}]}]}]},
                        {"const": 2.0}]},
                },
            }],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B_FCCR"}],
        })
        rf = solve_pro_forma_capacity(
            prog_fccr, {"ebitda": "$100M", "interest": "$30M"}, "B_FCCR")
        self.assertTrue(rf["verified"])
        self.assertAlmostEqual(rf["binding_cap"], 250_000_000.0, delta=5e4)

    def test_cycle_still_raises_program_cycle_error(self):
        prog = compile_rule_program({
            "program_id": "cyc", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "post_cap",
                         "aggregate_cap": {"field": "ebitda"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1"}],
        })
        with self.assertRaises(ProgramCycleError):
            evaluate_program(
                prog, {"ebitda": "$100M"},
                derived_specs=[{"name": "ebitda", "expr": {"op": "add", "args": [
                    {"field": "ebitda"}, {"const": "$1M"}]}}],
            )

    def test_sublimit_zero_double_count(self):
        prog = compile_rule_program({
            "program_id": "sub_ndc", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_REV", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$700M"}},
                {"basket_id": "B_LC", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$250M"}, "parent_basket_id": "B_REV"},
                {"basket_id": "B_SWING", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$100M"}, "parent_basket_id": "B_LC"},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
                {"exception_id": "E3", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_SWING"},
            ],
        })
        s1 = solve_max_capacity(prog, {})
        s2 = solve_optimal_path(prog, {})
        self.assertAlmostEqual(s1["max_capacity"], 700_000_000.0, delta=1.0)
        self.assertAlmostEqual(s2["max_capacity"], 700_000_000.0, delta=1.0)
        self.assertTrue(s2["witness_verified"])

    def test_jcrew_dropdown_and_impossibility_certificate(self):
        prog = compile_rule_program({
            "program_id": "dropdown", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_INV", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$200M"},
                 "from_scope": "core_obligor", "to_scope": "unrestricted",
                 "action_kind": "transfer"},
                {"basket_id": "B_UNRES_DEBT", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$500M"},
                 "to_scope": "unrestricted", "tier": 1,
                 "requires_scope_capacity": "unrestricted"},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_INV"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_UNRES_DEBT"},
            ],
        })
        res = solve_optimal_path(prog, {}, objective_scope="unrestricted", target_amount=350_000_000.0)
        self.assertAlmostEqual(res["objective_capacity"], 200_000_000.0, delta=1.0)
        self.assertEqual([s["action"] for s in res["steps"]], ["transfer", "incur"])
        self.assertTrue(res["witness_verified"])
        self.assertTrue(res["impossible"])
        self.assertAlmostEqual(res["impossibility_certificate"]["shortfall"], 150_000_000.0, delta=1.0)

    def test_serta_reclassification_path(self):
        prog = compile_rule_program({
            "program_id": "reclass", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_FIX", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$100M"}, "reclassifiable": True},
                {"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                 "pro_forma": {
                     "var": "x", "currency": "USD",
                     "expr": {"op": "le", "args": [
                         {"op": "div", "args": [
                             {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                             {"field": "ebitda"}]},
                         {"const": 4.5}]},
                 }},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_FIX"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_RATIO"},
            ],
        })
        res = solve_optimal_path(prog, {"debt": "$350M", "ebitda": "$100M"})
        self.assertAlmostEqual(res["max_capacity"], 200_000_000.0, delta=2e4)
        self.assertTrue(res["witness_verified"])

    def test_interpretation_spread_matrix(self):
        prog = compile_rule_program({
            "program_id": "spread1", "base_rule": "DENY",
            "assumptions": [
                {"assumption_id": "A1", "default": False, "section_id": "6.04(f)",
                 "verbatim": "additional permitted basket $180M"},
                {"assumption_id": "A2", "default": False, "section_id": "1.01",
                 "verbatim": "IP transfer carve-out $70M"},
            ],
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_BASE", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$175M"}},
                {"basket_id": "B_A1", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$180M"},
                 "when_assumption": "A1"},
                {"basket_id": "B_A2", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$70M"},
                 "when_assumption": "A2"},
            ],
            "exceptions": [
                {"exception_id": "E0", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_BASE"},
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_A1",
                 "when_assumption": "A1"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_A2",
                 "when_assumption": "A2"},
            ],
        })
        sp = solve_interpretation_spread(prog, {})
        self.assertTrue(sp["ok"] and sp["exhaustive"])
        self.assertAlmostEqual(sp["min_value"], 175_000_000.0, delta=1.0)
        self.assertAlmostEqual(sp["max_value"], 425_000_000.0, delta=1.0)
        self.assertAlmostEqual(sp["total_spread"], 250_000_000.0, delta=1.0)
        self.assertEqual([x["assumption_id"] for x in sp["per_assumption_impact"]], ["A1", "A2"])
        self.assertAlmostEqual(sp["per_assumption_impact"][0]["marginal_spread"], 180_000_000.0, delta=1.0)
        self.assertLess(sp["wall_ms"], 50.0)


class TestL5CEGISLoop(unittest.TestCase):
    def test_cegis_catches_sublimit_double_count_and_repairs(self):
        doc = _doc(
            "Section 2.01 Revolving Credit Facility up to $700,000,000. "
            "Section 2.04 Letter of Credit sublimit of $250,000,000 included within the revolving commitment."
        )
        calls = [0]

        def proposer(*_args, **_kw):
            calls[0] += 1
            b_lc = {"basket_id": "B_LC", "cycle_mode": "pre_cap",
                    "aggregate_cap": {"field": "lc_cap"},
                    "label": "Letter of Credit sublimit of $250,000,000 included within the revolving commitment"}
            if calls[0] >= 2:
                b_lc["sublimit_of"] = "B_REV"
            return {
                "rule_program": {
                    "program_id": "cegis_sub", "base_rule": "DENY",
                    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                    "baskets": [
                        {"basket_id": "B_REV", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "rev_cap"},
                         "label": "Revolving Credit Facility up to $700,000,000"},
                        b_lc,
                    ],
                    "exceptions": [
                        {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
                        {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
                    ],
                },
                "bindings": {
                    "rev_cap": {"value": "$700,000,000", "verbatim": "Revolving Credit Facility up to $700,000,000"},
                    "lc_cap": {"value": "$250,000,000", "verbatim": "Letter of Credit sublimit of $250,000,000 included within the revolving commitment"},
                },
            }

        res = compile_from_docs(doc, "max revolver and LC capacity", proposer_fn=proposer)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertTrue(any(d["code"] == "SUBLIMIT_DOUBLE_COUNT" for d in res.diagnostics_history[0]))
        self.assertAlmostEqual(solve_max_capacity(res.program, res.facts)["max_capacity"], 700_000_000.0, delta=1.0)

    def test_cegis_catches_fabricated_assumption_and_repairs(self):
        doc = _doc("Section 6.04(f) General Basket of $50,000,000 may be reclassified at borrower option.")
        calls = [0]

        def proposer(*_args, **_kw):
            calls[0] += 1
            verb = "fabricated non-existent ambiguity text" if calls[0] == 1 \
                else "may be reclassified at borrower option"
            return {
                "rule_program": {
                    "program_id": "cegis_a", "base_rule": "DENY",
                    "assumptions": [{"assumption_id": "A1", "default": False,
                                     "section_id": "6.04(f)", "verbatim": verb}],
                    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                    "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                                 "aggregate_cap": {"field": "b1_cap"}}],
                    "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                    "conditions": ["C1"], "basket_id": "B1"}],
                },
                "bindings": {
                    "b1_cap": {"value": "$50,000,000", "verbatim": "General Basket of $50,000,000"},
                },
            }

        res = compile_from_docs(doc, "general basket capacity", proposer_fn=proposer)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertTrue(any(d["code"] == "UNGROUNDED_ASSUMPTION" for d in res.diagnostics_history[0]))

    def test_cegis_catches_unbounded_leakage_and_repairs(self):
        doc = _doc("Section 6.01 Permitted Debt not to exceed $50,000,000 in aggregate.")
        calls = [0]

        def proposer(*_args, **_kw):
            calls[0] += 1
            if calls[0] == 1:
                return {
                    "rule_program": {
                        "program_id": "cegis_unb", "base_rule": "DENY",
                        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                        "baskets": [],
                        "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                        "conditions": ["C1"], "basket_id": None,
                                        "label": "Permitted Debt not to exceed $50,000,000 in aggregate"}],
                    },
                    "bindings": {
                        "cap1": {"value": "$50,000,000", "verbatim": "not to exceed $50,000,000 in aggregate"},
                    },
                }
            return {
                "rule_program": {
                    "program_id": "cegis_unb", "base_rule": "DENY",
                    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                    "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                                 "aggregate_cap": {"field": "cap1"}}],
                    "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                    "conditions": ["C1"], "basket_id": "B1",
                                    "label": "Permitted Debt not to exceed $50,000,000 in aggregate"}],
                },
                "bindings": {
                    "cap1": {"value": "$50,000,000", "verbatim": "not to exceed $50,000,000 in aggregate"},
                },
            }

        res = compile_from_docs(doc, "max permitted debt", proposer_fn=proposer)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertTrue(any(d["code"] == "UNBOUNDED_LEAKAGE_COUNTEREXAMPLE" for d in res.diagnostics_history[0]))


if __name__ == "__main__":
    unittest.main()
