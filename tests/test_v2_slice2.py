"""v2 Slice 2: safe auto-bind, stacking_order, CS-wired cascades, LME paths."""
from __future__ import annotations

import unittest

import pytest

from qleric.solve import (
    SAFE_AUTO_BIND_FIELDS,
    SolveError,
    capital_structure_summary,
    solve_consent_requirements,
    solve_lme_path,
    solve_minimal_amendment,
    solve_multi_instrument_stack,
    solve_optimal_path,
)
from qleric.state import IssuerState, statements_from_claims
from qleric.surface import _bind_program_statement_facts, solve_docs, stress_state


def _prog(pid, baskets, **kw):
    raw = {
        "program_id": pid, "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": baskets,
        "exceptions": [{"exception_id": f"E_{b['basket_id']}", "effect": "ALLOW",
                        "conditions": ["C1"], "basket_id": b["basket_id"],
                        **({"when_assumption": b["when_assumption"]} if b.get("when_assumption") else {})}
                       for b in baskets],
    }
    raw.update(kw)
    return raw


def _basket(bid, cap=None, **kw):
    b = {"basket_id": bid, "cycle_mode": "pre_cap"}
    if cap is not None:
        b["aggregate_cap"] = cap
    b.update(kw)
    return b


def _state_with_claims(rows, programs=None, **kw):
    data = {
        "schema_version": "7.1",
        "statements": {"fy24": statements_from_claims("fy24", rows)},
        "programs": programs or {},
        "facts": kw.pop("facts", {}),
    }
    data.update(kw)
    return IssuerState.from_dict(data)


def _claim(row_key, value, stype="balance_sheet"):
    return {"statement_type": stype, "row_key": row_key, "period_key": "2024-12-31",
            "scaled_value": float(value), "currency": "USD", "grounded": True,
            "verbatim": f"{row_key} ${value:,.0f}"}


def _cs_schedule(extra_rows=()):
    rows = [
        {"label": "Term Loan B", "kind": "tranche", "amount": 600_000_000.0,
         "currency": "USD", "carrying_usd": 600_000_000.0,
         "secured_hint": "explicit_secured", "entity_group": "ParentCo",
         "period": "2025-12-31", "due_year": 2031},
        {"label": "Subordinated Sub Notes", "kind": "tranche", "amount": 400_000_000.0,
         "currency": "USD", "carrying_usd": 400_000_000.0,
         "secured_hint": "explicit_unsecured", "entity_group": "ParentCo > SubCo",
         "period": "2025-12-31", "due_year": 2028},
        {"label": "Senior Notes", "kind": "tranche", "amount": 200_000_000.0,
         "currency": "USD", "carrying_usd": 200_000_000.0,
         "secured_hint": "explicit_unsecured", "entity_group": "ParentCo",
         "period": "2025-12-31", "due_year": 2028},
        *extra_rows,
    ]
    return {
        "rows": rows,
        "printed_totals": [{"label": "Total debt", "amount": 1_200_000_000.0,
                            "currency": "USD", "carrying_usd": 1_200_000_000.0,
                            "period": "2025-12-31", "entity_group": "ParentCo",
                            "is_carrying": False}],
        "reconciliations": [{"status": "EXACT_GROSS", "period": "2025-12-31",
                             "gross_tranches_sum": 1_200_000_000.0,
                             "printed_total": 1_200_000_000.0,
                             "currency": "USD", "delta_usd": 0.0}],
    }


# ---------------------------------------------------------------- safe bind

class TestSafeAutoBind(unittest.TestCase):
    def test_spec_primitives_are_safe_set(self):
        for f in ("cash_and_cash_equivalents", "total_assets",
                  "total_current_liabilities", "goodwill", "intangible_assets",
                  "long_term_debt", "total_debt"):
            self.assertIn(f, SAFE_AUTO_BIND_FIELDS)

    def test_safe_primitives_bind_from_statements(self):
        prog = _prog("p", [_basket("B1", {"op": "add", "args": [
            {"field": "goodwill"}, {"field": "intangible_assets"}]})])
        st = _state_with_claims([
            _claim("goodwill", 300_000_000), _claim("intangible_assets", 200_000_000),
            _claim("ebitda", 999_000_000)], programs={"p": prog})
        res = solve_multi_instrument_stack({"p": prog}, {}, state=st)
        self.assertEqual(res["stack_max_capacity"], 500_000_000.0)

    def test_bespoke_statement_rows_fail_closed(self):
        for field in ("ebitda", "CSND", "CNTA"):
            prog = _prog("p", [_basket("B1", {"op": "mul", "args": [
                {"const": 2.0}, {"field": field}]})])
            st = _state_with_claims([_claim(field.lower(), 100_000_000)],
                                    programs={"p": prog})
            with pytest.raises(SolveError) as ei:
                solve_multi_instrument_stack({"p": prog}, {}, state=st)
            self.assertEqual(ei.value.code, "SOLVE_UNDERSPECIFIED")
            self.assertIn(field, str(ei.value))

    def test_bespoke_explicit_fact_and_derived_definition_pass(self):
        prog = _prog("p", [_basket("B1", {"op": "mul", "args": [
            {"const": 2.0}, {"field": "ebitda"}]})])
        res = solve_multi_instrument_stack({"p": prog}, {"ebitda": 100.0})
        self.assertEqual(res["stack_max_capacity"], 200.0)
        # Contractual metric defined BY the program over safe primitives.
        prog2 = _prog("p2", [_basket("B1", {"field": "contract_cnta"})],
                      derived_fields=[{"name": "contract_cnta", "expr": {
                          "op": "sub", "args": [{"field": "total_assets"},
                                                {"field": "total_current_liabilities"}]}}])
        st = _state_with_claims([_claim("total_assets", 1_000_000_000),
                                 _claim("total_current_liabilities", 400_000_000)],
                                programs={"p2": prog2})
        res2 = solve_multi_instrument_stack({"p2": prog2}, {}, state=st)
        self.assertEqual(res2["stack_max_capacity"], 600_000_000.0)

    def test_capital_structure_supplies_total_debt(self):
        prog = _prog("p", [_basket("B1", {"field": "total_debt"})])
        st = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {"p": prog}, "facts": {},
            "capital_structure": {"doc1": _cs_schedule()}})
        res = solve_multi_instrument_stack({"p": prog}, {}, state=st)
        self.assertEqual(res["stack_max_capacity"], 1_200_000_000.0)

    def test_compile_time_autobind_only_safe(self):
        prog = _prog("p", [
            _basket("B1", {"op": "add", "args": [
                {"field": "total_assets"}, {"field": "ebitda"}]})])
        st = _state_with_claims([_claim("total_assets", 1_000_000_000),
                                 _claim("ebitda", 500_000_000)],
                                programs={"p": prog})
        self.assertEqual(_bind_program_statement_facts(st), 1)
        self.assertIn("total_assets", st.facts)
        self.assertNotIn("ebitda", st.facts)

    def test_surface_stack_bespoke_statement_fails_closed(self):
        prog = _prog("p", [_basket("B1", {"field": "ebitda"})])
        st = _state_with_claims([_claim("ebitda", 100_000_000)], programs={"p": prog})
        for op in ("stack", "capacity", "path"):
            out = stress_state(st, op=op)
            self.assertFalse(out["ok"], op)
            self.assertTrue(any("SOLVE_UNDERSPECIFIED" in e for e in out["errors"]), op)

    def test_single_program_capital_structure_total_debt(self):
        prog = _prog("p", [_basket("B1", {"field": "total_debt"})])
        st = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {"p": prog}, "facts": {},
            "capital_structure": {"doc1": _cs_schedule()}})
        out = stress_state(st, op="capacity")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["max_capacity"], 1_200_000_000.0)


# ------------------------------------------------------------- stacking order

_LEV = {"op": "le", "args": [{"op": "div", "args": [
    {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
    {"field": "ebitda"}]}, {"const": 4.5}]}


def _stacking_prog():
    return _prog("p", [
        _basket("B_FIXED", {"const": "$100M"}),
        _basket("B_R1", pro_forma={"var": "x", "currency": "USD", "expr": dict(_LEV)}),
        _basket("B_R2", pro_forma={"var": "x", "currency": "USD", "expr": dict(_LEV)}),
    ])


_FACTS = {"debt": "$0M", "ebitda": "$100M"}


class TestStackingOrder(unittest.TestCase):
    def test_ordered_vs_simultaneous_capacities(self):
        prog = _stacking_prog()
        fixed_first = solve_optimal_path(prog, _FACTS, stacking_order="fixed_first")
        ratio_first = solve_optimal_path(prog, _FACTS, stacking_order="ratio_first")
        simultaneous = solve_optimal_path(prog, _FACTS, stacking_order="simultaneous")
        self.assertAlmostEqual(fixed_first["objective_capacity"], 450_000_000.0, delta=2e4)
        self.assertAlmostEqual(ratio_first["objective_capacity"], 550_000_000.0, delta=2e4)
        # Simultaneous disregards concurrent fixed debt ($100M) when sizing the
        # ratio basket ($450M), while NEVER double-counting B_R1 + B_R2 (10.0x).
        self.assertAlmostEqual(simultaneous["objective_capacity"], 550_000_000.0, delta=2e4)
        self.assertEqual(simultaneous["stacking_order"], "simultaneous")
        self.assertTrue(simultaneous["witness_verified"])
        pf_steps = [s for s in simultaneous["steps"] if s["basket_id"].startswith("B_R")]
        self.assertAlmostEqual(sum(s["amount"] for s in pf_steps), 450_000_000.0, delta=2e4)
        # Only one material ratio draw (any secondary step is sub-$1k bisection noise).
        self.assertEqual(len([s for s in pf_steps if s["amount"] > 1000.0]), 1)

    def test_simultaneous_tiered_ratio_baskets_no_double_count(self):
        lev_35 = {"op": "le", "args": [{"op": "div", "args": [
            {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
            {"field": "ebitda"}]}, {"const": 3.5}]}
        prog = _prog("p", [
            _basket("B_FIXED", {"const": "$100M"}),
            _basket("B_SEC", pro_forma={"var": "x", "currency": "USD", "expr": lev_35}),
            _basket("B_TOT", pro_forma={"var": "x", "currency": "USD", "expr": dict(_LEV)}),
        ])
        sim = solve_optimal_path(prog, _FACTS, stacking_order="simultaneous")
        self.assertAlmostEqual(sim["objective_capacity"], 550_000_000.0, delta=2e4)
        self.assertTrue(sim["witness_verified"])

    def test_stack_sensitivity_reports_spread(self):
        res = solve_multi_instrument_stack({"p": _stacking_prog()}, _FACTS)
        sens = res["stacking_sensitivity"]
        self.assertIsNotNone(sens)
        self.assertTrue(sens["order_sensitive"])
        self.assertAlmostEqual(sens["orders"]["fixed_first"]["stack_max_capacity"],
                               450_000_000.0, delta=2e4)
        self.assertAlmostEqual(sens["orders"]["simultaneous"]["stack_max_capacity"],
                               550_000_000.0, delta=2e4)
        self.assertAlmostEqual(sens["spread"], 100_000_000.0, delta=4e4)

    def test_explicit_order_threads_through_stack_and_surface(self):
        res = solve_multi_instrument_stack(
            {"p": _stacking_prog()}, _FACTS, stacking_order="ratio-first")
        self.assertEqual(res["stacking_order"], "ratio_first")
        self.assertAlmostEqual(res["stack_max_capacity"], 550_000_000.0, delta=2e4)
        st = IssuerState.from_dict({"schema_version": "7.1",
                                    "programs": {"p": _stacking_prog()},
                                    "facts": dict(_FACTS)})
        out = stress_state(st, op="stack", stacking_order="fixed_first")
        self.assertTrue(out["ok"], out)
        self.assertAlmostEqual(out["stack_max_capacity"], 450_000_000.0, delta=2e4)
        bad = stress_state(st, op="stack", stacking_order="sideways")
        self.assertFalse(bad["ok"])
        self.assertTrue(any("SOLVE_UNDERSPECIFIED" in e for e in bad["errors"]))


# ------------------------------------------------------- capital-structure CS

_GT_SECURED = {"op": "gt", "args": [{"field": "capital_structure_secured_debt"},
                                    {"const": "$1M"}]}
_GT_WALL = {"op": "gt", "args": [{"field": "capital_structure_maturity_wall_amount"},
                                 {"const": "$100M"}]}


def _cascade_progs():
    src = _prog("src", [_basket("B_SRC", {"const": 10.0})],
                instrument_meta={"label": "Term Loan B", "doc_id": "doc1", "priority": 1})
    watch_eq = _prog("watch_eq", [_basket("B_WATCH", {"const": 1000.0})],
                     instrument_meta={"label": "Senior Notes"},
                     cross_triggers=[{"trigger_id": "T_EQ_RATABLE",
                                      "source_program_id": "src", "on_event": "breach",
                                      "effect": "breach", "threshold_expr": dict(_GT_SECURED)}])
    watch_acc = _prog("watch_acc", [_basket("B_WA", {"const": 1000.0})],
                      cross_triggers=[{"trigger_id": "T_XACCEL",
                                       "source_program_id": "src", "on_event": "accelerate",
                                       "effect": "breach", "threshold_expr": dict(_GT_SECURED)}])
    watch_wall = _prog("watch_wall", [_basket("B_WW", {"const": 1000.0})],
                       cross_triggers=[{"trigger_id": "T_WALL",
                                        "source_program_id": "src", "on_event": "breach",
                                        "effect": "breach", "threshold_expr": dict(_GT_WALL)}])
    return {"src": src, "watch_eq": watch_eq, "watch_acc": watch_acc,
            "watch_wall": watch_wall}


class TestCapitalStructureCascade(unittest.TestCase):
    def test_cs_wired_cascade_and_summary(self):
        progs = _cascade_progs()
        st = IssuerState.from_dict({
            "schema_version": "7.1", "programs": progs, "facts": {},
            "filings": [{"doc_id": "doc1"}],
            "capital_structure": {"doc1": _cs_schedule()}})
        items = [{"item_id": "i1", "basket_id": "B_SRC", "amount": 50.0}]
        res = solve_multi_instrument_stack(progs, {}, state=st, items=items)
        cas = res["cascade"]
        self.assertEqual(cas["baseline_breached"], ["src"])
        # Equal-and-ratable (breach-gated) and maturity-wall triggers fire;
        # the cross-acceleration watcher stays dormant on a plain breach.
        self.assertEqual({t["trigger_id"] for t in cas["trace"]}, {"T_EQ_RATABLE", "T_WALL"})
        for t in cas["trace"]:
            self.assertTrue(t["threshold_met"])
        self.assertNotIn("watch_acc", cas["breached_programs"])
        summary = res["capital_structure"]
        self.assertEqual(summary["secured_usd"], 600_000_000.0)
        self.assertEqual(summary["unsecured_usd"], 600_000_000.0)
        self.assertEqual(summary["parent_debt_usd"], 800_000_000.0)
        self.assertEqual(summary["restricted_subsidiary_debt_usd"], 400_000_000.0)
        self.assertEqual(summary["maturity_wall_year"], 2028)
        self.assertEqual(summary["maturity_wall_usd"], 600_000_000.0)
        match = res["per_instrument"]["src"]["capital_structure"]
        self.assertTrue(match["matched"])
        self.assertEqual(match["outstanding_usd"], 600_000_000.0)
        self.assertEqual(match["entity_groups"], ["ParentCo"])
        self.assertEqual(match["due_years"], [2031])

    def test_unspecified_tranche_fails_closed_when_classification_needed(self):
        mystery = {"label": "Mystery Loan", "kind": "tranche", "amount": 50_000_000.0,
                   "currency": "USD", "carrying_usd": 50_000_000.0,
                   "secured_hint": "unspecified", "entity_group": "ParentCo",
                   "period": "2025-12-31", "due_year": 2030}
        progs = _cascade_progs()
        st = IssuerState.from_dict({
            "schema_version": "7.1", "programs": progs, "facts": {},
            "capital_structure": {"doc1": _cs_schedule([mystery])}})
        summary = capital_structure_summary(st)
        self.assertEqual(summary["unspecified_usd"], 50_000_000.0)
        with pytest.raises(SolveError) as ei:
            solve_multi_instrument_stack(progs, {}, state=st)
        self.assertEqual(ei.value.code, "SOLVE_UNDERSPECIFIED")
        self.assertIn("unspecified", str(ei.value))
        # Also fails closed when a basket cap (not just cross_trigger) needs secured split.
        basket_prog = _prog("bp", [_basket("B1", {"field": "capital_structure_secured_debt"})])
        with pytest.raises(SolveError) as ei2:
            solve_multi_instrument_stack({"bp": basket_prog}, {}, state=st)
        self.assertEqual(ei2.value.code, "SOLVE_UNDERSPECIFIED")

    def test_sibling_entities_and_mixed_currency_no_invented_fx(self):
        st_nxst = IssuerState.from_dict({
            "schema_version": "7.1",
            "capital_structure": {"nxst": {"rows": [
                {"label": "TLB", "kind": "tranche", "amount": 6_000_000_000.0,
                 "currency": "USD", "secured_hint": "unspecified",
                 "entity_group": "Nexstar", "period": "2025"},
                {"label": "Mission TLB", "kind": "tranche", "amount": 350_000_000.0,
                 "currency": "USD", "secured_hint": "unspecified",
                 "entity_group": "Mission", "period": "2025"},
            ]}}})
        s_nx = capital_structure_summary(st_nxst)
        self.assertEqual(s_nx["parent_entity_group"], "Nexstar")
        self.assertEqual(s_nx["parent_debt_usd"], 6_000_000_000.0)
        self.assertEqual(s_nx["restricted_subsidiary_debt_usd"], 350_000_000.0)

        st_etn = IssuerState.from_dict({
            "schema_version": "7.1",
            "capital_structure": {"etn": {"rows": [
                {"label": "USD Notes", "kind": "tranche", "amount": 1_000_000_000.0,
                 "currency": "USD", "carrying_usd": 1_000_000_000.0,
                 "secured_hint": "explicit_unsecured", "period": "2025"},
                {"label": "EUR Notes", "kind": "tranche", "amount": 500_000_000.0,
                 "currency": "EUR", "carrying_usd": None,
                 "secured_hint": "unspecified", "period": "2025"},
            ]}}})
        s_etn = capital_structure_summary(st_etn)
        self.assertTrue(s_etn["mixed_currency"])
        self.assertEqual(s_etn["currency"], "MIXED")
        self.assertEqual(s_etn["unconverted_currencies"], ["EUR"])
        self.assertIsNone(s_etn["total_gross_usd"])
        self.assertIsNone(s_etn["secured_usd"])
        self.assertEqual(s_etn["by_currency_gross"], {"EUR": 500_000_000.0, "USD": 1_000_000_000.0})
        self.assertTrue(s_etn["has_unspecified_tranches"])
        # Mixed-currency unspecified tranche must still fail closed on secured classification.
        basket_prog = _prog("bp", [_basket("B1", {"field": "capital_structure_secured_debt"})])
        with pytest.raises(SolveError) as ei:
            solve_multi_instrument_stack({"bp": basket_prog}, {}, state=st_etn)
        self.assertEqual(ei.value.code, "SOLVE_UNDERSPECIFIED")


# ---------------------------------------------------------------------- LME

def _lme_programs():
    credit = _prog(
        "credit", [_basket("B1", {"const": 100.0})],
        assumptions=[{"assumption_id": "A_BYPASS", "default": False,
                      "branches": [False, True], "section_id": "9.10",
                      "verbatim": "open-market purchase bypass branch"}],
        governance_rules=[
            {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.10", "verbatim": "amendments require Required Lenders"},
            {"rule_id": "G_TIER", "threshold_pct": 66.6667, "scope_tags": ["tier_subordination"],
             "bypass_assumption": "A_BYPASS", "section_id": "9.10(b)(v)",
             "verbatim": "two-thirds consent required to subordinate liens"},
        ])
    notes = _prog(
        "notes", [_basket("B2", {"const": 100.0})],
        governance_rules=[
            {"rule_id": "N_DEF", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.02", "verbatim": "majority in principal amount"},
            {"rule_id": "N_PAY", "threshold_pct": 100.0, "scope_tags": ["payment_terms"],
             "section_id": "9.02(a)", "verbatim": "without consent of each holder affected"},
        ])
    return {"credit": credit, "notes": notes}


_CHANGES = [
    {"program_id": "credit", "kind": "tier_subordination", "tags": ["tier_subordination"]},
    {"program_id": "notes", "kind": "payment_terms", "tags": ["payment_terms"]},
]


class TestLmePath(unittest.TestCase):
    def test_minimum_path_bypasses_supermajority_sacred_blocks(self):
        res = solve_lme_path(_lme_programs(), _CHANGES)
        path = res["minimum_path"]
        self.assertTrue(path["exhaustive"])
        self.assertEqual(path["assignments"], {"A_BYPASS": True})
        self.assertEqual(path["per_instrument_thresholds"],
                         {"credit": 50.1, "notes": 100.0})
        self.assertEqual(path["max_threshold_pct"], 100.0)
        by_pid = {c["program_id"]: c for c in path["citations"]}
        credit_cite = by_pid["credit"]
        self.assertEqual(credit_cite["threshold_pct"], 50.1)
        self.assertEqual(credit_cite["nominal_threshold_pct"], 66.6667)
        self.assertEqual(credit_cite["nominal_classification"], "supermajority")
        self.assertIn("two-thirds", credit_cite["verbatim"])
        self.assertEqual(credit_cite["section_id"], "9.10(b)(v)")
        self.assertTrue(credit_cite["bypass_active"])
        notes_cite = by_pid["notes"]
        self.assertEqual(notes_cite["classification"], "sacred")
        self.assertIn("each holder", notes_cite["verbatim"])
        self.assertEqual([c["program_id"] for c in path["blocking_sacred_rights"]],
                         ["notes"])
        self.assertEqual(path["sacred_rights"][0]["rule_id"], "N_PAY")

    def test_pinned_bypass_off_keeps_supermajority(self):
        res = solve_lme_path(_lme_programs(), _CHANGES[:1],
                             assumptions={"A_BYPASS": False})
        path = res["minimum_path"]
        self.assertEqual(path["assignments"], {})
        self.assertEqual(path["max_threshold_pct"], 66.6667)
        self.assertEqual(path["citations"][0]["classification"], "supermajority")

    def test_reserved_and_missing_covenants_fail_closed(self):
        reserved = _prog("res", [_basket("B1", {"const": 100.0})],
                         governance_rules=[
                             {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                              "section_id": "9.01", "verbatim": "majority lenders"},
                             {"rule_id": "G_RES", "threshold_pct": 66.6667,
                              "scope_tags": ["cap_edit"], "section_id": "7.03",
                              "verbatim": "[Reserved]"}])
        change = [{"program_id": "res", "kind": "cap_edit", "tags": ["cap_edit"]}]
        for solver in (solve_consent_requirements, solve_lme_path):
            with pytest.raises(SolveError) as ei:
                solver({"res": reserved}, change)
            self.assertEqual(ei.value.code, "SOLVE_UNDERSPECIFIED")
        # Missing covenant entirely: no rules, no default.
        bare = _prog("bare", [_basket("B1", {"const": 100.0})])
        with pytest.raises(SolveError) as ei:
            solve_lme_path({"bare": bare},
                           [{"program_id": "bare", "kind": "payment_terms",
                             "tags": ["payment_terms"]}])
        self.assertEqual(ei.value.code, "SOLVE_UNDERSPECIFIED")

    def test_amendment_result_carries_minimum_lme_path(self):
        prog = _prog(
            "gov", [_basket("B_CAP", {"const": 100.0})],
            assumptions=[{"assumption_id": "A_BYPASS", "default": False,
                          "branches": [False, True], "section_id": "9.10",
                          "verbatim": "bypass branch"}],
            governance_rules=[
                {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                 "section_id": "9.10", "verbatim": "majority lenders"},
                {"rule_id": "G_CAP", "threshold_pct": 66.6667, "scope_tags": ["cap_edit"],
                 "bypass_assumption": "A_BYPASS", "section_id": "9.10(b)(i)",
                 "verbatim": "two-thirds required for cap increases"},
            ])
        res = solve_minimal_amendment({"gov": prog}, {}, target_amount=150.0)
        self.assertTrue(res["verified"], res)
        self.assertEqual(res["minimum_threshold_pct"], 50.1)
        path = res["lme_path"]["minimum_path"]
        self.assertEqual(path["assignments"], {"A_BYPASS": True})
        self.assertIn("two-thirds", path["citations"][0]["verbatim"])

    def test_surface_lme_op_and_solve_docs_fast_path(self):
        st = IssuerState.from_dict({"schema_version": "7.1",
                                    "programs": _lme_programs(), "facts": {}})
        out = stress_state(st, op="lme", proposed_changes=_CHANGES, lens="legal")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["op"], "lme")
        self.assertEqual(out["minimum_path"]["max_threshold_pct"], 100.0)
        self.assertIn("minimum_path", out["lens_view"])
        fast = solve_docs(state=st.to_dict(), op="lme", proposed_changes=_CHANGES)
        self.assertTrue(fast["ok"], fast.get("errors"))
        self.assertEqual(fast["solver_op"], "lme")
        self.assertEqual(fast["solution"]["minimum_path"]["assignments"],
                         {"A_BYPASS": True})
        st_fin = IssuerState.from_dict({
            "schema_version": "7.1", "programs": {"p": _stacking_prog()}, "facts": dict(_FACTS)})
        fin = stress_state(st_fin, op="stack", lens="finance")
        self.assertTrue(fin["ok"], fin)
        self.assertIn("stack_max_capacity", fin["lens_view"])
        self.assertIn("stacking_sensitivity", fin["lens_view"])


if __name__ == "__main__":
    unittest.main()
