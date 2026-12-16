"""Unit tests for Leg 50: Lean qleric/diff/ & Live Event Propagation."""
from __future__ import annotations

import pathlib
import unittest

import qleric
from qleric import (
    IssuerState,
    compile_docs,
    diff_covenant_capacity,
    diff_defined_terms,
    diff_program_capacity,
    guard_program_diff,
    locate_covenant_deltas,
    normalize_verdict,
    parse,
    propagate_filing,
)
from qleric.diff import (
    diff_covenant_capacity as diff_covenant_capacity_canon,
    diff_defined_terms as diff_defined_terms_canon,
    diff_program_capacity as diff_program_capacity_canon,
    guard_program_diff as guard_program_diff_canon,
    locate_covenant_deltas as locate_covenant_deltas_canon,
    propagate_filing as propagate_filing_canon,
)
from qleric.solve import (
    diff_program_capacity as solve_diff_program_capacity,
    guard_program_diff as solve_guard_program_diff,
)
from qleric.temporal import (
    diff_covenant_capacity as temp_diff_covenant_capacity,
    diff_defined_terms as temp_diff_defined_terms,
    locate_covenant_deltas as temp_locate_covenant_deltas,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _html_income(period: str, ebitda_m: float, debt_m: float, revenue_m: float = 500.0) -> bytes:
    return f"""<html><body>
    <h3>Consolidated Statements of Operations</h3>
    <p>(in millions)</p>
    <table>
      <tr><th>Line Item</th><th>{period}</th></tr>
      <tr><td>Total revenue</td><td>${revenue_m:,.1f}</td></tr>
      <tr><td>EBITDA</td><td>${ebitda_m:,.1f}</td></tr>
      <tr><td>Total debt</td><td>${debt_m:,.1f}</td></tr>
    </table>
    </body></html>""".encode("utf-8")


def _html_amendment(cap_str: str, def_clause: str = "Consolidated Net Income plus depreciation") -> bytes:
    return f"""<html><body>
    <h2>CREDIT AGREEMENT</h2>
    <h3>Section 1.01 Defined Terms.</h3>
    <p>"Consolidated EBITDA" means {def_clause}.</p>
    <h3>Section 6.01 Indebtedness.</h3>
    <p>The Borrower may incur Indebtedness under the general debt basket
    in an aggregate principal amount not to exceed {cap_str} at any time outstanding.</p>
    </body></html>""".encode("utf-8")


def _maint_leverage_program(max_lev: float = 4.0) -> dict:
    return {
        "program_id": "maint_lev",
        "base_rule": "DENY",
        "conditions": [{
            "condition_id": "C_LEV",
            "expr": {
                "op": "le",
                "args": [
                    {"op": "div", "args": [{"field": "total_debt"}, {"field": "ebitda"}]},
                    {"const": max_lev},
                ],
            },
        }],
        "exceptions": [{"exception_id": "E_ALLOW", "effect": "ALLOW", "conditions": ["C_LEV"]}],
    }


def _grower_basket_program() -> dict:
    return {
        "program_id": "grower_debt",
        "base_rule": "DENY",
        "baskets": [{
            "basket_id": "B_GROWER",
            "cycle_mode": "pre_cap",
            "aggregate_cap": {
                "op": "max",
                "args": [
                    {"const": "$50,000,000"},
                    {"op": "mul", "args": [{"const": 1.5}, {"field": "ebitda"}]},
                ],
            },
        }],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_GROWER"}],
    }


def _ambiguous_program(extra_cap_m: float = 100.0) -> dict:
    return {
        "program_id": "ambig_jcrew",
        "base_rule": "DENY",
        "assumptions": [{
            "assumption_id": "A_RECLASS",
            "default": False,
            "label": "Whether general basket may be stacked with grower carve-out",
        }],
        "baskets": [
            {
                "basket_id": "B_BASE",
                "cycle_mode": "pre_cap",
                "aggregate_cap": {"op": "mul", "args": [{"const": 0.5}, {"field": "ebitda"}]},
            },
            {
                "basket_id": "B_EXTRA",
                "cycle_mode": "pre_cap",
                "when_assumption": "A_RECLASS",
                "aggregate_cap": {"const": f"${extra_cap_m:,.0f},000,000"},
            },
        ],
        "exceptions": [
            {"exception_id": "E_BASE", "effect": "ALLOW", "basket_id": "B_BASE"},
            {"exception_id": "E_EXTRA", "effect": "ALLOW", "basket_id": "B_EXTRA",
             "when_assumption": "A_RECLASS"},
        ],
    }


class TestLeg50Consolidation(unittest.TestCase):
    def test_legacy_patchwork_files_deleted(self):
        removed = [
            ROOT / "qleric" / "temporal" / "dc_stages.py",
            ROOT / "qleric" / "temporal" / "dc_stages2.py",
            ROOT / "qleric" / "temporal" / "dc_helpers.py",
            ROOT / "qleric" / "temporal" / "covenants.py",
            ROOT / "qleric" / "temporal" / "capacity.py",
            ROOT / "qleric" / "temporal" / "terms.py",
            ROOT / "qleric" / "solve" / "guard.py",
            ROOT / "qleric" / "solve" / "diff.py",
        ]
        for p in removed:
            self.assertFalse(p.exists(), f"legacy patchwork file should be deleted: {p}")

    def test_unified_exports_and_compat_shims(self):
        self.assertIs(diff_defined_terms, diff_defined_terms_canon)
        self.assertIs(locate_covenant_deltas, locate_covenant_deltas_canon)
        self.assertIs(diff_covenant_capacity, diff_covenant_capacity_canon)
        self.assertIs(guard_program_diff, guard_program_diff_canon)
        self.assertIs(diff_program_capacity, diff_program_capacity_canon)
        self.assertIs(propagate_filing, propagate_filing_canon)
        self.assertIs(temp_diff_defined_terms, diff_defined_terms_canon)
        self.assertIs(temp_locate_covenant_deltas, locate_covenant_deltas_canon)
        self.assertIs(temp_diff_covenant_capacity, diff_covenant_capacity_canon)
        self.assertIs(solve_guard_program_diff, guard_program_diff_canon)
        self.assertIs(solve_diff_program_capacity, diff_program_capacity_canon)
        self.assertIn("propagate_filing", qleric.__all__)
        self.assertIn("normalize_verdict", qleric.__all__)

    def test_normalize_verdict(self):
        self.assertEqual(normalize_verdict("COMPLIANT_CERTIFIED"), "COMPLIANT")
        self.assertEqual(normalize_verdict("COMPLIANT"), "COMPLIANT")
        self.assertEqual(normalize_verdict("BREACHED"), "BREACHED")
        self.assertEqual(normalize_verdict("NEEDS_REVIEW"), "UNRESOLVED")
        self.assertEqual(normalize_verdict("COMPLIANT_CERTIFIED", outcome="DENY", has_baskets=False), "BREACHED")
        self.assertEqual(normalize_verdict("COMPLIANT_CERTIFIED", outcome="ALLOW", has_baskets=False), "COMPLIANT")

    def test_diff_program_capacity_interpretation_spread(self):
        pb = _ambiguous_program(extra_cap_m=100.0)
        pa = _ambiguous_program(extra_cap_m=150.0)
        res = diff_program_capacity(
            pb, pa,
            facts_before={"ebitda": "$100,000,000"},
            facts_after={"ebitda": "$100,000,000"},
            locator=[{
                "kind": "modified",
                "component_id": "B_EXTRA",
                "old_verbatim": "$100,000,000",
                "new_verbatim": "$150,000,000",
            }],
        )
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["interpretation_spread_before"], 100_000_000.0, places=2)
        self.assertAlmostEqual(res["interpretation_spread_after"], 150_000_000.0, places=2)
        self.assertAlmostEqual(res["interpretation_spread_delta"], 50_000_000.0, places=2)
        self.assertIsNotNone(res["interpretation_spread"])


class TestLeg50PropagateFiling(unittest.TestCase):
    def test_financial_ebitda_drop_flips_maintenance_covenant(self):
        d0 = parse(_html_income("2024-12-31", ebitda_m=120.0, debt_m=360.0), "html")
        d1 = parse(_html_income("2025-03-31", ebitda_m=80.0, debt_m=360.0), "html")
        st0 = compile_docs({"fy24": d0}, issuer_id="ACME", program=_maint_leverage_program(4.0), no_llm=True)["state"]
        out = propagate_filing(st0, {"q125": d1}, target_field="ebitda", no_llm=True)
        self.assertTrue(out["ok"])
        self.assertTrue(out["any_breach_flip"])
        self.assertLess(out["propagation_ms"], 20.0)
        self.assertEqual(out["cost_usd"], 0.0)
        tr = out["program_transitions"][0]
        self.assertEqual(tr["verdict_before"], "COMPLIANT")
        self.assertEqual(tr["verdict_after"], "BREACHED")
        self.assertTrue(tr["breach_triggered"])
        self.assertAlmostEqual(tr["headroom_before"], 1.0, places=4)
        self.assertAlmostEqual(tr["headroom_after"], -0.5, places=4)
        self.assertAlmostEqual(tr["headroom_delta"], -1.5, places=4)
        self.assertAlmostEqual(tr["tipping_before"], 90_000_000.0, delta=50_000.0)
        self.assertAlmostEqual(tr["tipping_after"], 90_000_000.0, delta=50_000.0)

    def test_grower_basket_stepdown_and_state_roundtrip(self):
        d0 = parse(_html_income("2024-12-31", ebitda_m=100.0, debt_m=140.0), "html")
        d1 = parse(_html_income("2025-03-31", ebitda_m=80.0, debt_m=140.0), "html")
        st0 = compile_docs({"fy24": d0}, issuer_id="ACME", program=_grower_basket_program(), no_llm=True)["state"]
        items = [{"item_id": "drawn", "amount": "$140,000,000", "basket_id": "B_GROWER"}]
        out = propagate_filing(st0, {"q125": d1}, items=items, target_field="ebitda", no_llm=True)
        tr = out["program_transitions"][0]
        self.assertEqual(tr["verdict_before"], "COMPLIANT")
        self.assertEqual(tr["verdict_after"], "BREACHED")
        self.assertAlmostEqual(tr["headroom_before"], 10_000_000.0, places=2)
        self.assertAlmostEqual(tr["headroom_after"], -20_000_000.0, places=2)
        self.assertAlmostEqual(tr["headroom_delta"], -30_000_000.0, places=2)
        self.assertAlmostEqual(tr["capacity_before"], 150_000_000.0, places=2)
        self.assertAlmostEqual(tr["capacity_after"], 120_000_000.0, places=2)
        self.assertAlmostEqual(tr["capacity_delta"], -30_000_000.0, places=2)
        # Round-trip IssuerState & history entry check
        st1 = IssuerState.from_dict(out["state"])
        self.assertEqual(st1.to_dict(), out["state"])
        self.assertTrue(any(h.get("op") == "propagate" for h in st1.history))

    def test_amendment_prior_docs_propagates_terms_and_capacity(self):
        da = parse(_html_amendment("$100,000,000", "Consolidated Net Income plus depreciation"), "html")
        db = parse(_html_amendment("$175,000,000", "Consolidated Net Income plus depreciation and projected cost savings"), "html")
        st0 = IssuerState(issuer_id="ACME")
        out = propagate_filing(
            st0, {"amd2": db}, prior_docs={"amd1": da},
            items=[{"item_id": "draw1", "amount": "$120,000,000", "basket_id": "B1"}],
            no_llm=True,
        )
        self.assertTrue(out["ok"])
        self.assertTrue(out["term_deltas"])
        self.assertIsNotNone(out["covenant_delta"])
        self.assertTrue(out["covenant_delta"]["ok"])
        tr = out["program_transitions"][0]
        self.assertEqual(tr["verdict_before"], "BREACHED")
        self.assertEqual(tr["verdict_after"], "COMPLIANT")
        self.assertAlmostEqual(tr["headroom_delta"], 75_000_000.0, places=2)
        self.assertAlmostEqual(tr["capacity_delta"], 75_000_000.0, places=2)

    def test_assumption_spread_propagation(self):
        d0 = parse(_html_income("2024-12-31", ebitda_m=100.0, debt_m=200.0), "html")
        d1 = parse(_html_income("2025-03-31", ebitda_m=160.0, debt_m=200.0), "html")
        prog = {
            "program_id": "spread_prog",
            "base_rule": "DENY",
            "assumptions": [{
                "assumption_id": "A_GROWER",
                "default": False,
            }],
            "baskets": [
                {"basket_id": "B_FIXED", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$50,000,000"}},
                {"basket_id": "B_GROW", "cycle_mode": "pre_cap",
                 "when_assumption": "A_GROWER",
                 "aggregate_cap": {"op": "mul", "args": [{"const": 1.0}, {"field": "ebitda"}]}},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_FIXED"},
                {"exception_id": "E2", "effect": "ALLOW", "basket_id": "B_GROW",
                 "when_assumption": "A_GROWER"},
            ],
        }
        st0 = compile_docs({"fy24": d0}, issuer_id="ACME", program=prog, no_llm=True)["state"]
        out = propagate_filing(st0, {"q125": d1}, no_llm=True)
        tr = out["program_transitions"][0]
        self.assertAlmostEqual(tr["interpretation_spread_before"], 100_000_000.0, places=2)
        self.assertAlmostEqual(tr["interpretation_spread_after"], 160_000_000.0, places=2)
        self.assertAlmostEqual(tr["interpretation_spread_delta"], 60_000_000.0, places=2)
        self.assertTrue(tr["per_assumption_impact"])
        self.assertLess(out["propagation_ms"], 20.0)


if __name__ == "__main__":
    unittest.main()
