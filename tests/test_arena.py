"""Unit tests for Leg 51: MCP multi-turn extensions & v7 L4 Agent Arena."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evals.eval_arena import (
    ArenaSession,
    _build_programs_and_prose,
    _execute_mcp_workflow,
    _grade_session,
    _make_html_fallback,
    _sha256,
)
from qleric.mcp import TOOLS, call as mcp_call


class TestLeg51MCPMultiTurn(unittest.TestCase):
    def test_mcp_tool_schemas_support_propagate_and_scope_tier(self):
        by_name = {t["name"]: t["inputSchema"]["properties"] for t in TOOLS}
        self.assertEqual(set(by_name), {"solve"})
        props = by_name["solve"]
        self.assertIn("compare_paths", props)
        self.assertIn("objective_scope", props)
        self.assertIn("objective_tier", props)
        self.assertIn("lens", props)

    def test_mcp_compile_diff_propagate_stress_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p0 = _make_html_fallback(tmp, "t0", "2024-12-31", "EBITDA", 120.0, 300.0)
            p1 = _make_html_fallback(tmp, "t1", "2025-03-31", "EBITDA", 80.0, 300.0)
            main_p, path_p, drawn, debt, oscope, otier, prose, xfacts = _build_programs_and_prose(
                "T01", "ACME", "ebitda", "EBITDA", 120e6, 80e6, variant=0,
            )
            sess = ArenaSession(
                session_id="T01", ticker="ACME", issuer_name="Acme Corp", kind="seq_10q",
                t0_path=p0, t1_path=p1, t0_sha256=_sha256(p0), t1_sha256=_sha256(p1),
                t0_label="10-K", t1_label="10-Q", metric_field="ebitda", metric_label="EBITDA",
                drawn_usd=drawn, debt_usd=debt, program=main_p, path_program=path_p,
                objective_scope=oscope, objective_tier=otier,
                pre_cliff_date="2025-06-30", post_cliff_date="2026-06-30",
                credit_prose=prose, extra_facts=xfacts,
                t0_fallback_val=120e6, t1_fallback_val=80e6,
            )
            res = _execute_mcp_workflow(sess, plan=None)
            grades = _grade_session(res["turns"], res["turns"], sess)
            self.assertEqual(len(grades), 5)
            self.assertTrue(all(g["ok"] for g in grades), grades)
            self.assertTrue(res["turns"][4]["witness_verified"])
            # Negative control: sublimit double-counting on Turn 4 MUST fail grading
            bad_pred = dict(res["turns"])
            bad_pred[4] = {
                "max_capacity_usd": res["turns"][4]["max_capacity_usd"] * 1.25,
                "steps": res["turns"][4]["steps"],
            }
            bad_grades = _grade_session(bad_pred, res["turns"], sess)
            self.assertFalse(bad_grades[3]["ok"])
            # Negative control: wrong post-cliff capacity on Turn 5 MUST fail grading
            bad_pred5 = dict(res["turns"])
            bad_pred5[5] = {
                "post_cliff_capacity_usd": res["turns"][5]["post_cliff_capacity_usd"] + 50_000_000.0,
                "interpretation_spread_usd": res["turns"][5]["interpretation_spread_usd"],
            }
            self.assertFalse(_grade_session(bad_pred5, res["turns"], sess)[4]["ok"])

    def test_mcp_stress_scope_and_tier_filtering(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p0 = _make_html_fallback(tmp, "s0", "2024-12-31", "EBITDA", 100.0, 200.0)
            _mp, path_p, _dr, _db, oscope, otier, _pr, xfacts = _build_programs_and_prose(
                "T02", "BETA", "ebitda", "EBITDA", 100e6, 100e6, variant=1,  # unrestricted scope
            )
            from qleric.mcp import _load as _mcp_load
            from qleric.surface import solve_docs as _direct_solve

            _raw, _doc0 = _mcp_load(str(p0))
            comp = _direct_solve({p0.name: (_raw, _doc0, str(p0))}, "",
                                  issuer_id="BETA", program=path_p, no_llm=True)
            st = comp["state"]
            st["facts"].update(xfacts)
            st["facts"].setdefault("ebitda", "$100,000,000")
            out_full = mcp_call("solve", {
                "state": st, "op": "path", "program_id": path_p["program_id"],
                "objective_scope": oscope, "objective_tier": otier,
            })
            out = out_full["solution"]
            self.assertTrue(out["ok"])
            self.assertTrue(out["witness_verified"])
            self.assertGreater(out["objective_capacity"], 0.0)


if __name__ == "__main__":
    unittest.main()
