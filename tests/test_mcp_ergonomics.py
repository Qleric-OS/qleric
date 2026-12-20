"""v9 Slice 2: MCP stress schema ergonomics and actionable validation hints ($0)."""
from __future__ import annotations

import unittest

from qleric import mcp
from qleric.state import IssuerState
from qleric.surface import stress_state


def _sample_state() -> dict:
    return IssuerState.from_dict({
        "schema_version": "7.1",
        "programs": {
            "notes": {
                "program_id": "notes",
                "base_rule": "DENY",
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "aggregate_cap": {"const": 100_000_000.0}}],
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                "conditions": [], "basket_id": "B1"}],
                "governance_rules": [
                    {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True},
                    {"rule_id": "G_PAY", "threshold_pct": 100.0,
                     "scope_tags": ["payment_terms"]},
                ],
            }
        },
        "facts": {},
    }).to_dict()


class TestMcpErgonomics(unittest.TestCase):
    def test_solve_schema_properties_have_descriptions_and_proposed_changes(self):
        self.assertEqual([t["name"] for t in mcp.TOOLS], ["solve"])
        solve_tool = mcp.TOOLS[0]
        props = solve_tool["inputSchema"]["properties"]
        self.assertIn("proposed_changes", props)
        self.assertIn("changes", props)
        self.assertIn("filed_as_of", props)
        self.assertIn("compare_paths", props)
        self.assertIn("lens", props)
        for name, spec in props.items():
            self.assertTrue(str(spec.get("description") or "").strip(),
                            f"MCP solve property {name!r} missing description")
        desc = solve_tool["description"]
        for op in ("stack", "consent", "amend"):
            self.assertIn(op, desc)

    def test_mcp_consent_accepts_both_proposed_changes_and_changes(self):
        st = _sample_state()
        ch = [{"program_id": "notes", "kind": "payment_terms", "tags": ["payment_terms"]}]
        r1 = mcp.call("solve", {"state": st, "op": "consent", "proposed_changes": ch})
        r2 = mcp.call("solve", {"state": st, "op": "consent", "changes": ch})
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["solution"]["max_threshold_pct"], 100.0)
        self.assertEqual(r1, r2)

    def test_validation_errors_include_actionable_hints(self):
        st = _sample_state()
        bad_op = stress_state(st, op="bogus")
        self.assertFalse(bad_op["ok"])
        self.assertIn("stack", bad_op.get("hint", ""))

        no_ch = stress_state(st, op="consent")
        self.assertFalse(no_ch["ok"])
        self.assertIn("proposed_changes", no_ch.get("hint", ""))

        no_amt = stress_state(st, op="amend")
        self.assertFalse(no_amt["ok"])
        self.assertIn("target_amount", no_amt.get("hint", ""))

        bad_pid = stress_state(st, op="stack", program_ids=["ghost"])
        self.assertFalse(bad_pid["ok"])
        self.assertIn("notes", bad_pid.get("hint", ""))

        empty_st = IssuerState.from_dict({"schema_version": "7.1"}).to_dict()
        no_prog = stress_state(empty_st, op="stack")
        self.assertFalse(no_prog["ok"])
        self.assertTrue(no_prog.get("hint"))

    def test_planner_agent_loop_recovers_via_history_and_hint(self):
        from unittest.mock import patch
        from evals.eval_v8_stack import _grade, _run_planner_arm, _tasks

        task = next(t for t in _tasks() if t["id"] == "v8t03_consent")
        seen_hist = []

        def fake_chat(system, user, schema_hint="", model=None, timeout=45, history=None):
            seen_hist.append(list(history or []))
            if not history:
                # Turn 1: omit proposed_changes -> triggers surface.py hint
                return {"calls": [{"op": "consent"}]}
            if len(seen_hist) == 2:
                self.assertIn("proposed_changes", user)
                return {"calls": task["calls"]}
            return {"done": True}

        with patch("qleric.lm.chat", side_effect=fake_chat):
            res = _run_planner_arm(task, "mock-model", max_turns=3)
        self.assertEqual(res["turns"], 3)
        self.assertEqual(_grade(task, res["answer"]), [])
        self.assertTrue(seen_hist[1])

    def test_mcp_solve_skeleton_and_closure_caps(self):
        import tempfile
        from pathlib import Path

        tool_names = [t["name"] for t in mcp.TOOLS]
        self.assertEqual(tool_names, ["solve"])
        solve_props = mcp.TOOLS[0]["inputSchema"]["properties"]
        self.assertIn("section_ids", solve_props)
        self.assertIn("no_llm", solve_props)

        txt = (
            'Section 1.01. Defined Terms. "Required Lenders" means Lenders holding more than 50% of Loans.\n'
            "Section 7.10. Financial Covenant. Consolidated First Lien Net Leverage Ratio shall not exceed 4.25:1.00.\n"
            "Section 9.02. Amendments. Release of all Collateral requires consent of 66-2/3% of Holders.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "credit.txt"
            p.write_text(txt, encoding="utf-8")
            c_res = mcp.call("solve", {"paths": [str(p)], "no_llm": True, "issuer_id": "ACME"})
            self.assertTrue(c_res["ok"])
            self.assertNotIn("state", c_res)
            from qleric.mcp import _load as _mcp_load
            from qleric.surface import solve_docs as _direct_solve

            _data, _doc = _mcp_load(str(p))
            st = _direct_solve({p.name: (_data, _doc)}, no_llm=True, issuer_id="ACME")["state"]
            self.assertIn("doc_index", st)

            # Skeleton mode (empty question) reuses state.doc_index with <= 2500 cap
            sk = mcp.call("solve", {"state": st, "no_llm": True, "max_chars": 99999})
            self.assertTrue(sk["ok"])
            self.assertEqual(sk["evidence"]["mode"], "skeleton")
            self.assertLessEqual(sk["evidence"]["char_len"], 2500)
            self.assertIn("7.10", sk["evidence"]["text"])

            # Closure mode clamps hard to <= 6000 chars even when caller asks for 50000
            cl = mcp.call("solve", {
                "paths": [str(p)], "state": st, "no_llm": True,
                "question": "What is the Section 7.10 leverage cap?",
                "section_ids": ["7.10"], "max_chars": 50000,
            })
            self.assertTrue(cl["ok"])
            self.assertLessEqual(cl["evidence"]["char_len"], 6000)
            self.assertIn("4.25:1.00", cl["evidence"]["text"])


if __name__ == "__main__":
    unittest.main()
