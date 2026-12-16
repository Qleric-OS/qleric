"""Leg 47 surface, post-Leg-48 trim: internal helpers + clean public surface.

The public CLI/MCP surface is now compile/diff/stress (+ ir/tables/mcp
utilities); ``synth_docs``/``solve_program`` remain internal library
helpers in ``qleric.surface`` that compile/stress delegate to.
``discover`` is gone from every front-end. Canonical workflow parity
lives in tests/test_leg48_surface.py.

Run: python3 -m unittest tests.test_leg47_surface -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


def _html(headers, rows, caption="(in millions)"):
    ncol = 1 + len(headers)
    trs = [f'<tr><td colspan="{ncol}">{caption}</td></tr>',
           "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    return ("<html><body><h2>Consolidated Statements of Operations</h2><table>"
            + "".join(trs) + "</table></body></html>").encode()


PRED = {"predicate_id": "p1",
        "statement": "No operative clause restricts incurrence above threshold",
        "polarity_mode": "absence", "target_entities": ["Company"],
        "deontic_scope": ["restriction"], "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"},
                                               {"const": "$5M"}]}}
RAW_PROGRAM = {
    "program_id": "surf1", "predicate": dict(PRED), "base_rule": "DENY",
    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
    "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"greater_of": [
                     {"const": "$1M"},
                     {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}},
                {"basket_id": "B2", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$7M"}}],
    "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                    "conditions": ["C1"], "basket_id": "B1"},
                   {"exception_id": "E2", "effect": "ALLOW",
                    "conditions": ["C1"], "basket_id": "B2"}]}
FACTS = {"metric": {"value": "$1,100,000,000", "grounded": True,
                    "verbatim": "metric $1,100,000,000",
                    "page_number": 1, "doc_id": "covenant"}}
ITEMS = [{"item_id": "i1", "amount": "$105M", "basket_id": "B1"}]


class TestInternalHelpers(unittest.TestCase):
    """synth_docs -> solve_program library chain (compile/stress delegate)."""

    def test_synth_program_then_solve_capacity_and_simulate(self):
        from qleric.surface import solve_program, synth_docs

        synth = synth_docs(program=RAW_PROGRAM)
        self.assertTrue(synth["ok"], synth)
        self.assertEqual(synth["program_id"], "surf1")
        cap = solve_program(synth["program"], FACTS, op="capacity")
        self.assertTrue(cap["ok"], cap.get("errors"))
        self.assertEqual(cap["max_capacity"], 117_000_000.0)  # 10% x 1.1B + $7M
        self.assertTrue(cap["paths"][0]["verified"])
        sim = solve_program(synth["program"], FACTS, op="simulate", items=ITEMS)
        self.assertEqual(sim["verdict"], "COMPLIANT_CERTIFIED")
        self.assertEqual(sim["headrooms"]["B1"]["value"], 5_000_000.0)

    def test_invalid_program_fails_closed(self):
        from qleric.surface import solve_program, synth_docs

        bad = {"program_id": "bad"}  # no predicate etc.
        self.assertFalse(synth_docs(program=bad)["ok"])
        self.assertFalse(solve_program(RAW_PROGRAM, FACTS, op="bogus")["ok"])


class TestTrimmedSurface(unittest.TestCase):
    def test_cli_subcommands_clean(self):
        from qleric.cli import SUBCMDS

        self.assertEqual(SUBCMDS, frozenset(
            {"compile", "diff", "stress", "ir", "tables", "mcp"}))

    def test_mcp_tools_canonical_only(self):
        from qleric.mcp import TOOLS

        names = {t["name"] for t in TOOLS}
        self.assertTrue({"compile", "diff", "stress"} <= names)
        self.assertFalse({"discover", "synth", "solve"} & names)

    def test_no_discover_anywhere_public(self):
        import qleric
        import qleric.surface as surface

        self.assertFalse(hasattr(surface, "discover_docs"))
        self.assertFalse(hasattr(qleric, "discover_docs"))
        # Internal helpers remain importable from the surface module.
        self.assertTrue(hasattr(surface, "synth_docs"))
        self.assertTrue(hasattr(surface, "solve_program"))

    def test_drift_library_still_works(self):
        from qleric import parse
        from qleric.tables.drift import scan_comparative_drift

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            a = d / "fy23.html"
            a.write_bytes(_html(("2023", "2022"), [("Revenue", "1,000", "900")]))
            b = d / "fy24.html"
            b.write_bytes(_html(("2024", "2023"), [("Revenue", "1,200", "1,100")]))
            res = scan_comparative_drift(
                {"fy23.html": parse(a.read_bytes(), "html"),
                 "fy24.html": parse(b.read_bytes(), "html")})
        self.assertEqual(res["findings"][0]["classification"], "SILENT_DRIFT")
        self.assertEqual(res["findings"][0]["old_value"], 1_000_000_000.0)
        self.assertEqual(res["findings"][0]["new_value"], 1_100_000_000.0)
        self.assertEqual(json.loads(json.dumps(res["findings"][0]))["row_key"], "revenue")


if __name__ == "__main__":
    unittest.main()
