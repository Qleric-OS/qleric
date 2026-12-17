"""E5 real-world watch CLI dogfood regressions ($0, hermetic).

Pins the four real-world friction points uncovered by running
``python -m qleric.watch --once`` end-to-end across sequential SEC filings
(10-K -> 10-Q -> 8-K Ex-10.1) and IFRS 20-F -> 6-K filings:
1. ``qleric.state.verify_state_pins(load_state(path))`` resolving relative
   ``archive/<sha>.<ext>`` paths stored by ``qleric.watch``.
2. Trailing-word currency captions like ``(in millions of euros)`` and
   ``(in thousands of pounds sterling)`` propagating currency to cells
   without a leading currency symbol.
3. IFRS ``Turnover`` binding to canonical ``revenue`` + ``ltm_revenue``.
4. ``bind_state_facts`` preferring dated claims over non-dated header rows
   and newer fiscal periods over older shorter-label rows (Shopify Q1 bug).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from qleric import parse
from qleric.program import bind_state_facts
from qleric.state import load_state, verify_state_pins
from qleric.tables.hierarchy import tables_to_json


def _run_watch_cli(dataroom: Path, issuer_id: str,
                   root: Path | None = None) -> tuple[int, dict]:
    cmd = [sys.executable, "-m", "qleric.watch", "--once",
           "--dataroom", str(dataroom), "--issuer-id", issuer_id]
    if root is not None:
        cmd += ["--root", str(root)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, json.loads(proc.stdout)


_TEN_K_HTML = """<!DOCTYPE html><html><body>
<h1>FORM 10-K</h1><p>Filed February 20, 2025.</p>
<h2>Consolidated Statements of Operations</h2>
<p>(in millions of dollars)</p>
<table>
  <tr><th>Line Item</th><th>Year Ended December 31, 2024</th><th>Year Ended December 31, 2023</th></tr>
  <tr><td>Total revenue</td><td>$10,000</td><td>$9,000</td></tr>
  <tr><td>Net income</td><td>1,500</td><td>1,200</td></tr>
</table>
<h2>Consolidated Balance Sheets</h2>
<p>(in millions of dollars)</p>
<table>
  <tr><th>Line Item</th><th>December 31, 2024</th><th>December 31, 2023</th></tr>
  <tr><td>Cash and cash equivalents</td><td>$2,000</td><td>$1,800</td></tr>
  <tr><td>Total assets</td><td>18,000</td><td>16,500</td></tr>
</table>
</body></html>"""

_TEN_Q_HTML = """<!DOCTYPE html><html><body>
<h1>FORM 10-Q</h1><p>Filed May 5, 2025.</p>
<h2>Consolidated Statements of Operations</h2>
<p>(in millions of dollars)</p>
<table>
  <tr><th>Line Item</th><th>Three Months Ended March 31, 2025</th><th>Three Months Ended March 31, 2024</th></tr>
  <tr><td>Total revenue</td><td>$2,800</td><td>$2,400</td></tr>
  <tr><td>Net income</td><td>420</td><td>350</td></tr>
</table>
</body></html>"""

_EX10_1_HTML = """<!DOCTYPE html><html><body>
<h1>CREDIT AGREEMENT</h1>
<p>Section 6.01 Indebtedness. The Borrower shall not incur Indebtedness
except Permitted Indebtedness up to $500,000,000.</p>
</body></html>"""

_IFRS_20F_HTML = """<!DOCTYPE html><html><body>
<h1>FORM 20-F — Annual Report (IFRS)</h1>
<p>Filed March 15, 2025.</p>
<h2>Consolidated Statements of Profit or Loss</h2>
<p>(in millions of euros)</p>
<table>
  <tr><th>Line Item</th><th>Year Ended December 31, 2024 (€M)</th><th>Year Ended December 31, 2023 (€M)</th></tr>
  <tr><td>Turnover</td><td>€12.450,5</td><td>€11.200,0</td></tr>
  <tr><td>Profit for the year</td><td>1.840,2</td><td>1.610,0</td></tr>
</table>
<h2>Consolidated Statements of Financial Position</h2>
<p>(in thousands of pounds sterling)</p>
<table>
  <tr><th>Line Item</th><th>As of December 31, 2024</th><th>As of December 31, 2023</th></tr>
  <tr><td>Borrowings</td><td>5.200,0</td><td>4.800,0</td></tr>
</table>
</body></html>"""

_IFRS_6K_HTML = """<!DOCTYPE html><html><body>
<h1>FORM 6-K — Interim Financial Statements (IFRS)</h1>
<p>Filed August 5, 2025.</p>
<h2>Consolidated Statements of Profit or Loss</h2>
<p>(in millions of euros)</p>
<table>
  <tr><th>Line Item</th><th>Six Months Ended June 30, 2025 (€M)</th><th>Six Months Ended June 30, 2024 (€M)</th></tr>
  <tr><td>Turnover</td><td>€6.520,0</td><td>€6.010,0</td></tr>
  <tr><td>Profit for the year</td><td>980,5</td><td>890,0</td></tr>
</table>
</body></html>"""


class TestWatchDogfoodRegressions(unittest.TestCase):
    def test_watch_default_root_and_verify_state_pins(self):
        with tempfile.TemporaryDirectory(prefix="e5_seq_") as td:
            dr = Path(td) / "dataroom"
            dr.mkdir()
            for fname, body in [
                ("01_fy24_10k.htm", _TEN_K_HTML),
                ("02_q1_25_10q.htm", _TEN_Q_HTML),
                ("03_ex10_1.htm", _EX10_1_HTML),
            ]:
                (dr / fname).write_text(body, encoding="utf-8")
                rc, out = _run_watch_cli(dr, "ACME")
                self.assertEqual(rc, 0)
                self.assertTrue(out["ok"])
                self.assertEqual(len(out["applied"]), 1)
                self.assertEqual(out["quarantined"], [])

            # Replay pass must skip all 3 and never scan .qleric-watch/archive
            rc_r, out_r = _run_watch_cli(dr, "ACME")
            self.assertEqual(rc_r, 0)
            self.assertEqual(len(out_r["applied"]), 0)
            self.assertEqual(len(out_r["skipped"]), 3)

            watch_root = dr / ".qleric-watch"
            st = load_state(str(watch_root / "state.json"))
            self.assertEqual(st.schema_version, "7.1")
            self.assertEqual(len(st.filings), 3)
            pins = verify_state_pins(st)
            self.assertTrue(pins["ok"], pins)
            self.assertEqual(pins["checked"], 3)
            self.assertTrue((watch_root / "state.prev.json").exists())

            bound = bind_state_facts(None, st)
            self.assertAlmostEqual(bound["revenue"]["numeric_value"], 2_800_000_000.0)
            self.assertAlmostEqual(bound["ltm_revenue"]["numeric_value"], 10_400_000_000.0)

    def test_watch_ifrs_20f_to_6k_eur_currency_and_ltm(self):
        doc = parse(_IFRS_20F_HTML.encode("utf-8"), "html")
        tbls = tables_to_json(doc)
        self.assertEqual(tbls[0]["scale_unit"]["currency"], "EUR")
        self.assertEqual(tbls[0]["scale_unit"]["multiplier"], 1_000_000)
        self.assertEqual(tbls[1]["scale_unit"]["currency"], "GBP")
        self.assertEqual(tbls[1]["scale_unit"]["multiplier"], 1_000)

        with tempfile.TemporaryDirectory(prefix="e5_ifrs_") as td:
            dr = Path(td) / "dataroom"
            dr.mkdir()
            (dr / "01_2024_20f.htm").write_text(_IFRS_20F_HTML, encoding="utf-8")
            rc1, out1 = _run_watch_cli(dr, "EUROCORP")
            self.assertEqual(rc1, 0)
            self.assertTrue(out1["ok"])

            (dr / "02_2025_6k.htm").write_text(_IFRS_6K_HTML, encoding="utf-8")
            rc2, out2 = _run_watch_cli(dr, "EUROCORP")
            self.assertEqual(rc2, 0)
            self.assertTrue(out2["ok"])

            st = load_state(str(dr / ".qleric-watch" / "state.json"))
            self.assertTrue(verify_state_pins(st)["ok"])
            bound = bind_state_facts(None, st)
            self.assertEqual(bound["revenue"]["currency"], "EUR")
            self.assertAlmostEqual(bound["revenue"]["numeric_value"], 6_520_000_000.0)
            self.assertEqual(bound["ltm_revenue"]["currency"], "EUR")
            self.assertAlmostEqual(bound["ltm_revenue"]["numeric_value"], 12_960_500_000.0)
            # Profit for the year had no € symbol in its cell; must inherit EUR.
            self.assertEqual(bound["net_income"]["currency"], "EUR")
            self.assertAlmostEqual(bound["net_income"]["numeric_value"], 980_500_000.0)
            # Borrowings in (in thousands of pounds sterling) -> GBP.
            self.assertEqual(bound["total_debt"]["currency"], "GBP")
            self.assertAlmostEqual(bound["total_debt"]["numeric_value"], 5_200_000.0)

    def test_bind_state_facts_dated_and_newer_period_wins(self):
        state = {
            "schema_version": "7.1",
            "filings": [{"doc_id": "10k"}, {"doc_id": "10q"}],
            "statements": {
                "10k": {
                    "tables": [{
                        "statement_type": "income_statement",
                        "claims": [{
                            "row_key": "total revenues",
                            "period_key": "years ended december 31",
                            "scaled_value": 8880.0,
                            "currency": "USD",
                            "unit_kind": "currency",
                            "doc_id": "10k",
                            "grounded": True,
                        }],
                    }],
                },
                "10q": {
                    "tables": [{
                        "statement_type": "other",
                        "claims": [
                            {
                                "row_key": "revenues",
                                "period_key": "2024-03-31",
                                "scaled_value": 1861.0,
                                "currency": "USD",
                                "unit_kind": "currency",
                                "doc_id": "10q",
                                "grounded": True,
                            },
                            {
                                "row_key": "total revenue",
                                "period_key": "2025-03-31",
                                "scaled_value": 2_360_000_000.0,
                                "currency": "USD",
                                "unit_kind": "currency",
                                "doc_id": "10q",
                                "grounded": True,
                            },
                        ],
                    }],
                },
            },
        }
        bound = bind_state_facts(None, state)
        self.assertAlmostEqual(bound["revenue"]["numeric_value"], 2_360_000_000.0)
        self.assertEqual(bound["revenue"]["period_key"], "2025-03-31")

    def test_watch_same_doc_id_collision_quarantines(self):
        with tempfile.TemporaryDirectory(prefix="e5_col_") as td:
            dr = Path(td) / "dataroom"
            dr.mkdir()
            (dr / "ex10_1.htm").write_text(_EX10_1_HTML, encoding="utf-8")
            rc1, out1 = _run_watch_cli(dr, "COLLIDE")
            self.assertEqual(rc1, 0)
            self.assertEqual(len(out1["applied"]), 1)

            # Overwrite same filename with different bytes -> fail-closed quarantine (rc=1)
            (dr / "ex10_1.htm").write_text(
                _EX10_1_HTML.replace("$500,000,000", "$750,000,000"), encoding="utf-8"
            )
            rc2, out2 = _run_watch_cli(dr, "COLLIDE")
            self.assertEqual(rc2, 1)
            self.assertFalse(out2["ok"])
            self.assertEqual(len(out2["quarantined"]), 1)
            st = load_state(str(dr / ".qleric-watch" / "state.json"))
            self.assertTrue(verify_state_pins(st)["ok"])
            self.assertEqual(len(st.filings), 1)


if __name__ == "__main__":
    unittest.main()
