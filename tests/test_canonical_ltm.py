"""H4 regression tests: canonical aliasing + fail-closed LTM.

Key guard: balance-sheet *stock* concepts (cash, accounts payable,
...) must never get an LTM roll-up — FY + YTD_curr − YTD_prev is only
valid for flow concepts. Cash-flow statements carry working-capital
and ending-cash stock rows, so the exclusion keys on the concept's
home statement, not the row's statement type alone.
"""
from __future__ import annotations

import unittest

from qleric.identity import canonical_metric
from qleric.program import bind_state_facts


def _claim(row_key, period_key, value, duration=None, stype="income_statement",
           col_header=""):
    c = {"row_key": row_key, "period_key": period_key,
         "scaled_value": float(value), "currency": "USD",
         "unit_kind": "currency", "doc_id": "d1",
         "verbatim": f"{row_key} {value}", "grounded": True,
         "col_header": col_header, "statement_type": stype}
    if duration:
        c["duration"] = duration
    return c


def _state(claims_by_type):
    tables = [{"statement_type": st, "claims": claims}
              for st, claims in claims_by_type.items()]
    return {"filings": [{"doc_id": "d1"}],
            "statements": {"d1": tables}, "facts": {}}


def _triple(row_key, stype, fy=1000.0, prev=700.0, curr=800.0):
    return _state({stype: [
        _claim(row_key, "2024", fy, "FY", stype),
        _claim(row_key, "2024-09-30", prev, "9M", stype),
        _claim(row_key, "2025-09-30", curr, "9M", stype),
    ]})


class TestCanonicalMetric(unittest.TestCase):
    def test_core_mappings(self):
        cases = {
            "Total revenue": "revenue", "Net sales": "revenue",
            "Cash and cash equivalents": "cash",
            "Total assets": "total_assets",
            "Net income (loss)": "net_income",
            "Operating income (loss)": "operating_income",
            "Interest expense, net": "interest_expense",
            "Depreciation and amortization": "da",
            "Consolidated EBITDA": "ebitda",
            "Total debt": "total_debt",
            "Accounts payable": "accounts_payable",
            "Accounts receivable, net": "accounts_receivable",
        }
        for label, concept in cases.items():
            self.assertEqual(canonical_metric(label), concept, label)

    def test_lookalikes_stay_unmapped(self):
        for label in ("Deferred revenue", "Gross margin",
                      "Comprehensive income", "Restricted cash"):
            self.assertIsNone(canonical_metric(label), label)


class TestLtmRollup(unittest.TestCase):
    def test_flow_ltm_derives_with_provenance(self):
        bound = bind_state_facts(None, _triple("Total revenue", "income_statement"))
        rec = bound["ltm_revenue"]
        self.assertEqual(rec["numeric_value"], 1100.0)
        self.assertEqual(rec["source"], "ltm_derived")
        legs = rec["ltm_provenance"]
        self.assertEqual([p["duration"] for p in legs], ["FY", "9M", "9M"])
        self.assertEqual([p["numeric_value"] for p in legs], [1000.0, 800.0, 700.0])

    def test_balance_sheet_stock_never_derives_from_cash_flow(self):
        # Ending-cash / working-capital rows live on cash-flow
        # statements but are point-in-time stocks: no LTM roll-up.
        for row_key, concept in (
                ("Cash and cash equivalents", "cash"),
                ("Accounts payable", "accounts_payable"),
                ("Accounts receivable", "accounts_receivable"),
                ("Inventories", "inventory")):
            bound = bind_state_facts(None, _triple(row_key, "cash_flow"))
            self.assertNotIn(f"ltm_{concept}", bound, row_key)
            # Alias fields of stock concepts must not leak either.
            self.assertNotIn("ltm_cash_and_cash_equivalents", bound, row_key)
            # Canonical bind itself still works (exact/canonical keys).
            self.assertIn(concept, bound, row_key)

    def test_balance_sheet_stock_never_derives_from_balance_sheet(self):
        bound = bind_state_facts(None, _triple("Total assets", "balance_sheet"))
        self.assertNotIn("ltm_total_assets", bound)

    def test_fail_closed_missing_leg(self):
        state = _state({"income_statement": [
            _claim("Total revenue", "2024", 1000, "FY"),
            _claim("Total revenue", "2025-09-30", 800, "9M"),
        ]})
        self.assertNotIn("ltm_revenue", bind_state_facts(None, state))

    def test_fail_closed_unverified_duration(self):
        state = _state({"income_statement": [
            _claim("Total revenue", "2024", 1000),
            _claim("Total revenue", "2024-09-30", 700),
            _claim("Total revenue", "2025-09-30", 800),
        ]})
        self.assertNotIn("ltm_revenue", bind_state_facts(None, state))

    def test_fail_closed_duration_mixing(self):
        state = _state({"income_statement": [
            _claim("Total revenue", "2024", 1000, "FY"),
            _claim("Total revenue", "2024-09-30", 700, "9M"),
            _claim("Total revenue", "2025-06-30", 500, "6M"),
        ]})
        self.assertNotIn("ltm_revenue", bind_state_facts(None, state))


if __name__ == "__main__":
    unittest.main()
