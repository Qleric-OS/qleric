"""Hermetic $0 tests for Leg 40: real-filing table reconciliation fixes.

Covers the 40.1 auth contract through ``reconcile_tables`` (per-line
authority marker -> RESTATED; role-only -> UNMOTIVATED_DRIFT) and the
scale/TOC-column dedup regressions from real EDGAR HTML filings.
"""
from __future__ import annotations

import unittest

from qleric import parse
from qleric.documents import Document


def _html_table(preamble: str, rows: list[list[str]], headers=("Line item", "2024")) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = (f"<html><body><p>{preamble}</p><table><thead><tr>{th}</tr></thead>"
            f"<tbody>{trs}</tbody></table></body></html>")
    return parse(html.encode("utf-8"), "html")


def _html_multi(blocks) -> Document:
    parts = []
    for preamble, headers, rows in blocks:
        th = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        parts.append(f"<p>{preamble}</p><table><thead><tr>{th}</tr></thead>"
                     f"<tbody>{trs}</tbody></table>")
    return parse(("<html><body>" + "".join(parts) + "</body></html>").encode(), "html")


class TestRealFilingReconcileBugs(unittest.TestCase):
    """Leg 40.2 critical fixes from real EDGAR HTML filings (AXON/TSLA)."""

    def _rec(self, a, b):
        from qleric import reconcile_tables
        return reconcile_tables([("a", a, "base"), ("b", b, "amendment")],
                                align_renamed=True)

    def _item(self, rec, row_key, period="2024"):
        return next(i for i in rec["items"]
                    if i["row_key"] == row_key and i["period_key"] == period)

    def test_cover_amendment_no_grants_no_authority(self):
        base = _html_table("($ in thousands)", [["Total Revenue", "1,000"]])
        gov = _html_table(
            "AMENDMENT NO. 1 TO ANNUAL REPORT ON FORM 10-K/A (Mark One)",
            [["Total Revenue", "1,250"]])
        rec = self._rec(base, gov)
        self.assertEqual(self._item(rec, "total revenue")["status"],
                         "UNMOTIVATED_DRIFT")

    def test_genuine_restatement_cue_still_authorizes(self):
        base = _html_table("($ in thousands)", [["Total Revenue", "1,000"]])
        amd = _html_table(
            "($ in thousands) Restatement of Previously Issued Financial Statements",
            [["Total Revenue", "1,250"]])
        rec = self._rec(base, amd)
        item = self._item(rec, "total revenue")
        self.assertEqual(item["status"], "RESTATED")
        self.assertEqual(item["superseded"], [1_000_000.0])

    def test_toc_page_column_never_reconciled(self):
        toc_a = (("", ["Item", "Page"], [["Item 10", "93"], ["Item 1", "4"]]),
                 ("($ in thousands)", ["Line item", "2024"], [["Cash", "100"]]))
        toc_b = (("", ["Item", "Page"], [["Item 10", "1"], ["Item 1", "4"]]),
                 ("($ in thousands)", ["Line item", "2024"], [["Cash", "100"]]))
        rec = self._rec(_html_multi(toc_a), _html_multi(toc_b))
        self.assertFalse(any(i["period_key"] == "page" for i in rec["items"]),
                         rec["items"])
        self.assertEqual(rec["drift_count"], 0)

    def test_explicit_scale_reprint_wins_dedup(self):
        # MD&A summary (no banner) reprints the balance-sheet figure; the
        # explicitly-scaled audited statement must win within the filing.
        base = _html_multi([
            ("Summary", ["Line item", "2024"], [["Cash and equivalents", "454,844"]]),
            ("($ in thousands)", ["Line item", "2024"], [["Cash and equivalents", "454,844"]]),
        ])
        amd = _html_table("($ in thousands)", [["Cash and equivalents", "454,844"]],
                          headers=("Line item", "2024 As Restated"))
        rec = self._rec(base, amd)
        item = self._item(rec, "cash and equivalents")
        self.assertEqual(item["status"], "UNCHANGED")
        self.assertEqual(item["value"], 454_844_000.0)

    def test_pure_scale_representation_is_not_restatement(self):
        base = _html_table("", [["Cash and equivalents", "454,844"]])
        amd = _html_table("($ in thousands)", [["Cash and equivalents", "454,844"]],
                          headers=("Line item", "2024 As Restated"))
        rec = self._rec(base, amd)
        item = self._item(rec, "cash and equivalents")
        self.assertEqual(item["status"], "UNCHANGED")
        self.assertEqual(item["value"], 454_844_000.0)



if __name__ == "__main__":
    unittest.main()
