"""Hermetic $0 tests for Leg 44.2: intra-filing table/prose & math-break scanner.

Fixtures are EDGAR-shaped HTML through the real ingest stack. Covers the
three break kinds, the hostile decoys (half-ULP rounding overlap,
segment-vs-consolidated scope collision, sign-convention flips, disclosed
reclassification), and the ranker evidence contract on every break.
"""
from __future__ import annotations

import time
import unittest

from qleric import discover_internal_breaks, parse, scan_internal_breaks
from qleric.discover import rank_findings


def _tbl(headers, rows, caption=""):
    cap = f'<tr><td colspan="3">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        trs.append("<tr><td>" + "</td><td>".join(map(str, r)) + "</td></tr>")
    return "<table>" + "".join(trs) + "</table>"


def _doc(body: str):
    return parse(("<html><body>" + body + "</body></html>").encode(), "html")


def _kinds(res):
    return [(b["kind"], b["period_key"]) for b in res["breaks"] if not b["explained"]]


class TestSubtotalMathBreak(unittest.TestCase):
    def test_broken_subtotal_fires_with_intervals(self):
        doc = _doc(_tbl(["", "2024", "2023"],
                        [("Product revenue", "600", "500"),
                         ("Service revenue", "400", "300"),
                         ("Total revenue", "900", "800")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        hits = [b for b in res["breaks"] if b["kind"] == "SUBTOTAL_MATH_BREAK"]
        # 2024: 600+400=1000 vs reported 900 breaks. 2023: 500+300=800 agrees.
        self.assertEqual([b["period_key"] for b in hits], ["2024"])
        b = hits[0]
        self.assertEqual(b["old_value"], 900_000_000.0)
        self.assertEqual(b["new_value"], 1_000_000_000.0)
        self.assertGreater(b["interval_gap"], 0.0)
        self.assertEqual([c["row_label"] for c in b["children"]],
                         ["Product revenue", "Service revenue"])
        self.assertEqual(res["subtotal_math_break_count"], 1)
        self.assertEqual(res["decision"], "NEEDS_REVIEW")

    def test_clean_subtotal_silent(self):
        doc = _doc(_tbl(["", "2024"],
                        [("Product revenue", "600"), ("Service revenue", "400"),
                         ("Total revenue", "1,000")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])
        self.assertEqual(res["checked"]["subtotal_checks"], 1)
        self.assertEqual(res["decision"], "VERIFIED")

    def test_intermediate_subtotal_then_grand_total(self):
        rows = [("Cash", "100"), ("Receivables", "150"),
                ("Subtotal current assets", "250"), ("Inventory", "50"),
                ("Total assets", "300")]
        res = scan_internal_breaks(_doc(_tbl(["", "2024"], rows, "(in thousands)")), "d0")
        self.assertEqual(res["breaks"], [])
        rows_bad = [("Cash", "100"), ("Receivables", "150"),
                    ("Subtotal current assets", "250"), ("Inventory", "50"),
                    ("Total assets", "310")]
        res2 = scan_internal_breaks(_doc(_tbl(["", "2024"], rows_bad, "(in thousands)")), "d0")
        self.assertEqual([b["row_label"] for b in res2["breaks"]], ["Total assets"])

    def test_nested_intermediate_data_row_not_double_counted(self):
        # "Current portion" (indent 1) sums Cash+Securities (indent 2);
        # grand total = Current portion + Receivables. Deeper rows are
        # not also direct children of the grand total.
        import fitz
        from qleric import parse as _parse
        d = fitz.open()
        p = d.new_page()
        y = 50
        rows = [["", "2024"],
                ["Current portion", "100"],
                ["Cash and equivalents", "60"],
                ["Marketable securities", "40"],
                ["Accounts receivable", "25"],
                ["Total assets", "125"]]
        indents = [0, 1, 2, 2, 1, 0]
        for ri, row in enumerate(rows):
            p.draw_rect(fitz.Rect(50, y, 220, y + 22), color=(0, 0, 0), width=0.8)
            p.draw_rect(fitz.Rect(220, y, 350, y + 22), color=(0, 0, 0), width=0.8)
            p.insert_text((50 + indents[ri] * 18, y + 15), row[0], fontsize=9.5)
            p.insert_text((225, y + 15), row[1], fontsize=9.5)
            y += 22
        doc = _parse(d.tobytes(), "pdf")
        res = scan_internal_breaks(doc, "d0")
        hits = [b for b in res["breaks"] if b["kind"] == "SUBTOTAL_MATH_BREAK"
                and b["row_label"] == "Total assets"]
        self.assertEqual(hits, [])

    def test_blank_child_aborts_fail_closed(self):
        doc = _doc(_tbl(["", "2024"],
                        [("Product revenue", "600"), ("Service revenue", ""),
                         ("Total revenue", "900")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])


class TestTableProseConflict(unittest.TestCase):
    def test_dollar_and_percent_conflicts_fire(self):
        doc = _doc("<p>Total revenue was $950 million in 2024. "
                   "Gross margin was 42.5% in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("Product revenue", "600"), ("Service revenue", "400"),
                           ("Total revenue", "1,000"), ("Gross margin %", "38.5")],
                          "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        prose = [b for b in res["breaks"] if b["kind"] == "TABLE_PROSE_CONFLICT"]
        self.assertEqual(len(prose), 2)
        by_old = {b["old_value"]: b for b in prose}
        self.assertEqual(by_old[1_000_000_000.0]["new_value"], 950_000_000.0)
        self.assertEqual(by_old[38.5]["new_value"], 42.5)
        self.assertEqual(res["table_prose_conflict_count"], 2)

    def test_prose_agreeing_with_table_silent(self):
        doc = _doc("<p>Total revenue was $1,000 million in 2024.</p>"
                   + _tbl(["", "2024"], [("Total revenue", "1,000")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])
        self.assertGreaterEqual(res["checked"]["prose_mentions"], 1)

    def test_half_ulp_rounding_overlap_silent(self):
        # $412.8M prose = [412.75M, 412.85M]; table 412,847 (in thousands)
        # = [412.8465M, 412.8475M]. Intervals overlap: rounding, not a break.
        doc = _doc("<p>Revenue was $412.8 million in 2024.</p>"
                   + _tbl(["", "2024"], [("Revenue", "412,847")], "(in thousands)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])
        self.assertEqual(res["decision"], "VERIFIED")

    def test_delta_mention_vetoed_but_level_mention_fires(self):
        doc = _doc("<p>Total revenue increased by $100 million in 2024.</p>"
                   + _tbl(["", "2024"], [("Total revenue", "1,000")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"] if b["kind"] == "TABLE_PROSE_CONFLICT"], [])
        doc2 = _doc("<p>Total revenue increased to $950 million in 2024.</p>"
                    + _tbl(["", "2024"], [("Total revenue", "1,000")], "(in millions)"))
        res2 = scan_internal_breaks(doc2, "d0")
        self.assertEqual(len([b for b in res2["breaks"]
                              if b["kind"] == "TABLE_PROSE_CONFLICT"]), 1)

    def test_footnote_marker_is_not_money_and_generic_token_not_label(self):
        doc = _doc("<p>(2) Unused disclosure note not linked to any cell. "
                   "Senior notes are described in (2) above.</p>"
                   + _tbl(["", "2024"], [("Senior Notes", "300")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "TABLE_PROSE_CONFLICT"], [])

    def test_per_share_prose_conflict(self):
        doc = _doc("<p>Earnings per share were $2.45 per share in 2024.</p>"
                   + _tbl(["", "2024"], [("Net income per share", "2.10")],
                          "(in millions, except per share data)"))
        # Label "Net income per share": prose label tokens include "per share".
        res = scan_internal_breaks(doc, "d0")
        hits = [b for b in res["breaks"] if b["kind"] == "TABLE_PROSE_CONFLICT"]
        # Binding is fail-closed on label recall; when bound it must be per_share.
        for b in hits:
            self.assertEqual(b["unit_kind"], "per_share")
        self.assertEqual(len(hits), 1)


class TestFootnoteRollup(unittest.TestCase):
    def test_breakdown_short_of_agreed_total_fires_rollup_not_subtotal(self):
        doc = _doc(_tbl(["", "2024"],
                        [("Net revenue", "1,000"), ("Cost of revenue", "600")],
                        "(in millions)")
                   + "<p>Note 5. Revenue by source.</p>"
                   + _tbl(["", "2024"],
                          [("Products", "600"), ("Services", "300"),
                           ("Total net revenue", "1,000")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        kinds = [b["kind"] for b in res["breaks"]]
        self.assertEqual(kinds, ["FOOTNOTE_ROLLUP_BREAK"])
        b = res["breaks"][0]
        self.assertEqual(b["old_value"], 1_000_000_000.0)  # primary total
        self.assertEqual(b["new_value"], 900_000_000.0)    # breakdown sum
        self.assertEqual(res["footnote_rollup_break_count"], 1)
        self.assertEqual(res["subtotal_math_break_count"], 0)

    def test_self_consistent_footnote_total_disagreeing_with_primary(self):
        doc = _doc(_tbl(["", "2024"], [("Net revenue", "1,000")], "(in millions)")
                   + "<p>Note 5. Revenue by source.</p>"
                   + _tbl(["", "2024"],
                          [("Products", "600"), ("Services", "300"),
                           ("Total net revenue", "900")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b["kind"] for b in res["breaks"]], ["FOOTNOTE_ROLLUP_BREAK"])

    def test_segment_total_never_pairs_with_consolidated(self):
        doc = _doc("<h2>Consolidated Statements of Operations</h2>"
                   + _tbl(["", "2024"],
                          [("Net revenues", "1,200"), ("Cost of revenues", "700"),
                           ("Gross profit", "500")], "(in millions)")
                   + "<h2>Segment Information</h2><p>Segment detail follows. "
                     "Segment net revenues were $300 million in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("Products", "180"), ("Services", "120"),
                           ("Total net revenues", "300")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])
        self.assertTrue(any(s["status"] == "SEGMENT_COLLISION"
                            for s in res["suppressed_candidates"]))

    def test_segment_prose_binds_segment_table(self):
        doc = _doc("<h2>Consolidated Statements of Operations</h2>"
                   + _tbl(["", "2024"], [("Net revenues", "1,200")], "(in millions)")
                   + "<p>Segment net revenues were $350 million in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("Products", "180"), ("Services", "120"),
                           ("Total net revenues", "300")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        hits = [b for b in res["breaks"] if b["kind"] == "TABLE_PROSE_CONFLICT"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["old_value"], 300_000_000.0)  # segment, not 1.2B


class TestFootnoteCueFixes(unittest.TestCase):
    """Subset-containment scope regression: cue sets, not overlap."""

    def test_no_total_segment_heading_suppressed(self):
        doc = _doc("<h2>Statements of Operations</h2>"
                   + _tbl(["", "2024"], [("Net revenue", "1,200")], "(in millions)")
                   + "<h2>Segment net revenue by source</h2>"
                   + _tbl(["", "2024"], [("Products", "180"), ("Services", "120")],
                          "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "FOOTNOTE_ROLLUP_BREAK"], [])
        self.assertTrue(any(s["status"] == "SEGMENT_COLLISION"
                            for s in res["suppressed_candidates"]))

    def test_cue_overlap_no_longer_compatible(self):
        doc = _doc("<h2>Consolidated Segment Results</h2>"
                   + _tbl(["", "2024"], [("Net revenues", "1,200")], "(in millions)")
                   + "<h2>Segment Information</h2>"
                   + _tbl(["", "2024"],
                          [("Products", "180"), ("Services", "120"),
                           ("Total net revenues", "300")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "FOOTNOTE_ROLLUP_BREAK"], [])
        self.assertTrue(any(s["status"] == "SEGMENT_COLLISION"
                            for s in res["suppressed_candidates"]))

    def test_disjoint_cues_still_suppressed(self):
        doc = _doc("<h2>Consolidated Statements of Operations</h2>"
                   + _tbl(["", "2024"], [("Net revenues", "1,200")], "(in millions)")
                   + "<h2>Segment Information</h2>"
                   + _tbl(["", "2024"],
                          [("Products", "180"), ("Services", "120"),
                           ("Total net revenues", "300")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "FOOTNOTE_ROLLUP_BREAK"], [])

    def test_no_total_legit_agrees_silent(self):
        doc = _doc("<h2>Statements of Operations</h2>"
                   + _tbl(["", "2024"], [("Net revenue", "300")], "(in millions)")
                   + "<h2>Net revenue by source</h2>"
                   + _tbl(["", "2024"], [("Products", "180"), ("Services", "120")],
                          "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])

    def test_agreeing_primary_preferred_over_earliest(self):
        doc = _doc(_tbl(["", "2024"], [("Total current assets", "909")], "(in millions)")
                   + _tbl(["", "2024"], [("Total current assets", "1,477")],
                          "(in millions)")
                   + "<h2>Current assets detail</h2>"
                   + _tbl(["", "2024"],
                          [("Cash", "800"), ("Receivables", "600"),
                           ("Total current assets", "1,477")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        hits = [b for b in res["breaks"] if b["kind"] == "FOOTNOTE_ROLLUP_BREAK"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["old_value"], 1_477_000_000.0)


class TestF9Gates(unittest.TestCase):
    """Falsifier F9: bare/numeric/person rows and non-period columns."""

    def test_bare_total_never_pairs_across_tables(self):
        doc = _doc(_tbl(["", "2024"], [("Total", "1,000")], "(in millions)")
                   + _tbl(["", "2024"],
                          [("Widgets", "600"), ("Gadgets", "300"),
                           ("Total", "900")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "FOOTNOTE_ROLLUP_BREAK"], [])

    def test_numeric_only_row_never_binds_prose(self):
        doc = _doc("<p>Adjusted EBITDA was $7,900 million in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("100.0%", "100.0"), ("Adjusted EBITDA", "7,900")],
                          "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"] if b["row_key"] == "100 0"], [])

    def test_shares_row_is_not_currency_evidence(self):
        doc = _doc("<p>Shares beneficially owned totaled $1.0 million in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("Shares Beneficially Owned", "1,000,809")], ""))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "TABLE_PROSE_CONFLICT"], [])

    def test_respectively_list_binds_positionally(self):
        doc = _doc("<p>Our research and development expense totaled $77.2 million, "
                   "$113.7 million, and $99.6 million during the years ended "
                   "December 31, 2024, 2023 and 2022, respectively.</p>"
                   + _tbl(["", "2024", "2023", "2022"],
                          [("Research and development", "77,226", "113,745", "99,579")],
                          "(in thousands)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "TABLE_PROSE_CONFLICT"], [], res["breaks"])

    def test_composition_sentence_subject_is_not_generic_row(self):
        rows = [("Intangible assets, net", "84,660")] + [
            (f"Other line item number {i}", "10") for i in range(30)]
        doc = _doc("<p>As of December 31, 2024, we had net working capital of "
                   "$729.0 million, which was comprised of current assets and "
                   "current liabilities.</p>"
                   + _tbl(["", "2024"], rows, "(in thousands)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual([b for b in res["breaks"]
                          if b["kind"] == "TABLE_PROSE_CONFLICT"], [], res["breaks"])

    def test_person_row_needs_metric_token_in_segment(self):
        tbl = _tbl(["Name", "2024 Salary"], [("Mr Manor", "500")], "(in thousands)")
        doc_a = _doc("<p>Mr Manor received an equity award valued at "
                     "$900 thousand in 2024.</p>" + tbl)
        res_a = scan_internal_breaks(doc_a, "d0")
        self.assertEqual([b for b in res_a["breaks"]
                          if b["kind"] == "TABLE_PROSE_CONFLICT"], [], res_a["breaks"])
        doc_b = _doc("<p>Mr Manor's salary was $900 thousand in 2024.</p>" + tbl)
        res_b = scan_internal_breaks(doc_b, "d0")
        hits = [b for b in res_b["breaks"] if b["kind"] == "TABLE_PROSE_CONFLICT"]
        self.assertEqual(len(hits), 1, res_b["breaks"])
        self.assertEqual(hits[0]["old_value"], 500_000.0)


class TestSignAndExplanation(unittest.TestCase):
    def test_parenthesized_total_sign_flip_silent(self):
        doc = _doc("<p>Costs and expenses were $400 million in 2024.</p>"
                   + _tbl(["", "2024"],
                          [("Research", "200"), ("Marketing", "200"),
                           ("Total costs and expenses", "(400)")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(res["breaks"], [])

    def test_disclosed_reclass_tags_explained(self):
        doc = _doc("<p>Certain prior period amounts were reclassified to conform "
                   "to current presentation. Total revenue was $950 million "
                   "in 2024.</p>"
                   + _tbl(["", "2024"], [("Total revenue", "900")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(len(res["breaks"]), 1)
        b = res["breaks"][0]
        self.assertEqual(b["kind"], "TABLE_PROSE_CONFLICT")
        self.assertEqual(b["status"], "EXPLAINED_RECLASS")
        self.assertTrue(b["explained"])
        self.assertFalse(b["contradiction"])
        self.assertTrue(b["explanation_verbatim"])
        self.assertEqual(res["explained_count"], 1)
        self.assertEqual(res["table_prose_conflict_count"], 0)
        self.assertEqual(res["decision"], "VERIFIED")


class TestRankerContractAndWrapper(unittest.TestCase):
    def test_breaks_carry_interval_and_scope_evidence(self):
        doc = _doc("<p>Total revenue was $950 million in 2024.</p>"
                   + _tbl(["", "2024"], [("Total revenue", "900")], "(in millions)"))
        res = scan_internal_breaks(doc, "d0")
        self.assertEqual(len(res["breaks"]), 1)
        b = res["breaks"][0]
        for key in ("old_interval", "new_interval", "old_lo", "old_hi", "new_lo",
                    "new_hi", "old_ulp", "new_ulp", "half_ulp_tol", "interval_gap",
                    "rel_delta", "normalized_old_value", "normalized_new_value",
                    "old_raw", "new_raw", "scope_evidence"):
            self.assertIn(key, b)
        self.assertGreater(b["half_ulp_tol"], 0.0)
        self.assertEqual(b["materiality_usd"], b["interval_gap"])
        self.assertEqual(b["scope_a"], b["scope_b"])
        self.assertTrue(b["scope_compatible"])
        self.assertFalse(b["sign_flip_only"])
        self.assertTrue(b["table_verbatim"])
        self.assertTrue(b["prose_verbatim"])
        # Ranker keeps a genuine, fully-evidenced prose break.
        ranked = rank_findings(res["breaks"])
        self.assertEqual(len(ranked), 1)
        self.assertIsNone(ranked[0].get("suppression_reason"))

    def test_discover_wrapper_aggregates(self):
        bad = _doc(_tbl(["", "2024"],
                        [("Product revenue", "600"), ("Service revenue", "400"),
                         ("Total revenue", "900")], "(in millions)"))
        good = _doc(_tbl(["", "2024"], [("Revenue", "412,847")], "(in thousands)"))
        out = discover_internal_breaks({"bad": bad, "good": good})
        self.assertEqual(out["doc_ids"], ["bad", "good"])
        self.assertEqual(out["subtotal_math_break_count"], 1)
        self.assertEqual(out["decision"], "NEEDS_REVIEW")
        self.assertEqual(out["documents"]["bad"]["doc_id"], "bad")

    def test_empty_doc_fail_closed(self):
        res = scan_internal_breaks(_doc("<p>No tables here.</p>"), "d0")
        self.assertEqual(res["breaks"], [])
        self.assertEqual(res["decision"], "NEEDS_REVIEW")

    def test_scan_speed_on_synthetic_filing(self):
        body = "<p>Total revenue was $950 million in 2024.</p>" + _tbl(
            ["", "2024"],
            [(f"Line item {i}", str(100 + i)) for i in range(60)]
            + [("Total revenue", "900")], "(in millions)")
        doc = _doc(body)
        t0 = time.perf_counter()
        scan_internal_breaks(doc, "d0")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 1000.0)  # generous bound; target <150ms


if __name__ == "__main__":
    unittest.main()
