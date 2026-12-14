"""Hermetic $0 tests for Leg 44.1: cross-filing comparative drift scanner.

Fixtures are EDGAR-shaped HTML (comparative columns, As Restated / Reclassified
/ split-adjusted headers, statement-page disclosure cues) parsed through the
real ingest stack. No network.
"""
from __future__ import annotations

import unittest

from qleric import parse, reconcile_tables, scan_comparative_drift
from qleric.tables.reconcile import TableCellClaim, _claim_half_ulp, _scope_compatible


def _html_doc(rows, *, caption="", cue="", headers=("2024", "2023")):
    """One EDGAR-shaped HTML filing page: optional cue heading, caption band, table."""
    head = f"<h2>{cue}</h2>" if cue else ""
    cap = f'<tr><td colspan="3">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    html = ("<html><body>" + head + "<table>" + "".join(trs)
            + "</table></body></html>").encode()
    return parse(html, "html")


def _a2023(val="1,000"):
    return _html_doc([("Revenue", val, "900")], headers=("2023", "2022"))


def _b2023(val="1,100", **kw):
    headers = kw.pop("headers", ("2024", "2023"))
    return _html_doc([("Revenue", "1,200", val)], headers=headers, **kw)


class TestSilentDrift(unittest.TestCase):
    def test_comparative_shift_without_disclosure_is_silent(self):
        r = scan_comparative_drift({"a": _a2023(), "b": _b2023()})
        self.assertEqual(r["decision"], "NEEDS_REVIEW")
        self.assertEqual(len(r["findings"]), 1)
        f = r["findings"][0]
        self.assertEqual(f["status"], "SILENT_DRIFT")
        self.assertEqual(f["classification"], "SILENT_DRIFT")
        self.assertTrue(f["contradiction"])
        self.assertFalse(f["explained"])
        self.assertEqual((f["row_key"], f["period_key"]), ("revenue", "2023"))
        self.assertEqual(f["old_value"], 1000.0)
        self.assertEqual(f["new_value"], 1100.0)
        self.assertEqual(f["delta"], 100.0)
        self.assertEqual(f["half_ulp_tol"], 1.0)  # sum of both half-ULPs (0.5 + 0.5)
        self.assertEqual(f["old_interval"], [999.5, 1000.5])
        self.assertEqual(f["new_interval"], [1099.5, 1100.5])
        self.assertEqual(f["interval_gap"], 99.0)
        self.assertEqual(f["materiality_usd"], 99.0)
        self.assertAlmostEqual(f["rel_delta"], 99.0 / 1100.0)
        self.assertEqual(f["normalized_old_value"], 1000.0)
        self.assertEqual(f["normalized_new_value"], 1100.0)
        self.assertTrue(f["scope_compatible"])
        self.assertEqual(f["scope_jaccard"], 1.0)
        self.assertEqual(f["old"]["half_ulp"], 0.5)
        self.assertEqual(f["explanations"], [])
        self.assertIsNone(f["explanation"])
        self.assertEqual(f["old"]["doc_id"], "a")
        self.assertEqual(f["new"]["doc_id"], "b")
        self.assertEqual(r["silent_drift_count"], 1)
        self.assertEqual(r["explained_count"], 0)
        self.assertEqual(r["compared_count"], 1)

    def test_unchanged_comparative_no_finding(self):
        r = scan_comparative_drift({"a": _a2023(), "b": _b2023("1,000")})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["unchanged_count"], 1)
        self.assertEqual(r["decision"], "VERIFIED")

    def test_pure_scale_representation_no_finding(self):
        a = _html_doc([("Revenue", "1,000", "900")], caption="(in millions)",
                      headers=("2023", "2022"))
        b = _html_doc([("Revenue", "1,200,000", "1,000,000")], caption="(in thousands)",
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["decision"], "VERIFIED")

    def test_every_transition_reported_not_collapsed(self):
        a = _a2023("1,000")
        b = _b2023("1,100", cue="Restatement of Previously Issued Financial Statements")
        c = _html_doc([("Revenue", "1,300", "1,200")], headers=("2025", "2023"))
        r = scan_comparative_drift({"a": a, "b": b, "c": c})
        self.assertEqual(len(r["findings"]), 2)
        self.assertEqual([f["classification"] for f in r["findings"]],
                         ["EXPLAINED_RESTATEMENT", "SILENT_DRIFT"])
        self.assertEqual([f["delta"] for f in r["findings"]], [100.0, 100.0])
        self.assertEqual(r["findings"][1]["old"]["doc_id"], "b")
        self.assertEqual(r["findings"][1]["new"]["doc_id"], "c")
        self.assertEqual(len(r["by_key"][("revenue", "2023", "unknown")]), 2)
        self.assertEqual(r["classification_counts"],
                         {"EXPLAINED_RESTATEMENT": 1, "SILENT_DRIFT": 1})

    def test_dict_filed_as_of_with_dict_docs_reorders(self):
        a = _html_doc([("Revenue", "1,000", "900")], headers=("2023", "2022"))
        b = _html_doc([("Revenue", "1,200", "1,100")], headers=("2024", "2023"))
        filed = {"b": "2025-02-01", "a": "2024-02-01"}
        r = scan_comparative_drift({"b": b, "a": a}, filed_as_of=filed)
        self.assertTrue(r["order_corrected_by_filed_as_of"])
        self.assertEqual(r["doc_ids"], ["a", "b"])
        self.assertEqual(r["filed_as_of"], ["2024-02-01", "2025-02-01"])
        self.assertEqual(r["findings"][0]["new"]["filed_as_of"], "2025-02-01")
        # Shared _collect path: reconcile_tables accepts the same mapping form.
        r2 = reconcile_tables({"b": b, "a": a}, filed_as_of=filed)
        self.assertTrue(r2["order_corrected_by_filed_as_of"])
        self.assertEqual(r2["doc_ids"], ["a", "b"])

    def test_filed_as_of_reorders_out_of_order_input(self):
        r = scan_comparative_drift({"b": _b2023(), "a": _a2023()},
                                   filed_as_of=["2025-02-01", "2024-02-01"])
        self.assertTrue(r["order_corrected_by_filed_as_of"])
        self.assertEqual(r["doc_ids"], ["a", "b"])
        f = r["findings"][0]
        self.assertEqual(f["old"]["doc_id"], "a")
        self.assertEqual(f["new"]["filed_as_of"], "2025-02-01")


class TestHalfUlpGate(unittest.TestCase):
    def test_eps_rounding_within_half_ulp_not_flagged(self):
        a = _html_doc([("Net income per share", "2.45", "2.10")], headers=("2023", "2022"))
        b = _html_doc([("Net income per share", "3.00", "2.451")], headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r["findings"], [])

    def test_eps_touching_intervals_not_flagged_but_disjoint_is(self):
        a = _html_doc([("Net income per share", "2.45", "2.10")], headers=("2023", "2022"))
        # 2.46: intervals [2.445, 2.455] and [2.455, 2.465] touch -> no candidate.
        b_touch = _html_doc([("Net income per share", "3.00", "2.46")], headers=("2024", "2023"))
        self.assertEqual(scan_comparative_drift({"a": a, "b": b_touch})["findings"], [])
        # 2.47: intervals disjoint by one cent -> candidate, tol = 0.005 + 0.005.
        b = _html_doc([("Net income per share", "3.00", "2.47")], headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(len(r["findings"]), 1)
        self.assertAlmostEqual(r["findings"][0]["half_ulp_tol"], 0.01)
        self.assertAlmostEqual(r["findings"][0]["interval_gap"], 0.01)
        self.assertIsNone(r["findings"][0]["materiality_usd"])  # per-share, not currency
        self.assertEqual(r["findings"][0]["status"], "SILENT_DRIFT")

    def test_millions_half_ulp_uses_coarser_presentation(self):
        a = _html_doc([("Revenue", "1,000", "900")], caption="(in millions)",
                      headers=("2023", "2022"))
        b = _html_doc([("Revenue", "1,200", "1,000.0004")], caption="(in millions)",
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r["findings"], [])  # diff 400 << half-ULP sum 500,050
        r2 = scan_comparative_drift({"a": a, "b": b}, half_ulp_tol=200.0)
        self.assertEqual(len(r2["findings"]), 1)
        self.assertEqual(r2["findings"][0]["half_ulp_tol"], 200.0)

    def test_negative_half_ulp_tol_rejected(self):
        with self.assertRaises(ValueError):
            scan_comparative_drift({}, half_ulp_tol=-1.0)

    def test_claim_half_ulp_helper(self):
        a = _html_doc([("Revenue", "1,000", "900")], caption="(in millions)",
                      headers=("2023", "2022"))
        from qleric.tables.reconcile import extract_table_claims
        c = [x for x in extract_table_claims(a, "a") if x.period_key == "2023"][0]
        self.assertEqual(_claim_half_ulp(c), 500_000.0)


class TestExplainedClassifications(unittest.TestCase):
    def test_as_restated_column_explains(self):
        b = _b2023(headers=("2024", "2023 As Restated"))
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        self.assertEqual(len(r["findings"]), 1)
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_RESTATEMENT")
        self.assertEqual(r["decision"], "VERIFIED")
        self.assertIn("EXPLAINED_RESTATEMENT", {s["kind"] for s in f["explanations"]})

    def test_statement_page_restatement_cue_explains(self):
        b = _b2023(cue="Restatement of Previously Issued Financial Statements")
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_RESTATEMENT")
        self.assertIn("restatement_verbatim", {s["source"] for s in f["explanations"]})

    def test_prior_reported_pairing_explains(self):
        b = _html_doc([("Revenue", "1,200", "1,000", "1,100")],
                      headers=("2024", "2023 As Previously Reported", "2023"))
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        f = r["findings"][0]
        self.assertEqual(f["new_value"], 1100.0)  # plain 2023 column, not prior-reported
        self.assertEqual(f["status"], "EXPLAINED_RESTATEMENT")
        self.assertIn("prior_reported_column", {s["source"] for s in f["explanations"]})

    def test_reclassified_column_explains(self):
        b = _b2023(headers=("2024", "2023 (Reclassified)"))
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_RECLASS")
        self.assertIn("col_header", {s["source"] for s in f["explanations"]})

    def test_reclass_page_cue_explains(self):
        b = _b2023(cue="Certain prior period amounts have been reclassified "
                       "to conform to current presentation")
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_RECLASS")
        self.assertTrue(any(s["kind"] == "EXPLAINED_RECLASS" and s["source"] == "page_cue"
                            for s in f["explanations"]))

    def test_stock_split_adjusted_column_explains(self):
        a = _html_doc([("Net income per share", "4.90", "4.20")], headers=("2023", "2022"))
        b = _html_doc([("Net income per share", "3.00", "2.45")],
                      headers=("2024", "2023 (Stock Split Adjusted)"))
        r = scan_comparative_drift({"a": a, "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_SPLIT")
        self.assertAlmostEqual(f["value_ratio"], 0.5)
        self.assertIn("col_header", {s["source"] for s in f["explanations"]})

    def test_stock_split_page_cue_explains(self):
        a = _html_doc([("Net income per share", "4.90", "4.20")], headers=("2023", "2022"))
        b = _html_doc([("Net income per share", "3.00", "2.45")],
                      cue="The Company effected a two-for-one stock split and per share "
                          "amounts were retroactively adjusted",
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "EXPLAINED_SPLIT")
        self.assertTrue(any(s["source"] == "page_cue" for s in f["explanations"]))

    def test_discontinued_ops_outranks_generic_reclass_wording(self):
        b = _b2023(cue="Income from discontinued operations is presented separately "
                       "and prior amounts were reclassified to conform to current presentation")
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        f = r["findings"][0]
        self.assertEqual(f["status"], "DISCONTINUED_OPS")
        kinds = {s["kind"] for s in f["explanations"]}
        self.assertIn("EXPLAINED_RECLASS", kinds)
        self.assertIn("DISCONTINUED_OPS", kinds)

    def test_bare_discontinued_stub_alone_does_not_explain(self):
        # A stub label on the same page is not a disclosure sentence: fail-closed.
        b = _html_doc([("Revenue", "1,200", "1,100"),
                       ("Income from discontinued operations", "(25)", "(10)")],
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": _a2023(), "b": b})
        rev = [f for f in r["findings"] if f["row_key"] == "revenue"]
        self.assertEqual(len(rev), 1)
        self.assertEqual(rev[0]["status"], "SILENT_DRIFT")


class TestBasisAndAlignment(unittest.TestCase):
    def test_gaap_and_nongaap_never_compared(self):
        a = _html_doc([("Operating Income", "1,000", "900"),
                       ("Adjusted Operating Income (Non-GAAP)", "850", "800")],
                      headers=("2023", "2022"))
        # Adjusted comparative in b equals the GAAP a figure (1,000); it must
        # still compare against adjusted a (850), never against GAAP.
        b = _html_doc([("Operating Income", "1,200", "1,000"),
                       ("Adjusted Operating Income (Non-GAAP)", "1,100", "1,000")],
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(len(r["findings"]), 1)
        f = r["findings"][0]
        self.assertEqual(f["basis"], "non_gaap")
        self.assertEqual(f["old_value"], 850.0)
        self.assertEqual(f["new_value"], 1000.0)
        self.assertIn("adjusted", f["row_key"])

    def test_renamed_restated_line_aligns_only_when_requested(self):
        a = _a2023()
        b = _html_doc([("Total revenues", "1,200", "1,100")],
                      cue="Restatement of Previously Issued Financial Statements",
                      headers=("2024", "2023"))
        r_off = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r_off["findings"], [])
        r = scan_comparative_drift({"a": a, "b": b}, align_renamed=True)
        self.assertEqual(r["alias_map"], {"total revenues": "revenue"})
        f = r["findings"][0]
        self.assertEqual(f["row_key"], "revenue")
        self.assertEqual(f["status"], "EXPLAINED_RESTATEMENT")


def _scoped_claim(row_keys, title="", val=100.0):
    return TableCellClaim(
        doc_index=0, doc_id="d0", role="base", page_number=1,
        row_key=row_keys[0] if row_keys else "revenue", row_label="Revenue",
        row_qualifier="", period_key="2023", col_header="2023", col_qualifier="",
        raw_value=str(val), numeric_value=val, scale_multiplier=1.0,
        scaled_value=val, verbatim="Revenue 100", bbox=(0.0, 0.0, 1.0, 1.0),
        table_title=title, scope_row_keys=tuple(row_keys))


class TestPartialReprintSubset(unittest.TestCase):
    _FULL = ["cash and equivalents", "accounts receivable", "inventories",
             "total current assets", "accounts payable", "accrued expenses",
             "short term debt", "total current liabilities"]

    def test_subset_containment_passes_despite_low_jaccard(self):
        a = _scoped_claim(self._FULL, title="Consolidated Balance Sheets")
        b = _scoped_claim(["cash and equivalents", "accounts payable",
                           "total current liabilities"],
                          title="Consolidated Balance Sheets")
        compat, jac, reason = _scope_compatible(a, b, 0.5)
        self.assertTrue(compat)
        self.assertEqual(reason, "heading_match")
        self.assertLess(jac, 0.5)  # raw Jaccard 3/8 — excerpt reprint

    def test_subset_containment_without_headings(self):
        a = _scoped_claim(self._FULL)
        b = _scoped_claim(["cash and equivalents", "accounts payable",
                           "total current liabilities"])
        compat, jac, reason = _scope_compatible(a, b, 0.5)
        self.assertTrue(compat)
        self.assertEqual(reason, "subset_containment")
        self.assertAlmostEqual(jac, 3 / 8)

    def test_cue_conflict_blocks_even_clean_subset(self):
        a = _scoped_claim(self._FULL, title="Consolidated Balance Sheets")
        b = _scoped_claim(["total current liabilities", "total revenues"],
                          title="Segment Information")
        compat, _jac, reason = _scope_compatible(a, b, 0.5)
        self.assertFalse(compat)
        self.assertEqual(reason, "cue_conflict")

    def test_low_containment_still_blocked(self):
        a = _scoped_claim(self._FULL)
        b = _scoped_claim(["total current liabilities", "oil and gas", "renewables"])
        compat, _jac, reason = _scope_compatible(a, b, 0.5)
        self.assertFalse(compat)
        self.assertEqual(reason, "row_set_mismatch")

    def test_excerpted_amended_statement_restatement_fires(self):
        # AXON-shaped: amended filing reprints an excerpted balance sheet
        # (clean row subset, low raw Jaccard) carrying a genuine restatement.
        a = _html_doc([("Cash and equivalents", "100", "90"),
                       ("Accounts receivable", "300", "280"),
                       ("Inventories", "150", "140"),
                       ("Total current assets", "550", "510"),
                       ("Accounts payable", "200", "180"),
                       ("Accrued expenses", "120", "110"),
                       ("Short-term debt", "80", "70"),
                       ("Total current liabilities", "997,586", "900,000")],
                      headers=("2023", "2022"))
        b = _html_doc([("Cash and equivalents", "120", "100"),
                       ("Accounts payable", "220", "200"),
                       ("Total current liabilities", "1,700,000", "1,677,875")],
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"orig": a, "amd": b})
        self.assertEqual(len(r["findings"]), 1)
        f = r["findings"][0]
        self.assertEqual(f["row_key"], "total current liabilities")
        self.assertEqual(f["old_value"], 997586.0)
        self.assertEqual(f["new_value"], 1677875.0)
        self.assertEqual(f["status"], "SILENT_DRIFT")
        self.assertTrue(f["scope_match"])  # subset reprint asserts match
        self.assertTrue(f["scope_compatible"])
        self.assertEqual(f["scope_containment"], 1.0)
        self.assertLess(f["scope_jaccard"], 0.5)
        self.assertNotEqual(f["scope_a"]["scope_id"], f["scope_b"]["scope_id"])


    def test_subset_magnitude_gap_rejected(self):
        # Statement-scale value vs footnote-detail value on shared labels:
        # magnitude_class 9 vs 2 (diff 7) must not subset-pair.
        a = _scoped_claim(self._FULL, val=4_540_000_000.0)
        b = _scoped_claim(["cash and equivalents", "accounts payable",
                           "total current liabilities"], val=832.0)
        compat, _jac, reason = _scope_compatible(a, b, 0.5)
        self.assertFalse(compat)
        self.assertEqual(reason, "row_set_mismatch")

    def test_subset_magnitude_step_passes(self):
        # AXON discriminator: 997,586k (class 8) -> 1,677,875k (class 9), diff 1.
        a = _scoped_claim(self._FULL, val=997_586_000.0)
        b = _scoped_claim(["cash and equivalents", "accounts payable",
                           "total current liabilities"], val=1_677_875_000.0)
        compat, _jac, reason = _scope_compatible(a, b, 0.5)
        self.assertTrue(compat)
        self.assertEqual(reason, "subset_containment")

    def test_part3_footnote_subset_never_pairs_with_statement(self):
        # Clean Part-III style amendment: amended filing carries only a
        # footnote subset table; statement-scale comparatives must not pair.
        a = _html_doc([("Total revenues", "12,000,000", "11,000,000"),
                       ("Cost of revenues", "7,000,000", "6,000,000"),
                       ("Gross profit", "5,000,000", "5,000,000"),
                       ("Research and development", "5,000,000", "4,540,000"),
                       ("Sales and marketing", "3,000,000", "2,800,000"),
                       ("General and administrative", "2,000,000", "1,900,000"),
                       ("Operating income", "1,500,000", "1,200,000"),
                       ("Net income", "1,200,000", "1,000,000"),
                       ("Cash and cash equivalents", "900,000", "800,000")],
                      headers=("2023", "2022"))
        b = _html_doc([("Research and development", "900", "832"),
                       ("Sales and marketing", "800", "700"),
                       ("General and administrative", "600", "500")],
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"orig": a, "amd": b})
        self.assertEqual(r["findings"], [])
        self.assertTrue(any(u["row_key"] == "research and development"
                            for u in r["unpaired"]))

    def test_same_filing_pairs_never_compared(self):
        # One filing holding both IS and a subset footnote table: the
        # same-doc transition between them is never a drift candidate,
        # even when subset+magnitude gates pass (containment 4/5, |Δmag|=1).
        def _tbl(rows):
            trs = ["<tr><th>Line item</th><th>2024</th><th>2023</th></tr>"]
            for row in rows:
                trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
            return "<table>" + "".join(trs) + "</table>"

        is_rows = [("Total revenues", "1,200", "1,000"), ("Cost of revenues", "700", "600"),
                   ("Gross profit", "500", "400"), ("Research and development", "1,100", "1,000"),
                   ("Sales and marketing", "300", "250"), ("General and administrative", "200", "180"),
                   ("Operating income", "150", "120"), ("Net income", "120", "100"),
                   ("Cash and cash equivalents", "90", "80")]
        fn_rows = [("Research and development", "950", "900"),
                   ("Sales and marketing", "280", "240"),
                   ("General and administrative", "190", "170"),
                   ("Net income", "110", "95"),
                   ("Stock-based compensation expense", "50", "45")]
        doc = parse(("<html><body>" + _tbl(is_rows) + _tbl(fn_rows)
                     + "</body></html>").encode(), "html")
        r = scan_comparative_drift({"only": doc})
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["compared_count"], 0)


class TestEdgeBriefDecoys(unittest.TestCase):
    def test_coarse_presentation_rounding_overlaps_fine_presentation(self):
        # $412.8M (half-ULP 50,000) vs 412,847 thousands (half-ULP 500):
        # point gap 47,000 but intervals overlap -> no candidate.
        a = _html_doc([("Revenue", "412.8", "400.0")], caption="(in millions)",
                      headers=("2023", "2022"))
        b = _html_doc([("Revenue", "500,000", "412,847")], caption="(in thousands)",
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertGreaterEqual(r["unchanged_count"], 1)

    def test_disjoint_intervals_carry_gap_materiality(self):
        a = _html_doc([("Revenue", "412.8", "400.0")], caption="(in millions)",
                      headers=("2023", "2022"))
        b = _html_doc([("Revenue", "500,000", "412,900")], caption="(in thousands)",
                      headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(len(r["findings"]), 1)
        f = r["findings"][0]
        self.assertEqual(f["old_interval"], [412_750_000.0, 412_850_000.0])
        self.assertEqual(f["new_interval"], [412_899_500.0, 412_900_500.0])
        self.assertEqual(f["interval_gap"], 49_500.0)
        self.assertEqual(f["materiality_usd"], 49_500.0)
        self.assertAlmostEqual(f["rel_delta"], 49_500.0 / 412_900_000.0)
        self.assertEqual(f["status"], "SILENT_DRIFT")

    def test_segment_table_never_pairs_with_consolidated(self):
        a = _html_doc([("Total revenues", "1,200", "1,000"),
                       ("Cost of revenues", "700", "600"),
                       ("Gross profit", "500", "400"),
                       ("Net income", "120", "100")], headers=("2023", "2022"))
        b = _html_doc([("Oil and gas", "200", "180"),
                       ("Renewables", "150", "120"),
                       ("Total revenues", "350", "300")], headers=("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual([f for f in r["findings"] if f["row_key"] == "total revenues"], [])
        self.assertEqual(r["findings"], [])
        self.assertTrue(any(u["row_key"] == "total revenues"
                            and u["reason"] == "row_set_mismatch"
                            and u["scope_jaccard"] < 0.5
                            for u in r["unpaired"]))

    def test_both_scopes_in_one_filing_pair_within_scope(self):
        def _two_table(cons, seg, h2023):
            def _tbl(rows):
                trs = ["<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in h2023) + "</tr>"]
                for row in rows:
                    trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
                return "<table>" + "".join(trs) + "</table>"
            html = ("<html><body>" + _tbl(cons) + _tbl(seg) + "</body></html>").encode()
            return parse(html, "html")

        cons_a = [("Total revenues", "1,200", "1,000"), ("Cost of revenues", "700", "600"),
                  ("Gross profit", "500", "400"), ("Net income", "120", "100")]
        seg_a = [("Oil and gas", "200", "180"), ("Renewables", "150", "120"),
                 ("Total revenues", "350", "300")]
        cons_b = [("Total revenues", "1,300", "1,100"), ("Cost of revenues", "720", "600"),
                  ("Gross profit", "580", "400"), ("Net income", "140", "100")]
        seg_b = [("Oil and gas", "210", "180"), ("Renewables", "160", "120"),
                 ("Total revenues", "380", "320")]
        a = _two_table(cons_a, seg_a, ("2023", "2022"))
        b = _two_table(cons_b, seg_b, ("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        tots = sorted(f["old_value"] for f in r["findings"] if f["row_key"] == "total revenues")
        news = sorted(f["new_value"] for f in r["findings"] if f["row_key"] == "total revenues")
        # Comparative columns are 2023 in both filings: a=1,200/350, b=1,100/320.
        self.assertEqual(tots, [350.0, 1200.0])  # each scope paired with itself only
        self.assertEqual(news, [320.0, 1100.0])

    def test_sign_flip_only_expense_suppressed_but_real_change_fires(self):
        def _doc(rev_row, exp_rows, headers):
            return _html_doc([rev_row, ("Costs and expenses:", "", "")] + exp_rows,
                             headers=headers)

        # Comparative column is 2023 in both filings (first col in a, second in b):
        # a shows (280)/(140) parenthesized, b shows 280/140 positive — flip only.
        # (3-digit parenthesized values: 2-digit "(40)" is eaten by the
        # pre-existing footnote-trail strip in _parse_table_number.)
        a = _doc(("Revenue", "1,000", "900"),
                 [("Operating expenses", "(280)", "(240)"),
                  ("Research expenses", "(140)", "(130)")], ("2023", "2022"))
        b = _doc(("Revenue", "1,200", "1,000"),
                 [("Operating expenses", "300", "280"),
                  ("Research expenses", "150", "140")], ("2024", "2023"))
        r = scan_comparative_drift({"a": a, "b": b})
        self.assertEqual(r["findings"], [])
        self.assertEqual(sorted(s["row_key"] for s in r["sign_flip_suppressed"]),
                         ["operating expenses", "research expenses"])
        # Genuine magnitude change under the flipped convention still fires,
        # on normalized values (280 -> 320), raw delta preserved as evidence.
        b2 = _doc(("Revenue", "1,200", "1,000"),
                  [("Operating expenses", "340", "320"),
                   ("Research expenses", "150", "140")], ("2024", "2023"))
        r2 = scan_comparative_drift({"a": a, "b": b2})
        self.assertEqual(len(r2["findings"]), 1)
        f = r2["findings"][0]
        self.assertEqual(f["row_key"], "operating expenses")
        self.assertEqual(f["normalized_old_value"], 280.0)
        self.assertEqual(f["normalized_new_value"], 320.0)
        self.assertEqual(f["delta"], 40.0)
        self.assertEqual(f["raw_delta"], 600.0)
        self.assertEqual(f["status"], "SILENT_DRIFT")

    def test_ranker_contract_scope_evidence(self):
        r = scan_comparative_drift({"a": _a2023(), "b": _b2023()})
        f = r["findings"][0]
        self.assertTrue(f["scope_match"])
        self.assertEqual(f["scope_a"]["row_keys"], ["revenue"])
        self.assertEqual(f["scope_a"]["scope_id"], f["scope_b"]["scope_id"])
        self.assertIn("magnitude_class", f["scope_a"])
        self.assertEqual(f["old"]["scope_row_keys"], ["revenue"])

    def test_precomputed_tbls_reuse_identical_and_nonmutating(self):
        import copy

        from qleric.tables.hierarchy import tables_to_json
        from qleric.tables.reconcile import scan_internal_breaks

        a, b = _a2023(), _b2023()
        ta, tb = tables_to_json(a), tables_to_json(b)
        ta0, tb0 = copy.deepcopy(ta), copy.deepcopy(tb)
        key = lambda r: [(f["row_key"], f["period_key"], f["classification"],
                          f["old_value"], f["new_value"]) for f in r["findings"]]
        r0 = scan_comparative_drift({"a": a, "b": b})
        r1 = scan_comparative_drift({"a": a, "b": b}, tbls_by_id={id(a): ta, id(b): tb})
        self.assertEqual(key(r0), key(r1))
        self.assertEqual(r0["classification_counts"], r1["classification_counts"])
        self.assertEqual((ta, tb), (ta0, tb0))  # drift path does not mutate tbls
        bk = lambda r: sorted(repr((x.get("kind"), x.get("row_key"),
                                     x.get("period_key"))) for x in r["breaks"])
        br0 = scan_internal_breaks(a, "a")
        br1 = scan_internal_breaks(a, "a", tbls=ta)
        self.assertEqual(bk(br0), bk(br1))
        self.assertEqual(ta, ta0)  # breaks/fingerprint/eval path does not mutate tbls

    def test_scan_timing_many_tables_exercises_conversion_and_fingerprint(self):
        # Synthetic many-table doc: exercises tables_to_json conversion
        # (drift path) + scope fingerprinting (breaks path), not just
        # pre-parsed claim arithmetic.
        import time

        from qleric.tables.reconcile import scan_internal_breaks

        tbl_html = ("<table><tr><th>Line item</th><th>2024</th><th>2023</th></tr>"
                    + "".join(f"<tr><td>Row {i}</td><td>{1000 + i}</td><td>{900 + i}</td></tr>"
                              for i in range(6)) + "</table>")
        html = ("<html><body>" + tbl_html * 24 + "</body></html>").encode()
        doc = parse(html, "html")

        def _run():
            scan_comparative_drift([doc, doc])
            scan_internal_breaks(doc, "d0")

        best = min((lambda t0: (_run(), time.perf_counter() - t0)[1])(time.perf_counter())
                   for _ in range(3))
        self.assertLess(best, 0.150)


class TestConversionCache(unittest.TestCase):
    def test_tables_to_json_cached_per_document(self):
        from qleric.tables.hierarchy import tables_to_json

        a, b = _a2023(), _b2023()
        ta = tables_to_json(a)
        self.assertIs(tables_to_json(a), ta)  # second scan hits per-doc cache
        self.assertIsNot(tables_to_json(b), ta)
        a.meta["unrelated"] = 1  # meta mutation does not affect conversion
        self.assertIs(tables_to_json(a), ta)

    def test_tables_cache_length_guard_recomputes_on_structural_change(self):
        from qleric.tables.hierarchy import tables_to_json

        a, b = _a2023(), _b2023()
        ta = tables_to_json(a)
        a.pages.append(b.pages[0])  # structural mutation: guard must miss
        self.assertIsNot(tables_to_json(a), ta)


class TestDegenerateInputs(unittest.TestCase):
    def test_single_and_empty_sequences_need_review(self):
        r1 = scan_comparative_drift({"a": _a2023()})
        self.assertEqual(r1["findings"], [])
        self.assertEqual(r1["compared_count"], 0)
        self.assertEqual(r1["decision"], "NEEDS_REVIEW")
        r0 = scan_comparative_drift({})
        self.assertEqual(r0["findings"], [])
        self.assertEqual(r0["decision"], "NEEDS_REVIEW")

    def test_top_level_export(self):
        self.assertTrue(callable(scan_comparative_drift))


if __name__ == "__main__":
    unittest.main()
