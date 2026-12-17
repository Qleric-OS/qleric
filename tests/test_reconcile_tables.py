"""Hermetic $0 tests for Leg 40.1: EDGAR table hardening (E1-E5) + manifest.

Fixtures are EDGAR-shaped HTML (caption bands, As Restated columns, Part III
governance-only amendments, multi-page continued statements) parsed through
the real ingest stack. No network: the manifest test validates the pinned
public-corpus schema/counts only (hashes verified by the fetch script).
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from qleric import parse, reconcile_tables
from qleric.tables.align import (
    align_renamed_rows,
    alignment_score,
    basis_compatible,
    detect_basis,
    numeric_compatible,
)
from qleric.tables.hierarchy import _except_scope, _parse_unit_match
from qleric.tables.claims import TableCellClaim, extract_table_claims

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "evals" / "edgar_corpus_manifest.json"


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


def _claim(di, rk, label, pk, val, basis="unknown"):
    return TableCellClaim(
        doc_index=di, doc_id=f"d{di}", role="base", page_number=1,
        row_key=rk, row_label=label, row_qualifier="", period_key=pk,
        col_header=pk, col_qualifier="", raw_value=str(val),
        numeric_value=val, scale_multiplier=1.0, scaled_value=val,
        verbatim=f"{label} {val}", bbox=(0.0, 0.0, 1.0, 1.0), basis=basis,
    )


class TestBasisGate(unittest.TestCase):
    def test_detect_basis(self):
        self.assertEqual(detect_basis("Operating Income"), "unknown")
        self.assertEqual(detect_basis("Adjusted Operating Income (Non-GAAP)"), "non_gaap")
        self.assertEqual(detect_basis("Adjusted EBITDA"), "non_gaap")
        self.assertEqual(detect_basis("Net Income (GAAP)"), "gaap")
        self.assertTrue(basis_compatible("gaap", "unknown"))
        self.assertFalse(basis_compatible("gaap", "non_gaap"))
        self.assertFalse(basis_compatible("unknown", "non_gaap"))

    def test_gaap_vs_nongaap_never_aliases(self):
        # E5 proven collision: identical value/position scored 0.79 pre-fix.
        s, parts = alignment_score(
            "Operating Income", "Adjusted Operating Income (Non-GAAP)",
            values_a=[800_000_000.0], values_b=[800_000_000.0],
            shared_periods=["2024"], pos_a=3, pos_b=3, span=10)
        self.assertLess(s, 0.55)
        self.assertFalse(parts["basis_match"])
        claims = [_claim(0, "operating income", "Operating Income", "2024", 800_000_000.0),
                  _claim(1, "adjusted operating income non gaap",
                         "Adjusted Operating Income (Non-GAAP)", "2024", 800_000_000.0)]
        self.assertEqual(align_renamed_rows(claims), ({}, {}))
        # Fact tags cannot override the basis gate either.
        alias, _ev = align_renamed_rows(
            claims, fact_tags_by_doc=[{"Operating Income": "us-gaap:OperatingIncomeLoss"},
                                      {"Adjusted Operating Income (Non-GAAP)": "us-gaap:OperatingIncomeLoss"}])
        self.assertEqual(alias, {})

    def test_net_income_vs_adjusted_ebitda_never_aliases(self):
        claims = [_claim(0, "net income", "Net Income", "2024", 500.0),
                  _claim(1, "adjusted ebitda", "Adjusted EBITDA", "2024", 500.0)]
        self.assertEqual(align_renamed_rows(claims), ({}, {}))

    def test_same_basis_rename_still_aliases(self):
        claims = [_claim(0, "adjusted operating income", "Adjusted Operating Income (Non-GAAP)",
                         "2024", 900.0, basis="non_gaap"),
                  _claim(1, "adjusted operating earnings", "Adjusted Operating Earnings (Non-GAAP)",
                         "2024", 900.0, basis="non_gaap")]
        alias, ev = align_renamed_rows(claims)
        self.assertEqual(alias, {"adjusted operating earnings": "adjusted operating income"})
        self.assertEqual(ev["adjusted operating earnings"]["basis_a"], "non_gaap")
        self.assertTrue(ev["adjusted operating earnings"]["basis_match"])

    def test_reconcile_gaap_nongaap_keys_distinct(self):
        doc = _html_doc([("Operating Income", "800", "780"),
                         ("Adjusted Operating Income (Non-GAAP)", "850", "820")])
        claims = extract_table_claims(doc, "d0")
        by_label = {(c.row_label, c.period_key): c for c in claims}
        gaap = by_label[("Operating Income", "2024")]
        adj = by_label[("Adjusted Operating Income (Non-GAAP)", "2024")]
        self.assertNotEqual(gaap.row_key, adj.row_key)
        self.assertEqual(adj.basis, "non_gaap")
        self.assertEqual(adj.to_dict()["basis"], "non_gaap")


class TestPerShareScaleException(unittest.TestCase):
    def test_except_scope_parsing(self):
        m = _parse_unit_match("(in millions, except per share data)")
        self.assertIsNotNone(m)
        self.assertEqual(m["multiplier"], 1_000_000)
        self.assertEqual(m["except_scope"], "per_share")
        self.assertEqual(_except_scope("(in thousands, except percentages and ratios)"), "mixed")
        self.assertEqual(_except_scope("($ in millions)"), "")

    def test_eps_ignores_caption_multiplier(self):
        doc = _html_doc(
            [("Revenue", "1,000", "900"),
             ("Net income per share", "2.45", "2.10"),
             ("Gross margin %", "42.5", "40.0")],
            caption="(in millions, except per share data)")
        claims = extract_table_claims(doc, "d0")
        by = {(c.row_label, c.period_key): c for c in claims}
        rev = by[("Revenue", "2024")]
        eps = by[("Net income per share", "2024")]
        pct = by[("Gross margin %", "2024")]
        self.assertEqual(rev.scaled_value, 1_000_000_000.0)
        self.assertEqual(rev.unit_kind, "currency")
        self.assertEqual(eps.scaled_value, 2.45)  # never 2,450,000
        self.assertEqual(eps.unit_kind, "per_share")
        self.assertEqual(eps.scale_multiplier, 1.0)
        self.assertEqual(pct.scaled_value, 42.5)
        self.assertEqual(pct.unit_kind, "percent")

    def test_ambiguous_row_under_except_caption_fails_closed(self):
        doc = _html_doc(
            [("Revenue", "500", "450"), ("Shares", "12", "11")],
            caption="(in thousands, except per share data)")
        r = reconcile_tables({"d0": doc})
        self.assertGreaterEqual(r["unit_ambiguous_count"], 1)
        self.assertEqual(r["unit_ambiguous_items"][0]["reason"],
                         "ambiguous_unit_under_except_caption")
        keys = {(i["row_key"], i["period_key"]) for i in r["items"]}
        self.assertIn(("revenue", "2024"), keys)
        self.assertNotIn(("shares", "2024"), keys)

    def test_margin_row_under_except_percentages_not_scaled(self):
        # EDGE eval probe: "Gross Margin" 38.5 under
        # "(in thousands, except percentages and ratios)" must stay 38.5.
        doc = _html_doc(
            [("Total Revenue", "412,814", "390,000"),
             ("Gross Margin", "38.5", "37.1"),
             ("Current Ratio", "2.4", "2.1")],
            caption="(in thousands, except percentages and ratios)")
        claims = extract_table_claims(doc, "d0")
        by = {(c.row_label, c.period_key): c for c in claims}
        self.assertEqual(by[("Total Revenue", "2024")].scaled_value, 412_814_000.0)
        self.assertEqual(by[("Gross Margin", "2024")].scaled_value, 38.5)
        self.assertEqual(by[("Gross Margin", "2024")].unit_kind, "percent")
        self.assertEqual(by[("Current Ratio", "2024")].scaled_value, 2.4)
        self.assertEqual(by[("Current Ratio", "2024")].unit_kind, "ratio")

    def test_unit_caption_row_never_becomes_claim(self):
        # HOOD real filing leaks "(in millions, except share and per share
        # data)" as a body row carrying year numbers as fake values.
        from qleric.tables.claims import _is_unit_caption_label
        self.assertTrue(_is_unit_caption_label("(in millions, except share and per share data)"))
        self.assertTrue(_is_unit_caption_label("(in thousands)"))
        self.assertFalse(_is_unit_caption_label("Revenue (in millions)"))
        self.assertFalse(_is_unit_caption_label("Net income per share"))

    def test_percent_suffix_cell_infers_percent_kind(self):
        # BILL-style margin table: label/caption silent, cell carries %.
        doc = _html_doc([("Gross profit", "77%", "74%"), ("Revenue", "1,000", "900")],
                        caption="(in millions)")
        claims = extract_table_claims(doc, "d0")
        by = {(c.row_label, c.period_key): c for c in claims}
        gp = by[("Gross profit", "2024")]
        self.assertEqual(gp.unit_kind, "percent")
        self.assertEqual(gp.scaled_value, 77.0)
        self.assertEqual(by[("Revenue", "2024")].scaled_value, 1_000_000_000.0)


class TestParentheticalNegatives(unittest.TestCase):
    def test_paren_negative_scaled_by_caption(self):
        doc = _html_doc([("Net loss", "(18,400)", "(9,100)")],
                        caption="(in thousands)")
        claims = extract_table_claims(doc, "d0")
        c = [x for x in claims if x.period_key == "2024"][0]
        self.assertEqual(c.scaled_value, -18_400_000.0)

    def test_sign_flip_never_tight(self):
        tight, loose, _rel = numeric_compatible(18.4e6, -18.4e6, 0.01, 1e-4)
        self.assertFalse(tight)
        self.assertFalse(loose)


class TestPartialAmendmentAndCues(unittest.TestCase):
    def test_part3_only_amendment_leaves_statements_operative(self):
        base = _html_doc([("Revenue", "1,000", "900"), ("Net income", "120", "100")])
        amd = parse(b"<html><body><h2>Amendment No. 1</h2><p>Part III, Item 11, "
                    b"Executive Compensation is hereby amended and restated.</p></body></html>",
                    "html")
        r = reconcile_tables({"base": base, "amd": amd}, roles=["base", "amendment"])
        self.assertEqual(r["decision"], "VERIFIED")
        by_key = {(i["row_key"], i["period_key"]): i for i in r["items"]}
        self.assertEqual(by_key[("revenue", "2024")]["status"], "UNCHANGED")
        self.assertEqual(by_key[("revenue", "2024")]["value"], 1000.0)

    def test_role_alone_cannot_supersede_colliding_cell(self):
        base = _html_doc([("Revenue", "1,000", "900")])
        amd = _html_doc([("Revenue", "1,100", "900")])  # no cue, no restated col
        r = reconcile_tables({"base": base, "amd": amd}, roles=["base", "amendment"])
        item = [i for i in r["items"] if i["period_key"] == "2024"][0]
        self.assertEqual(item["status"], "UNMOTIVATED_DRIFT")
        self.assertIsNone(item["value"])

    def test_same_page_cue_supersedes_per_line(self):
        base = _html_doc([("Revenue", "1,000", "900")])
        amd = _html_doc([("Revenue", "1,100", "900")],
                        cue="Restatement of Previously Issued Financial Statements")
        r = reconcile_tables({"base": base, "amd": amd}, roles=["base", "amendment"])
        item = [i for i in r["items"] if i["period_key"] == "2024"][0]
        self.assertEqual(item["status"], "RESTATED")
        self.assertEqual(item["value"], 1100.0)
        self.assertEqual(item["superseded_values"], [1000.0])
        self.assertEqual(item["superseded"], [1000.0])
        self.assertTrue(item["restatement_basis"])
        self.assertEqual(item["chain"][-1]["raw"], "1,100")

    def test_renamed_restated_line_aligns(self):
        base = _html_doc([("Revenue", "1,000", "900")])
        amd = _html_doc([("Total revenues", "1,100", "900")],
                        cue="Restatement of Previously Issued Financial Statements")
        r = reconcile_tables({"base": base, "amd": amd}, roles=["base", "amendment"],
                             align_renamed=True)
        self.assertEqual(r["alias_map"], {"total revenues": "revenue"})
        item = [i for i in r["items"] if i["period_key"] == "2024"][0]
        self.assertEqual(item["status"], "RESTATED")


class TestComparativeAndFiledOrder(unittest.TestCase):
    def _comparative_b(self):
        return _html_doc([("Revenue", "1,200", "1,100")],
                         headers=("2024", "2023 As Restated"))

    def test_comparative_prior_year_restated_only(self):
        a = _html_doc([("Revenue", "1,000", "900")], headers=("2023", "2022"))
        b = self._comparative_b()
        r = reconcile_tables({"a": a, "b": b})
        by_key = {(i["row_key"], i["period_key"]): i for i in r["items"]}
        self.assertEqual(by_key[("revenue", "2023")]["status"], "RESTATED")
        self.assertEqual(by_key[("revenue", "2023")]["superseded_values"], [1000.0])
        self.assertEqual(by_key[("revenue", "2024")]["status"], "UNCHANGED")

    def test_comparative_unmotivated_change_drifts(self):
        a = _html_doc([("Revenue", "1,000", "900")], headers=("2023", "2022"))
        b = _html_doc([("Revenue", "1,200", "1,100")], headers=("2024", "2023"))
        r = reconcile_tables({"a": a, "b": b})
        by_key = {(i["row_key"], i["period_key"]): i for i in r["items"]}
        self.assertEqual(by_key[("revenue", "2023")]["status"], "UNMOTIVATED_DRIFT")

    def test_filed_as_of_reorders_out_of_order_input(self):
        a = _html_doc([("Revenue", "1,000", "900")], headers=("2023", "2022"))
        b = self._comparative_b()
        r = reconcile_tables({"b": b, "a": a},
                             filed_as_of=["2025-02-01", "2024-02-01"])
        self.assertTrue(r["order_corrected_by_filed_as_of"])
        self.assertEqual(r["doc_ids"], ["a", "b"])
        self.assertEqual(r["filed_as_of"], ["2024-02-01", "2025-02-01"])
        item = [i for i in r["items"] if i["period_key"] == "2023"][0]
        self.assertEqual(item["status"], "RESTATED")
        self.assertEqual(item["filed_as_of"], "2025-02-01")
        self.assertEqual(item["chain"][0]["doc_id"], "a")


class TestMultiPageSplit(unittest.TestCase):
    def test_continued_statement_reprint_deduped(self):
        html = ("<html><body>"
                "<table><tr><th>Line item</th><th>2024</th><th>2023</th></tr>"
                "<tr><td>Revenue</td><td>1,000</td><td>900</td></tr></table>"
                "<hr style='page-break-after:always'/>"
                "<table><tr><th>Line item</th><th>2024</th><th>2023</th></tr>"
                "<tr><td>Revenue</td><td>1,000</td><td>900</td></tr>"
                "<tr><td>Net income</td><td>120</td><td>100</td></tr></table>"
                "</body></html>").encode()
        doc = parse(html, "html")
        claims = extract_table_claims(doc, "d0")
        rev24 = [c for c in claims if c.row_key == "revenue" and c.period_key == "2024"]
        self.assertEqual(len(rev24), 1)
        r = reconcile_tables({"d0": doc})
        self.assertGreaterEqual(r["duplicate_claim_count"], 1)


class TestMultiRowHeaderAndWrappedStub(unittest.TestCase):
    """Track 5.1-A: stacked SEC headers + wrapped row stubs."""

    def test_multirow_year_header_and_junk_period_rejection(self):
        # Group header row + year row carrying $/% change fragments: the
        # year row must fuse under the group header (periods 2025/2024/
        # 2023), never collapse onto dateless "Year Ended December 31,".
        html = (b"<html><body><table>"
                b"<tr><th></th><th colspan='3'>Year Ended December 31,</th>"
                b"<th colspan='2'>Change</th></tr>"
                b"<tr><th></th><th>2025</th><th>2024</th><th>2023</th><th>$</th><th>%</th></tr>"
                b"<tr><td>Revenue</td><td>2,167,937</td><td>1,669,626</td>"
                b"<td>1,296,745</td><td>498,311</td><td>30</td></tr>"
                b"</table></body></html>")
        claims = extract_table_claims(parse(html, "html"), "d0")
        rev = {c.period_key: c.scaled_value for c in claims if c.row_key == "revenue"}
        self.assertEqual(rev, {"2025": 2167937.0, "2024": 1669626.0, "2023": 1296745.0})
        self.assertNotIn("year ended december 31", {c.period_key for c in claims})

        # Three-row "As / Previously / Reported" + "As / Restated" stack
        # (LCID shape): qualifier-only columns carry no date token, so
        # they must yield no period claim — never the junk period "as".
        html2 = (b"<html><body><table>"
                 b"<tr><td></td><td>As</td><td></td><td>As</td></tr>"
                 b"<tr><td></td><td>Previously</td><td></td><td>As</td></tr>"
                 b"<tr><td></td><td>Reported</td><td>Adjustments</td><td>Restated</td></tr>"
                 b"<tr><td>Accumulated Deficit</td><td>(2,521,839)</td>"
                 b"<td>(60,946,036)</td><td>(63,467,875)</td></tr>"
                 b"</table></body></html>")
        claims2 = extract_table_claims(parse(html2, "html"), "d0")
        periods2 = {c.period_key for c in claims2 if c.row_key == "accumulated deficit"}
        self.assertEqual(periods2, set())

    def test_wrapped_stub_soft_hyphen_and_footnote_align(self):
        # Amended stub wrapped across lines with a soft hyphen, a
        # hyphen-break, and trailing footnote markers must normalize to
        # the same row_key as the clean one-line original stub.
        base = _html_doc([("Accumulated deficit", "100")], headers=("2024",))
        amd_html = ("<html><body><h2>Restatement of Previously Issued "
                    "Financial Statements</h2><table>"
                    "<tr><th>Line item</th><th>2024</th></tr>"
                    "<tr><td>Accumu­lated defi-\ncit (1) *</td><td>120</td></tr>"
                    "</table></body></html>").encode()
        amd = parse(amd_html, "html")
        self.assertEqual(extract_table_claims(base, "a")[0].row_key,
                         "accumulated deficit")
        self.assertEqual(extract_table_claims(amd, "b")[0].row_key,
                         "accumulated deficit")
        r = reconcile_tables({"a": base, "b": amd})
        item = [i for i in r["items"]
                if i["row_key"] == "accumulated deficit" and i["period_key"] == "2024"][0]
        self.assertEqual(item["status"], "RESTATED")
        self.assertEqual(item["value"], 120.0)
        self.assertEqual(item["superseded_values"], [100.0])


class TestEdgarManifest(unittest.TestCase):
    def test_manifest_schema_counts_and_hashes(self):
        self.assertTrue(MANIFEST.exists(), "evals/edgar_corpus_manifest.json missing")
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        pairs = man["restatement_pairs"]
        packages = man["credit_packages"]
        self.assertGreaterEqual(len(pairs), 15)
        self.assertGreaterEqual(len(packages), 5)
        partial = [p for p in pairs if p.get("amendment_scope") == "partial"]
        self.assertGreaterEqual(len(partial), 3)
        acc_re = re.compile(r"^\d{10}-\d{2}-\d{6}$")
        sha_re = re.compile(r"^[0-9a-f]{64}$")
        for p in pairs:
            for side in ("original", "amended"):
                f = p[side]
                self.assertRegex(f["accession_number"], acc_re)
                self.assertRegex(f["sha256"], sha_re)
                self.assertIn(f["accession_number"].replace("-", ""), f["url"])
                self.assertTrue(f["url"].startswith("https://www.sec.gov/Archives/edgar/data/"))
                self.assertIn(f["primary_document"], f["url"])
            self.assertLessEqual(f["form"] if False else p["original"]["filed_date"],
                                 p["amended"]["filed_date"])
        for pkg in packages:
            forms = {(d["form"], d["role"]) for d in pkg["documents"]}
            self.assertTrue(any(role == "credit_agreement" for _f, role in forms))
            self.assertTrue(any(role == "amendment" for _f, role in forms))
            self.assertTrue(any(d["form"] in ("10-K", "10-Q", "10-K/A") for d in pkg["documents"]))
            for d in pkg["documents"]:
                self.assertRegex(d["accession_number"], acc_re)
                self.assertRegex(d["sha256"], sha_re)
        for st in man.get("debt_stacks") or []:
            for d in st["documents"]:
                self.assertRegex(d["accession_number"], acc_re)
                self.assertRegex(d["sha256"], sha_re)
                self.assertIn(d["accession_number"].replace("-", ""), d["url"])
                self.assertTrue(d["url"].startswith(
                    "https://www.sec.gov/Archives/edgar/data/"))
                self.assertIn(d["primary_document"], d["url"])
        for st in man.get("blind_heldout_stacks") or []:
            for d in st["documents"]:
                self.assertRegex(d["accession_number"], acc_re)
                self.assertRegex(d["sha256"], sha_re)
                self.assertIn(d["accession_number"].replace("-", ""), d["url"])
                self.assertTrue(d["url"].startswith(
                    "https://www.sec.gov/Archives/edgar/data/"))
                self.assertIn(d["primary_document"], d["url"])
        self.assertIn("fetch", man.get("deterministic_fetch", {})["script"])

    def test_leg47_universe_counts_and_bundles(self):
        # Leg 47.1 bar, manifest-only (no network): >=30 distinct issuers,
        # >=80 distinct filings, >=8 matched same-issuer credit bundles and
        # sequential 10-K/10-K/A/10-Q chains. SHA reproducibility itself is
        # proven by evals/fetch_edgar_corpus.py, not here.
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        issuers, urls = set(), {}

        def reg(cik, f):
            issuers.add(str(cik).lstrip("0"))
            if f["url"] in urls:
                self.assertEqual(urls[f["url"]], f["sha256"],
                                 f"same URL pinned to two hashes: {f['url']}")
            urls[f["url"]] = f["sha256"]
            cik_in_url = f["url"].split("/data/")[1].split("/")[0]
            self.assertEqual(cik_in_url, str(int(cik)))

        for p in man["restatement_pairs"]:
            for side in ("original", "amended"):
                reg(p["issuer"]["cik"], p[side])
        self.assertGreaterEqual(len(man["credit_packages"]), 8)
        for pkg in man["credit_packages"]:
            roles = {d["role"] for d in pkg["documents"]}
            self.assertTrue({"credit_agreement", "amendment", "periodic_report"} <= roles)
            self.assertTrue(any(d["form"] in ("10-K", "10-Q") and d["role"] == "periodic_report"
                                for d in pkg["documents"]))
            filed = [d["filed_date"] for d in pkg["documents"]]
            self.assertEqual(filed, sorted(filed))
            for d in pkg["documents"]:
                reg(pkg["issuer"]["cik"], d)  # same-CIK check inside reg
        chains = man.get("sequential_chains") or []
        self.assertGreaterEqual(len(chains), 8)
        has_three_form_chain = False
        for ch in chains:
            filings = ch["filings"]
            self.assertGreaterEqual(len(filings), 3)
            self.assertTrue(all(f["form"] in ("10-K", "10-K/A", "10-Q") for f in filings))
            filed = [f["filed_date"] for f in filings]
            self.assertEqual(filed, sorted(filed))
            self.assertEqual(len(filed), len(set(filed)))
            reports = [f.get("report_date", "") for f in filings]
            self.assertEqual(reports, sorted(reports))
            has_three_form_chain = has_three_form_chain or \
                {"10-K", "10-K/A", "10-Q"} <= {f["form"] for f in filings}
            for f in filings:
                reg(ch["issuer"]["cik"], f)
        self.assertTrue(has_three_form_chain,
                        "no chain covers 10-K -> 10-K/A -> 10-Q for one issuer")
        stacks = man.get("debt_stacks") or []
        self.assertGreaterEqual(len(stacks), 4)
        for st in stacks:
            roles = {d["role"] for d in st["documents"]}
            self.assertTrue({"credit_agreement", "periodic_report"} <= roles,
                            f"stack {st.get('stack_id')} missing bank/periodic doc")
            self.assertTrue(any("indenture" in r or r == "officers_certificate"
                                for r in roles),
                            f"stack {st.get('stack_id')} has no indenture-family doc")
            self.assertTrue(3 <= len(st["documents"]) <= 5)
            filed = [d["filed_date"] for d in st["documents"]]
            self.assertEqual(filed, sorted(filed))
            for d in st["documents"]:
                reg(st["issuer"]["cik"], d)
        blind_stacks = man.get("blind_heldout_stacks") or []
        self.assertEqual(len(blind_stacks), 4)
        for st in blind_stacks:
            roles = {d["role"] for d in st["documents"]}
            self.assertTrue({"credit_agreement", "annual_report", "quarterly_report"}
                            <= roles,
                            f"blind stack {st.get('stack_id')} missing docs")
            self.assertTrue(any("indenture" in r for r in roles),
                            f"blind stack {st.get('stack_id')} has no indenture doc")
            filed = [d["filed_date"] for d in st["documents"]]
            self.assertEqual(filed, sorted(filed))
            for d in st["documents"]:
                reg(st["issuer"]["cik"], d)
        self.assertGreaterEqual(len(issuers), 30)
        self.assertGreaterEqual(len(urls), 80)
        counts = man.get("counts", {})
        self.assertEqual(counts.get("distinct_issuers"), len(issuers))
        self.assertEqual(counts.get("distinct_filings"), len(urls))
        self.assertEqual(counts.get("sequential_chains"), len(chains))
        self.assertEqual(counts.get("matched_same_issuer_bundles"),
                         len(man["credit_packages"]))
        self.assertEqual(counts.get("debt_stacks"), len(stacks))
        self.assertEqual(counts.get("blind_heldout_stacks"), len(blind_stacks))


if __name__ == "__main__":
    unittest.main()
