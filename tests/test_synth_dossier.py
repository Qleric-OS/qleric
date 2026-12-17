"""Hermetic $0 tests for Leg 41.1: deterministic pre-compilation dossier.

Covers the Slice 41.1 dossier builder (`qleric/synth.py`):
schema/JSON-cleanliness, corpus closure with amendments (incl. the
as_of active flag retaining inactive overrides), definition chains at
def_depth=5, reconciled table catalog (restated + drift kept flagged),
struck filtering, and truncation priority (overrides + catalog latest
rows survive >24k of prose filler).
"""
from __future__ import annotations

import json
import unittest

from qleric.documents import Document, Page
from qleric.ingest.api import parse
from qleric.synth import build_dossier, snippet_for

CANONICAL_KEYS = {
    "text", "query", "as_of", "filed_as_of", "filed_as_of_by_doc",
    "ordered_doc_ids", "doc_ids", "docs", "sections", "section_details",
    "overrides", "override_snippets", "table_catalog", "closure_entries",
    "hops", "definitions", "defined_terms", "windows", "struck_dropped",
    "struck_dropped_spans", "reconciliation", "corpus_graph", "stats",
}


def _doc(pages_text, fmt="PDF", meta=None):
    return Document(
        format=fmt,
        pages=[Page(number=i + 1, text=t) for i, t in enumerate(pages_text)],
        meta=dict(meta or {}),
    )


def _html_doc(rows, *, caption="", cue="", headers=("2024", "2023")):
    head = f"<h2>{cue}</h2>" if cue else ""
    cap = f'<tr><td colspan="3">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    html = ("<html><body>" + head + "<table>" + "".join(trs) + "</table></body></html>").encode()
    return parse(html, "html")


def _base_amd_docs():
    base = _doc([
        "Master Terms\nDated January 10, 2024\n"
        "1. Introduction\nBaseline terms apply.\n"
        "3. Payment Terms\nPayment due Net 30.\n"
        "8. Pricing Reference\nPricing tiers are listed for payment review.\n",
    ])
    amd1 = _doc([
        "FIRST AMENDMENT\nDated June 1, 2024\n"
        "Section 3 is deleted in its entirety and replaced to read: Payment due Net 45 days from receipt.\n",
    ])
    amd2 = _doc([
        "SECOND AMENDMENT\nDated November 5, 2024\n"
        "Section 3 is revised to read: Payment due Net 60 days from receipt.\n",
    ])
    return [("base.pdf", base), ("amd1.pdf", amd1), ("amd2.pdf", amd2)]


class TestDossierSchema(unittest.TestCase):
    def test_canonical_keys_single_doc(self):
        doc = _doc(["Section 3 Cap. The cap marker is zeta42 under Section 3."])
        d = build_dossier(doc, "cap marker zeta42 Section 3")
        self.assertIsInstance(d, dict)
        self.assertTrue(CANONICAL_KEYS <= set(d.keys()), CANONICAL_KEYS - set(d.keys()))
        self.assertIsInstance(d["text"], str)
        self.assertLessEqual(len(d["text"]), 24000)
        self.assertEqual(len(d["text"]), d["stats"]["output_chars"])
        self.assertIsInstance(d["sections"], list)
        self.assertIsInstance(d["overrides"], list)
        self.assertIsInstance(d["table_catalog"], list)
        self.assertIsInstance(d["struck_dropped"], int)
        self.assertEqual(d["prompt"], d["text"])  # alias access, no stored dup
        json.dumps(d)  # JSON-clean: no Document objects embedded

    def test_empty_inputs_present_not_absent(self):
        d = build_dossier({}, "anything?")
        self.assertTrue(CANONICAL_KEYS <= set(d.keys()))
        self.assertEqual(d["sections"], [])
        self.assertEqual(d["overrides"], [])
        self.assertEqual(d["table_catalog"], [])
        self.assertEqual(d["struck_dropped"], 0)
        self.assertLessEqual(len(d["text"]), 24000)
        json.dumps(d)

    def test_deterministic_sorted(self):
        docs = _base_amd_docs()
        q = "payment terms Section 3 pricing"
        d1 = build_dossier(docs, q, filed_as_of=["2024-01-10", "2024-06-01", "2024-11-05"])
        d2 = build_dossier(docs, q, filed_as_of=["2024-01-10", "2024-06-01", "2024-11-05"])
        self.assertEqual(d1, d2)
        self.assertEqual(d1["sections"], sorted(d1["sections"]))
        ov_ids = [o["override_id"] for o in d1["overrides"]]
        self.assertEqual(ov_ids, sorted(ov_ids))
        cat_keys = [(c["row_key"], c["period_key"]) for c in d1["table_catalog"]]
        self.assertEqual(cat_keys, sorted(cat_keys))


class TestAmendmentClosure(unittest.TestCase):
    def test_both_patches_survive_with_snippets(self):
        d = build_dossier(
            _base_amd_docs(), "payment terms Section 3 pricing",
            filed_as_of=["2024-01-10", "2024-06-01", "2024-11-05"],
            as_of="2025-01-01",
        )
        patches = [o for o in d["overrides"] if o["kind"] == "section_patch"]
        self.assertEqual(len(patches), 2)
        self.assertTrue(all(o["target_doc_id"] == "base.pdf" for o in patches))
        self.assertTrue(all(o["active"] for o in patches))
        verbs = " ".join(o["verbatim"] for o in patches)
        self.assertIn("Net 45", verbs)
        self.assertIn("Net 60", verbs)
        for ov in patches:
            self.assertEqual(snippet_for(d, ov["override_id"]), ov["verbatim"])
            self.assertIn(ov["override_id"], d["text"])
        self.assertTrue(any("3" in s for s in d["sections"]))

    def test_future_amendment_kept_but_inactive(self):
        d = build_dossier(
            _base_amd_docs(), "payment terms Section 3 pricing",
            filed_as_of=["2024-01-10", "2024-06-01", "2024-11-05"],
            as_of="2024-07-01",
        )
        by_src = {o["source_doc_id"]: o for o in d["overrides"] if o["kind"] == "section_patch"}
        self.assertEqual(set(by_src), {"amd1.pdf", "amd2.pdf"})  # never silently dropped
        self.assertTrue(by_src["amd1.pdf"]["active"])
        self.assertFalse(by_src["amd2.pdf"]["active"])
        self.assertIn(by_src["amd2.pdf"]["override_id"], d["text"])

    def test_definition_chain_unrolls(self):
        pages = [
            "1. Scope Rule\nThe Alpha Metric controls the scope test.\n"
            "2. Indirect Rule\nNothing operative here.\n"
            "3. Notice Rule\nNothing operative here.\n"
            "4. Audit Rule\nNothing operative here.\n"
            "5. Severance Rule\nNothing operative here.\n"
            "6. Waiver Rule\nNothing operative here.\n"
            "7. Counterpart Rule\nNothing operative here.\n"
            "8. Definitions\n"
            "\"Alpha Metric\" means the measure built on \"Beta Metric\".\n"
            "\"Beta Metric\" means the measure built on \"Gamma Metric\".\n"
            "\"Gamma Metric\" means the measure built on \"Delta Metric\".\n"
            "\"Delta Metric\" means the measure built on \"Epsilon Metric\".\n"
            "\"Epsilon Metric\" means the terminal zeta measure.\n",
        ]
        d = build_dossier(_doc(pages), "Alpha Metric scope test")
        terms = {t.lower() for t in d["definitions"]} | {
            str(t.get("term") or "").lower() for t in d["defined_terms"]
        }
        self.assertIn("beta metric", terms)
        self.assertIn("gamma metric", terms)
        self.assertIn("zeta measure", d["text"])


class TestTableCatalog(unittest.TestCase):
    def test_restated_renamed_row_latest_only(self):
        base = _html_doc([("Revenue", "1,000", "900")])
        amd = _html_doc(
            [("Total revenues", "1,100", "900")],
            cue="Restatement of Previously Issued Financial Statements",
        )
        d = build_dossier(
            [("base.htm", base, "base"), ("amd.htm", amd, "amendment")],
            "revenue 2024",
        )
        by_key = {(c["row_key"], c["period_key"]): c for c in d["table_catalog"]}
        item = by_key[("revenue", "2024")]
        self.assertEqual(item["status"], "RESTATED")
        self.assertTrue(item["restated"])
        self.assertEqual(item["latest_value"], 1100.0)
        self.assertEqual(item["value"], 1100.0)
        self.assertEqual(item["superseded_values"], [1000.0])
        self.assertTrue(item["grounded"])
        self.assertEqual(item["doc_id"], "amd.htm")
        self.assertIn("1,100", d["text"])
        self.assertEqual(d["reconciliation"]["alias_map"], {"total revenues": "revenue"})

    def test_scale_and_unit_kind(self):
        doc = _html_doc([("Revenue", "1,000", "900")], caption="(in millions)")
        d = build_dossier(doc, "revenue 2024")
        item = {(c["row_key"], c["period_key"]): c for c in d["table_catalog"]}[("revenue", "2024")]
        self.assertEqual(item["latest_value"], 1_000_000_000.0)
        self.assertEqual(item["scale_multiplier"], 1_000_000.0)
        self.assertEqual(item["unit_kind"], "currency")
        self.assertIn("basis", item)

    def test_drift_kept_flagged_not_dropped(self):
        a = _html_doc([("Revenue", "1,000", "900")])
        b = _html_doc([("Revenue", "1,200", "900")])
        d = build_dossier({"a.htm": a, "b.htm": b}, "revenue 2024")
        item = {(c["row_key"], c["period_key"]): c for c in d["table_catalog"]}[("revenue", "2024")]
        self.assertEqual(item["status"], "UNMOTIVATED_DRIFT")
        self.assertFalse(item["grounded"])
        self.assertIsNone(item["latest_value"])


class TestStruckFiltering(unittest.TestCase):
    def test_struck_sentence_absent_clean_kept(self):
        doc = _doc(
            ["Section 2 Term. The term shall be five years. The cap is cleanmarker 42."],
            meta={"struck_spans": [{"page_number": 1, "text": "The term shall be five years."}]},
        )
        d = build_dossier(doc, "term cap cleanmarker")
        self.assertNotIn("five years", d["text"])
        self.assertIn("cleanmarker", d["text"])
        self.assertGreaterEqual(d["struck_dropped"], 1)
        self.assertGreaterEqual(len(d["struck_dropped_spans"]), 1)

    def test_clean_duplicate_survives(self):
        sent = "Section 2 Term. The term shall be five years."
        doc = _doc(
            [sent, sent],
            meta={"struck_spans": [{"page_number": 1, "text": sent}]},
        )
        d = build_dossier(doc, "term five years")
        self.assertIn("five years", d["text"])


class TestTruncationPriority(unittest.TestCase):
    def test_overrides_and_catalog_survive_filler(self):
        # >24k of prose filler that closure/windows would happily pull.
        filler_pages = [
            f"{i}. Filler Section\n" + " ".join(
                f"The payment cap marker alpha{i} controls payment review under Section 7 "
                f"with extensive explanatory prose repeated for volume {i}."
                for _ in range(6)
            )
            for i in range(1, 90)
        ]
        base = _doc([
            "Master Terms\nDated January 10, 2024\n"
            "1. Introduction\nBaseline terms apply.\n"
            "3. Payment Terms\nPayment due Net 30 under Section 7.\n"
            "7. Pricing Reference\nPricing marker alpha0 for payment review.\n",
            *filler_pages,
        ])
        amd = _doc([
            "FIRST AMENDMENT\nDated June 1, 2024\n"
            "Section 3 is deleted in its entirety and replaced to read: Payment due Net 45 days from receipt for pricing.\n",
        ])
        t1 = _html_doc([("Revenue", "1,000", "900")])
        t2 = _html_doc(
            [("Total revenues", "1,100", "900")],
            cue="Restatement of Previously Issued Financial Statements",
        )
        docs = [
            ("base.pdf", base, "base"),
            ("amd.pdf", amd, "amendment"),
            ("t1.htm", t1, "base"),
            ("t2.htm", t2, "amendment"),
        ]
        d = build_dossier(docs, "payment pricing Section 3 revenue 2024")
        self.assertLessEqual(len(d["text"]), 24000)
        # Small-budget build forces the >budget filler through the
        # truncation path: prose filler is cut, mandatory blocks survive.
        self.assertGreater(d["stats"]["input_chars"], 24000)
        d_small = build_dossier(docs, "payment pricing Section 3 revenue 2024", max_chars=1500)
        self.assertLessEqual(len(d_small["text"]), 1500)
        self.assertTrue(d_small["stats"]["truncated_prose"])
        for ov in d_small["overrides"]:
            if ov["active"]:
                self.assertIn(ov["override_id"], d_small["text"])
        # Machine catalog stays complete; text carries the ranked subset
        # (superseded ruling: no all-pairs-in-text assertion at tight budget).
        self.assertEqual(len(d_small["table_catalog"]), len(d["table_catalog"]))
        self.assertIn("revenue | 2024", d_small["text"])
        self.assertGreater(d["overrides"], [])
        for ov in d["overrides"]:
            if ov["active"]:
                self.assertIn(ov["override_id"], d["text"])
        self.assertGreater(d["table_catalog"], [])
        for entry in d["table_catalog"]:
            self.assertIn(f"{entry['row_key']} | {entry['period_key']}", d["text"])
        restated = {(c["row_key"], c["period_key"]) for c in d["table_catalog"] if c["restated"]}
        self.assertIn(("revenue", "2024"), restated)


class TestCatalogScaleStarvation(unittest.TestCase):
    """TALO-shaped: 500-row machine catalog must not starve prose."""

    def test_operative_amounts_and_relevant_row_survive(self):
        rows_base = [(f"Metric {i} Alpha", str(1000 + i), "900") for i in range(250)]
        rows_amd = [
            (label, "9,999" if label == "Metric 137 Alpha" else val, prior)
            for label, val, prior in rows_base
        ]
        t1 = _html_doc(rows_base, caption="(in millions)")
        t2 = _html_doc(
            rows_amd, caption="(in millions)",
            cue="Restatement of Previously Issued Financial Statements",
        )
        filler = " ".join(
            f"Filler note {k} discusses borrowing base mechanics alpha metric operations."
            for k in range(30)
        )
        prose = _doc([
            "1. Borrowing Base\n"
            + filler
            + " The borrowing base recital states $700,000,000 for the alpha metric 137 facility."
            + " The borrowing base availability is $925,000,000 for the alpha metric program."
            + " Closing provisions follow with standard administrative mechanics.\n",
        ])
        docs = [
            ("base.htm", t1, "base"),
            ("amd.htm", t2, "amendment"),
            ("prose.pdf", prose, "amendment"),
        ]
        d = build_dossier(docs, "borrowing base alpha metric 137 2024 $700,000,000")
        self.assertEqual(len(d["table_catalog"]), 500)
        self.assertLessEqual(len(d["text"]), 24000)
        self.assertIn("$700,000,000", d["text"])
        self.assertIn("$925,000,000", d["text"])
        self.assertIn("metric 137 alpha | 2024", d["text"])
        self.assertEqual(d["stats"]["catalog_rows_total"], 500)
        self.assertGreater(d["stats"]["catalog_text_rows_rendered"], 0)
        self.assertLess(d["stats"]["catalog_text_rows_rendered"], 500)
        item = {(c["row_key"], c["period_key"]): c for c in d["table_catalog"]}[("metric 137 alpha", "2024")]
        self.assertTrue(item["restated"])
        self.assertEqual(item["latest_value"], 9_999_000_000.0)


class TestC8BareShardingAndClosureGrounding(unittest.TestCase):
    """C8: bare/§/Roman article headings + space-joined groundable closure."""

    def test_bare_numeric_and_section_sign_covenant_sharding(self):
        from qleric.synth.dossier import discover_covenant_shards

        pad = " Additional operative basket terms and conditions apply to the Borrower and its Subsidiaries." * 6
        doc_bare = _doc([
            "5. AFFIRMATIVE COVENANTS.\n"
            "5.1 Taxes and Liens. Borrower shall pay all taxes and discharge statutory liens promptly." + pad + "\n"
            "6. NEGATIVE COVENANTS.\n"
            "6.1 Indebtedness. Borrower shall not incur Indebtedness exceeding $150,000,000." + pad + "\n"
            "6.2 Liens. Borrower shall not create Liens securing more than $50,000,000." + pad + "\n"
            "6.7 Distributions. Borrower shall not make Distributions exceeding $25,000,000." + pad + "\n"
            "7. EVENTS OF DEFAULT.\n7.1 Payment Default. Failure to pay principal when due.\n",
        ])
        shards = discover_covenant_shards({"abl": doc_bare})
        ids = {s["section_id"]: s["category"] for s in shards}
        self.assertNotIn("5.1", ids)  # affirmative covenants skipped
        self.assertEqual(ids.get("6.1"), "indebtedness")
        self.assertEqual(ids.get("6.2"), "liens")
        self.assertEqual(ids.get("6.7"), "restricted_payments")

        doc_sec = _doc([
            "§8. NEGATIVE COVENANTS.\n"
            "§8.1 Restrictions on Indebtedness. Borrower will not incur debt over $100,000,000." + pad + "\n"
            "§8.5 Intentionally Omitted." + pad + "\n"
            "§9. FINANCIAL COVENANTS.\n"
            "§9.2 Total Leverage Ratio. Borrower shall not permit Total Leverage Ratio to exceed 3.50 to 1.00." + pad + "\n",
        ])
        shards2 = discover_covenant_shards({"reit": doc_sec})
        ids2 = {s["section_id"]: s["category"] for s in shards2}
        self.assertEqual(ids2.get("8.1"), "indebtedness")
        self.assertNotIn("8.5", ids2)
        self.assertEqual(ids2.get("9.2"), "financial")

    def test_closure_node_entry_has_no_synthetic_colon(self):
        from qleric import grounding
        from qleric.layout.graph import SectionNode, _format_node_entry

        page_txt = "Article 2\nThe Credits Section 2.01. Commitments. Lenders agree to extend $100,000,000."
        doc = _doc([page_txt])
        node = SectionNode(
            id="Article 2", title="Article 2", level=1, page_start=1, page_end=1,
            bbox=(0.0, 0.0, 100.0, 20.0),
            body="The Credits Section 2.01. Commitments. Lenders agree to extend $100,000,000.",
        )
        res = _format_node_entry(node, "Ref", lambda s: s, 500)
        self.assertIsNotNone(res)
        _entry, content = res
        self.assertNotIn("Article 2:", content)
        self.assertIsNotNone(grounding.locate(content, doc.pages, exact=True))


if __name__ == "__main__":
    unittest.main()
