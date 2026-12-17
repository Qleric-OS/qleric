"""Leg46 Fix1: HTML redline (struck) handling in qleric/ingest/html.py.

Struck runs (<s>/<strike>/<del> or style text-decoration:line-through)
must never glue to adjacent inserted text, and must be mirrored into
doc.meta["struck_spans"] with the Leg28 PDF key shape:
{page_number:int, bbox:None, text:str, coverage:1.0}.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from qleric import parse

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path("/tmp/qleric_edgar_cache")


def _parse(html: str):
    return parse(html.encode("utf-8"), "html")


def _all_text(doc) -> str:
    return "\n".join(p.text for p in doc.pages)


class TestHtmlRedline(unittest.TestCase):
    def test_s_tag_separates_struck_from_inserted(self):
        doc = _parse(
            "<html><body><p>exceeding "
            "<s>$175,000,000</s><u>$200,000,000</u> in aggregate.</p></body></html>"
        )
        text = _all_text(doc)
        self.assertIn("$175,000,000 $200,000,000", text)
        self.assertNotIn("175,000,000200,000,000", text)
        self.assertEqual(
            doc.meta.get("struck_spans"),
            [{"page_number": 1, "bbox": None,
              "text": "$175,000,000", "coverage": 1.0}],
        )

    def test_style_line_through_span(self):
        doc = _parse(
            '<html><body><p>cap <span style="text-decoration: line-through;">$50M</span>'
            " $60M applies.</p></body></html>"
        )
        text = _all_text(doc)
        self.assertIn("$50M $60M", text)
        spans = doc.meta.get("struck_spans") or []
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["text"], "$50M")
        self.assertEqual(spans[0]["coverage"], 1.0)
        self.assertIsNone(spans[0]["bbox"])
        self.assertEqual(spans[0]["page_number"], 1)

    def test_del_and_nested_coalesce(self):
        doc = _parse(
            "<html><body><p>x <del>old <b>amount</b> here</del> y</p></body></html>"
        )
        spans = doc.meta.get("struck_spans") or []
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["text"], "old amount here")
        self.assertIn("old amount here y", _all_text(doc))

    def test_table_cell_redline_separated(self):
        doc = _parse(
            "<html><body><table>"
            "<tr><th>Amount</th><th>Limit</th></tr>"
            "<tr><td>Debt cap</td>"
            "<td><s>$175,000,000</s><u>$200,000,000</u></td></tr>"
            "</table></body></html>"
        )
        text = _all_text(doc)
        self.assertNotIn("175,000,000200,000,000", text)
        spans = doc.meta.get("struck_spans") or []
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["text"], "$175,000,000")
        self.assertEqual(spans[0]["page_number"], doc.pages[0].number)

    def test_no_struck_no_meta_key(self):
        doc = _parse("<html><body><p>plain $10M text</p></body></html>")
        self.assertNotIn("struck_spans", doc.meta)

    def test_void_br_inside_struck_font_does_not_leak(self):
        # Regression (HCC HTML4 redline): unclosed <br> inside a struck tag
        # must not unbalance _struck_stack and swallow subsequent redlines.
        doc = _parse(
            '<html><body>'
            '<p><font style="text-decoration:line-through">old lead<br>arranger</font> '
            'normal text not to exceed $'
            '<font style="text-decoration:line-through">55,000,000</font>'
            '<font style="text-decoration:underline">80,000,000</font>;</p>'
            '</body></html>'
        )
        text = _all_text(doc)
        self.assertNotIn("55,000,00080,000,000", text)
        self.assertIn("$ 55,000,000 80,000,000", text)
        spans = [s["text"] for s in (doc.meta.get("struck_spans") or [])]
        self.assertIn("55,000,000", spans)
        self.assertFalse(any("80,000,000" in s for s in spans))
        self.assertFalse(any("normal text" in s for s in spans))


class TestPkg02Exit(unittest.TestCase):
    def test_cached_pkg02_amendment_no_glue(self):
        man = json.loads(
            (ROOT / "evals" / "edgar_corpus_manifest.json").read_text("utf-8")
        )
        pkg = man["credit_packages"][1]
        self.assertEqual(pkg["package_id"], "edgar-credit-package-02")
        url = pkg["documents"][1]["url"]
        parts = url.split("/Archives/edgar/data/")[-1].split("/")
        path = CACHE / "_".join(parts[-2:])
        if not path.exists():
            self.skipTest(f"cached pkg02 amendment absent: {path}")
        doc = parse(path.read_bytes(), "html")
        text = _all_text(doc)
        self.assertNotIn("175,000,000200,000,000", text)
        spans = doc.meta.get("struck_spans") or []
        self.assertTrue(spans, "pkg02 amendment must yield struck spans")
        self.assertTrue(
            any("175,000,000" in (s.get("text") or "") for s in spans),
            f"no struck span carries 175,000,000: {spans!r}",
        )
        self.assertIn("175,000,000 200,000,000", text)
        self.assertFalse(
            any("200,000,000" in (s.get("text") or "") for s in spans),
            "inserted $200,000,000 must not be in any struck span",
        )
        for s in spans:
            self.assertEqual(set(s), {"page_number", "bbox", "text", "coverage"})
            self.assertIsNone(s["bbox"])
            self.assertEqual(s["coverage"], 1.0)
            self.assertGreaterEqual(s["page_number"], 1)


if __name__ == "__main__":
    unittest.main()
