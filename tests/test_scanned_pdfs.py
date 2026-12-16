"""Scanned & vector-redline PDFs (F-OCR1, F-OCR2, F-OCR4, F-OCR5), $0.

All fixtures are fitz-generated in memory: no OCR engine, no network,
no files. The core stays OCR-free (``tests/test_minimal_deps.py``
untouched) -- scanned pages surface as ``NoTextLayer`` or the
``"no-text-layer"`` reading-order flag, never as silently OCR'd text.

F-OCR1  Image-only (scanned) PDF -> ``NoTextLayer``.
F-OCR2  Mixed text + scan pages -> text page kept, scan page flagged
        ``"no-text-layer"`` with empty text.
F-OCR4  Two-column layout -> ``columns-2`` reading order (left column
        fully before right column).
F-OCR5  Vector redline: a horizontal rule through a figure is detected
        only with ``detect_strikethroughs=True``; default parse carries
        no ``struck_spans`` and an underline is not a strikethrough.
"""
from __future__ import annotations

import unittest

import fitz

from qleric import parse
from qleric.ingest.errors import NoTextLayer


def _solid(w, h, r, g, b):
    p = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, w, h))
    p.set_rect(p.irect, (r, g, b))
    return p


def _scan_page(doc, rect=(50, 50, 300, 200)):
    pg = doc.new_page(width=612, height=792)
    pg.insert_image(fitz.Rect(*rect), pixmap=_solid(200, 150, 210, 210, 210))
    return pg


class TestScannedPages(unittest.TestCase):
    def test_f_ocr1_image_only_pdf_raises_no_text_layer(self):
        doc = fitz.open()
        _scan_page(doc)
        with self.assertRaises(NoTextLayer) as ctx:
            parse(doc.tobytes(), "pdf")
        self.assertIn("OCR not supported", str(ctx.exception))

    def test_f_ocr2_mixed_text_and_scan_pages(self):
        doc = fitz.open()
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text(
            (72, 72),
            "Only real page with enough words to avoid sparse single doc.",
            fontsize=12)
        _scan_page(doc)
        d = parse(doc.tobytes(), "pdf")  # must not raise
        self.assertEqual(len(d.pages), 2)
        self.assertIn("Only real page", d.pages[0].text)
        self.assertEqual(d.pages[1].text, "")
        self.assertEqual(d.meta["ingest"]["reading_order"],
                         ["legacy", "no-text-layer"])
        self.assertTrue(d.pages[1].sparse)
        self.assertEqual(d.meta["ingest"]["sparse_pages"], [2])


class TestTwoColumnOrder(unittest.TestCase):
    def test_f_ocr4_two_column_reading_order(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        left = ["LEFTMARK row%d filler words here now" % i for i in range(12)]
        right = ["RIGHTMARK row%d filler words there now" % i for i in range(12)]
        y = 72
        for a, b in zip(left, right):
            pg.insert_text((50, y), a, fontsize=11)
            pg.insert_text((320, y), b, fontsize=11)
            y += 16
        d = parse(doc.tobytes(), "pdf")
        self.assertEqual(d.meta["ingest"]["reading_order"], ["columns-2"])
        t = d.pages[0].text
        self.assertLess(max(t.index(s) for s in left),
                        min(t.index(s) for s in right))
        blocks = d.pages[0].blocks
        self.assertTrue(blocks[0].text.startswith("LEFTMARK"))
        self.assertTrue(blocks[-1].text.startswith("RIGHTMARK"))


def _redline_pdf(*, underline=False):
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text(
        (72, 100),
        "Indebtedness shall not exceed $100,000,000 $125,000,000 and "
        "trailing words here.",
        fontsize=12)
    for w in pg.get_text("words"):
        if "100,000,000" in w[4]:
            if underline:
                y = w[3] + 2
            else:
                y = (w[1] + w[3]) / 2
            pg.draw_line(fitz.Point(w[0] - 2, y), fitz.Point(w[2] + 2, y),
                         color=(1, 0, 0), width=1.2)
            break
    return doc.tobytes()


class TestVectorRedline(unittest.TestCase):
    def test_f_ocr5_detect_strikethroughs_vector_redline(self):
        data = _redline_pdf()
        d = parse(data, "pdf", detect_strikethroughs=True)
        spans = d.meta.get("struck_spans") or []
        self.assertEqual([s["text"] for s in spans], ["$100,000,000"])
        self.assertEqual(spans[0]["page_number"], 1)
        self.assertGreaterEqual(spans[0]["coverage"], 0.75)
        # The inserted replacement figure is present but not struck.
        self.assertIn("$125,000,000", d.pages[0].text)
        self.assertNotIn("$125,000,000", [s["text"] for s in spans])

    def test_f_ocr5_default_parse_has_no_struck_spans(self):
        d = parse(_redline_pdf(), "pdf")
        self.assertNotIn("struck_spans", d.meta)

    def test_f_ocr5_underline_is_not_strikethrough(self):
        d = parse(_redline_pdf(underline=True), "pdf",
                  detect_strikethroughs=True)
        self.assertEqual(d.meta.get("struck_spans"), [])


if __name__ == "__main__":
    unittest.main()
