"""Ingest circuit: hermetic red pairs for every slice. No CUAD, no network.

Run: python -m unittest tests.test_ingest -v
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import unittest

import fitz

from qleric import ingest, parse as root_parse
from qleric.documents import Document, Page, Table, parse as doc_parse
from qleric.ingest import INGEST_VERSION, Provenance
from qleric.ingest import api as ingest_api
from qleric.ingest import errors as ingest_errors
from qleric.ingest.errors import EncryptedPDF, NoTextLayer

WORDS_L = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
WORDS_R = "one two three four five six seven eight nine ten eleven twelve "


def two_col_page(pg, y0=72, n=12, lw=None, rw=None, x_mid=306, x0=50, x1=562):
    lw = lw or WORDS_L * 8
    rw = rw or WORDS_R * 8
    y = y0
    for _ in range(n):
        pg.insert_textbox(fitz.Rect(x0, y, x_mid - 7, 700), lw, fontsize=10, align=3)
        pg.insert_textbox(fitz.Rect(x_mid + 7, y, x1, 700), rw, fontsize=10, align=3)
        y += 16
    return y


def solid(w, h, r, g, b):
    p = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, w, h))
    p.set_rect(p.irect, (r, g, b))
    return p


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter)


class TestLegacy(unittest.TestCase):
    def test_constructors(self):
        d = Document(format="TXT", pages=[Page(number=1, text="hello")])
        self.assertEqual(d.meta, {})
        self.assertFalse(d.pages[0].sparse or d.pages[0].ocr)
        self.assertEqual(Table(page_number=1, headers=["a"], rows=[["b"]]).headers, ["a"])

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Page(number=1, text="x").sparse = True  # type: ignore[misc]

    def test_single_col_byte_identical(self):
        doc = fitz.open()
        pg = doc.new_page()
        pg.insert_text((72, 72), "A plain single column control line with words here.", fontsize=12)
        d = root_parse(doc.tobytes(), "pdf")
        self.assertEqual(d.meta["ingest"]["reading_order"], ["legacy"])
        self.assertEqual(d.pages[0].text, pg.get_text("text"))


class TestColumns(unittest.TestCase):
    def test_interleaved_two_col(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        left = ["LEFT-WORD row%d extra filler words here" % i for i in range(12)]
        right = ["RIGHT-WORD row%d more filler words there" % i for i in range(12)]
        y = 72
        for a, b in zip(left, right):
            pg.insert_text((50, y), a, fontsize=11)
            pg.insert_text((320, y), b, fontsize=11)
            y += 16
        t = root_parse(doc.tobytes(), "pdf").pages[0].text
        self.assertLess(max(t.index(s) for s in left), min(t.index(s) for s in right))

    def test_justified_gutter_floor(self):
        self.assertEqual(two_col_doc(14).meta["ingest"]["reading_order"], ["columns-2"])
        self.assertEqual(two_col_doc(8).meta["ingest"]["reading_order"], ["legacy"])

    def test_form_layout_row_major(self):
        doc = fitz.open()
        pg = doc.new_page()
        for i, s in enumerate(["Initech", "Invoice #: GB-4532-A", "Issued 03/01/2026",
                               "Bill To: Soylent Co", "Due On 2026-03-01",
                               "Total Amount EUR 6505,98", "Page 1 of 1", "VAT EUR 54.19"]):
            pg.insert_text((50 if i % 2 == 0 else 320, 60 + i * 15), s, fontsize=11)
        d = root_parse(doc.tobytes(), "pdf")
        self.assertIn(d.meta["ingest"]["reading_order"][0], ("legacy", "legacy-form"))

    def test_spanning_top_url(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        pg.insert_text((50, 40), "https://example.com/document/12/section-that-crosses-the-center", fontsize=10)
        two_col_page(pg)
        d = root_parse(doc.tobytes(), "pdf")
        t = d.pages[0].text
        self.assertEqual(d.meta["ingest"]["reading_order"], ["columns-2"])
        self.assertEqual(t.count("example.com"), 1)
        self.assertLess(t.index("example.com"), t.index("alpha"))

    def test_spanning_mid_url(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        y = two_col_page(pg, n=5)
        pg.insert_text((50, y + 4), "https://example.com/document/12/section-that-crosses-the-center", fontsize=10)
        two_col_page(pg, y0=y + 20, n=7)
        d = root_parse(doc.tobytes(), "pdf")
        self.assertEqual(d.meta["ingest"]["reading_order"], ["legacy-spanning"])

    def test_spanning_cap(self):
        doc = fitz.open()
        pg = doc.new_page(width=612, height=792)
        y = 30
        for i in range(5):
            pg.insert_text((50, y), "https://example.com/document/%d/section-that-crosses-the-center" % i, fontsize=10)
            y += 14
        two_col_page(pg, y0=y + 6)
        d = root_parse(doc.tobytes(), "pdf")
        self.assertEqual(d.meta["ingest"]["reading_order"], ["legacy-spanning"])


def two_col_doc(gutter):
    from qleric import parse as _parse
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    mid = 306
    words = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor " * 8
    pg.insert_textbox(fitz.Rect(50, 72, mid - gutter / 2, 700), words, fontsize=10, align=3)
    pg.insert_textbox(fitz.Rect(mid + gutter / 2, 72, 562, 700), words, fontsize=10, align=3)
    return _parse(doc.tobytes(), "pdf")


class TestNoTextLayer(unittest.TestCase):
    def test_textless_pdf_raises(self):
        doc = fitz.open()
        doc.new_page()
        with self.assertRaises(NoTextLayer):
            root_parse(doc.tobytes(), "pdf")

    def test_image_intake_raises(self):
        with self.assertRaises(NoTextLayer):
            root_parse(b"\x89PNG\r\n\x1a\nnot-an-image", "png")

    def test_mixed_blank_page_keeps_text_page(self):
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Only real page with enough words to avoid sparse single doc.", fontsize=12)
        doc.new_page()
        d = root_parse(doc.tobytes(), "pdf")
        self.assertIn("no-text-layer", d.meta["ingest"]["reading_order"])
        self.assertIn("Only real page", d.pages[0].text)


class TestImages(unittest.TestCase):
    def test_empty_inventory_shape(self):
        # A2: ingest/images.py deleted; Provenance.images stays wire-shaped
        # (one entry per page) but is no longer populated from XObjects.
        doc = fitz.open()
        pg = doc.new_page()
        pg.insert_text((72, 700), "enough words on this page for the parser to accept it fully", fontsize=12)
        pg.insert_image(fitz.Rect(50, 50, 150, 150), pixmap=solid(100, 100, 255, 0, 0))
        inv = root_parse(doc.tobytes(), "pdf").meta["ingest"]["images"]
        self.assertEqual(inv, [{"total": 0, "images": []}])

class TestContract(unittest.TestCase):
    def test_error_hierarchy(self):
        self.assertTrue(issubclass(ingest_errors.NoTextLayer, ValueError))
        self.assertTrue(issubclass(EncryptedPDF, ingest_errors.IngestError))

    def test_old_paths(self):
        self.assertIs(root_parse, doc_parse)
        self.assertIs(root_parse, ingest_api.parse)
        self.assertIs(Document, ingest.types.Document)

    def test_meta_shape(self):
        d = root_parse(open("tests/fixtures/golden/con_000.pdf", "rb").read(), "pdf")
        self.assertEqual(list(d.meta["ingest"].keys()),
                         ["parser", "ocr_pages", "ocr_attempted", "ocr_rotated",
                          "ocr_engine", "ocr_ms", "sparse_pages", "reading_order",
                          "images", "scripts", "cjk_share", "version"])
        self.assertEqual(d.meta["ingest"]["version"], INGEST_VERSION)

    def test_provenance_shape(self):
        from qleric.ingest import ImagePlacement, PageImages
        prov = Provenance(
            reading_order=("legacy",), ocr_pages=(), ocr_attempted=(),
            ocr_rotated=(), ocr_engine="none", ocr_ms=0, sparse_pages=(),
            images=(PageImages(total=1, placements=(
                ImagePlacement(xref=7, bbox=(1.0, 2.0, 3.0, 4.0),
                               bboxes=((1.0, 2.0, 3.0, 4.0),),
                               width=16, height=16, colorspace="ICCBased",
                               smask=0, icon=True),)),),
            scripts=(["latin"],), cjk_share=(0.0,))
        self.assertEqual(prov.as_dict(),
                         {"parser": "pymupdf-text", "ocr_pages": [], "ocr_attempted": [],
                          "ocr_rotated": [], "ocr_engine": "none", "ocr_ms": 0,
                          "sparse_pages": [], "reading_order": ["legacy"],
                          "images": [{"total": 1, "images": [
                              {"xref": 7, "width": 16, "height": 16,
                               "colorspace": "ICCBased", "smask": 0, "icon": True,
                               "bboxes": [[1.0, 2.0, 3.0, 4.0]],
                               "bbox": [1.0, 2.0, 3.0, 4.0]}]}],
                          "scripts": [["latin"]], "cjk_share": [0.0], "version": 1})

    def test_import_closure(self):
        code = ("import sys; import qleric.ingest; "
                "mods = sorted(m for m in sys.modules if m.startswith(('qleric','rapidfuzz','fitz','docx','flask'))); "
                "print(','.join(mods))")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=".", timeout=60)
        self.assertEqual(p.stdout.strip(), "qleric,qleric.ingest,qleric.ingest.errors,qleric.ingest.provenance,qleric.ingest.types",
                         p.stderr[-500:])

    def test_parse_pdf_stdout_clean(self):
        # PyMuPDF prints a pymupdf_layout recommendation to stdout on the
        # first find_tables() call, corrupting JSON-on-stdout callers
        # (e.g. `qleric audit`). Fresh subprocess: banner fires once per
        # process, so in-process capture cannot reliably catch it.
        built = fitz.open()
        page = built.new_page(width=612, height=792)
        page.draw_rect(fitz.Rect(100, 100, 300, 200))
        page.draw_line(fitz.Point(200, 100), fitz.Point(200, 200))
        page.draw_line(fitz.Point(100, 150), fitz.Point(300, 150))
        for x, y, text in ((110, 120, "Name"), (210, 120, "Amount"),
                           (110, 170, "Alpha"), (210, 170, "42")):
            page.insert_text((x, y), text, fontsize=11)
        data = built.tobytes()
        built.close()
        code = ("import json, sys; "
                "from qleric.ingest.pdf import parse_pdf; "
                "doc = parse_pdf(sys.stdin.buffer.read()); "
                "print(json.dumps({'tables': len(doc.tables)}))")
        p = subprocess.run([sys.executable, "-c", code], input=data,
                           capture_output=True, cwd=".", timeout=60)
        out = p.stdout.decode("utf-8", errors="replace")
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", errors="replace")[-500:])
        self.assertNotIn("pymupdf_layout", out)
        parsed = json.loads(out)  # banner before JSON would raise here
        self.assertGreaterEqual(parsed["tables"], 1)


if __name__ == "__main__":
    unittest.main()
