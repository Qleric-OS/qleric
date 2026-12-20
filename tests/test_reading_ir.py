"""Unit tests for Leg 9 (2D XY-Cut reading order + canonical stateless DocumentIR)."""
from __future__ import annotations

import json
import unittest

import fitz

from qleric import grounding, parse, to_ir, to_markdown
from qleric.documents import Document, Page, Table, TextBlock
from qleric.layout.reading import block_in_rects, classify_layout, order_blocks


def _blk(txt: str, x0: float, y0: float, x1: float, y1: float, *, fs: float = 10.0, bold: bool = False, ln: int = 0) -> TextBlock:
    return TextBlock(text=txt, bbox=(x0, y0, x1, y1), font_size=fs, bold=bold, line_no=ln)


class TestReadingOrder(unittest.TestCase):
    def test_symmetric_two_col_and_table_exclusion(self):
        blocks = []
        for i in range(6):
            y = 100.0 + i * 16.0
            blocks.append(_blk(f"Left column sentence number {i} with enough prose words.", 48.0, y, 275.0, y + 11.0, ln=i * 2))
            blocks.append(_blk(f"Right column sentence number {i} with enough prose words.", 320.0, y, 560.0, y + 11.0, ln=i * 2 + 1))
        table_rect = (315.0, 220.0, 565.0, 290.0)
        blocks.append(_blk("Cell A   $100.00", 320.0, 230.0, 540.0, 245.0, ln=98))

        ordered = order_blocks(blocks, page_width=612.0, page_height=792.0, table_rects=[table_rect], exclude_tables=True)
        texts = [b.text for b in ordered]
        self.assertFalse(any("Cell A" in t for t in texts))
        self.assertEqual(len(texts), 12)
        self.assertTrue(all("Left column" in t for t in texts[:6]))
        self.assertTrue(all("Right column" in t for t in texts[6:]))
        self.assertEqual(classify_layout(blocks[:12], page_width=612.0, page_height=792.0), "columns-2")

    def test_three_column_order_preserved(self):
        blocks = []
        for i in range(6):
            y = 90.0 + i * 16.0
            blocks.append(_blk(f"Col1 item {i} alpha beta gamma delta", 36.0, y, 190.0, y + 11.0))
            blocks.append(_blk(f"Col2 item {i} epsilon zeta eta theta", 216.0, y, 375.0, y + 11.0))
            blocks.append(_blk(f"Col3 item {i} iota kappa lambda mu", 400.0, y, 565.0, y + 11.0))

        ordered = order_blocks(blocks, page_width=612.0, page_height=792.0)
        texts = [b.text for b in ordered]
        self.assertTrue(all(t.startswith("Col1") for t in texts[:6]))
        self.assertTrue(all(t.startswith("Col2") for t in texts[6:12]))
        self.assertTrue(all(t.startswith("Col3") for t in texts[12:18]))
        self.assertEqual(classify_layout(blocks, page_width=612.0, page_height=792.0), "columns-3")

    def test_asymmetric_left_sidebar_comes_after_main_body(self):
        blocks = []
        for i in range(6):
            y = 100.0 + i * 16.0
            blocks.append(_blk(f"Margin note {i} side ref", 36.0, y, 150.0, y + 10.0, fs=8.5))
            blocks.append(_blk(
                f"Main body paragraph line {i} discusses primary technical details across the wide column cleanly.",
                210.0, y, 565.0, y + 12.0, fs=10.5,
            ))
        ordered = order_blocks(blocks, page_width=612.0, page_height=792.0)
        texts = [b.text for b in ordered]
        self.assertTrue(all(t.startswith("Main body") for t in texts[:6]))
        self.assertTrue(all(t.startswith("Margin note") for t in texts[6:12]))
        self.assertEqual(classify_layout(blocks, page_width=612.0, page_height=792.0), "sidebar")

    def test_spanning_band_sandwich(self):
        blocks = [
            _blk("1. Overview Headline Spanning Full Page Width Across Margin", 48.0, 50.0, 560.0, 66.0, fs=14.0, bold=True),
        ]
        for i in range(4):
            y = 90.0 + i * 15.0
            blocks.append(_blk(f"Upper left {i} text words here", 48.0, y, 275.0, y + 10.0))
            blocks.append(_blk(f"Upper right {i} text words here", 320.0, y, 560.0, y + 10.0))
        blocks.append(_blk("Figure 1: Full-width architecture summary spanning both columns cleanly.", 48.0, 175.0, 560.0, 190.0))
        for i in range(4):
            y = 215.0 + i * 15.0
            blocks.append(_blk(f"Lower left {i} continuation words", 48.0, y, 275.0, y + 10.0))
            blocks.append(_blk(f"Lower right {i} continuation words", 320.0, y, 560.0, y + 10.0))

        ordered = order_blocks(blocks, page_width=612.0, page_height=792.0)
        texts = [b.text for b in ordered]
        self.assertTrue(texts[0].startswith("1. Overview"))
        self.assertTrue(all(t.startswith("Upper left") for t in texts[1:5]))
        self.assertTrue(all(t.startswith("Upper right") for t in texts[5:9]))
        self.assertTrue(texts[9].startswith("Figure 1:"))
        self.assertTrue(all(t.startswith("Lower left") for t in texts[10:14]))
        self.assertTrue(all(t.startswith("Lower right") for t in texts[14:18]))

    def test_justified_narrow_gap_and_row_major_form_do_not_split(self):
        # 7pt gap with body_fs=10 -> must NOT split
        narrow = []
        for i in range(6):
            y = 100.0 + i * 16.0
            narrow.append(_blk(f"Justified first half line {i} alpha beta gamma delta.", 50.0, y, 296.5, y + 10.0, fs=10.0))
            narrow.append(_blk(f"Justified second half line {i} epsilon zeta eta theta.", 303.5, y, 560.0, y + 10.0, fs=10.0, bold=False))
        ordered_n = order_blocks(narrow, page_width=612.0, page_height=792.0)
        self.assertTrue(ordered_n[0].text.startswith("Justified first"))
        self.assertTrue(ordered_n[1].text.startswith("Justified second"))
        self.assertEqual(classify_layout(narrow, page_width=612.0, page_height=792.0), "single")

        # Sparse short row-major form (<10 words per side, <6 rows) -> must stay row-major
        form = [
            _blk("Order:", 50.0, 100.0, 95.0, 112.0),
            _blk("9981", 340.0, 100.0, 390.0, 112.0),
            _blk("Total:", 50.0, 120.0, 95.0, 132.0),
            _blk("$50.00", 340.0, 120.0, 395.0, 132.0),
            _blk("Code:", 50.0, 140.0, 95.0, 152.0),
            _blk("A-7", 340.0, 140.0, 380.0, 152.0),
        ]
        ord_f = order_blocks(form, page_width=612.0, page_height=792.0)
        self.assertEqual([b.text for b in ord_f], ["Order:", "9981", "Total:", "$50.00", "Code:", "A-7"])

    def test_rotated_pdf_multicol_blocks(self):
        pdf = fitz.open()
        pg = pdf.new_page(width=792, height=612)
        for i in range(6):
            y = 80.0 + i * 16.0
            pg.insert_text((48, y), f"Left rotated row {i} alpha beta gamma delta.", fontsize=10)
            pg.insert_text((420, y), f"Right rotated row {i} one two three four.", fontsize=10)
        pg.set_rotation(90)
        doc = parse(pdf.tobytes(), "pdf")
        texts = [b.text for b in doc.pages[0].blocks if "rotated row" in b.text]
        self.assertEqual(len(texts), 12)
        self.assertTrue(all(t.startswith("Left rotated") for t in texts[:6]))
        self.assertTrue(all(t.startswith("Right rotated") for t in texts[6:]))


class TestDocumentIR(unittest.TestCase):
    def test_ir_and_markdown_golden_table_no_dup_and_grounded(self):
        with open("tests/fixtures/golden/invoice_table.pdf", "rb") as fh:
            raw = fh.read()
        doc = parse(raw, "pdf")
        ir = to_ir(doc)
        md = to_markdown(doc, citations=True)

        # Valid JSON round-trip
        dumped = json.dumps(ir)
        self.assertIsInstance(json.loads(dumped), dict)
        self.assertGreaterEqual(len(ir["tables"]), 1)

        # Every paragraph/heading node locates against doc.pages
        for node in ir["nodes"]:
            if node["kind"] in ("heading", "paragraph"):
                lines = [ln for ln in node["text"].splitlines() if ln.strip()]
                ok = bool(grounding.locate(node["text"], doc.pages)) or all(
                    grounding.locate(ln, doc.pages) for ln in lines
                )
                self.assertTrue(ok, f"Failed grounding for node: {node}")

        # No prose paragraph duplicates table row values when table has cell rects
        para_blob = "\n".join(n["text"] for n in ir["nodes"] if n["kind"] == "paragraph")
        for tbl in doc.tables:
            if tbl.cells:
                for row in tbl.rows:
                    joined = " ".join(c.strip() for c in row if c.strip())
                    if len(joined) > 8:
                        self.assertNotIn(joined, para_blob)

        self.assertIn("| ", md)
        self.assertIn("[p.", md)

    def test_unboxed_tables_filtered_or_grounded(self):
        blocks = (
            TextBlock(text="1. Overview", bbox=(40.0, 50.0, 200.0, 65.0), font_size=12.0, bold=True),
            TextBlock(text="Left column body sentence.", bbox=(40.0, 80.0, 260.0, 95.0), font_size=10.0),
            TextBlock(text="Right column body sentence.", bbox=(310.0, 80.0, 540.0, 95.0), font_size=10.0),
            TextBlock(text="Metric", bbox=(40.0, 140.0, 120.0, 152.0), font_size=9.5, bold=True),
            TextBlock(text="Q1", bbox=(200.0, 140.0, 240.0, 152.0), font_size=9.5, bold=True),
            TextBlock(text="Q2", bbox=(300.0, 140.0, 340.0, 152.0), font_size=9.5, bold=True),
            TextBlock(text="Revenue", bbox=(40.0, 160.0, 120.0, 172.0), font_size=9.5),
            TextBlock(text="125", bbox=(200.0, 160.0, 240.0, 172.0), font_size=9.5),
            TextBlock(text="140", bbox=(300.0, 160.0, 340.0, 172.0), font_size=9.5),
            TextBlock(text="Margin", bbox=(40.0, 180.0, 120.0, 192.0), font_size=9.5),
            TextBlock(text="42%", bbox=(200.0, 180.0, 240.0, 192.0), font_size=9.5),
            TextBlock(text="45%", bbox=(300.0, 180.0, 340.0, 192.0), font_size=9.5),
        )
        fake_prose_tbl = Table(
            page_number=1,
            headers=["1. Overview", "Some Very Long Narrative Sentence As Header Beyond Words Limit"],
            rows=[
                ["Left column body sentence is too prose heavy here for a real table cell.", "More long narrative words."],
                ["Another long sentence spanning across a prose two-column academic page.", "Continuation words here."],
            ],
            cells=[],
        )
        real_unboxed_tbl = Table(
            page_number=1,
            headers=["Metric", "Q1", "Q2"],
            rows=[["Revenue", "125", "140"], ["Margin", "42%", "45%"]],
            cells=[],
        )
        doc = Document(
            format="PDF",
            pages=[Page(number=1, text="\n".join(b.text for b in blocks), blocks=blocks)],
            tables=[fake_prose_tbl, real_unboxed_tbl],
            meta={"ingest": {"reading_order": "xycut"}},
        )
        ir = to_ir(doc)
        self.assertEqual(len(ir["tables"]), 1)
        self.assertEqual(ir["tables"][0]["headers"], ["Metric", "Q1", "Q2"])
        self.assertEqual(len(ir["tables"][0]["bbox"]), 4)
        for node in ir["nodes"]:
            self.assertEqual(len(node["bbox"]), 4)
        para_blob = "\n".join(n["text"] for n in ir["nodes"] if n["kind"] == "paragraph")
        self.assertIn("Left column body sentence.", para_blob)
        self.assertNotIn("Revenue", para_blob)
        self.assertNotIn("Margin", para_blob)

    def test_ir_txt_fallback(self):
        doc = Document(
            format="TXT",
            pages=[Page(number=1, text="1. Introduction\n\nFirst paragraph text here.\n\n2. Details\n\nSecond paragraph text here.")],
        )
        ir = to_ir(doc)
        md = to_markdown(doc, citations=False)
        self.assertEqual(ir["format"], "TXT")
        self.assertGreaterEqual(len(ir["nodes"]), 2)
        self.assertNotIn("[p.", md)
        self.assertTrue(block_in_rects((10.0, 10.0, 30.0, 30.0), [(0.0, 0.0, 40.0, 40.0)]))


if __name__ == "__main__":
    unittest.main()
