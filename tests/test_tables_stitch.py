"""Unit tests for Leg 10 cross-page stitching and hierarchical Table-to-JSON."""
from __future__ import annotations

import json
import unittest

import fitz

from qleric import parse, stitch_tables, table_to_json, tables_to_json
from qleric.ingest.types import Document, Page, Table, TextBlock


def _ruled_table_page(
    page,
    *,
    y0: float,
    col_widths: list[float],
    rows: list[list[str]],
    x0: float = 50.0,
    row_h: float = 20.0,
    bold_rows: set[int] | None = None,
    indents: dict[int, float] | None = None,
    superscripts: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> float:
    """Draw a ruled table on a PyMuPDF page and return its bottom y1."""
    bold_rows = bold_rows or set()
    indents = indents or {}
    superscripts = superscripts or {}
    sh = page.new_shape()
    xs = [x0]
    for w in col_widths:
        xs.append(xs[-1] + w)
    cur_y = y0
    for ri, row in enumerate(rows):
        for j in range(len(col_widths)):
            sh.draw_rect(fitz.Rect(xs[j], cur_y, xs[j + 1], cur_y + row_h))
        cur_y += row_h
    sh.finish(width=0.6)
    sh.commit()

    cur_y = y0
    for ri, row in enumerate(rows):
        font = "hebo" if ri in bold_rows else "helv"
        for j, txt in enumerate(row):
            if (ri, j) in superscripts:
                main_txt, sup_txt = superscripts[(ri, j)]
                tx = xs[j] + 4.0 + (indents.get(ri, 0.0) if j == 0 else 0.0)
                page.insert_text((tx, cur_y + 13.5), main_txt, fontsize=9.0, fontname=font)
                mw = fitz.get_text_length(main_txt, fontname=font, fontsize=9.0)
                page.insert_text((tx + mw + 1.5, cur_y + 9.0), sup_txt, fontsize=5.5, fontname="helv")
            elif txt:
                tx = xs[j] + 4.0 + (indents.get(ri, 0.0) if j == 0 else 0.0)
                page.insert_text((tx, cur_y + 13.5), txt, fontsize=9.0, fontname=font)
        cur_y += row_h
    return cur_y


class TestLeg10StitchAndHierarchy(unittest.TestCase):
    def test_stitch_repeated_headers_and_three_page_chain(self):
        pdf = fitz.open()
        cols = [220.0, 90.0, 90.0]
        p1 = pdf.new_page()
        p1.insert_text((50, 50), "Schedule A — Summary", fontsize=12, fontname="hebo")
        _ruled_table_page(p1, y0=70, col_widths=cols, rows=[
            ["Line Item", "2024", "2023"],
            ["Cash and equivalents", "$120", "$100"],
            ["Accounts receivable", "$80", "$75"],
        ])
        p2 = pdf.new_page()
        p2.insert_text((50, 48), "Schedule A — Summary (continued)", fontsize=10, fontname="hebo")
        _ruled_table_page(p2, y0=65, col_widths=cols, rows=[
            ["Line Item", "2024", "2023"],
            ["Inventory", "$45", "$40"],
            ["Prepaid expenses", "$15", "$12"],
        ])
        p3 = pdf.new_page()
        _ruled_table_page(p3, y0=65, col_widths=cols, rows=[
            ["Line Item", "2024", "2023"],
            ["Total current assets", "$260", "$227"],
        ])
        raw = pdf.tobytes()
        pdf.close()

        doc = parse(raw, "pdf")
        stitched = stitch_tables(doc)
        self.assertEqual(len(stitched), 1)
        st = stitched[0]
        self.assertEqual(st.pages, (1, 2, 3))
        self.assertEqual(st.page_start, 1)
        self.assertEqual(st.page_end, 3)
        self.assertEqual(len(st.rows), 5)
        self.assertFalse(any(r[0] == "Line Item" for r in st.rows))
        self.assertEqual(st.row_pages, [1, 1, 2, 2, 3])
        self.assertIn("continued", (st.continued_caption or "").lower())

    def test_stitch_headerless_and_midrow_wrap_merge(self):
        pdf = fitz.open()
        cols = [220.0, 90.0, 90.0]
        p1 = pdf.new_page()
        _ruled_table_page(p1, y0=650, col_widths=cols, rows=[
            ["Item", "FY24", "FY23"],
            ["Long-term debt obligations", "$400", "$350"],
            ["Property, plant and", "$150", "$140"],
        ])
        p2 = pdf.new_page()
        _ruled_table_page(p2, y0=60, col_widths=cols, rows=[
            ["equipment, net", "", ""],
            ["Intangible assets", "$90", "$95"],
        ])
        raw = pdf.tobytes()
        pdf.close()

        doc = parse(raw, "pdf")
        stitched = stitch_tables(doc)
        self.assertEqual(len(stitched), 1)
        self.assertEqual(len(stitched[0].rows), 3)
        self.assertEqual(stitched[0].rows[1][0], "Property, plant and equipment, net")
        self.assertEqual(stitched[0].rows[1][1], "$150")
        self.assertEqual(stitched[0].rows[2][0], "Intangible assets")

    def test_false_stitch_barriers(self):
        cols = [220.0, 90.0, 90.0]

        # 1. SectionNode heading barrier between page 1 bottom and page 2 top
        pdf1 = fitz.open()
        p1 = pdf1.new_page()
        y1 = _ruled_table_page(p1, y0=120, col_widths=cols, rows=[["Item", "2024", "2023"], ["Cash", "$10", "$8"]])
        p1.insert_text((50, y1 + 40), "2. Segment Liabilities", fontsize=12, fontname="hebo")
        p2 = pdf1.new_page()
        _ruled_table_page(p2, y0=80, col_widths=cols, rows=[["Item", "2024", "2023"], ["Debt", "$20", "$15"]])
        d1 = parse(pdf1.tobytes(), "pdf")
        pdf1.close()
        self.assertEqual(len(stitch_tables(d1)), 2)

        # 2. >= 2 intervening prose sentences barrier
        pdf2 = fitz.open()
        p1 = pdf2.new_page()
        y1 = _ruled_table_page(p1, y0=120, col_widths=cols, rows=[["Item", "2024", "2023"], ["Cash", "$10", "$8"]])
        p1.insert_text((50, y1 + 35), "The balance sheet summary above reflects continuing operations across all domestic business segments.", fontsize=10)
        p1.insert_text((50, y1 + 52), "The separate table on the following page details unrelated maturity schedules for senior notes.", fontsize=10)
        p2 = pdf2.new_page()
        _ruled_table_page(p2, y0=80, col_widths=cols, rows=[["Item", "2024", "2023"], ["Notes due 2028", "$200", "$200"]])
        d2 = parse(pdf2.tobytes(), "pdf")
        pdf2.close()
        self.assertEqual(len(stitch_tables(d2)), 2)

        # 3. Divergent column geometry / column count
        pdf3 = fitz.open()
        p1 = pdf3.new_page()
        _ruled_table_page(p1, y0=120, col_widths=cols, rows=[["Item", "2024", "2023"], ["Cash", "$10", "$8"]])
        p2 = pdf3.new_page()
        _ruled_table_page(p2, y0=80, col_widths=[100.0, 100.0, 100.0, 100.0], rows=[["A", "B", "C", "D"], ["x", "1", "2", "3"]])
        d3 = parse(pdf3.tobytes(), "pdf")
        pdf3.close()
        self.assertEqual(len(stitch_tables(d3)), 2)

        # 4. Distinct new header without (continued) caption
        pdf4 = fitz.open()
        p1 = pdf4.new_page()
        _ruled_table_page(p1, y0=120, col_widths=cols, rows=[["Asset", "FY24", "FY23"], ["Cash", "$10", "$8"]])
        p2 = pdf4.new_page()
        _ruled_table_page(p2, y0=80, col_widths=cols, rows=[["Region", "Headcount", "Growth"], ["EMEA", "120", "8%"]])
        d4 = parse(pdf4.tobytes(), "pdf")
        pdf4.close()
        self.assertEqual(len(stitch_tables(d4)), 2)

    def test_hierarchy_indents_wrapped_labels_subtotals_compound_units_and_footnotes(self):
        pdf = fitz.open()
        p1 = pdf.new_page(height=900)
        p1.insert_text((50, 48), "Consolidated Operating Schedule ($ in millions)", fontsize=10, fontname="hebo")
        rows = [
            ["Account", "Q1 2024", "Q2 2024"],
            ["Operating Expenses", "", ""],
            ["Research & Development", "$120", "$130"],
            ["Core Systems", "$80", "$85"],
            ["Cloud infrastructure and", "$40", "$45"],
            ["platform engineering", "", ""],
            ["Total Operating Expenses", "$120", "$130"],
            ["Other Adjustments", "(1,250)", "(42.0)"],
            ["Interest Rate Variance", "(3.5%)", "$(500)"],
            ["Standalone Check", "(12)", "$99"],
            ["Panel B: Capital Summary", "", ""],
            ["Debt Facility", "$500", "$480"],
        ]
        indents = {
            1: 0.0,   # Operating Expenses
            2: 12.0,  # R&D
            3: 24.0,  # Core Systems
            4: 24.0,  # Cloud infrastructure and
            5: 24.0,  # platform engineering (wrapped 2nd line)
            6: 0.0,   # Total Operating Expenses
            7: 0.0,
            8: 0.0,
            9: 0.0,
            10: 0.0,  # Panel B
            11: 12.0, # Debt Facility
        }
        superscripts = {
            (2, 0): ("Research & Development", "1"),
            (11, 1): ("$500", "(a)"),
        }
        # Note: make rows[3] + rows[4] children of R&D and rows[2] parent, or adjust R&D vs children
        y_end = _ruled_table_page(
            p1,
            y0=60,
            col_widths=[250.0, 95.0, 95.0],
            rows=rows,
            bold_rows={0, 1, 6, 10},
            indents=indents,
            superscripts=superscripts,
        )
        p1.insert_text((50, y_end + 18), "(1) Excludes stock-based compensation awards.", fontsize=8.0)
        p1.insert_text((50, y_end + 32), "(a) Revolving credit line matures in 2029.", fontsize=8.0)
        # Orphan footnote NOT present in table cells shouldn't falsely attach
        raw = pdf.tobytes()
        pdf.close()

        doc = parse(raw, "pdf")
        out = tables_to_json(doc)
        self.assertEqual(len(out), 1)
        tj = out[0]

        # JSON round-trip cleanly supported
        rt = json.loads(json.dumps(tj))
        self.assertEqual(rt["scale_unit"]["currency"], "$")
        self.assertEqual(rt["scale_unit"]["unit"], "millions")
        self.assertEqual(rt["scale_unit"]["multiplier"], 1_000_000)

        # Compound Panel A / Panel B splitting
        self.assertEqual(len(rt["subtables"]), 2)
        self.assertEqual(rt["subtables"][1]["title"], "Panel B: Capital Summary")

        by_lbl = {r["label"]: r for r in rt["rows"]}
        # Wrapped 2nd line merged onto "Cloud infrastructure and platform engineering"
        self.assertIn("Cloud infrastructure and platform engineering", by_lbl)
        self.assertNotIn("platform engineering", by_lbl)
        self.assertEqual(
            by_lbl["Cloud infrastructure and platform engineering"]["row_path"],
            ["Operating Expenses", "Research & Development", "Cloud infrastructure and platform engineering"],
        )
        # Subtotal closer popped "Operating Expenses"
        self.assertEqual(by_lbl["Total Operating Expenses"]["row_path"], ["Total Operating Expenses"])
        self.assertEqual(by_lbl["Other Adjustments"]["row_path"], ["Other Adjustments"])
        self.assertEqual(by_lbl["Debt Facility"]["row_path"], ["Debt Facility"])

        # Footnote links + accounting-negative guards
        self.assertEqual(by_lbl["Research & Development"]["footnotes"], ["1"])
        self.assertEqual(by_lbl["Debt Facility"]["footnotes"], ["a"])
        self.assertEqual(by_lbl["Other Adjustments"]["footnotes"], [])
        self.assertEqual(by_lbl["Interest Rate Variance"]["footnotes"], [])
        self.assertEqual(by_lbl["Standalone Check"]["footnotes"], [])
        self.assertEqual(set(rt["footnotes"].keys()), {"1", "a"})

    def test_unit_caption_negative_control_and_multi_level_header_paths(self):
        doc = Document(
            format="PDF",
            pages=[
                Page(
                    number=1,
                    text="The company invested $5 million in equipment last quarter.",
                    blocks=(
                        TextBlock(text="The company invested $5 million in equipment last quarter.", bbox=(50.0, 50.0, 420.0, 62.0), font_size=10.0),
                    ),
                )
            ],
            tables=[
                Table(
                    page_number=1,
                    headers=["Metric", "FY 2024", "FY 2024"],
                    rows=[["", "Q1", "Q2"], ["Cash", "10", "12"]],
                    cells=[
                        [[50, 90, 200, 110], [200, 90, 300, 110], [300, 90, 400, 110]],
                        [[50, 110, 200, 130], [200, 110, 300, 130], [300, 110, 400, 130]],
                    ],
                    header_cells=[[50, 70, 200, 90], [200, 70, 300, 90], [300, 70, 400, 90]],
                )
            ],
        )
        res = table_to_json(doc.tables[0], doc=doc)
        self.assertIsNone(res["scale_unit"])
        self.assertEqual(res["column_paths"], [["Metric"], ["FY 2024", "Q1"], ["FY 2024", "Q2"]])


if __name__ == "__main__":
    unittest.main()
