"""Fix 2 hermetic tests ($0): upstream hierarchy.py parser bugs.

1. Compound check B must not eat undrawn facility rows (label + year +
   dash cells) as internal header bands, corrupting downstream keys.
2. Non-<th> multi-row header bands (date/unit <td> rows) must promote
   into columns instead of leaking into body rows.
3. Footnote blocks glued onto (or merged into) the last data row label
   must be harvested into table footnotes, leaving the label clean.
"""
from __future__ import annotations

from qleric.ingest.types import Table
from qleric.tables.hierarchy import table_to_json


def _labels(out):
    return [r["label"] for r in out["rows"]]


def test_compound_b_does_not_eat_undrawn_revolver_row():
    out = table_to_json(Table(page_number=1,
        headers=["Facility", "Maturity", "Outstanding", "Rate", "Fees"],
        rows=[
            ["Term Loan B", "2030", "$1,000", "5.0%", ""],
            ["Senior Notes", "2028", "$500", "6.0%", ""],
            ["CVA Revolving Credit Facility", "2029", "", "—", "—"],
            ["Total debt", "", "$1,500", "", ""],
        ]))
    assert "CVA Revolving Credit Facility" in _labels(out)
    assert len(out["subtables"]) == 1
    total = [r for r in out["rows"] if r["label"] == "Total debt"][0]
    assert total["values"]["Outstanding"] == "$1,500"


def test_compound_b_dash_only_and_empty_undrawn_variants():
    out = table_to_json(Table(page_number=1,
        headers=["Facility", "Amount"],
        rows=[
            ["Term Loan", "$800"],
            ["Notes", "$200"],
            ["Credit Facility", "—"],
            ["Multi-currency revolver due June 2030", "—"],
            ["Total", "$1,000"],
        ]))
    labels = _labels(out)
    assert "Credit Facility" in labels
    assert "Multi-currency revolver due June 2030" in labels
    assert len(out["subtables"]) == 1

    out2 = table_to_json(Table(page_number=1,
        headers=["Facility", "Maturity", "Outstanding"],
        rows=[
            ["Term Loan", "2030", "$800"],
            ["Notes", "2028", "$200"],
            ["Revolving Credit Facility", "2029", ""],
            ["Total", "", "$1,000"],
        ]))
    assert "Revolving Credit Facility" in _labels(out2)
    total2 = [r for r in out2["rows"] if r["label"] == "Total"][0]
    assert total2["values"]["Outstanding"] == "$1,000"


def test_compound_b_genuine_header_band_still_splits():
    out = table_to_json(Table(page_number=1,
        headers=["Item", "Amount", "Rate"],
        rows=[
            ["Cash", "$10", "1%"],
            ["Debt", "$20", "2%"],
            ["", "Principal", "Coupon"],
            ["Notes", "$30", "3%"],
            ["Bonds", "$40", "4%"],
        ]))
    assert len(out["subtables"]) == 2
    notes = [r for r in out["rows"] if r["label"] == "Notes"][0]
    assert notes["values"]["Principal"] == "$30"


def test_td_header_band_promotes_date_and_unit_rows():
    out = table_to_json(Table(page_number=1,
        headers=["Summary of Long-Term Debt", "Amount", "", ""],
        rows=[
            ["Maturity Dates", "", "", ""],
            ["", "December 31, 2025", "December 31, 2024", ""],
            ["(in millions)", "", "", ""],
            ["Term Loan B", "$1,000", "$1,200", ""],
            ["Senior Notes", "$500", "$500", ""],
        ]))
    assert any("December 31, 2025" in c for c in out["columns"]), out["columns"]
    assert out["rows"][0]["label"] == "Term Loan B"
    assert "(in millions)" not in _labels(out)
    assert out["scale_unit"]["multiplier"] == 1_000_000


def test_td_header_band_ragged_rows_promote():
    out = table_to_json(Table(page_number=1,
        headers=["Summary of Long-Term Debt", "", ""],
        rows=[
            ["Maturity Dates"],
            ["", "December 31, 2025", "December 31, 2024"],
            ["Term Loan B", "$1,000", "$1,200"],
        ]))
    assert any("December 31, 2025" in c for c in out["columns"])
    assert _labels(out) == ["Term Loan B"]


def test_section_divider_not_promoted_under_real_headers():
    out = table_to_json(Table(page_number=1,
        headers=["Item", "2025", "2024"],
        rows=[
            ["Current assets", "", ""],
            ["Cash", "$10", "$8"],
            ["Receivables", "$5", "$4"],
        ]))
    assert out["columns"] == ["Item", "2025", "2024"]
    assert out["rows"][0]["kind"] == "section"
    assert out["rows"][0]["label"] == "Current assets"


def test_glued_footnote_tail_split_from_data_label():
    out = table_to_json(Table(page_number=1,
        headers=["Item", "Amount"],
        rows=[
            ["Term Loan B", "$1,000"],
            ["Long-term debt, net (a) Carrying amounts exclude unamortized "
             "discounts. (b) Maturities extend beyond five years. "
             "(c) See Note 10 for terms.", "$1,450"],
        ]))
    row = [r for r in out["rows"] if r["values"].get("Amount") == "$1,450"][0]
    assert row["label"] == "Long-term debt, net"
    assert row["footnotes"] == ["a"]
    assert out["footnotes"]["a"]["text"].startswith("Carrying amounts")


def test_separate_footnote_row_harvested_and_dropped():
    out = table_to_json(Table(page_number=1,
        headers=["Item", "Amount"],
        rows=[
            ["Term Loan B (a)", "$1,000"],
            ["Long-term debt, net", "$1,450"],
            ["(a) The aggregate maturities of long-term debt are as follows "
             "for each of the next five years.", "", ""],
        ]))
    assert _labels(out) == ["Term Loan B", "Long-term debt, net"]
    assert out["rows"][0]["footnotes"] == ["a"]
    assert "aggregate maturities" in out["footnotes"]["a"]["text"]


def test_td_header_band_slices_row_pages_on_stitched_table():
    from qleric.tables.stitch import StitchedTable

    st = StitchedTable(
        page_start=1,
        page_end=2,
        pages=(1, 2),
        headers=["Summary of Debt", "", ""],
        header_rows=[["Summary of Debt", "", ""]],
        rows=[
            ["Maturity Dates", "December 31, 2025", "December 31, 2024"],
            ["(in millions)", "", ""],
            ["Term Loan B", "$1,000", "$900"],
            ["Senior Notes", "$500", "$500"],
        ],
        cells=[],
        header_cells=[],
        row_pages=[1, 1, 1, 2],
        source_indices=(0, 1),
        bboxes_by_page={},
    )
    out = table_to_json(st)
    by_lbl = {r["label"]: r["page_number"] for r in out["rows"]}
    assert by_lbl == {"Term Loan B": 1, "Senior Notes": 2}
