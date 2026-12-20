"""Debt-schedule content classifier + extraction (deterministic $0).

Fixtures are tables_to_json-shaped dicts (rows: kind/label/row_path/
values{leaf-col: raw string}, columns incl. the label column,
column_paths, scale_unit). Claims, when passed, are to_dict-shaped.

Run: python3 -m pytest tests/test_debt_schedule_classifier.py -q
"""
from __future__ import annotations

from qleric.debt_schedule import (
    classify_debt_row_kind,
    entity_group_for,
    extract_capital_structure,
    secured_hint_for,
)
from qleric.identity import (
    STATEMENT_TYPES,
    classify_evidence,
    classify_table,
    pair_blocked_by_identity,
)

P24 = "Principal amount December 31, 2024"
P23 = "Principal amount December 31, 2023"
DATE24 = "December 31, 2024"


def _tbl(columns, rows, *, scale_unit=None, continued_caption="", subtables=None):
    """rows: (label, [values for columns[1:]], kind, row_path|None)."""
    out = []
    for label, vals, kind, path in rows:
        values = {columns[0]: label}
        values.update(dict(zip(columns[1:], vals)))
        out.append({
            "kind": kind, "label": label,
            "row_path": list(path) if path else [label],
            "values": values, "cell_meta": {}, "indent_level": 0,
            "subtable_index": 0, "page_number": 1,
        })
    return {
        "columns": list(columns),
        "column_paths": [[c] for c in columns],
        "rows": out,
        "scale_unit": scale_unit or {"currency": None, "unit": "millions",
                                     "multiplier": 1000000, "raw": "(in millions)"},
        "continued_caption": continued_caption,
        "preceding_context": "",
        "subtables": subtables or [{"index": 0, "title": None}],
    }


def _two_tranche_tbl(**kw):
    return _tbl(["Line item", P24, P23], [
        ("Term Loan B due 2030", ["1,000", "900"], "data", None),
        ("7.625% Senior Notes due 2030", ["500", "500"], "data", None),
        ("Total debt", ["1,500", "1,400"], "total", None),
    ], **kw)


# --- classifier: STATEMENT_TYPES / fallbacks -------------------------------

def test_statement_type_registered_and_program_skip():
    assert "debt_schedule" in STATEMENT_TYPES
    assert "debt_maturity" in STATEMENT_TYPES  # distinctness preserved
    from qleric.program_ir import _CANON_SKIP_TYPES

    assert "debt_schedule" in _CANON_SKIP_TYPES


def test_waterfall_stays_debt_maturity():
    tbl = _tbl(["Line item", "2026", "2027", "Thereafter"], [
        ("2026", ["100", "", ""], "data", None),
        ("2027", ["", "120", ""], "data", None),
        ("Thereafter", ["", "", "900"], "data", None),
        ("Total principal payments", ["1,120", "1,120", "1,120"], "total", None),
    ])
    assert classify_table(tbl, heading="Long-term debt") == "debt_maturity"
    assert classify_evidence(heading="Maturities of Long-Term Debt") == "debt_maturity"


def test_maturity_heading_guards_even_with_tranche_rows():
    # Heading maturity rule wins over content — documented guard.
    assert classify_table(_two_tranche_tbl(),
                          heading="Maturities of Long-Term Debt") == "debt_maturity"


def test_two_tranches_plus_principal_is_debt_schedule():
    tbl = _two_tranche_tbl()
    assert classify_table(tbl, heading="Long-term debt") == "debt_schedule"
    assert classify_evidence(
        heading="Long-term debt", columns=[P24, P23],
        row_labels=["Term Loan B due 2030", "7.625% Senior Notes due 2030"]
    ) == "debt_schedule"
    out = extract_capital_structure([tbl], headings=["Long-term debt"])
    assert out["source"] == "debt_schedule"
    assert len(out["tranches"]) == 4  # 2 tranches x 2 periods
    assert out["periods"] == ["2024", "2023"]
    assert {r["due_year"] for r in out["tranches"]} == {2030}
    assert out["tranches"][0]["amount"] == 1_000_000_000  # raw x millions scale


def test_one_tranche_is_not_debt_schedule():
    tbl = _tbl(["Line item", P24], [
        ("Term Loan B due 2030", ["1,000"], "data", None),
        ("Total debt", ["1,000"], "total", None),
    ])
    assert classify_table(tbl, heading="Long-term debt") != "debt_schedule"
    assert extract_capital_structure([tbl])["source"] == "no_table_detected"


def test_heading_alone_never_suffices():
    tbl = _tbl(["Line item", P24], [
        ("Widgets", ["10"], "data", None),
        ("Gadgets", ["20"], "data", None),
    ])
    assert classify_table(tbl, heading="Long-term debt") != "debt_schedule"
    assert extract_capital_structure([tbl], headings=["Long-term debt"])["rows"] == []


def test_hybrid_tranche_rows_by_year_columns_is_maturity():
    # Choice pinned: rows=tranches, columns=2026|2027|2028|Thereafter is a
    # maturity-by-tranche waterfall (amounts maturing per bucket year), so
    # it stays debt_maturity, never debt_schedule and never generic other.
    tbl = _tbl(["Line item", "2026", "2027", "2028", "Thereafter"], [
        ("Term Loan B due 2030", ["100", "100", "100", "700"], "data", None),
        ("Senior Notes due 2031", ["50", "50", "50", "350"], "data", None),
    ])
    assert classify_table(tbl, heading="Long-term debt") == "debt_maturity"
    assert extract_capital_structure([tbl])["source"] == "no_table_detected"


def test_meta_and_adjustment_do_not_count_toward_threshold():
    tbl = _tbl(["Line item", P24], [
        ("Convertible Senior Notes due 2030", ["800"], "data", None),
        ("Conversion price per share", ["42.50"], "data", None),
        ("Less: unamortized discount", ["(30)"], "data", None),
        ("Total debt", ["770"], "total", None),
    ])
    assert classify_table(tbl, heading="Long-term debt") != "debt_schedule"
    assert extract_capital_structure([tbl])["source"] == "no_table_detected"


def test_pair_blocked_cross_schedule_maturity():
    sched = {"statement_type": "debt_schedule", "row_key": "term loan b",
             "col_header": DATE24, "filed_as_of": "2025-02-01"}
    mat = {"statement_type": "debt_maturity", "row_key": "term loan b",
           "col_header": DATE24, "filed_as_of": "2025-02-01"}
    assert pair_blocked_by_identity(sched, mat, "2024")
    assert pair_blocked_by_identity(mat, sched, "2024")
    assert not pair_blocked_by_identity(sched, dict(sched), "2024")


# --- row kinds / secured / entity ------------------------------------------

def test_row_kind_precedence_and_separation():
    assert classify_debt_row_kind("Conversion rate") == "meta"
    assert classify_debt_row_kind("Effective interest rate") == "meta"
    assert classify_debt_row_kind("Finance lease obligations") == "finance_lease"
    assert classify_debt_row_kind("Capital lease liabilities") == "finance_lease"
    assert classify_debt_row_kind("Less: unamortized discount") == "adjustment"
    assert classify_debt_row_kind("Less: current portion of long-term debt") == "adjustment"
    assert classify_debt_row_kind("Unamortized debt issuance costs") == "adjustment"
    assert classify_debt_row_kind("Term Loan B due 2030") == "tranche"
    assert classify_debt_row_kind("Total debt") is None
    assert classify_debt_row_kind("Subtotal senior notes") is None


def test_adjustment_signed_as_printed_not_flipped():
    tbl = _tbl(["Line item", P24], [
        ("Term Loan B due 2030", ["1,000"], "data", None),
        ("Revolving credit facility due 2028", ["200"], "data", None),
        ("Less: unamortized discount", ["(30)"], "data", None),
        ("Less: current portion of long-term debt", ["(100)"], "data", None),
        ("Total debt, net carrying amount", ["1,070"], "total", None),
    ])
    out = extract_capital_structure([tbl])
    by_label = {r["label"]: r for r in out["rows"]}
    assert by_label["Less: unamortized discount"]["kind"] == "adjustment"
    assert by_label["Less: unamortized discount"]["amount"] == -30_000_000
    assert by_label["Less: current portion of long-term debt"]["amount"] == -100_000_000
    # Printed total excluded from rows, captured with is_carrying.
    assert "Total debt, net carrying amount" not in by_label
    assert out["printed_totals"][0]["is_carrying"] is True
    assert out["printed_totals"][0]["amount"] == 1_070_000_000


def test_meta_and_lease_rows_in_extraction():
    tbl = _tbl(["Line item", P24], [
        ("Convertible Senior Notes due 2030", ["800"], "data", None),
        ("Senior Notes due 2029", ["400"], "data", None),
        ("Conversion rate", ["12.5"], "data", None),
        ("Finance lease obligations", ["60"], "data", None),
        ("Total debt", ["1,260"], "total", None),
    ])
    out = extract_capital_structure([tbl])
    kinds = {r["label"]: r["kind"] for r in out["rows"]}
    assert kinds["Conversion rate"] == "meta"
    assert kinds["Finance lease obligations"] == "finance_lease"
    assert len(out["tranches"]) == 2
    assert out["printed_totals"][0]["is_carrying"] is False  # gross total


def test_secured_hints():
    # Bare Term Loan B: never infer secured.
    assert secured_hint_for("Term Loan B") == "unspecified"
    assert secured_hint_for("Term Loan B", ["Term Loan B"]) == "unspecified"
    # Ancestor section literal cue.
    assert secured_hint_for("Term Loan B", ["Secured Debt:", "Term Loan B"]) == "explicit_secured"
    assert secured_hint_for("Term Loan B", ["First Lien Obligations", "Term Loan B"]) == "explicit_secured"
    # Row literal wins over ancestor on conflict.
    assert secured_hint_for("Senior Unsecured Notes due 2030",
                            ["Secured Debt:", "Senior Unsecured Notes due 2030"]) == "explicit_unsecured"
    assert secured_hint_for("Unsecured revolving credit facility",
                            ["Secured Debt"]) == "explicit_unsecured"
    assert secured_hint_for("8.000% unsecured notes") == "explicit_unsecured"


def test_entity_group_preserved():
    path = ["Nexstar Broadcasting", "Mission Broadcasting", "Term Loan B due 2030"]
    assert entity_group_for(path, "Term Loan B due 2030") == "Nexstar Broadcasting > Mission Broadcasting"
    tbl = _tbl(["Line item", P24], [
        ("Term Loan B due 2030", ["300"], "data", path),
        ("Revolving credit facility due 2028", ["100"], "data",
         ["Nexstar Broadcasting", "Mission Broadcasting", "Revolving credit facility due 2028"]),
        ("Subtotal — Mission Broadcasting debt", ["400"], "data",
         ["Nexstar Broadcasting", "Mission Broadcasting", "Subtotal — Mission Broadcasting debt"]),
    ])
    out = extract_capital_structure([tbl])
    assert out["rows"][0]["entity_group"] == "Nexstar Broadcasting > Mission Broadcasting"
    assert out["printed_totals"][0]["entity_group"] == "Nexstar Broadcasting > Mission Broadcasting"


# --- FX honesty --------------------------------------------------------------

def test_eur_row_carrying_none_without_usd_column():
    tbl = _tbl(["Line item", "Principal amount (EUR) December 31, 2024"], [
        ("Term Loan B due 2030", ["1,000"], "data", None),
        ("Senior Notes due 2030", ["500"], "data", None),
        ("Total debt", ["1,500"], "total", None),
    ], scale_unit={"currency": "EUR", "unit": "millions", "multiplier": 1000000,
                   "raw": "(in millions of euros)"})
    out = extract_capital_structure([tbl])
    assert out["tranches"], out
    assert all(r["currency"] == "EUR" for r in out["tranches"])
    assert all(r["carrying_usd"] is None for r in out["tranches"])


def test_eur_row_carrying_from_printed_usd_column():
    tbl = _tbl(["Line item", "Principal amount (EUR) December 31, 2024",
                "USD December 31, 2024"], [
        ("Term Loan B due 2030", ["1,000", "1,080"], "data", None),
        ("Senior Notes due 2030", ["500", "540"], "data", None),
        ("Total debt", ["1,500", "1,620"], "total", None),
    ], scale_unit={"currency": "EUR", "unit": "millions", "multiplier": 1000000,
                   "raw": "(in millions of euros)"})
    out = extract_capital_structure([tbl])
    tl = out["tranches"][0]
    assert tl["currency"] == "EUR"
    assert tl["amount"] == 1_000_000_000
    assert tl["carrying_usd"] == 1_080_000_000  # printed USD column, no FX math
    assert out["printed_totals"][0]["carrying_usd"] == 1_620_000_000


def test_usd_dollar_header_sets_carrying():
    tbl = _tbl(["Line item", "$ December 31, 2024"], [
        ("Term Loan B due 2030", ["1,000"], "data", None),
        ("Senior Notes due 2030", ["500"], "data", None),
    ], scale_unit={"currency": "$", "unit": "millions", "multiplier": 1000000,
                   "raw": "(in millions)"})
    out = extract_capital_structure([tbl])
    assert out["tranches"][0]["currency"] == "USD"
    assert out["tranches"][0]["carrying_usd"] == out["tranches"][0]["amount"]


# --- claims join / dedup / honesty -------------------------------------------

def test_claims_join_scaled_value_wins_over_raw_fallback():
    tbl = _two_tranche_tbl()
    # Consistent claim (numeric matches printed cell, scale matches table):
    # its scaled_value + iXBRL currency win over the raw fallback.
    claims = [{
        "row_label": "Term Loan B due 2030", "row_key": "term loan b due 2030",
        "col_header": P24, "period_key": "2024", "scaled_value": 1_000_000_000.0,
        "numeric_value": 1000.0, "scale_multiplier": 1_000_000.0,
        "currency": "EUR", "statement_type": "debt_schedule",
    }]
    out = extract_capital_structure([tbl], claims, types=["debt_schedule"])
    tl24 = [r for r in out["tranches"] if r["label"].startswith("Term Loan") and r["period"] == "2024"][0]
    assert tl24["amount"] == 1_000_000_000.0
    assert tl24["currency"] == "EUR"
    # Inconsistent claim (numeric 123 vs printed 1,000): rejected, raw path.
    bad = [dict(claims[0], numeric_value=123.0, scaled_value=123456789.0,
                scale_multiplier=1.0)]
    out2 = extract_capital_structure([tbl], bad, types=["debt_schedule"])
    tl24b = [r for r in out2["tranches"] if r["label"].startswith("Term Loan") and r["period"] == "2024"][0]
    assert tl24b["amount"] == 1_000_000_000.0
    # Currency still EUR: table-native currency is derived from claims at
    # table level even when the cell claim itself was rejected.
    assert tl24b["currency"] == "EUR"


def test_prose_only_never_fabricates():
    # The function only ever sees tables: empty/absent/non-qualifying inputs
    # yield the honest empty payload rather than prose-derived rows.
    assert extract_capital_structure([]) == {
        "source": "no_table_detected", "rows": [], "tranches": [],
        "printed_totals": [], "periods": []}
    assert extract_capital_structure(None)["source"] == "no_table_detected"  # type: ignore[arg-type]
    widgets = _tbl(["Line item", DATE24], [("Widgets", ["3"], "data", None)])
    assert extract_capital_structure([widgets])["source"] == "no_table_detected"


def _dedup_tbl(tl, sn):
    return _tbl(["Line item", P24], [
        ("Term Loan B due 2030", [str(tl)], "data", None),
        ("Senior Notes due 2030", [str(sn)], "data", None),
        ("Total debt", ["1,500"], "total", None),
    ])


def test_real_tables_to_json_fallback_shape():
    # End-to-end on the actual hierarchy output shape (values keyed by
    # leaf column, raw strings, scale_unit multiplier) with no claims.
    from pathlib import Path
    import tempfile

    from qleric import parse
    from qleric.tables.hierarchy import tables_to_json
    from tests.test_state_surface import _html

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "debt.html"
        p.write_bytes(_html(
            "Long-term debt", ("December 31, 2024", "December 31, 2023"), [
                ("Term Loan B due 2030", "1,000", "900"),
                ("7.625% Senior Notes due 2030", "500", "500"),
                ("Total debt", "1,500", "1,400")]))
        tbls = tables_to_json(parse(p.read_bytes(), "html"))
    assert classify_table(tbls[0], heading="Long-term debt") == "debt_schedule"
    out = extract_capital_structure(tbls, headings=["Long-term debt"])
    assert out["source"] == "debt_schedule"
    assert len(out["tranches"]) == 4
    assert out["printed_totals"][0]["amount"] == 1_500_000_000


def test_dedup_prefers_notes_over_mda_same_total():
    mda = _dedup_tbl(1000, 500)
    notes = _dedup_tbl(900, 600)  # same printed total 1,500, same period
    out = extract_capital_structure(
        [mda, notes],
        headings=["Management's Discussion and Analysis — Liquidity and Capital Resources",
                  "Notes to Consolidated Financial Statements"])
    assert out["source"] == "debt_schedule"
    amounts = sorted(r["amount"] for r in out["tranches"])
    assert amounts == [600_000_000, 900_000_000]  # Notes version kept, MD&A dropped
    assert len(out["printed_totals"]) == 1


def test_equity_convertible_hedge_rows_never_debt_schedule():
    # AXON regression: equity statement rows mentioning convertible note
    # hedges + "Amount" columns must not classify as a debt schedule.
    cols = ["label", "Common Stock / Amount", "Additional Paid-in Capital",
            "Treasury Stock / Amount", "Retained Earnings",
            "Total Stockholders' Equity"]
    tbl = _tbl(cols, [
        ("Balance, December 31, 2023", ["1", "100", "(5)", "50", "146"], "data", None),
        ("Tax benefit related to convertible note hedge", ["—", "48,858", "—", "—", "48,858"], "data", None),
        ("Purchase of convertible note hedge", ["—", "(194,994)", "—", "—", "(194,994)"], "data", None),
        ("Issuance of common stock", ["—", "94,705", "—", "—", "94,705"], "data", None),
    ])
    assert classify_table(tbl, heading="Consolidated Statements of Stockholders' Equity") == "equity_rollforward"
    assert classify_table(tbl) == "equity_rollforward"  # column fingerprint alone
    assert classify_debt_row_kind("Tax benefit related to convertible note hedge") is None
    assert classify_debt_row_kind("Purchase of convertible note hedge") is None
    out = extract_capital_structure([tbl], types=["equity_rollforward"])
    assert out["source"] == "no_table_detected"


def test_duplicate_columns_carrying_beats_fair_value():
    # MCHP regression: "Carrying Amount" copy (1) holds "$", copy (2) the
    # numbers; Fair Value copies sit alongside. Native slot = carrying (2).
    cols = ["label", "2024 / Carrying / Amount", "2024 / Carrying / Amount (2)",
            "2024 / Fair / Value", "2024 / Fair / Value (2)"]
    tbl = _tbl(cols, [
        ("Commercial Paper", ["$", "1,355.1", "$", "1,359.0"], "data", None),
        ("2025 Term Loan Facility", ["$", "750.0", "$", "751.0"], "data", None),
        ("4.250% 2025 Notes", ["1,195.0", "1,195.0", "1,181.8", "1,181.8"], "data", None),
        ("Total", ["$", "3,300.1", "$", "3,291.8"], "total", None),
    ])
    out = extract_capital_structure([tbl])
    by_label = {r["label"]: r for r in out["tranches"]}
    assert by_label["Commercial Paper"]["amount"] == 1_355_100_000  # not fair value
    assert by_label["2025 Term Loan Facility"]["amount"] == 750_000_000
    assert out["printed_totals"][0]["amount"] == 3_300_100_000


def test_fair_value_hierarchy_in_columns_is_not_debt_schedule():
    # ASC 820 shape (PHM): "Fair Value Hierarchy" heads columns while
    # Level 1/2/3 sit in columns or row labels; instrument-shaped rows
    # with amounts must not double-count as a second debt schedule.
    tbl_a = _tbl(["Line item", P24, "Fair Value Hierarchy Level 1",
                  "Fair Value Hierarchy Level 2"], [
        ("Term Loan B due 2030", ["1,000", "", ""], "data", None),
        ("7.625% Senior Notes due 2030", ["500", "", ""], "data", None),
        ("Total debt", ["1,500", "", ""], "total", None),
    ])
    assert classify_table(tbl_a) == "other"
    assert extract_capital_structure([tbl_a])["source"] == "no_table_detected"

    tbl_b = _tbl(["Line item", P24, "Fair Value Hierarchy"], [
        ("Term Loan B due 2030", ["1,000", "Level 1"], "data", None),
        ("7.625% Senior Notes due 2030", ["500", "Level 2"], "data", None),
        ("Level 1", ["1,000", ""], "data", None),
        ("Level 2", ["500", ""], "data", None),
        ("Total debt", ["1,500", ""], "total", None),
    ])
    assert classify_table(tbl_b) == "other"
    assert extract_capital_structure([tbl_b])["source"] == "no_table_detected"

    # Control: a plain Fair Value amount column (no hierarchy levels)
    # on a genuine schedule stays debt_schedule.
    tbl_d = _tbl(["Line item", P24, "Fair Value"], [
        ("Term Loan B due 2030", ["1,000", "1,050"], "data", None),
        ("7.625% Senior Notes due 2030", ["500", "510"], "data", None),
        ("Total debt", ["1,500", "1,560"], "total", None),
    ])
    assert classify_table(tbl_d) == "debt_schedule"
    assert extract_capital_structure([tbl_d])["source"] == "debt_schedule"

    # Levels only in cell values (not labels/columns) still exclude.
    tbl_e = _tbl(["Line item", P24, "Fair Value"], [
        ("Term Loan B due 2030", ["1,000", "Level 1"], "data", None),
        ("7.625% Senior Notes due 2030", ["500", "Level 2"], "data", None),
        ("Total debt", ["1,500", ""], "total", None),
    ])
    assert classify_table(tbl_e) == "other"
    assert extract_capital_structure([tbl_e])["source"] == "no_table_detected"


def test_cell_meta_scale_beats_wrong_claim_scale():
    # NXST regression: claim scaled=1714 scale_multiplier=1 contradicts
    # cell_meta scale=6; printed raw 1,715 x 10^6 wins.
    tbl = _tbl(["label", "2025"], [
        ("5.625% Notes, due July 2027", ["1,715"], "data", None),
        ("Term Loan A, due June 2030", ["1,852"], "data", None),
        ("Total outstanding debt", ["3,567"], "total", None),
    ])
    for r in tbl["rows"]:
        r["cell_meta"] = {"2025": {"scale": 6, "unit": "USD", "sign": ""}}
    claims = [{
        "row_label": "5.625% Notes, due July 2027", "row_key": "5.625% notes due july 2027",
        "col_header": "2025", "period_key": "2025", "scaled_value": 1714.0,
        "numeric_value": 1714.0, "scale_multiplier": 1.0,
        "currency": "USD", "statement_type": "debt_schedule",
    }]
    out = extract_capital_structure([tbl], claims, types=["debt_schedule"])
    notes = [r for r in out["tranches"] if r["label"].startswith("5.625")][0]
    assert notes["amount"] == 1_715_000_000
    loan = [r for r in out["tranches"] if r["label"].startswith("Term Loan")][0]
    assert loan["amount"] == 1_852_000_000


def test_bare_year_period_columns_are_schedule():
    # NXST Note 8 shape: comparative bare-year period columns (2025/2024),
    # two of them — period columns, not a maturity waterfall.
    tbl = _tbl(["label", "2025", "2024"], [
        ("Term Loan A, due June 2030", ["1,857", ""], "data", None),
        ("5.625% Notes, due July 2027", ["1,714", "1,714"], "data", None),
        ("Total outstanding debt", ["6,333", "6,523"], "total", None),
    ])
    assert classify_table(tbl) == "debt_schedule"
    out = extract_capital_structure([tbl], types=["debt_schedule"])
    assert out["source"] == "debt_schedule"
    assert out["printed_totals"][0]["amount"] == 6_333_000_000


def test_finance_lease_mention_in_heading_does_not_veto_schedule():
    # HLT regression: heading mentions finance leases in passing; strong
    # debt content must outrank the footnote-other guard.
    tbl = _two_tranche_tbl()
    heading = ("Long-term debt balances, including obligations for finance "
               "leases, and associated interest rates and maturities as of "
               "December 31, 2024, were as follows")
    assert classify_table(tbl, heading=heading) == "debt_schedule"
    assert classify_evidence(
        heading=heading, columns=[P24],
        row_labels=["Term Loan B due 2030", "Senior Notes due 2030"]
    ) == "debt_schedule"


def test_types_gate_is_single_source_of_truth():
    tbl = _two_tranche_tbl()
    assert extract_capital_structure([tbl], types=["other"])["source"] == "no_table_detected"
    assert extract_capital_structure([tbl], types=["debt_maturity"])["source"] == "no_table_detected"
    assert extract_capital_structure([tbl], types=["debt_schedule"])["source"] == "debt_schedule"
    out = extract_capital_structure([tbl])  # no types: content alone
    assert out["source"] == "debt_schedule"


def test_dilutive_and_conversion_tables_never_schedule():
    # MCHP regressions: EPS dilutive-effect rows, conversion-price and
    # conversion-rate tables name instruments but carry no principal.
    assert classify_debt_row_kind("Dilutive effect of 2015 Senior Convertible Debt") is None
    eps = _tbl(["label", "Fiscal Year Ended March 31, 2025"], [
        ("Net income (loss)", ["100"], "data", None),
        ("Dilutive effect of 2015 Senior Convertible Debt", ["1.2"], "data", None),
        ("Dilutive effect of 2017 Senior Convertible Debt", ["0.7"], "data", None),
        ("Diluted weighted average common shares outstanding", ["200"], "data", None),
    ])
    assert classify_table(eps, heading="Net Income Per Common Share") != "debt_schedule"
    conv = _tbl(["label", "March 31, 2025 / Conversion Rate",
                 "March 31, 2025 / Approximate Conversion Price"], [
        ("2017 Senior Convertible Debt", ["12.5", "80.0"], "data", None),
        ("2024 Senior Convertible Debt", ["10.0", "100.0"], "data", None),
    ])
    assert classify_table(conv, heading="applicable conversion rates") != "debt_schedule"
    price = _tbl(["label", "Fiscal Year Ended March 31, 2025"], [
        ("2015 Senior Convertible Debt", ["28.49"], "data", None),
        ("2017 Senior Convertible Debt", ["44.27"], "data", None),
    ])
    assert classify_table(
        price,
        heading="weighted average conversion price per share used in "
                "calculating the dilutive effect") != "debt_schedule"


def test_settlement_flow_table_never_schedule():
    # MCHP regression: principal-settled history (flow measures, no
    # period columns) is not an outstanding-principal schedule.
    tbl = _tbl(["label", "Principal Amount Settled", "Total Cash Consideration"], [
        ("2025 Term Loan Facility", ["750.0", "750.0"], "data", ["December 2024", "2025 Term Loan Facility"]),
        ("0.983% 2024 Notes", ["1,000.0", "1,000.0"], "data", ["September 2024", "0.983% 2024 Notes"]),
    ])
    assert classify_table(tbl, heading="debt settlement transactions") != "debt_schedule"


def test_ship_loan_and_year_notes_are_tranches():
    # NCLH/MKSI regressions: loan-ending ship tranches and bare year-note
    # labels are instruments; per-instrument ", net" rows are subtotals.
    assert classify_debt_row_kind("Leonardo newbuild one loan") == "tranche"
    assert classify_debt_row_kind("€529.8 million Breakaway one loan (1)") == "tranche"
    assert classify_debt_row_kind("2034 Notes") == "tranche"
    assert classify_debt_row_kind("Convertible Notes, net") is None
    assert classify_debt_row_kind("Term Loan Facility, net") is None
    tbl = _tbl(["label", P24], [
        ("Leonardo newbuild one loan", ["500"], "data", None),
        ("2034 Notes", ["700"], "data", None),
        ("2034 Notes, net", ["690"], "data", None),
        ("Total debt", ["1,200"], "total", None),
    ])
    out = extract_capital_structure([tbl])
    assert {r["label"] for r in out["tranches"]} == {
        "Leonardo newbuild one loan", "2034 Notes"}
    assert [t["label"] for t in out["printed_totals"]] == ["2034 Notes, net", "Total debt"]
    assert out["printed_totals"][0]["is_carrying"] is True


def test_dedup_identical_totals_different_entity_groups_both_kept():
    def ent_tbl(entity):
        return _tbl(["Line item", P24], [
            ("Term Loan B due 2030", ["1,000"], "data", [entity, "Term Loan B due 2030"]),
            ("Senior Notes due 2030", ["500"], "data", [entity, "Senior Notes due 2030"]),
            ("Total debt", ["1,500"], "total", [entity, "Total debt"]),
        ])
    out = extract_capital_structure(
        [ent_tbl("Nexstar Broadcasting"), ent_tbl("Mission Broadcasting")])
    assert len(out["printed_totals"]) == 2  # identical totals, different groups
    assert {t["entity_group"] for t in out["printed_totals"]} == {
        "Nexstar Broadcasting", "Mission Broadcasting"}
    assert len(out["tranches"]) == 4


# --- universal Note 10 rules (seen-set regressions) --------------------------

def test_swap_notional_table_excluded():
    tbl = _tbl(["Debt Instrument", "Swap Notional as of December 31, 2025",
                "Maturity", "Debt Floating Rate", "Spread"], [
        ("Vessel A term loan", ["61", "Oct 2026", "SOFR", "1.5%"], "data", None),
        ("Vessel B term loan", ["91", "Apr 2027", "SOFR", "1.6%"], "data", None),
    ])
    assert classify_table(tbl) != "debt_schedule"
    assert extract_capital_structure([tbl])["source"] == "no_table_detected"


def test_row0_year_subheader_and_space_less_and_split_total():
    tbl = _tbl(["label", "December 31,", "December 31, (2)"], [
        ("($ in millions)", ["2025", "2024"], "data", None),
        ("5.00% Senior Notes due 2029", ["1,000", "900"], "data", None),
        ("Term A loan due June 2030", ["500", "600"], "data", None),
        ("Other", ["20", "10"], "data", None),
        ("Less current portion", ["(50)", "(40)"], "data", None),
        ("Long-term debt", ["1,470", "1,470"], "data", None),
        ("Current portion of long-term debt", ["50", "40"], "data", None),
        ("Short-term committed loans", ["25", "15"], "data", None),
    ])
    assert classify_table(tbl) == "debt_schedule"
    out = extract_capital_structure([tbl])
    assert out["source"] == "debt_schedule"
    p25 = [r for r in out["rows"] if r["period"] == "2025"]
    assert sum(r["amount"] for r in p25 if r["kind"] == "tranche") == 1_520_000_000
    assert sum(r["amount"] for r in p25 if r["kind"] == "adjustment") == -50_000_000
    assert {r["label"] for r in p25} >= {"Other", "Term A loan due June 2030"}
    assert "Short-term committed loans" not in {r["label"] for r in p25}


def test_structural_schedule_dash_cell_never_borrows_claim():
    tbl = _tbl(["label", "Maturity", "Rate", "November 30, 2025", "November 30, 2024"], [
        ("Notes", ["Jun 2027", "7.88%", "192", "200"], "data", ["Secured", "Notes"]),
        ("Notes (b)", ["Mar 2026", "7.63%", "—", "300"], "data", ["Unsecured", "Notes (b)"]),
        ("Floating rate", ["Dec 2031", "SOFR+1%", "500", "400"], "data", ["Unsecured", "Floating rate"]),
        ("Total Debt", ["", "", "692", "900"], "total", None),
    ])
    assert classify_table(tbl) == "debt_schedule"
    claims = [{
        "row_label": "Notes", "row_key": "notes",
        "col_header": "November 30, 2025", "period_key": "2025-11-30",
        "scaled_value": 192_000_000.0, "numeric_value": 192.0,
        "scale_multiplier": 1_000_000.0, "currency": "USD",
        "statement_type": "debt_schedule",
    }]
    out = extract_capital_structure([tbl], claims, types=["debt_schedule"])
    p25 = [r for r in out["rows"] if r["period"] == "2025-11-30"]
    assert sum(r["amount"] for r in p25 if r["kind"] == "tranche") == 692_000_000
    assert {r["due_year"] for r in p25} == {2027, 2031}
    assert any(r["secured_hint"] == "explicit_secured" for r in p25)


def test_catchall_excludes_pre_long_term_short_term_and_keeps_rounding_unit():
    tbl = _tbl(["label", "2025"], [
        ("Short-term debt", ["83"], "data", None),
        ("Long-term debt", [""], "section", None),
        ("Senior Notes due 2028", ["300"], "data", None),
        ("Term Loan A due 2029", ["200"], "data", None),
        ("U.S. dollar due 2027", ["1,000"], "data", None),
        ("Euro due 2027", ["501"], "data", None),
        ("Total long-term debt", ["2,000"], "total", None),
    ])
    out = extract_capital_structure([tbl])
    labels = {r["label"] for r in out["tranches"]}
    assert "U.S. dollar due 2027" in labels
    assert "Euro due 2027" in labels
    assert "Short-term debt" not in labels
    assert sum(r["amount"] for r in out["tranches"]) == 2_001_000_000


def test_exact_comprehensive_table_drops_untotaled_subsidiary_detail():
    sub = _tbl(["label", P24], [
        ("5.00% senior notes due 2028", ["300"], "data", None),
        ("6.00% senior notes due 2029", ["400"], "data", None),
    ])
    cons = _tbl(["label", P24], [
        ("Senior unsecured notes", ["700"], "data", None),
        ("Credit facilities", ["300"], "data", None),
        ("Total debt", ["1,000"], "total", None),
    ])
    out = extract_capital_structure([sub, cons])
    assert {r["label"] for r in out["tranches"]} == {
        "Senior unsecured notes", "Credit facilities"}
    assert sum(r["amount"] for r in out["tranches"]) == 1_000_000_000
