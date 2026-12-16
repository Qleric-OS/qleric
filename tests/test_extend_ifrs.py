"""Slice E1 — IFRS & multi-currency ugly-input fixtures (extend.md §2.2).

Red-first fixtures F-EUR1..5, F-GBP1, F-IFRS1: European decimal commas,
dot-thousands, bare ``in € millions`` captions, currency stamping,
IFRS headings/labels. All $0, inline HTML / TXT, no network.
"""
from __future__ import annotations

import unittest

import qleric
from qleric import IssuerState, diff_defined_terms, parse
from qleric.identity import canonical_metric, classify_evidence
from qleric.documents import Document, Page
from qleric.tables.claims import _parse_table_number


def _infer_col_decimal_sep(cells, header="", currency=""):
    from qleric.tables.claims import _infer_col_decimal_sep as _f
    return _f(cells, header, currency)


def _claims(state: dict, doc_id: str) -> list[dict]:
    out: list[dict] = []
    for tbl in state["statements"][doc_id]:
        out.extend(tbl.get("claims") or [])
    return out


def _claim(state: dict, doc_id: str, row_key: str, period: str | None = None) -> dict:
    for c in _claims(state, doc_id):
        if c["row_key"] == row_key and (period is None or c.get("period_key") == period):
            return c
    raise AssertionError(f"no claim for {row_key!r}; have {[c['row_key'] for c in _claims(state, doc_id)]}")


class TestFSwiftEUR1DecimalComma(unittest.TestCase):
    """F-EUR1: IFRS income statement, (in € millions), decimal-comma cells."""

    HTML = """<html><body>
    <p>Consolidated statement of profit or loss (in € millions)</p>
    <table>
    <tr><td></td><td>2024</td><td>2023</td></tr>
    <tr><td>Revenue</td><td>1.250,50</td><td>1.100,00</td></tr>
    <tr><td>Gross profit</td><td>500,25</td><td>450,00</td></tr>
    <tr><td>Operating profit</td><td>200,00</td><td>180,00</td></tr>
    <tr><td>Profit for the period</td><td>150,00</td><td>140,00</td></tr>
    </table></body></html>""".encode()

    def test_scaled_values_exact(self):
        res = qleric.compile_docs({"eur1": parse(self.HTML, "html")}, issuer_id="EUR1", no_llm=True)
        st = res["state"]
        rev = _claim(st, "eur1", "revenue", "2024")
        self.assertEqual(rev["scaled_value"], 1_250_500_000.0)
        self.assertEqual(rev["numeric_value"], 1250.50)
        gp = _claim(st, "eur1", "gross profit", "2024")
        self.assertEqual(gp["scaled_value"], 500_250_000.0)
        pft = _claim(st, "eur1", "profit for the period", "2024")
        self.assertEqual(pft["scaled_value"], 150_000_000.0)
        self.assertEqual(st["statements"]["eur1"][0]["statement_type"], "income_statement")

    def test_half_ulp_exact(self):
        res = qleric.compile_docs({"eur1": parse(self.HTML, "html")}, issuer_id="EUR1", no_llm=True)
        rev = _claim(res["state"], "eur1", "revenue", "2024")
        # "1.250,50" prints 2 decimal digits; at x1e6 half-ULP = 0.005 * 1e6.
        self.assertEqual(rev["half_ulp"], 5000.0)

    def test_parser_and_inference_units(self):
        self.assertEqual(_parse_table_number("1.250,50", decimal_sep=","), 1250.50)
        self.assertEqual(_parse_table_number("300,00", decimal_sep=","), 300.0)
        self.assertEqual(_infer_col_decimal_sep(["1.250,50", "500,25", "200,00"], "", "EUR"), ",")
        self.assertEqual(_infer_col_decimal_sep(["1,250.50", "500.25"], "", "USD"), ".")


class TestFEUR2SymbolsAndParens(unittest.TestCase):
    """F-EUR2: €-prefixed, dot-thousands and parenthesized-negative cells."""

    HTML = """<html><body>
    <p>Consolidated statement of financial position (€ in millions)</p>
    <table>
    <tr><td></td><td>2024</td></tr>
    <tr><td>Cash and cash equivalents</td><td>€25.000.000</td></tr>
    <tr><td>Trade receivables</td><td>(€1.250,50)</td></tr>
    <tr><td>Total equity</td><td>1.250</td></tr>
    </table></body></html>""".encode()

    def test_cells_not_dropped(self):
        res = qleric.compile_docs({"eur2": parse(self.HTML, "html")}, issuer_id="EUR2", no_llm=True)
        st = res["state"]
        cash = _claim(st, "eur2", "cash and cash equivalents")
        self.assertEqual(cash["numeric_value"], 25_000_000.0)
        self.assertEqual(cash["scaled_value"], 25_000_000_000_000.0)
        recv = _claim(st, "eur2", "trade receivables")
        self.assertEqual(recv["numeric_value"], -1250.50)
        # Ambiguous single-dot-thousands resolved by column locale (€ caption
        # + unambiguous decimal-comma/dot-thousands neighbours).
        eq = _claim(st, "eur2", "total equity")
        self.assertEqual(eq["numeric_value"], 1250.0)

    def test_half_ulp_dot_thousands_integers(self):
        # Dot-thousands integers print no decimals: half-ULP = 0.5 x scale,
        # never 0.001 x scale (thousands dot mistaken for decimal point).
        res = qleric.compile_docs({"eur2": parse(self.HTML, "html")}, issuer_id="EUR2", no_llm=True)
        st = res["state"]
        self.assertEqual(_claim(st, "eur2", "cash and cash equivalents")["half_ulp"], 500_000.0)
        self.assertEqual(_claim(st, "eur2", "total equity")["half_ulp"], 500_000.0)
        from qleric.tables.hierarchy import _printed_dec
        self.assertEqual(_printed_dec("€25.000.000", ","), 0)
        self.assertEqual(_printed_dec("1.250", ","), 0)
        self.assertEqual(_printed_dec("1.250,50", ","), 2)
        self.assertEqual(_printed_dec("1,250.50", "."), 2)

    def test_parser_units(self):
        self.assertEqual(_parse_table_number("€25.000.000", decimal_sep=","), 25_000_000.0)
        self.assertEqual(_parse_table_number("(€1.250,50)", decimal_sep=","), -1250.50)
        self.assertEqual(_parse_table_number("(1.250,50)", decimal_sep=","), -1250.50)
        self.assertEqual(_parse_table_number("1.250", decimal_sep=","), 1250.0)
        self.assertEqual(_parse_table_number("1.250", decimal_sep="."), 1.25)


class TestFEUR3BareCaption(unittest.TestCase):
    """F-EUR3: bare (unparenthesized) 'in € millions' scale captions."""

    def _scaled(self, heading: str) -> dict:
        html = f"""<html><body><p>{heading}</p>
        <table><tr><td></td><td>2024</td></tr>
        <tr><td>Cash and cash equivalents</td><td>300</td></tr></table></body></html>""".encode()
        res = qleric.compile_docs({"b": parse(html, "html")}, issuer_id="BARE", no_llm=True)
        return _claim(res["state"], "b", "cash and cash equivalents")

    def test_heading_tail_bare_caption(self):
        c = self._scaled("Consolidated statement of financial position, in € millions")
        self.assertEqual(c["scaled_value"], 300_000_000.0)
        self.assertEqual(c.get("currency"), "EUR")

    def test_own_line_bare_caption(self):
        c = self._scaled("In € millions")
        self.assertEqual(c["scaled_value"], 300_000_000.0)
        self.assertEqual(c.get("currency"), "EUR")


class TestFEUR4CurrencyStamp(unittest.TestCase):
    """F-EUR4: propagated facts keep their real currency (never default USD)."""

    def _doc(self, v: str) -> Document:
        return parse(
            f"<html><body><p>Consolidated statement of financial position (€ in millions)</p>"
            f"<table><tr><td></td><td>2024</td></tr>"
            f"<tr><td>Cash and cash equivalents</td><td>{v}</td></tr></table></body></html>".encode(),
            "html")

    def test_eur_fact_stamped(self):
        r = qleric.compile_docs({"e1": self._doc("300")}, issuer_id="EUR4", no_llm=True)
        card = qleric.propagate_filing(
            IssuerState.from_dict(r["state"]), {"e2": self._doc("320")}, no_llm=True)
        fact = card["state"]["facts"]["cash_and_cash_equivalents"]
        self.assertEqual(fact["currency"], "EUR")
        self.assertTrue(str(fact["value"]).startswith("EUR "))

    def test_usd_fact_unchanged_pin(self):
        def usd(v: str) -> Document:
            return parse(
                f"<html><body><p>Consolidated statements of operations ($ in millions)</p>"
                f"<table><tr><td></td><td>2024</td></tr>"
                f"<tr><td>Cash and cash equivalents</td><td>{v}</td></tr></table></body></html>".encode(),
                "html")
        r = qleric.compile_docs({"u1": usd("300")}, issuer_id="USD4", no_llm=True)
        card = qleric.propagate_filing(
            IssuerState.from_dict(r["state"]), {"u2": usd("320")}, no_llm=True)
        fact = card["state"]["facts"]["cash_and_cash_equivalents"]
        self.assertEqual(fact["currency"], "USD")
        self.assertEqual(fact["numeric_value"], 320_000_000.0)


class TestCurrencyPolish(unittest.TestCase):
    """Cell symbol overrides caption; non-monetary rows stay unstamped."""

    def test_helper_precedence(self):
        from qleric.tables.claims import _claim_currency_of
        eur_tbl = {"scale_unit": {"currency": "EUR"}}
        self.assertEqual(_claim_currency_of(eur_tbl, "$1,250", "currency"), "USD")
        self.assertEqual(_claim_currency_of(eur_tbl, "300", "currency"), "EUR")
        self.assertEqual(_claim_currency_of(eur_tbl, "€5", "percent"), "")
        self.assertEqual(_claim_currency_of(eur_tbl, "12,5%", "percent"), "")
        self.assertEqual(_claim_currency_of(eur_tbl, "3.50", "ratio"), "")
        self.assertEqual(_claim_currency_of(eur_tbl, "1,000", "shares"), "")

    def test_mixed_table_end_to_end(self):
        html = """<html><body>
        <p>Consolidated statement of financial position (in € millions)</p>
        <table>
        <tr><td></td><td>2024</td></tr>
        <tr><td>Cash and cash equivalents</td><td>$300</td></tr>
        <tr><td>Gross margin</td><td>12,5%</td></tr>
        </table></body></html>""".encode()
        res = qleric.compile_docs({"m1": parse(html, "html")}, issuer_id="MIX", no_llm=True)
        st = res["state"]
        self.assertEqual(_claim(st, "m1", "cash and cash equivalents").get("currency"), "USD")
        margin = _claim(st, "m1", "gross margin")
        self.assertNotIn("currency", margin)


class TestFEUR5ClauseBound(unittest.TestCase):
    """F-EUR5: € dot-thousands bound inside covenant clause text."""

    def _bound_values(self, atoms: dict) -> list[float]:
        vals: list[float] = []
        for side in ("bounds",):
            for b in atoms.get(side) or []:
                if isinstance(b, dict) and isinstance(b.get("value"), (int, float)):
                    vals.append(float(b["value"]))
        return vals

    def test_eur_bound_diff(self):
        hdr = "Section 1.1 Definitions.\n"
        d1 = Document(format="TXT", pages=[Page(1, hdr + '"Permitted Indebtedness" means obligations not exceeding €25.000.000.')])
        d2 = Document(format="TXT", pages=[Page(1, hdr + '"Permitted Indebtedness" means obligations not exceeding €30.000.000.')])
        res = diff_defined_terms(d1, d2)
        kinds = {m["kind"] for m in res["mutations"]}
        self.assertIn("NUMERIC_CHANGED", kinds)
        old_vals: list[float] = []
        new_vals: list[float] = []
        for m in res["mutations"]:
            old_vals += self._bound_values(m.get("atoms_old") or {})
            new_vals += self._bound_values(m.get("atoms_new") or {})
        self.assertIn(25_000_000.0, old_vals)
        self.assertIn(30_000_000.0, new_vals)


class TestFGBP1(unittest.TestCase):
    """F-GBP1: £ US-style decimals + (in £ thousands) — regression pin."""

    def test_gbp_thousands(self):
        html = b"""<html><body>
        <p>Consolidated statement of financial position (in \xc2\xa3 thousands)</p>
        <table><tr><td></td><td>2024</td></tr>
        <tr><td>Cash and cash equivalents</td><td>\xc2\xa31,250.50</td></tr></table></body></html>"""
        res = qleric.compile_docs({"g1": parse(html, "html")}, issuer_id="GBP1", no_llm=True)
        c = _claim(res["state"], "g1", "cash and cash equivalents")
        self.assertEqual(c["numeric_value"], 1250.50)
        self.assertEqual(c["scaled_value"], 1_250_500.0)
        self.assertEqual(c.get("currency"), "GBP")
        self.assertEqual(_parse_table_number("£1,250.50"), 1250.50)
        self.assertEqual(_infer_col_decimal_sep(["£1,250.50", "£9,999.99"], "", "GBP"), ".")


class TestFIFRS1(unittest.TestCase):
    """F-IFRS1: IFRS headings + canonical aliases (+ abstentions pinned)."""

    def test_heading_profit_or_loss(self):
        self.assertEqual(
            classify_evidence(heading="Consolidated statement of profit or loss",
                              row_labels=["Revenue", "Gross profit", "Profit for the period"]),
            "income_statement")
        self.assertEqual(
            classify_evidence(heading="Statement of profit or loss and other comprehensive income",
                              row_labels=[]),
            "income_statement")
        self.assertEqual(
            classify_evidence(heading="Statement of profit or loss",
                              row_labels=["Revenue", "Cost of sales", "Gross profit",
                                          "Operating profit", "Profit before tax",
                                          "Profit for the period"]),
            "income_statement")

    def test_canonical_aliases(self):
        self.assertEqual(canonical_metric("Profit for the period"), "net_income")
        self.assertEqual(canonical_metric("Profit for the year"), "net_income")
        self.assertIsNone(canonical_metric("Profit for the period attributable to owners of the parent"))
        self.assertEqual(canonical_metric("Current borrowings"), "short_term_debt")
        self.assertEqual(canonical_metric("Non-current borrowings"), "long_term_debt")
        self.assertEqual(canonical_metric("Borrowings", "balance_sheet"), "total_debt")
        self.assertIsNone(canonical_metric("Borrowings"))
        self.assertIsNone(canonical_metric("Borrowings", "income_statement"))
        self.assertIsNone(canonical_metric("Lease liabilities"))
        self.assertIsNone(canonical_metric("Lease liabilities", "balance_sheet"))

    def test_existing_aliases_unchanged_pins(self):
        self.assertEqual(canonical_metric("Total borrowings"), "total_debt")
        self.assertEqual(canonical_metric("Long term borrowings"), "long_term_debt")
        self.assertEqual(canonical_metric("Operating profit"), "operating_income")
        self.assertEqual(canonical_metric("Trade receivables"), "accounts_receivable")
        self.assertEqual(canonical_metric("Inventories"), "inventory")


if __name__ == "__main__":
    unittest.main()
