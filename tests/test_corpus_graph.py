"""Leg 27: document algebra (derived AST evaluation).

Keyless, hermetic, no external corpora.
Run: python3 -m unittest tests.test_leg27 -v
"""
from __future__ import annotations

import copy
import unittest

from qleric.algebra import (
    AlgebraError,
    collect_leaf_refs,
    compile_expr,
    evaluate,
    evaluate_derived_fields,
    order_derived_specs,
)
from qleric.documents import Document, Page


def _g(value, verbatim=None):
    return {"value": value, "grounded": True, "decision": "VERIFIED_FAST",
            "verbatim": verbatim or str(value), "page_number": 1}


def _u(value=None):
    return {"value": value, "grounded": False, "decision": "NEEDS_REVIEW",
            "verbatim": None, "page_number": None}


BASE_FIELDS = {
    "debt": _g("$5,000,000.00", "Senior Debt: $5,000,000.00"),
    "cash": _g("$1,250,000.00", "Cash: $1,250,000.00"),
    "fee": _g("$1,000.00", "Fee: $1,000.00"),
    "rate": _g("5%", "Rate 5%"),
    "cap_rate": _g("8%", "Cap 8%"),
    "qty": _g("200", "Qty 200"),
    "shares_a": _g("100 shares", "100 shares"),
    "shares_b": _g("50 shares", "50 shares"),
    "start": _g("2024-01-15", "Dated 2024-01-15"),
    "end": _g("2024-02-14", "Ends 2024-02-14"),
    "term": _g("30 days", "Term 30 days"),
    "eur_amt": _g("EUR 10,000.00", "EUR 10,000.00"),
    "big_m": _g("$5 million", "Amount $5 million"),
    "big_k": _g("$3,000 thousand", "Amount $3,000 thousand"),
}


def _eval(expr, fields=None):
    return evaluate(expr, copy.deepcopy(fields or BASE_FIELDS))


class TestAlgebraOps(unittest.TestCase):
    def test_money_sub_add_sum(self):
        d = _eval({"op": "sub", "args": [{"field": "debt"}, {"field": "cash"}]})
        self.assertEqual(d["value"], 3750000.0)
        self.assertEqual(d["unit"], "USD")
        self.assertEqual(d["currency"], "USD")
        self.assertIn("steps", d)
        self.assertTrue(len(d["steps"]) >= 3)
        a = _eval({"op": "add", "args": [{"field": "cash"}, {"field": "fee"}]})
        self.assertEqual(a["value"], 1251000.0)
        s = _eval({"op": "sum", "args": [{"field": "cash"}, {"field": "fee"}, {"const": "$250.00"}]})
        self.assertEqual(s["value"], 1251250.0)

    def test_scale_words_normalize(self):
        d = _eval({"op": "add", "args": [{"field": "big_m"}, {"field": "big_k"}]})
        self.assertEqual(d["value"], 8000000.0)
        self.assertEqual(d["unit"], "USD")

    def test_money_mul_div(self):
        m = _eval({"op": "mul", "args": [{"field": "debt"}, {"const": 2}]})
        self.assertEqual(m["value"], 10000000.0)
        self.assertEqual(m["unit"], "USD")
        mp = _eval({"op": "mul", "args": [{"field": "debt"}, {"field": "rate"}]})
        self.assertEqual(mp["value"], 250000.0)
        dv = _eval({"op": "div", "args": [{"field": "debt"}, {"const": 4}]})
        self.assertEqual(dv["value"], 1250000.0)
        r = _eval({"op": "div", "args": [{"field": "cash"}, {"field": "debt"}]})
        self.assertAlmostEqual(r["value"], 0.25)
        self.assertEqual(r["unit"], "")

    def test_money_min_max(self):
        self.assertEqual(_eval({"op": "min", "args": [{"field": "debt"}, {"field": "cash"}]})["value"], 1250000.0)
        self.assertEqual(_eval({"op": "max", "args": [{"field": "debt"}, {"field": "cash"}]})["value"], 5000000.0)

    def test_plain_numbers(self):
        self.assertEqual(_eval({"op": "add", "args": [{"field": "qty"}, {"const": 50}]})["value"], 250)
        self.assertEqual(_eval({"op": "sub", "args": [{"field": "qty"}, {"const": 80}]})["value"], 120)
        self.assertEqual(_eval({"op": "mul", "args": [{"field": "qty"}, {"const": 3}]})["value"], 600)
        self.assertEqual(_eval({"op": "div", "args": [{"field": "qty"}, {"const": 4}]})["value"], 50)
        self.assertEqual(_eval({"op": "sum", "args": [{"const": 1}, {"const": 2}, {"const": 3}]})["value"], 6)
        self.assertAlmostEqual(_eval({"op": "ratio", "args": [{"const": 1}, {"const": 4}]})["value"], 0.25)
        self.assertAlmostEqual(_eval({"op": "pct_of", "args": [{"const": 25}, {"const": 200}]})["value"], 12.5)

    def test_shared_units(self):
        s = _eval({"op": "add", "args": [{"field": "shares_a"}, {"field": "shares_b"}]})
        self.assertEqual(s["value"], 150)
        self.assertEqual(s["unit"], "share")
        m = _eval({"op": "mul", "args": [{"field": "shares_a"}, {"const": 2}]})
        self.assertEqual(m["value"], 200)
        dv = _eval({"op": "div", "args": [{"field": "shares_a"}, {"const": 4}]})
        self.assertEqual(dv["value"], 25)

    def test_pct_ops(self):
        a = _eval({"op": "add", "args": [{"field": "rate"}, {"field": "cap_rate"}]})
        self.assertEqual(a["value"], 13.0)
        self.assertEqual(a["unit"], "%")
        p = _eval({"op": "pct_of", "args": [{"field": "cash"}, {"field": "debt"}]})
        self.assertEqual(p["value"], 25.0)
        self.assertEqual(p["unit"], "%")
        r = _eval({"op": "ratio", "args": [{"field": "cash"}, {"field": "debt"}]})
        self.assertAlmostEqual(r["value"], 0.25)
        self.assertEqual(r["unit"], "")

    def test_date_arithmetic(self):
        d = _eval({"op": "date_add_days", "args": [{"field": "start"}, {"const": 30}]})
        self.assertEqual(d["value"], "2024-02-14")
        self.assertEqual(d["unit"], "date")
        leap = _eval({"op": "date_add_days", "args": [{"const": "2024-02-28"}, {"const": 1}]})
        self.assertEqual(leap["value"], "2024-02-29")
        non_leap = _eval({"op": "date_add_days", "args": [{"const": "2023-02-28"}, {"const": 1}]})
        self.assertEqual(non_leap["value"], "2023-03-01")
        span = _eval({"op": "sub", "args": [{"field": "end"}, {"field": "start"}]})
        self.assertEqual(span["value"], 30.0)
        self.assertEqual(span["unit"], "days")
        with_dur = _eval({"op": "date_add_days", "args": [{"field": "start"}, {"field": "term"}]})
        self.assertEqual(with_dur["value"], "2024-02-14")
        mdy = _eval({"op": "date_add_days", "args": [{"const": "01/15/2024"}, {"const": 0}]})
        self.assertEqual(mdy["value"], "2024-01-15")

    def test_durations(self):
        a = _eval({"op": "add", "args": [{"field": "term"}, {"const": "15 days"}]})
        self.assertEqual(a["value"], 45.0)
        self.assertEqual(a["unit"], "days")

    def test_coalesce(self):
        f = dict(BASE_FIELDS)
        f["missing"] = _u()
        c = evaluate({"op": "coalesce", "args": [{"field": "missing"}, {"field": "fee"}]}, f)
        self.assertEqual(c["value"], 1000.0)
        c2 = evaluate({"op": "coalesce", "args": [{"field": "fee"}, {"field": "missing"}]}, f)
        self.assertEqual(c2["value"], 1000.0)

    def test_if_else(self):
        t = _eval({"op": "if_else", "args": [{"const": True}, {"field": "cash"}, {"field": "fee"}]})
        self.assertEqual(t["value"], 1250000.0)
        f = _eval({"op": "if_else", "args": [{"const": False}, {"field": "cash"}, {"field": "fee"}]})
        self.assertEqual(f["value"], 1000.0)
        cond = _eval({"op": "if_else", "args": [
            {"op": "gt", "args": [{"field": "debt"}, {"field": "cash"}]},
            {"field": "debt"}, {"field": "cash"}]})
        self.assertEqual(cond["value"], 5000000.0)
        obj_form = _eval({"cond": {"const": True}, "then": {"const": 7}, "else": {"const": 9}})
        self.assertEqual(obj_form["value"], 7)

    def test_comparisons_and_logic(self):
        self.assertTrue(_eval({"op": "gt", "args": [{"field": "debt"}, {"field": "cash"}]})["value"])
        self.assertTrue(_eval({"op": "ge", "args": [{"field": "debt"}, {"field": "debt"}]})["value"])
        self.assertTrue(_eval({"op": "lt", "args": [{"field": "cash"}, {"field": "debt"}]})["value"])
        self.assertTrue(_eval({"op": "le", "args": [{"field": "cash"}, {"field": "cash"}]})["value"])
        self.assertTrue(_eval({"op": "eq", "args": [{"field": "cash"}, {"field": "cash"}]})["value"])
        self.assertTrue(_eval({"op": "ne", "args": [{"field": "cash"}, {"field": "debt"}]})["value"])
        self.assertTrue(_eval({"op": "eq", "args": [{"field": "start"}, {"const": "2024-01-15"}]})["value"])
        self.assertTrue(_eval({"op": "and", "args": [{"const": True}, {"const": True}]})["value"])
        self.assertFalse(_eval({"op": "and", "args": [{"const": True}, {"const": False}]})["value"])
        self.assertTrue(_eval({"op": "or", "args": [{"const": False}, {"const": True}]})["value"])
        self.assertTrue(_eval({"op": "not", "args": [{"const": False}]})["value"])

    def test_nested_and_shorthand(self):
        n = _eval({"op": "add", "args": [
            {"op": "mul", "args": [{"field": "qty"}, {"const": 10}]}, {"const": 5}]})
        self.assertEqual(n["value"], 2005)
        short = _eval({"add": [{"const": 1}, {"const": 2}]})
        self.assertEqual(short["value"], 3)

    def test_explicit_convert(self):
        c = _eval({"op": "convert", "args": [{"field": "eur_amt"}],
                   "to_currency": "USD", "rate": 1.1})
        self.assertEqual(c["value"], 11000.0)
        self.assertEqual(c["currency"], "USD")
        mixed_ok = _eval({"op": "add", "args": [
            {"op": "convert", "args": [{"field": "eur_amt"}], "to_currency": "USD", "rate": 1.1},
            {"field": "fee"}]})
        self.assertEqual(mixed_ok["value"], 12000.0)
        u = _eval({"op": "convert", "args": [{"field": "shares_a"}], "to_unit": "lot", "rate": 0.1})
        self.assertEqual(u["value"], 10.0)
        self.assertEqual(u["unit"], "lot")

    def test_leaf_as_assertion(self):
        f = dict(BASE_FIELDS)
        f["plain"] = _g("5000", "Count 5000")
        ok = evaluate({"op": "add", "args": [
            {"field": "plain", "as": "money", "currency": "USD"}, {"field": "fee"}]}, f)
        self.assertEqual(ok["value"], 6000.0)


class TestAlgebraFailClosed(unittest.TestCase):
    def _fails(self, expr, fields=None):
        with self.assertRaises(AlgebraError):
            evaluate(expr, copy.deepcopy(fields or BASE_FIELDS))

    def test_mixed_currencies_rejected(self):
        self._fails({"op": "add", "args": [{"field": "debt"}, {"field": "eur_amt"}]})
        self._fails({"op": "sub", "args": [{"field": "eur_amt"}, {"field": "cash"}]})
        self._fails({"op": "ratio", "args": [{"field": "eur_amt"}, {"field": "cash"}]})

    def test_ambiguous_units_rejected(self):
        f = dict(BASE_FIELDS)
        f["plain"] = _g("5000", "Count 5000")
        self._fails({"op": "add", "args": [{"field": "debt"}, {"field": "plain"}]}, f)
        self._fails({"op": "add", "args": [{"field": "shares_a"}, {"const": 5}]}, f)
        f["acres"] = _g("10 acres", "10 acres")
        self._fails({"op": "add", "args": [{"field": "shares_a"}, {"field": "acres"}]}, f)
        self._fails({"op": "add", "args": [{"field": "rate"}, {"field": "qty"}]}, f)

    def test_ungrounded_and_review_leaves_rejected(self):
        f = dict(BASE_FIELDS)
        f["missing"] = _u()
        f["review"] = dict(_g("$5", "five"))
        f["review"]["decision"] = "NEEDS_REVIEW"
        f["review"]["grounded"] = False
        f["review"]["value"] = None
        self._fails({"op": "add", "args": [{"field": "missing"}, {"field": "fee"}]}, f)
        self._fails({"op": "add", "args": [{"field": "review"}, {"field": "fee"}]}, f)
        f2 = dict(BASE_FIELDS)
        f2["bad"] = dict(_g("$5", "five"))
        f2["bad"]["decision"] = "NEEDS_REVIEW"
        self._fails({"op": "add", "args": [{"field": "bad"}, {"field": "fee"}]}, f2)

    def test_non_numeric_text_rejected(self):
        f = dict(BASE_FIELDS)
        f["words"] = _g("hello world", "hello world")
        self._fails({"op": "add", "args": [{"field": "words"}, {"field": "fee"}]}, f)
        self._fails({"op": "add", "args": [{"const": "abc"}, {"const": 1}]}, f)

    def test_malformed_expr_rejected(self):
        for bad in ({"op": "nope", "args": []}, {"op": "add", "args": [{"const": 1}]},
                    {"op": "sub", "args": [{"const": 1}]}, {"field": ""},
                    {"table": "t"}, {"const": {"nested": 1}}, {"op": "if_else", "args": []},
                    {"op": "convert", "args": [{"const": 1}]}, ["not", "an", "expr"]):
            with self.subTest(bad=bad):
                with self.assertRaises(AlgebraError):
                    compile_expr(bad)

    def test_failed_derived_record_is_fail_closed(self):
        specs = [{"name": "bad", "type": "money",
                  "expr": {"op": "add", "args": [{"field": "debt"}, {"field": "eur_amt"}]}}]
        out = evaluate_derived_fields(specs, copy.deepcopy(BASE_FIELDS))
        rec = out["bad"]
        self.assertFalse(rec["grounded"])
        self.assertIsNone(rec["value"])
        self.assertIn("error", rec["derivation"])
        self.assertEqual(rec["derivation"]["error_kind"], "CURRENCY_MISMATCH")

    def test_derived_type_and_declared_unit_checked(self):
        specs = [{"name": "w", "type": "money", "currency": "EUR",
                  "expr": {"op": "add", "args": [{"field": "debt"}, {"field": "cash"}]}}]
        out = evaluate_derived_fields(specs, copy.deepcopy(BASE_FIELDS))
        self.assertFalse(out["w"]["grounded"])
        specs2 = [{"name": "w2", "type": "date",
                   "expr": {"op": "add", "args": [{"field": "debt"}, {"field": "cash"}]}}]
        out2 = evaluate_derived_fields(specs2, copy.deepcopy(BASE_FIELDS))
        self.assertFalse(out2["w2"]["grounded"])


class TestTableLeaves(unittest.TestCase):
    def _table_fields(self):
        rows = [
            {"label": "Alpha", "2024": "$1,000.00", "2023": "$900.00",
             "verbatim": "Alpha 2024 $1,000.00", "page_number": 1},
            {"label": "Beta", "2024": "$2,000.00", "2023": "$1,800.00",
             "verbatim": "Beta 2024 $2,000.00", "page_number": 1},
        ]
        return {"ledger": {"value": rows, "grounded": True, "decision": "VERIFIED_FAST",
                           "verbatim": "Alpha Beta ledger", "page_number": 1}}

    def test_single_cell(self):
        d = evaluate({"op": "add", "args": [
            {"table": "ledger", "row": "Alpha", "column": "2024"},
            {"table": "ledger", "row": "Beta", "column": "2024"}]}, self._table_fields())
        self.assertEqual(d["value"], 3000.0)
        self.assertEqual(d["unit"], "USD")

    def test_column_range_sum(self):
        d = evaluate({"op": "sum", "args": [{"table": "ledger", "column": "2024"}]},
                     self._table_fields())
        self.assertEqual(d["value"], 3000.0)

    def test_missing_cell_fails(self):
        with self.assertRaises(AlgebraError):
            evaluate({"op": "add", "args": [
                {"table": "ledger", "row": "Gamma", "column": "2024"}, {"const": 1}]},
                self._table_fields())

    def test_reconciliation_items_fallback(self):
        tables = {"items": [{"row_key": "alpha", "period_key": "2024", "scaled_value": 100.0,
                             "raw_value": "$100.00"}]}
        f = {"ledger": {"value": None, "grounded": False, "decision": "NEEDS_REVIEW"}}
        with self.assertRaises(AlgebraError):
            evaluate({"op": "add", "args": [
                {"table": "ledger", "row": "alpha", "column": "2024"}, {"const": 5}]}, f)
        d = evaluate({"op": "add", "args": [
            {"table": "ledger", "row": "alpha", "column": "2024"}, {"const": 5}]},
            dict(f), tables_reconciliation=tables)
        self.assertEqual(d["value"], 105)


class TestDerivedChains(unittest.TestCase):
    def test_chain_and_nested(self):
        specs = [
            {"name": "sub_total", "type": "money",
             "expr": {"op": "add", "args": [{"field": "cash"}, {"field": "fee"}]}},
            {"name": "grand", "type": "money",
             "expr": {"op": "add", "args": [{"field": "sub_total"}, {"field": "debt"}]}},
        ]
        out = evaluate_derived_fields(specs, copy.deepcopy(BASE_FIELDS))
        self.assertEqual(out["sub_total"]["value"], 1251000.0)
        self.assertEqual(out["grand"]["value"], 6251000.0)
        self.assertTrue(out["grand"]["grounded"])
        refs = collect_leaf_refs(compile_expr(specs[1]["expr"]))
        self.assertEqual([r["field"] for r in refs], ["sub_total", "debt"])

    def test_order_and_cycle(self):
        specs = [
            {"name": "b", "expr": {"op": "add", "args": [{"field": "a"}, {"const": 1}]}},
            {"name": "a", "expr": {"const": 1}},
        ]
        ordered = order_derived_specs(specs)
        self.assertEqual([s["name"] for s in ordered], ["a", "b"])
        with self.assertRaises(AlgebraError):
            order_derived_specs([
                {"name": "a", "expr": {"field": "b"}},
                {"name": "b", "expr": {"field": "a"}},
            ])


if __name__ == "__main__":
    unittest.main()
