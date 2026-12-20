"""Leg 48: persistent IssuerState, Seam 1 identity, compile/diff/stress.

Covers deterministic state round-trip + SHA pins, keyless statement
identity (HOOD cross-table trap, ADBE duration, LEN maturity), and
100% CLI/MCP JSON parity across compile/diff/stress at $0.

Run: python3 -m unittest tests.test_leg48_surface -v
"""
from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock


def _html(heading, headers, rows, caption="(in millions)"):
    ncol = 1 + len(headers)
    trs = [f'<tr><td colspan="{ncol}">{caption}</td></tr>',
           "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    return (f"<html><body><h2>{heading}</h2><table>{''.join(trs)}</table>"
            "</body></html>").encode()


PRED = {"predicate_id": "p1",
        "statement": "No operative clause restricts incurrence above threshold",
        "polarity_mode": "absence", "target_entities": ["Company"],
        "deontic_scope": ["restriction"], "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"},
                                               {"const": "$5M"}]}}
RAW_PROGRAM = {
    "program_id": "surf1", "predicate": dict(PRED), "base_rule": "DENY",
    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
    "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"greater_of": [
                     {"const": "$1M"},
                     {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}},
                {"basket_id": "B2", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$7M"}}],
    "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                    "conditions": ["C1"], "basket_id": "B1"},
                   {"exception_id": "E2", "effect": "ALLOW",
                    "conditions": ["C1"], "basket_id": "B2"}]}
FACTS = {"metric": {"value": "$1,100,000,000", "grounded": True,
                    "verbatim": "metric $1,100,000,000",
                    "page_number": 1, "doc_id": "covenant"}}

IS = "Consolidated Statements of Operations"
SBC = "Stock-Based Compensation"


def _cli(argv):
    from qleric.cli import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class Leg48Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        self.is24 = self.d / "fy24.html"
        self.is24.write_bytes(_html(IS, ("2024", "2023"), [
            ("Revenue", "1,000", "900"),
            ("Technology and development", "300", "280"),
            ("Net income (loss)", "100", "90")]))
        self.sbc24 = self.d / "sbc24.html"
        self.sbc24.write_bytes(_html(SBC, ("2024", "2023"), [
            ("Technology and development", "50", "40"),
            ("Unrecognized stock-based compensation", "22", "18"),
            ("Aggregate intrinsic value", "7", "5")]))
        self.is25 = self.d / "fy25.html"
        self.is25.write_bytes(_html(IS, ("2025", "2024"), [
            ("Revenue", "1,200", "1,100"),
            ("Technology and development", "320", "300"),
            ("Net income (loss)", "130", "110")]))
        self.sbc25 = self.d / "sbc25.html"
        self.sbc25.write_bytes(_html(SBC, ("2025", "2024"), [
            ("Technology and development", "99", "55"),
            ("Unrecognized stock-based compensation", "25", "22"),
            ("Aggregate intrinsic value", "9", "7")]))
        self.state = self.d / "state.json"

    def tearDown(self):
        self.dir.cleanup()

    def compile_cli(self, *extra):
        rc, out = _cli(["solve", str(self.is24), str(self.sbc24), "--no-llm",
                        "--program", json.dumps(RAW_PROGRAM), *extra,
                        "--save-state", str(self.state)])
        self.assertEqual(rc, 0, out)
        return json.loads(self.state.read_text())

    def doc(self, path):
        from qleric import parse

        return parse(Path(path).read_bytes(), "html")


class TestStateRoundTrip(Leg48Base):
    def test_schema_pins_and_types(self):
        state = self.compile_cli()
        self.assertEqual(state["schema_version"], "7.1")
        self.assertEqual(len(state["filings"]), 2)
        for f in state["filings"]:
            self.assertEqual(len(f["sha256"]), 64)
        self.assertIn("surf1", state["programs"])
        types = {t["statement_type"] for tbls in state["statements"].values() for t in tbls}
        self.assertEqual(types, {"income_statement", "sbc_footnote"})

    def test_round_trip_bit_identical(self):
        from qleric.state import dumps_state, load_state, loads_state, save_state

        self.compile_cli()
        raw = self.state.read_bytes()
        st = load_state(str(self.state))
        self.assertEqual(dumps_state(st).encode(), raw)
        self.assertEqual(dumps_state(loads_state(raw.decode())).encode(), raw)
        again = self.d / "again.json"
        save_state(st, str(again))
        self.assertEqual(again.read_bytes(), raw)

    def test_verify_pins_detects_tamper(self):
        from qleric.state import load_state, verify_state_pins

        self.compile_cli()
        st = load_state(str(self.state))
        self.assertTrue(verify_state_pins(st)["ok"])
        self.is24.write_bytes(b"<html>tampered</html>")
        res = verify_state_pins(st)
        self.assertFalse(res["ok"])
        self.assertEqual([m["doc_id"] for m in res["mismatches"]], ["fy24.html"])

    def test_wrong_schema_rejected(self):
        from qleric.state import IssuerState, StateError

        with self.assertRaises(StateError):
            IssuerState.from_dict({"schema_version": "6.0"})

    def test_compiled_7_1_compact_on_disk(self):
        from qleric.state import flatten_claims, load_state

        self.compile_cli()
        state = json.loads(self.state.read_text())
        for tbls in state["statements"].values():
            for tbl in tbls:
                for c in tbl["claims"]:
                    self.assertNotIn("statement_type", c)
                    self.assertNotIn("table_title", c)
                    self.assertNotIn("raw", c)
                    if "scope_row_keys" in tbl:
                        self.assertNotIn("scope_row_keys", c)
        flat = flatten_claims(load_state(str(self.state)))
        for claims in flat.values():
            for c in claims:
                self.assertIn("statement_type", c)
                self.assertIn("scope_row_keys", c)
                self.assertIn("raw", c)


_SRKS = ["revenue", "net income"]


def _expanded_claim(row_key, raw):
    return {
        "doc": 0, "doc_id": "d.html", "role": "table", "page_number": 1,
        "row_key": row_key, "row_label": row_key.title(), "row_qualifier": "",
        "period_key": "2024", "col_header": "2024", "raw": raw,
        "col_qualifier": "", "raw_value": raw, "numeric_value": 1000.0,
        "scale_multiplier": 1000.0, "scaled_value": 1000000.0,
        "basis": "unknown", "unit_kind": "currency", "filed_as_of": "2025-01-01",
        "verbatim": f"{row_key} {raw}", "bbox": [], "restatement_verbatim": "",
        "half_ulp": 0.5, "ulp": 1.0,
        "table_title": "Consolidated Statements of Operations",
        "scope_row_keys": list(_SRKS), "scope_id": "",
        "section_path": "", "section_sign": 1,
        "statement_type": "income_statement",
        "normalized_value": 1000000.0, "duration": None,
    }


class TestSchema71Compact(unittest.TestCase):
    def _data70(self):
        claims = [_expanded_claim("revenue", "1,000"), _expanded_claim("net income", "100")]
        return {"schema_version": "7.0", "issuer_id": "x",
                "statements": {"d.html": [{
                    "table_id": "d.html#income_statement#notitle",
                    "doc_id": "d.html", "statement_type": "income_statement",
                    "scope_id": "", "title": "Consolidated Statements of Operations",
                    "claims": claims}]}}, claims

    def test_7_0_loads_compact_and_flatten_restores_exactly(self):
        from qleric.state import IssuerState, dumps_state, flatten_claims, loads_state

        data70, claims70 = self._data70()
        st = IssuerState.from_dict(copy.deepcopy(data70))
        self.assertEqual(st.schema_version, "7.1")
        tbl = st.statements["d.html"][0]
        self.assertEqual(tbl["scope_row_keys"], _SRKS)
        for c in tbl["claims"]:
            for k in ("scope_row_keys", "statement_type", "scope_id", "table_title",
                      "raw", "basis", "row_qualifier", "col_qualifier",
                      "restatement_verbatim", "duration"):
                self.assertNotIn(k, c, k)
        self.assertEqual(flatten_claims(st)["d.html"], claims70)
        expanded = IssuerState(schema_version="7.0",
                               statements=copy.deepcopy(data70["statements"]))
        migrated = dumps_state(st)
        self.assertLess(len(migrated.encode()), len(dumps_state(expanded).encode()))
        self.assertEqual(dumps_state(loads_state(migrated)), migrated)

    def test_statements_from_claims_compact_edges(self):
        from qleric.state import IssuerState, flatten_claims, statements_from_claims

        a = _expanded_claim("revenue", "DIFFERS")
        a["raw_value"] = "1,000"
        a["basis"] = "reported"
        a["unit_kind"] = "unknown"
        a["duration"] = "FY"
        b = _expanded_claim("net income", "100")
        c = _expanded_claim("revenue", "9")
        c["table_title"] = "Other Table"
        c["scope_row_keys"] = ["revenue"]
        d = _expanded_claim("net income", "8")
        d["table_title"] = "Other Table"
        d["scope_row_keys"] = ["net income", "extra"]
        tables = statements_from_claims("d.html", [a, b, c, d])
        by_title = {t["title"]: t for t in tables}
        main = by_title["Consolidated Statements of Operations"]
        self.assertEqual(main["scope_row_keys"], _SRKS)
        ca = [x for x in main["claims"] if x["row_key"] == "revenue"][0]
        self.assertEqual(ca["raw"], "DIFFERS")       # raw != raw_value: kept
        self.assertEqual(ca["basis"], "reported")    # non-default: kept
        self.assertEqual(ca["unit_kind"], "unknown")  # deliberately kept
        self.assertEqual(ca["duration"], "FY")
        other = by_title["Other Table"]
        self.assertNotIn("scope_row_keys", other)     # members differ: no hoist
        for x in other["claims"]:
            self.assertIn("scope_row_keys", x)
            self.assertNotIn("statement_type", x)
        flat = {x["row_key"] + x["table_title"]: x
                for x in flatten_claims(IssuerState(statements={"d.html": tables}))["d.html"]}
        self.assertEqual(flat["revenueConsolidated Statements of Operations"], a)
        self.assertEqual(flat["net incomeOther Table"], d)


class TestIdentity(Leg48Base):
    def test_evidence_cases(self):
        from qleric.identity import classify_evidence

        cases = [
            (dict(heading="Consolidated Statements of Operations"), "income_statement"),
            (dict(heading="Consolidated Balance Sheets"), "balance_sheet"),
            (dict(heading="Consolidated Statements of Cash Flows"), "cash_flow"),
            (dict(heading="Consolidated Statements of Changes in Stockholders' Equity"),
             "equity_rollforward"),
            (dict(heading="Stock-Based Compensation"), "sbc_footnote"),
            (dict(heading="Maturities of Long-Term Debt"), "debt_maturity"),
            (dict(heading="Segment Information"), "segment_breakdown"),
            (dict(heading="Non-GAAP Financial Measures — Reconciliation"), "nongaap_reconciliation"),
            (dict(row_labels=["Revenue", "Cost of revenue", "Gross profit", "Net income"]),
             "income_statement"),
            (dict(row_labels=["Total assets", "Total current liabilities"]), "balance_sheet"),
            (dict(row_labels=["Unrecognized stock-based compensation",
                              "Aggregate intrinsic value"]), "sbc_footnote"),
            (dict(row_labels=["Widgets"]), "other"),
        ]
        for kw, want in cases:
            self.assertEqual(classify_evidence(**kw), want, kw)

    def test_pair_guards(self):
        from qleric.identity import pair_blocked_by_identity

        inc = {"statement_type": "income_statement", "row_key": "technology and development",
               "col_header": "2024", "filed_as_of": "2025-02-01"}
        sbc = {"statement_type": "sbc_footnote", "row_key": "technology and development",
               "col_header": "2024", "filed_as_of": "2025-02-01"}
        other = {"statement_type": "other", "row_key": "technology and development",
                 "col_header": "2024", "filed_as_of": "2025-02-01"}
        self.assertTrue(pair_blocked_by_identity(inc, sbc, "2024"))
        self.assertTrue(pair_blocked_by_identity(inc, other, "2024"))
        self.assertFalse(pair_blocked_by_identity(inc, dict(inc), "2024"))
        self.assertFalse(pair_blocked_by_identity(other, dict(other), "2024"))
        fy = {"statement_type": "income_statement", "row_key": "revenue",
              "col_header": "Twelve Months Ended December 31, 2024", "filed_as_of": "2025-02-01"}
        q3 = {"statement_type": "income_statement", "row_key": "revenue",
              "col_header": "Three Months Ended December 31, 2024", "filed_as_of": "2025-02-01"}
        self.assertTrue(pair_blocked_by_identity(fy, q3, "2024"))  # FY never pairs 3M
        mat_old = {"statement_type": "debt_maturity", "row_key": "2026",
                   "col_header": "December 31, 2024", "filed_as_of": "2025-01-30"}
        mat_new = {"statement_type": "debt_maturity", "row_key": "2026",
                   "col_header": "December 31, 2025", "filed_as_of": "2026-01-30"}
        self.assertTrue(pair_blocked_by_identity(mat_old, mat_new, "2024"))

    def test_llm_batch_and_fallback(self):
        from qleric.identity import classify_tables
        from qleric.tables.hierarchy import tables_to_json

        tbls = tables_to_json(self.doc(self.is24))

        def fake_chat(system, user, schema):
            return {"labels": [{"index": 0, "statement_type": "balance_sheet"}]}

        # Deterministic typed keyless labels are primary: LLM cannot override.
        self.assertEqual(classify_tables(tbls, self.doc(self.is24), chat_fn=fake_chat),
                         ["income_statement"])
        # ...but the LLM fills tables the keyless rules leave "other".
        generic = self.d / "generic.html"
        generic.write_bytes(_html("Notes", ("2024",), [("Widgets", "3"), ("Gadgets", "5")]))
        gdoc = self.doc(generic)
        gtbls = tables_to_json(gdoc)
        self.assertEqual(classify_tables(gtbls, gdoc), ["other"])

        def fake_income(system, user, schema):
            return {"labels": [{"index": 0, "statement_type": "income_statement"}]}

        self.assertEqual(classify_tables(gtbls, gdoc, chat_fn=fake_income),
                         ["income_statement"])

        def boom(system, user, schema):
            raise RuntimeError("down")

        doc = self.doc(self.is24)
        self.assertEqual(classify_tables(tbls, doc, chat_fn=boom), ["income_statement"])
        self.assertEqual(classify_tables(tbls, doc), ["income_statement"])  # keyless $0


class TestCompileDiffStressParity(Leg48Base):
    def test_solve_ingest_parity_stdout_and_file(self):
        from qleric.mcp import call

        rc, out = _cli(["solve", str(self.is24), str(self.sbc24), "--no-llm",
                        "--program", json.dumps(RAW_PROGRAM)])
        self.assertEqual(rc, 0)
        cli_result = json.loads(out)
        mcp_result = call("solve", {"paths": [str(self.is24), str(self.sbc24)],
                                    "no_llm": True, "program": RAW_PROGRAM})
        self.assertEqual(cli_result, mcp_result)
        # --save-state writes the bare state; stdout/MCP payloads omit "state".
        rc, _ = _cli(["solve", str(self.is24), str(self.sbc24), "--no-llm",
                      "--program", json.dumps(RAW_PROGRAM), "--save-state", str(self.state)])
        self.assertEqual(rc, 0)
        self.assertNotIn("state", cli_result)
        self.assertNotIn("state", mcp_result)
        self.assertEqual(json.loads(self.state.read_text())["schema_version"], "7.1")

    def test_mcp_tools_listed(self):
        from qleric.mcp import TOOLS

        names = [t["name"] for t in TOOLS]
        self.assertEqual(names, ["solve"])

    def test_diff_parity_and_zero_cross_table(self):
        from qleric.mcp import call

        self.compile_cli()
        rc, out = _cli(["solve", "--state", str(self.state),
                        "--compare", str(self.is25), str(self.sbc25), "--no-llm"])
        self.assertEqual(rc, 0)
        cli_result = json.loads(out)
        mcp_result = call("solve", {"state": str(self.state),
                                    "compare_paths": [str(self.is25), str(self.sbc25)],
                                    "no_llm": True})
        cli_result["diff"].pop("propagation_ms", None)
        mcp_result["diff"].pop("propagation_ms", None)
        self.assertEqual(cli_result, mcp_result)
        findings = mcp_result["diff"]["financial_deltas"]
        # Same-type drift only: revenue/net-income (income) + technology (sbc).
        pairs = {(f["statement_type"], f["row_key"]) for f in findings}
        self.assertIn(("income_statement", "revenue"), pairs)
        self.assertIn(("sbc_footnote", "technology and development"), pairs)
        for f in findings:
            self.assertEqual(f["old"]["statement_type"], f["statement_type"])
            self.assertEqual(f["new"]["statement_type"], f["statement_type"])
        # The HOOD trap: income Technology 300 must never meet SBC Technology values.
        for f in findings:
            if f["row_key"] == "technology and development" \
                    and f["statement_type"] == "income_statement":
                self.fail("cross-table collision emitted")

    def test_duration_and_maturity_diff_zero(self):
        fy = self.d / "fy.html"
        fy.write_bytes(_html(IS, ("Twelve Months Ended December 31, 2024", "2023"),
                             [("Revenue", "1,000", "900")]))
        q = self.d / "q.html"
        q.write_bytes(_html(IS, ("Three Months Ended December 31, 2024", "2023"),
                            [("Revenue", "260", "900")]))
        state_f = self.d / "dur_state.json"
        rc, _ = _cli(["solve", str(fy), "--no-llm", "--save-state", str(state_f)])
        self.assertEqual(rc, 0)
        rc, out = _cli(["solve", "--state", str(state_f), "--compare", str(q), "--no-llm"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["diff"]["financial_deltas"], [])

        mat1 = self.d / "mat1.html"
        mat1.write_bytes(_html("Maturities of Long-Term Debt", ("December 31, 2024",),
                               [("2025", "100"), ("2026", "200"), ("2027", "300")]))
        mat2 = self.d / "mat2.html"
        mat2.write_bytes(_html("Maturities of Long-Term Debt", ("December 31, 2025",),
                               [("2026", "150"), ("2027", "300"), ("2028", "50")]))
        from qleric import parse
        from qleric.surface import compile_docs, diff_state

        d1, d2 = parse(mat1.read_bytes(), "html"), parse(mat2.read_bytes(), "html")
        d1.meta["filed_as_of"] = "2025-01-30"
        d2.meta["filed_as_of"] = "2026-01-30"
        comp = compile_docs({"mat1.html": (mat1.read_bytes(), d1)}, "", no_llm=True)
        self.assertEqual(comp["statement_counts"], {"mat1.html": {"debt_maturity": 1}})
        res = diff_state(comp["state"], {"mat2.html": (mat2.read_bytes(), d2)}, no_llm=True)
        self.assertEqual(res["findings"], [])

    def test_stress_parity_and_ops(self):
        from qleric.mcp import call

        self.compile_cli()
        facts_f = self.d / "facts.json"
        facts_f.write_text(json.dumps(FACTS))
        for op in ("capacity", "simulate", "path", "spread"):
            rc, _out = _cli(["solve", "--state", str(self.state), "--op", op,
                             "--facts", str(facts_f), "-o", str(self.d / f"{op}.json")])
            cli = json.loads((self.d / f"{op}.json").read_text())
            mcp = call("solve", {"state": str(self.state), "op": op, "facts": FACTS})
            self.assertEqual(cli, mcp, op)
            sol = cli["solution"]
            if op == "capacity":
                self.assertEqual(sol["max_capacity"], 117_000_000.0)
                self.assertEqual(rc, 0)
            if op == "path":
                self.assertTrue(sol["ok"])
                self.assertTrue(sol["steps"])
                self.assertTrue(sol["paths"])
            if op == "spread":
                self.assertTrue(sol["ok"])
                self.assertEqual(rc, 0)
                self.assertEqual(sol["total_spread"], 0.0)

    def test_stress_no_program_fails_closed(self):
        from qleric.mcp import call

        rc, _ = _cli(["solve", str(self.is24), "--no-llm", "--save-state", str(self.state)])
        self.assertEqual(rc, 0)
        rc, out = _cli(["solve", "--state", str(self.state), "--op", "capacity", "--no-llm"])
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(out)["ok"])
        mcp = call("solve", {"state": str(self.state), "op": "capacity", "no_llm": True})
        self.assertEqual(json.loads(out), mcp)

    def test_keyless_and_fast(self):
        from qleric.mcp import call
        from qleric.state import load_state
        from qleric.surface import stress_state

        with mock.patch.dict(os.environ, {}, clear=True):
            mcp = call("solve", {"paths": [str(self.is24)], "no_llm": True,
                                 "program": RAW_PROGRAM})
        self.assertTrue(mcp["ok"])
        self.assertEqual(mcp["cost_usd"], 0.0)
        self.compile_cli()
        loaded = load_state(str(self.state))
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            res = stress_state(loaded.to_dict(), op="capacity", facts=FACTS)
            times.append(time.perf_counter() - t0)
        self.assertTrue(res["ok"])
        self.assertLess(min(times), 0.005, times)

    def test_query_no_llm_fast_path(self):
        from qleric.mcp import call

        rc, out = _cli(["solve", str(self.is24), "--no-llm",
                        "-q", "What restricts debt incurrence?"])
        self.assertEqual(rc, 0)
        cli = json.loads(out)
        self.assertEqual(cli["mode"], "inspect")
        self.assertIn("evidence", cli)
        self.assertNotIn("state", cli)
        self.assertEqual(cli["provenance"]["tier"], "VERIFIED_DETERMINISTIC")
        mcp = call("solve", {"paths": [str(self.is24)], "no_llm": True,
                             "question": "What restricts debt incurrence?"})
        self.assertEqual(cli, mcp)


if __name__ == "__main__":
    unittest.main()
