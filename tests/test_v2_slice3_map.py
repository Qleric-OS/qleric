"""v2 Slice 3: cold-start MAP bridge — rich IR synthesis + CEGIS, fuzzy
Note 10 linker, blank-label subtotal recovery, multi-instrument cold
dispatch in solve_docs. Hermetic $0 (mock proposer, real verifier)."""
from __future__ import annotations

from qleric.debt_schedule import extract_capital_structure
from qleric.ingest.types import Document, Page
from qleric.program import compile_rule_program
from qleric.solve import solve_multi_instrument_stack
from qleric.state import IssuerState
from qleric import parse as _parse_html
from qleric.surface import solve_docs
from qleric.synth.cegis import run_cegis_checks
from qleric.synth.compile import compile_from_docs

# ---------------------------------------------------------------- fixtures

_CNTA_SENTENCE = (
    '"Consolidated Net Tangible Assets" means total assets of $1,000,000,000 minus '
    'total current liabilities of $400,000,000 minus goodwill of $100,000,000 '
    'minus intangible assets of $50,000,000.'
)
_DEBT_SENTENCE = "shall not incur Indebtedness in excess of $250,000,000"
_DEF_SENTENCE = "Amendments require Required Lenders holding more than 50.1% in principal amount"
_SUPER_SENTENCE = (
    "Subordination of Liens requires lenders holding 66-2/3% in principal amount, "
    "unless effected by open-market purchases pursuant to clause (x)"
)
_SACRED_SENTENCE = "No amendment may change payment terms without consent of each holder affected"
_BYPASS_SPAN = "unless effected by open-market purchases pursuant to clause (x)"
_DISREGARD_SENTENCE = (
    "For purposes of the ratio test, the Fixed Basket shall be disregarded and "
    "incurrence shall be tested without giving effect to the Fixed Basket."
)


def _credit_doc(with_disregard: bool = False) -> Document:
    p1 = (
        "CREDIT AGREEMENT\nTerm Loan B\n"
        f"Section 1.01. Defined Terms. {_CNTA_SENTENCE}\n"
        f"Section 7.02. Indebtedness. The Borrower { _DEBT_SENTENCE}.\n"
    )
    p2 = (
        f"Section 9.10. {_DEF_SENTENCE}.\n"
        f"Section 9.10(b)(v). {_SUPER_SENTENCE}.\n"
        f"Section 9.02. {_SACRED_SENTENCE}.\n"
        "On an Event of Default under the Indenture, the Agent may accelerate "
        "if secured obligations exceed $1,000,000.\n"
        + (f"{_DISREGARD_SENTENCE}\n" if with_disregard else "")
    )
    return Document(format="html",
                    pages=[Page(number=1, text=p1), Page(number=2, text=p2)])


def _rich_candidate(stacking: str | None = "simultaneous") -> dict:
    cand = {
        "rule_program": {
            "program_id": "credit_prog",
            "base_rule": "DENY",
            "baskets": [
                {"basket_id": "B_DEBT", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"field": "debt_cap"}},
                {"basket_id": "B_CNTA", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"field": "cnta"}},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_DEBT"},
                {"exception_id": "E2", "effect": "ALLOW", "basket_id": "B_CNTA"},
            ],
            "derived_fields": [{
                "name": "cnta",
                "expr": {"op": "sub", "args": [
                    {"op": "sub", "args": [
                        {"op": "sub", "args": [{"field": "total_assets"},
                                               {"field": "total_current_liabilities"}]},
                        {"field": "goodwill"}]},
                    {"field": "intangible_assets"}]},
            }],
            "assumptions": [{
                "assumption_id": "A_BYPASS", "default": False, "branches": [False, True],
                "section_id": "9.10(b)(v)", "verbatim": _BYPASS_SPAN,
            }],
            "governance_rules": [
                {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                 "section_id": "9.10", "verbatim": _DEF_SENTENCE},
                {"rule_id": "G_SUPER", "threshold_pct": 66.6667,
                 "scope_tags": ["tier_subordination"], "bypass_assumption": "A_BYPASS",
                 "section_id": "9.10(b)(v)", "verbatim": _SUPER_SENTENCE},
                {"rule_id": "G_PAY", "threshold_pct": 100.0, "scope_tags": ["payment_terms"],
                 "section_id": "9.02", "verbatim": _SACRED_SENTENCE},
            ],
            "cross_triggers": [{
                "trigger_id": "T_XACCEL", "source_program_id": "notes_prog",
                "on_event": "breach", "effect": "accelerate", "cure_days": 10,
                "threshold_expr": {"op": "gt", "args": [
                    {"field": "capital_structure_secured_debt"}, {"const": "$1,000,000"}]},
            }],
        },
        "bindings": {
            "debt_cap": {"value": "$250,000,000", "verbatim": _DEBT_SENTENCE},
            "total_assets": {"value": "$1,000,000,000", "verbatim": _CNTA_SENTENCE},
            "total_current_liabilities": {"value": "$400,000,000", "verbatim": _CNTA_SENTENCE},
            "goodwill": {"value": "$100,000,000", "verbatim": _CNTA_SENTENCE},
            "intangible_assets": {"value": "$50,000,000", "verbatim": _CNTA_SENTENCE},
            "secured_floor": {"value": "$1,000,000",
                              "verbatim": "if secured obligations exceed $1,000,000"},
        },
        "items": [],
    }
    if stacking:
        cand["stacking_order"] = stacking
    return cand


class TestRichSynthesis:
    def test_mock_proposer_compiles_rich_ir_with_grounded_hint(self):
        doc = _credit_doc(with_disregard=True)

        def proposer(prompt):
            return _rich_candidate("simultaneous")

        res = compile_from_docs([("credit", doc)], "debt capacity headroom stack",
                                proposer_fn=proposer, max_rounds=2, max_cost_usd=0.05)
        assert res.ok, res.diagnostics_history
        prog = res.program
        assert {d.name for d in prog.derived_fields} == {"cnta"}
        gov = {r.rule_id: r.threshold_pct for r in prog.governance_rules}
        assert gov == {"G_DEF": 50.1, "G_SUPER": 66.6667, "G_PAY": 100.0}
        assert prog.governance_rules[1].bypass_assumption == "A_BYPASS"
        assert len(prog.cross_triggers) == 1
        assert prog.cross_triggers[0].on_event == "breach"
        assert prog.cross_triggers[0].effect == "accelerate"
        assert prog.instrument_meta.get("stacking_order") == "simultaneous"

    def test_silent_passages_strip_hint(self):
        doc = _credit_doc()  # no disregard wording anywhere

        def proposer(prompt):
            return _rich_candidate("simultaneous")

        res = compile_from_docs([("credit", doc)], "debt capacity",
                                proposer_fn=proposer, max_rounds=2, max_cost_usd=0.05)
        assert res.ok, res.diagnostics_history
        assert "stacking_order" not in res.program.instrument_meta


def _locate_clean(span, pref, entries):
    return ("clean", None, None)


def _entries(doc):
    return [("credit", doc, "")]


def _cegis_codes(prog_raw, facts, doc, locate=_locate_clean):
    compiled = compile_rule_program(prog_raw)
    diags = run_cegis_checks(compiled, facts, facts, {}, _entries(doc), locate)
    return {d["code"] for d in diags}


class TestCegisRichChecks:
    def _base_prog(self, **over):
        raw = {
            "program_id": "p1", "base_rule": "DENY",
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"const": 100.0}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}],
        }
        raw.update(over)
        return raw

    def test_derived_unbound_leaf_flagged(self):
        prog = self._base_prog(derived_fields=[{
            "name": "cnta", "expr": {"op": "sub", "args": [
                {"field": "total_assets"}, {"field": "mystery_leaf"}]}}])
        codes = _cegis_codes(prog, {"total_assets": 100.0}, _credit_doc())
        assert "UNGROUNDED_DERIVED_LEAF" in codes

    def test_reserved_governance_flagged(self):
        prog = self._base_prog(governance_rules=[{
            "rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
            "section_id": "9.10", "verbatim": _DEF_SENTENCE}, {
            "rule_id": "G_RES", "threshold_pct": 66.6667, "scope_tags": ["cap_edit"],
            "section_id": "7.03", "verbatim": "[Reserved]"}])
        codes = _cegis_codes(prog, {}, _credit_doc())
        assert "RESERVED_CLAUSE" in codes

    def test_trigger_leaf_rules(self):
        prog = self._base_prog(cross_triggers=[{
            "trigger_id": "T1", "source_program_id": "other_prog",
            "on_event": "breach", "effect": "accelerate",
            "threshold_expr": {"op": "gt", "args": [{"field": "mystery_leaf"},
                                                    {"const": 1.0}]}}])
        codes = _cegis_codes(prog, {}, _credit_doc())
        assert "UNGROUNDED_TRIGGER_LEAF" in codes
        prog2 = self._base_prog(cross_triggers=[{
            "trigger_id": "T1", "source_program_id": "other_prog",
            "on_event": "breach", "effect": "accelerate",
            "threshold_expr": {"op": "gt", "args": [
                {"field": "capital_structure_secured_debt"}, {"const": "$1M"}]}}])
        codes2 = _cegis_codes(prog2, {}, _credit_doc())
        assert "UNGROUNDED_TRIGGER_LEAF" not in codes2

    def test_ungrounded_stacking_hint_flagged(self):
        prog = self._base_prog(instrument_meta={"stacking_order": "simultaneous"})
        codes = _cegis_codes(prog, {}, _credit_doc())
        assert "UNGROUNDED_STACKING_HINT" in codes


# --------------------------------------------------------------- fuzzy linker

def _cs_state(programs, rows):
    return IssuerState.from_dict({
        "schema_version": "7.1", "programs": programs, "facts": {},
        "filings": [{"doc_id": "doc1"}],
        "capital_structure": {"doc1": {
            "rows": rows,
            "printed_totals": [{"label": "Total debt",
                                "amount": sum(r["amount"] for r in rows),
                                "currency": "USD", "carrying_usd": sum(r["amount"] for r in rows),
                                "period": "2025-12-31", "entity_group": "", "is_carrying": False}],
            "reconciliations": [{"status": "EXACT_GROSS", "period": "2025-12-31"}],
        }}})


def _row(label, amount, due, hint="explicit_unsecured"):
    return {"label": label, "kind": "tranche", "amount": amount, "currency": "USD",
            "carrying_usd": amount, "secured_hint": hint, "entity_group": "ParentCo",
            "period": "2025-12-31", "due_year": due}


def _notes_prog(label):
    return {
        "program_id": "notes_prog", "base_rule": "DENY",
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"const": 100.0}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}],
        "instrument_meta": {"label": label},
    }


class TestBareYearDue:
    def test_bare_year_notes_label_yields_due_year(self):
        from qleric.debt_schedule import _due_year
        from qleric.solve.stack import _fuzzy_key

        assert _due_year("2034 Notes") == 2034
        assert _due_year("4.250% Senior Notes due 2034") == 2034
        assert _due_year("5.625% Notes, due July 2027") == 2027
        assert _due_year("4.75% Notes, due November 15, 2028") == 2028
        assert _due_year("Term Loan Facility") is None
        assert _fuzzy_key("5.625% Notes, due July 2027") == (562, 2027, "notes")
        assert _fuzzy_key("2034 Notes") == (None, 2034, "notes")


class TestFuzzyLinker:
    def test_fuzzy_coupon_due_family_match(self):
        prog = _notes_prog("5.625% Notes due 2027")
        st = _cs_state({"notes_prog": prog},
                       [_row("5.625% Senior Notes due July 2027", 1_714_000_000.0, 2027),
                        _row("Term Loan A, due June 2030", 1_852_000_000.0, 2030,
                             "explicit_secured")])
        res = solve_multi_instrument_stack({"notes_prog": prog}, {}, state=st)
        match = res["per_instrument"]["notes_prog"]["capital_structure"]
        assert match["matched"] is True
        assert match["match"] == "fuzzy_coupon_due_family"
        assert match["outstanding_usd"] == 1_714_000_000.0

    def test_ambiguous_tie_fails_closed(self):
        prog = _notes_prog("5.625% Notes due 2027")
        st = _cs_state({"notes_prog": prog},
                       [_row("5.625% Senior Notes due July 2027", 1_000_000_000.0, 2027),
                        _row("5.625% Junior Notes due October 2027", 500_000_000.0, 2027)])
        res = solve_multi_instrument_stack({"notes_prog": prog}, {}, state=st)
        match = res["per_instrument"]["notes_prog"]["capital_structure"]
        assert match["matched"] is False
        assert match["outstanding_usd"] is None
        assert len(match["ambiguous_candidates"]) == 2

    def test_sparse_tranche_label_wildcards_unknown_coupon(self):
        prog = _notes_prog("4.250% Senior Notes due 2034")
        st = _cs_state({"notes_prog": prog},
                       [_row("2034 Notes", 1_000_000_000.0, 2034),
                        _row("Term Loan Facility", 500_000_000.0, None, "explicit_secured")])
        res = solve_multi_instrument_stack({"notes_prog": prog}, {}, state=st)
        match = res["per_instrument"]["notes_prog"]["capital_structure"]
        assert match["matched"] is True
        assert match["match"] == "fuzzy_coupon_due_family"
        assert match["outstanding_usd"] == 1_000_000_000.0

    def test_bare_family_label_without_coupon_or_year_never_matches(self):
        prog = _notes_prog("5.625% Notes due 2027")
        st = _cs_state({"notes_prog": prog},
                       [_row("Senior Notes", 999_000_000.0, None)])
        res = solve_multi_instrument_stack({"notes_prog": prog}, {}, state=st)
        match = res["per_instrument"]["notes_prog"]["capital_structure"]
        assert match["matched"] is False
        assert match["outstanding_usd"] is None

    def test_exact_label_wins_over_fuzzy_tie(self):
        prog = _notes_prog("5.625% Senior Notes due July 2027")
        st = _cs_state({"notes_prog": prog},
                       [_row("5.625% Senior Notes due July 2027", 1_000_000_000.0, 2027),
                        _row("5.625% Junior Notes due October 2027", 500_000_000.0, 2027)])
        res = solve_multi_instrument_stack({"notes_prog": prog}, {}, state=st)
        match = res["per_instrument"]["notes_prog"]["capital_structure"]
        assert match["matched"] is True
        assert match["match"] == "exact_label"
        assert match["outstanding_usd"] == 1_000_000_000.0


# ------------------------------------------------------- blank subtotal rows

_P24 = "Principal amount December 31, 2024"


def _sched_tbl(rows):
    out = []
    for label, vals, kind in rows:
        values = {"Line item": label, _P24: vals if isinstance(vals, str) else vals[0]}
        out.append({
            "kind": kind, "label": label, "row_path": [label] if label else [],
            "values": values, "cell_meta": {}, "indent_level": 0,
            "subtable_index": 0, "page_number": 1,
        })
    return {
        "columns": ["Line item", _P24],
        "column_paths": [["Line item"], [_P24]],
        "rows": out,
        "scale_unit": {"currency": None, "unit": "millions",
                       "multiplier": 1000000, "raw": "(in millions)"},
        "continued_caption": "", "preceding_context": "",
        "subtables": [{"index": 0, "title": None}],
    }


class TestBlankSubtotalRecovery:
    _TRANCHES = [
        ("Term Loan B due 2030", "1,000", "data"),
        ("7.625% Senior Notes due 2030", "500", "data"),
    ]

    def test_recovers_blank_subtotal_before_less_rows(self):
        tbl = _sched_tbl(self._TRANCHES + [
            ("", "1,500", "data"),
            ("Less: unamortized discount", "25", "data"),
            ("Less: current maturities of long-term debt", "100", "data"),
            ("Total carrying amount", "1,375", "total"),
        ])
        out = extract_capital_structure([tbl], types=["debt_schedule"])
        assert out["source"] == "debt_schedule"
        recovered = [t for t in out["printed_totals"] if t.get("recovered_blank_subtotal")]
        assert len(recovered) == 1
        assert recovered[0]["amount"] == 1_500_000_000

    def test_recovers_blank_subtotal_with_finance_leases(self):
        tbl = _sched_tbl(self._TRANCHES + [
            ("Finance lease liabilities", "340", "data"),
            ("", "1,840", "data"),
            ("Less: unamortized discount", "(96)", "data"),
            ("Total carrying amount", "1,744", "total"),
        ])
        out = extract_capital_structure([tbl], types=["debt_schedule"])
        recovered = [t for t in out["printed_totals"] if t.get("recovered_blank_subtotal")]
        assert len(recovered) == 1
        assert recovered[0]["amount"] == 1_840_000_000
        assert recovered[0]["is_carrying"] is False

    def test_no_recovery_when_sum_mismatch(self):
        tbl = _sched_tbl(self._TRANCHES + [
            ("", "1,600", "data"),
            ("Less: unamortized discount", "25", "data"),
            ("Total carrying amount", "1,375", "total"),
        ])
        out = extract_capital_structure([tbl], types=["debt_schedule"])
        assert not [t for t in out["printed_totals"] if t.get("recovered_blank_subtotal")]

    def test_no_recovery_without_less_neighbor(self):
        tbl = _sched_tbl([
            ("Term Loan B due 2030", "1,000", "data"),
            ("", "1,500", "data"),
            ("7.625% Senior Notes due 2030", "500", "data"),
            ("Total debt", "1,500", "total"),
        ])
        out = extract_capital_structure([tbl], types=["debt_schedule"])
        assert not [t for t in out["printed_totals"] if t.get("recovered_blank_subtotal")]


# ------------------------------------------------------------- cold dispatch

def _periodic_html() -> bytes:
    return (
        "<html><body><h3>Note 10. Long-Term Debt</h3><p>(in millions)</p>"
        "<table><tr><th>Instrument</th><th>2025</th></tr>"
        "<tr><td>Senior Secured Term Loan B, due 2030</td><td>$1,000</td></tr>"
        "<tr><td>5.500% Senior Unsecured Notes, due 2029</td><td>500</td></tr>"
        "<tr><td>Total long-term debt</td><td>$1,500</td></tr>"
        "</table></body></html>"
    ).encode()


def _indenture_candidate() -> dict:
    sentence = "shall not create Liens securing debt exceeding $100,000,000"
    return {
        "rule_program": {
            "program_id": "notes_prog", "base_rule": "DENY",
            "baskets": [{"basket_id": "B_LIEN", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "lien_cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_LIEN"}],
            "governance_rules": [
                {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                 "section_id": "9.02", "verbatim": "require holders of a majority"},
                {"rule_id": "G_PAY", "threshold_pct": 100.0, "scope_tags": ["payment_terms"],
                 "section_id": "9.02(a)", "verbatim": "without consent of each holder affected"},
            ],
        },
        "bindings": {"lien_cap": {"value": "$100,000,000", "verbatim": sentence}},
        "items": [],
        "stacking_order": "simultaneous",
    }


def _cold_mock(prompt):
    ids = {str(d.get("doc_id") or "") for d in (prompt.get("docs") or []) if isinstance(d, dict)}
    text = str((prompt.get("dossier") or {}).get("text") or "") + str(prompt.get("user") or "")
    if "credit" in ids or "CREDIT AGREEMENT" in text:
        return _rich_candidate(None)
    return _indenture_candidate()


def test_solve_docs_cold_multi_instrument_dispatch():
    credit_html = (
        "<html><body><h1>CREDIT AGREEMENT</h1><p>Term Loan B</p>"
        f"<p>Section 1.01. {_CNTA_SENTENCE}</p>"
        f"<p>Section 7.02. The Borrower {_DEBT_SENTENCE}.</p>"
        f"<p>Section 9.10. {_DEF_SENTENCE}.</p>"
        f"<p>Section 9.10(b)(v). {_SUPER_SENTENCE}.</p>"
        f"<p>Section 9.02. {_SACRED_SENTENCE}.</p>"
        "<p>On an Event of Default under the Indenture, the Agent may accelerate "
        "if secured obligations exceed $1,000,000.</p>"
        "</body></html>"
    )
    indent_html = (
        "<html><body><h1>5.500% Senior Notes due 2029</h1><p>INDENTURE</p>"
        "<p>Section 4.11. The Company shall not create Liens securing debt "
        "exceeding $100,000,000.</p>"
        f"<p>{_DISREGARD_SENTENCE}</p>"
        "<p>Section 9.02. Amendments require holders of a majority in principal "
        "amount. No amendment may change payment terms without consent of each "
        "holder affected.</p>"
        "</body></html>"
    )
    docs = [("fy25_10k", _parse_html(_periodic_html(), "html")),
            ("credit", _parse_html(credit_html.encode(), "html")),
            ("indenture", _parse_html(indent_html.encode(), "html"))]
    out = solve_docs(
        docs, "What is the total debt capacity headroom across the stack?",
        proposer_fn=_cold_mock, max_rounds=2, max_cost_usd=0.03,
    )
    assert out["ok"], out.get("errors")
    assert out["mode"] == "solve"
    assert out["solver_op"] == "stack"
    assert out["provenance"]["tier"] == "PROPOSER_COMPILED"
    assert out["median_solve_ms"] > 0
    programs = out["state"]["programs"]
    assert len(programs) >= 2
    metas = [p.get("instrument_meta") or {} for p in programs.values()]
    assert any(m.get("doc_id") for m in metas)
    all_progs = list(programs.values())
    assert sum(len(p.get("derived_fields") or []) for p in all_progs) > 0
    assert sum(len(p.get("governance_rules") or []) for p in all_progs) > 0
    assert sum(len(p.get("cross_triggers") or []) for p in all_progs) > 0
    hints = [m.get("stacking_order") for m in metas]
    assert "simultaneous" in hints
    solution = out["solution"]
    assert solution["ok"]
    matches = [e.get("capital_structure") for e in solution["per_instrument"].values()]
    fuzzy = [m for m in matches if m and m.get("matched") and m.get("match") != "exact_label"]
    assert len(fuzzy) >= 1


def test_pack_query_context_never_leaks_other_doc_overrides_or_defs():
    from qleric.synth.context import pack_query_context

    doc_a = Document(format="html", pages=[Page(number=1, text=(
        "Section 7.02. Indebtedness. Borrower may incur up to $100,000,000."
    ))])
    state = {
        "doc_index": {
            "docs": {"doc_a": {"pages": 1}, "doc_b": {"pages": 1}},
            "sections": [{"doc_id": "doc_a", "section_id": "7.02", "title": "Indebtedness",
                          "page_start": 1, "page_end": 1, "char_len": 80, "cues": ["$100,000,000"]}],
            "definitions": [{"doc_id": "doc_b", "term": "Threshold Amount", "page": 1,
                             "has_formula": True, "excerpt": "Threshold Amount means $252.5 million."}],
            "overrides": [{"source_doc": "doc_b", "target_doc": "doc_a", "target_section": "7.02",
                           "page": 1, "excerpt": "Section 7.02 is hereby amended to $50 million."}],
            "debt_tables": [],
        },
    }
    pkt = pack_query_context({"doc_a": doc_a}, "Threshold Amount Section 7.02", state=state)
    assert pkt["overrides"] == []
    assert pkt["resolved_definitions"] == []
    assert "doc_b" not in pkt["text"]
    assert "$252.5 million" not in pkt["text"]
