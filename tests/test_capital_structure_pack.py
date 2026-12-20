"""Capital-structure persistence + pack slot tests ($0, hermetic).

Covers: IssuerState.capital_structure round-trip/omit/clone/old-schema
load, the 8KB compact_capital_schedule cap on a synthetic 200-tranche
schedule, the query-gated pack slot (byte-identical non-debt path,
<=1100 slot / <=6000 total on debt queries), and surface wiring via
stubbed sibling modules (lazy-import contract).
"""
from __future__ import annotations

import json
import sys
import types as _types

import pytest

from qleric.ingest.types import Document, Page
from qleric.state import (
    CAPITAL_STRUCTURE_MAX_BYTES, IssuerState, StateError,
    compact_capital_schedule, dumps_state, loads_state, new_state,
)
from qleric.surface import compile_docs
from qleric.synth.context import CAPITAL_STRUCTURE_SLOT_MAX_CHARS, pack_query_context


def _credit_doc() -> Document:
    p2 = (
        'ARTICLE I DEFINITIONS\n'
        'Section 1.01. Defined Terms. As used in this Agreement:\n'
        '"Consolidated EBITDA" means Consolidated Net Income plus interest, taxes, '
        'depreciation and amortization, plus pro forma cost savings not to exceed '
        '30% of Consolidated EBITDA in any Test Period.\n'
    )
    p3 = (
        "ARTICLE VII NEGATIVE COVENANTS\n"
        "Section 7.10. Financial Covenant. The Borrower shall not permit the "
        "Consolidated First Lien Net Leverage Ratio as of the last day of any "
        "fiscal quarter to be greater than 4.25:1.00, and debt headroom under "
        "the senior notes and notes payable shall be tested by Consolidated EBITDA.\n"
    )
    return Document(format="html", pages=[Page(number=2, text=p2), Page(number=3, text=p3)])


def _row(label="Term Loan B", amount=1000.0, **kw):
    row = {"label": label, "kind": "tranche", "amount": amount, "currency": "USD",
           "carrying_usd": amount, "secured_hint": "explicit_secured",
           "entity_group": "ParentCo", "period": "2025-12-31", "due_year": 2031}
    row.update(kw)
    return row


def _schedule(rows=None, **kw):
    sched = {
        "source": "debt_schedule",
        "rows": rows if rows is not None else [_row()],
        "printed_totals": [{"label": "Total debt", "amount": 1000, "currency": "USD",
                            "carrying_usd": 1000, "period": "2025-12-31",
                            "entity_group": "ParentCo", "is_carrying": False}],
        "periods": ["2025-12-31"],
        "reconciliations": [{"status": "EXACT_GROSS", "period": "2025-12-31",
                             "gross_tranches_sum": 1000, "printed_total": 1000,
                             "currency": "USD", "delta_usd": 0.0}],
    }
    sched.update(kw)
    return sched


def _state_with_cs(schedule=None) -> IssuerState:
    st = new_state("ACME")
    st.capital_structure["doc1"] = compact_capital_schedule(schedule or _schedule())
    return st


def _size(sched) -> int:
    return len(json.dumps(sched, sort_keys=True, ensure_ascii=False).encode("utf-8"))


# ---------------------------------------------------------------- state field

def test_capital_structure_omitted_when_empty_and_roundtrips():
    st = new_state("ACME")
    assert "capital_structure" not in st.to_dict()
    assert "capital_structure" not in dumps_state(st)

    st2 = _state_with_cs()
    text = dumps_state(st2)
    assert "capital_structure" in json.loads(text)
    rt = loads_state(text)
    assert rt.capital_structure == st2.capital_structure
    assert dumps_state(rt) == text  # bit-stable sorted-key round-trip


def test_capital_structure_loads_old_71_state_without_key():
    old = {"schema_version": "7.1", "issuer_id": "ACME", "filings": [],
           "statements": {}, "programs": {}, "facts": {}, "history": []}
    st = IssuerState.from_dict(old)
    assert st.capital_structure == {}
    assert st.schema_version == "7.1"


def test_capital_structure_malformed_fails_closed():
    for bad in (["not", "a", "dict"], "nope", 7):
        with pytest.raises(StateError):
            IssuerState.from_dict({"schema_version": "7.1", "capital_structure": bad})


def test_capital_structure_clone_does_not_alias():
    st = _state_with_cs()
    cl = st.clone()
    cl.capital_structure["doc1"]["rows"][0]["label"] = "MUTATED"
    cl.capital_structure["doc1"]["reconciliations"][0]["status"] = "MUTATED"
    assert st.capital_structure["doc1"]["rows"][0]["label"] == "Term Loan B"
    assert st.capital_structure["doc1"]["reconciliations"][0]["status"] == "EXACT_GROSS"


# ---------------------------------------------------------------- compaction

def test_compact_strips_forbidden_and_none_and_coerces():
    sched = _schedule(rows=[_row(label="X" * 120, bbox=[0, 0, 1, 1], html="<td>x</td>",
                                 raw="$1,000", page=9, page_number=9,
                                 carrying_usd=None, due_year=None,
                                 unexpected="drop me")],
                      reconciliations=[{"status": "EXACT_GROSS", "period": "2025-12-31",
                                        "bbox": [1, 2], "raw_value_note": {"page": 3, "keep": 1.0}}])
    out = compact_capital_schedule(sched)
    row = out["rows"][0]
    assert row["label"] == "X" * 80
    assert row["amount"] == 1000 and isinstance(row["amount"], int)
    assert "carrying_usd" not in row and "due_year" not in row
    for forbidden in ("bbox", "html", "raw", "page", "page_number", "unexpected"):
        assert forbidden not in row
    blob = json.dumps(out)
    assert "bbox" not in blob and "<td>" not in blob
    rec = out["reconciliations"][0]
    assert "bbox" not in rec and rec["raw_value_note"] == {"keep": 1}


def test_compact_cap_enforced_on_synthetic_200_tranches():
    rows = [_row(label=f"Tranche {i:03d} with a fairly long descriptive label",
                 amount=float(1000 + i)) for i in range(200)]
    rows.append(_row(label="In thousands, except share data", kind="meta", amount=None))
    sched = _schedule(rows=rows)
    assert _size(sched) > CAPITAL_STRUCTURE_MAX_BYTES  # genuinely oversize

    out = compact_capital_schedule(sched)
    assert _size(out) <= CAPITAL_STRUCTURE_MAX_BYTES == 8192
    # meta rows dropped first; tail rows dropped; head rows kept in order
    assert all(r.get("kind") != "meta" for r in out["rows"])
    assert 0 < len(out["rows"]) < 200
    assert [r["amount"] for r in out["rows"]] == list(range(1000, 1000 + len(out["rows"])))
    # reconciliations + printed totals survive intact (labels short here)
    assert out["reconciliations"] == compact_capital_schedule(_schedule())["reconciliations"] or \
        out["reconciliations"][0]["status"] == "EXACT_GROSS"
    assert out["printed_totals"][0]["amount"] == 1000
    assert "Total debt".startswith(out["printed_totals"][0]["label"])
    # deterministic
    assert compact_capital_schedule(sched) == out


def test_compact_cap_counts_utf8_bytes():
    rows = [_row(label="Tranche café ☕ " + "é" * 60, amount=float(i)) for i in range(120)]
    out = compact_capital_schedule(_schedule(rows=rows))
    assert _size(out) <= 8192


# ---------------------------------------------------------------- pack gate

def test_pack_non_debt_query_byte_identical_with_and_without_cs():
    docs = [("credit_base", _credit_doc())]
    q = "What does the EBITDA definition say about footnotes?"
    with_cs = pack_query_context(docs, q, state=_state_with_cs())
    without_cs = pack_query_context(docs, q, state=new_state("ACME"))
    assert with_cs["text"] == without_cs["text"]
    assert with_cs["capital_structure"] == []
    assert "## Capital Structure" not in with_cs["text"]


def test_pack_gate_word_boundaries():
    docs = [("credit_base", _credit_doc())]
    st = _state_with_cs()
    # footnotes must NOT trip 'notes'
    pkt = pack_query_context(docs, "What do the footnotes say about §7.10?", state=st)
    assert pkt["capital_structure"] == []
    # 'the notes' / maturity extension DO trip
    for q in ("How much senior notes headroom is available?",
              "May the maturity extension be granted without consent?"):
        pkt = pack_query_context(docs, q, state=st)
        assert pkt["capital_structure"], q
        assert "## Capital Structure" in pkt["text"]


def test_pack_debt_query_slot_deducted_and_definition_survives():
    docs = [("credit_base", _credit_doc())]
    rows = [_row(label=f"Senior Secured Term Loan Tranche {i} long label",
                 amount=float(1000 * (i + 1))) for i in range(30)]
    st = _state_with_cs(_schedule(rows=rows))
    q = "What debt leverage headroom is permitted under the Consolidated EBITDA definition?"
    pkt = pack_query_context(docs, q, state=st, max_chars=6000)
    assert pkt["char_len"] == len(pkt["text"]) <= 6000
    assert pkt["capital_structure"]
    text = pkt["text"]
    slot = text.split("## Capital Structure", 1)[1].split("\n## ", 1)[0]
    assert len("## Capital Structure" + slot) <= CAPITAL_STRUCTURE_SLOT_MAX_CHARS == 1100
    assert "EXACT_GROSS" in text
    assert "Senior Secured Term Loan Tranche 0" in text
    # slot placed early; the strong definition hit is not amputated
    assert text.index("## Capital Structure") < text.index("## Referenced Definitions") \
        if "## Referenced Definitions" in text else True
    assert "Consolidated EBITDA" in pkt["resolved_definitions"]
    assert "Consolidated EBITDA" in text


def test_pack_debt_query_without_cs_falls_back_no_invented_rows():
    docs = [("credit_base", _credit_doc())]
    q = "What is the maximum debt leverage headroom?"
    pkt = pack_query_context(docs, q, state=new_state("ACME"))
    assert pkt["capital_structure"] == []
    assert "## Capital Structure" not in pkt["text"]
    assert pkt["char_len"] <= 6000


# ---------------------------------------------------------------- surface wiring

def _stub_siblings(monkeypatch, extract=None, reconcile=None):
    ds = _types.ModuleType("qleric.debt_schedule")
    ds.extract_capital_structure = extract or (  # type: ignore[attr-defined]
        lambda tbls, claims=None, *, types=None, headings=None: {
            "source": "debt_schedule", "rows": [_row(bbox=[0, 0, 9, 9])],
            "tranches": [_row()], "printed_totals": _schedule()["printed_totals"],
            "periods": ["2025-12-31"]})
    dr = _types.ModuleType("qleric.debt_recon")
    dr.reconcile_capital_structure = reconcile or (  # type: ignore[attr-defined]
        lambda rows, printed, *, tolerance=None: {
            "status": "EXACT_GROSS", "delta_usd": 0.0, "delta_native": 0.0,
            "gross_tranches_sum": 1000, "printed_total": 1000, "currency": "USD"})
    monkeypatch.setitem(sys.modules, "qleric.debt_schedule", ds)
    monkeypatch.setitem(sys.modules, "qleric.debt_recon", dr)


def test_surface_compile_stores_compacted_schedule_and_recon(monkeypatch):
    _stub_siblings(monkeypatch)
    res = compile_docs([("credit_base", _credit_doc())], issuer_id="ACME")
    assert res["ok"], res
    st = IssuerState.from_dict(res["state"])
    sched = st.capital_structure["credit_base"]
    assert sched["source"] == "debt_schedule"
    assert sched["rows"][0]["label"] == "Term Loan B"
    assert "bbox" not in sched["rows"][0]  # compacted on the way in
    assert _size(sched) <= 8192
    rec = sched["reconciliations"][0]
    assert rec["period"] == "2025-12-31" and rec["status"] == "EXACT_GROSS"


def test_surface_compile_no_debt_schedule_leaves_field_empty(monkeypatch):
    _stub_siblings(monkeypatch, extract=lambda *a, **k: {
        "source": "no_table_detected", "rows": [], "tranches": [],
        "printed_totals": [], "periods": []})
    res = compile_docs([("credit_base", _credit_doc())], issuer_id="ACME")
    assert res["ok"], res
    st = IssuerState.from_dict(res["state"])
    assert st.capital_structure == {}
    assert "capital_structure" not in st.to_dict()


def test_surface_extractor_failure_does_not_break_non_debt_compile(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("weird filing shape")

    _stub_siblings(monkeypatch, extract=boom)
    res = compile_docs([("credit_base", _credit_doc())], issuer_id="ACME")
    assert res["ok"], res
    st = IssuerState.from_dict(res["state"])
    assert st.capital_structure == {}
