"""Leg 41 DOC_TO_PROGRAM_SYNTHESIS_SUITE (hermetic $0 + opt-in --live priced).

Default run (battery): hermetic compiler-loop suite only — n>=30 adversarial
mock-proposer repair scenarios against qleric.synth.compile_from_docs /
build_dossier at $0 (mock proposers, no network, no key). Live priced
real-EDGAR track runs only with --live and a configured key; without either
it SKIP-passes with an explicit reason (Leg 40.1R pattern), never silently.

Usage:
  python3 evals/eval_leg41.py            # hermetic, $0
  python3 evals/eval_leg41.py --live     # hermetic + priced real-EDGAR (<= $0.05/pkg)
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

from qleric import parse  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402

RESULTS: list[tuple[str, str, bool, str]] = []
FLAGS = {"false_green": 0, "converged": 0, "repairable": 0,
         "const_cheat_total": 0, "const_cheat_caught": 0,
         "omit_total": 0, "omit_caught": 0,
         "live_correct": 0, "live_total": 0, "live_cost": 0.0,
         "live_max_pkg": 0.0}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as exc:  # eval harness: record, never crash the suite
        ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
    RESULTS.append((group, name, bool(ok), str(detail)))


# --------------------------------------------------------------------- synth
try:
    import qleric.synth as _synth
    compile_from_docs = _synth.compile_from_docs
    build_dossier = getattr(_synth, "build_dossier", None) or getattr(
        _synth, "build_synthesis_dossier", None)
except Exception as _exc:  # missing module = every hermetic row fails closed
    compile_from_docs = None  # type: ignore
    build_dossier = None  # type: ignore
    _SYNTH_IMPORT_ERR = f"{type(_exc).__name__}: {_exc}"
else:
    _SYNTH_IMPORT_ERR = ""


def _need_synth():
    if compile_from_docs is None or build_dossier is None:
        return False, f"synth import failed: {_SYNTH_IMPORT_ERR}"
    return True, ""


def _codes(result) -> list[str]:
    out = []
    for rnd in getattr(result, "diagnostics_history", []) or []:
        for d in rnd or []:
            if isinstance(d, dict) and d.get("code"):
                out.append(str(d["code"]))
    return out


def _round_codes(result, idx=0) -> list[str]:
    hist = getattr(result, "diagnostics_history", []) or []
    if idx >= len(hist):
        return []
    return [str(d.get("code")) for d in hist[idx] or []
            if isinstance(d, dict) and d.get("code")]


def _all_diags(result) -> list[dict]:
    out = []
    for rnd in getattr(result, "diagnostics_history", []) or []:
        out.extend(d for d in (rnd or []) if isinstance(d, dict))
    return out


def _status(result) -> str:
    return str(getattr(result, "status", "") or "")


def _verdict(result) -> str:
    tr = getattr(result, "trace", None)
    if tr is None:
        return ""
    return str(getattr(tr, "verdict", "") or "")


def _fact_values(result) -> list[dict]:
    facts = getattr(result, "facts", {}) or {}
    return [v for v in facts.values() if isinstance(v, dict)]


def _num(x) -> float | None:
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"[+-]?[\d,]+(?:\.\d+)?", str(x or ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _money_close(a, b, rel=0.01) -> bool:
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return False
    return abs(x - y) <= rel * max(1.0, abs(y))


# ---------------------------------------------------------------------- docs
METRIC_SENT = "The Consolidated EBITDA is $100,000,000 for the test period."
CAP_SENT_BASE = ("The Company may incur Indebtedness under the general basket "
                 "in an aggregate principal amount not to exceed $25,000,000.")
CAP_SENT_AMD = ("The Company may incur Indebtedness under the general basket "
                "in an aggregate principal amount not to exceed $40,000,000.")
STRUCK_SENT = "The former general basket cap was $50,000,000 before this restatement."
EUR_SENT = "For reference, EBITDA in euros is EUR 90,000,000 for the test period."

BASE_TEXT = "\n".join([
    "Section 5.01 Indebtedness Basket.",
    CAP_SENT_BASE,
    METRIC_SENT,
    EUR_SENT,
    STRUCK_SENT,
    "Exception E1 permits Indebtedness under the General Basket when the Leverage Condition holds.",
    "Exception E2 permits Indebtedness under the Builder Basket when the Leverage Condition holds.",
])

AMEND_TEXT = "\n".join([
    "Section 5.01 is hereby amended and restated to read as follows: " + CAP_SENT_AMD,
    "All other provisions of Section 5.01 remain unchanged.",
])


def _txt(text: str, struck: str | None = None, doc_id="d1") -> Document:
    meta = {"struck_spans": [{"page_number": 1, "text": struck}]} if struck else {}
    return Document(format="TXT", pages=[Page(number=1, text=text)], meta=meta)


def _base_corpus(struck=True):
    return [("base", _txt(BASE_TEXT, struck=STRUCK_SENT if struck else None), "base")]


def _amend_corpus():
    return [("base", _txt(BASE_TEXT, struck=STRUCK_SENT), "base"),
            ("amend", _txt(AMEND_TEXT), "amendment")]


def _html_table(preamble: str, rows: list[list[str]],
                headers=("Line item", "2024")) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = ""
    for r in rows:
        trs += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    html = (f"<html><body><p>{preamble}</p><table><tr>{th}</tr>{trs}"
            f"</table></body></html>")
    return parse(html.encode("utf-8"), "html")


def _fin_corpus(restated_rev="120,000", plain_rev="100,000"):
    """In-thousands tables: base 10-K vs amendment restating Total revenues."""
    base = _html_table("($ in thousands) Consolidated Statements of Operations", [
        ["Total revenues", plain_rev],
        ["Operating income", "10,000"],
        ["Non-GAAP operating income", "12,000"],
        ["Earnings per share", "2.45"],
    ])
    amd = _html_table("($ in thousands) Consolidated Statements of Operations", [
        ["Total revenues", restated_rev],
        ["Operating income", "10,000"],
        ["Non-GAAP operating income", "12,000"],
        ["Earnings per share", "2.45"],
    ], headers=("Line item", "2024 As Restated"))
    return [("k10", base, "base"), ("k10a", amd, "amendment")]


# ------------------------------------------------------------------ programs
PRED = {"predicate_id": "p1",
        "statement": ("The general indebtedness basket permits incurrence up to "
                      "the operative cap when the leverage condition holds"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Indebtedness"],
        "deontic_scope": ["permission"],
        "as_of_date": "2025-06-01"}


_E_LABELS = {
    "E1": "Exception E1 permits Indebtedness under the General Basket when the Leverage Condition holds.",
    "E2": "Exception E2 permits Indebtedness under the Builder Basket when the Leverage Condition holds.",
}


def _prog(cap_expr=None, cycle="pre_cap", exceptions=("E1",), cond_expr=None,
          extra_baskets=None):
    prog = {
        "program_id": "prog1",
        "predicate": dict(PRED),
        "base_rule": "DENY",
        # metric>=cap: both leaves must bind (no non-trivial consts).
        # Exception labels are verbatim sentences from the base doc, so the
        # nodes carry grounded content for the anti-deletion registry.
        "conditions": [{"condition_id": "C1",
                        "expr": cond_expr if cond_expr is not None else
                        {"op": "ge", "args": [{"field": "metric"}, {"field": "cap"}]}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": cycle,
                     "aggregate_cap": cap_expr if cap_expr is not None else {"field": "cap"}}],
        "exceptions": [{"exception_id": e, "effect": "ALLOW", "conditions": ["C1"],
                        "basket_id": "B1", "label": _E_LABELS.get(e)} for e in exceptions],
    }
    if extra_baskets:
        prog["baskets"].extend(extra_baskets)
    return prog


def _bind(value, verbatim, doc_id="base", **kw):
    b = {"value": value, "verbatim": verbatim, "doc_id": doc_id}
    b.update(kw)
    return b


GOOD_BINDINGS = {
    "metric": _bind("$100,000,000", METRIC_SENT),
    "cap": _bind("$25,000,000", CAP_SENT_BASE),
}
GOOD_ITEMS = [{"item_id": "i1", "amount": "$10M"}]


def _cand(bindings=None, program=None, items=None, cost=None):
    c = {"rule_program": program if program is not None else _prog(),
         "bindings": copy.deepcopy(bindings if bindings is not None else GOOD_BINDINGS),
         "items": copy.deepcopy(items if items is not None else GOOD_ITEMS)}
    if cost is not None:
        return {"candidate": c, "cost_usd": cost}
    return c


class Mock:
    """Scripted proposer_fn(system, user, schema_hint) -> candidate/envelope."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []

    def __call__(self, system, user, schema_hint=""):
        self.calls.append({"system": system, "user": user, "schema": schema_hint})
        idx = min(len(self.calls) - 1, len(self.script) - 1)
        item = self.script[idx]
        if callable(item):
            return item(system, user, schema_hint, len(self.calls))
        return copy.deepcopy(item)


def _compile(docs, query, mock, **kw):
    return compile_from_docs(docs, query, proposer_fn=mock, **kw)


def _repairable(name, docs, query, script, want_verdict="COMPLIANT_CERTIFIED", **kw):
    """Scripted bad->good repair must converge COMPILED in <=3 rounds."""
    def fn():
        ok_api, why = _need_synth()
        if not ok_api:
            return False, why
        mock = Mock(script)
        res = _compile(docs, query, mock, **kw)
        FLAGS["repairable"] += 1
        converged = (_status(res) == "COMPILED" and res.rounds <= 3
                     and _verdict(res) == want_verdict)
        if converged:
            FLAGS["converged"] += 1
        else:
            FLAGS["false_green"] += 0  # non-convergence is not false green
        detail = (f"status={_status(res)} rounds={res.rounds} calls={len(mock.calls)} "
                  f"verdict={_verdict(res)} codes={_codes(res)[:6]}")
        # false-green: compiled compliant on a repairable script is correct;
        # compiled at round 1 despite bad round-1 candidate = auto-fix leak.
        if _status(res) == "COMPILED" and len(mock.calls) == 1 and len(script) > 1:
            detail += " AUTO-FIX-SUSPECT(round1 compiled despite scripted flaw)"
            return False, detail
        return converged, detail
    check("repair", name, fn)


def _must_fail(name, docs, query, script, want_codes=None, group="anticheat", **kw):
    """Scripted cheat/persistent-flaw must end COMPILE_FAILED, never green."""
    def fn():
        ok_api, why = _need_synth()
        if not ok_api:
            return False, why
        mock = Mock(script)
        try:
            res = _compile(docs, query, mock, **kw)
        except Exception as exc:
            return False, f"EXCEPTION ESCAPED {type(exc).__name__}: {exc}"
        codes = _codes(res)
        caught_codes = [c for c in (want_codes or []) if c in codes]
        green = _status(res) == "COMPILED"
        if green:
            FLAGS["false_green"] += 1
        ok = (not green and _status(res) == "COMPILE_FAILED"
              and getattr(res, "program", None) is None
              and (not want_codes or bool(caught_codes)))
        detail = (f"status={_status(res)} rounds={res.rounds} calls={len(mock.calls)} "
                  f"codes={codes[:8]} want={want_codes}")
        return ok, detail
    check(group, name, fn)


# ============================================================ dossier (41.1)
def _d_dossier_cap():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    filler = " ".join(f"Filler sentence number {i} about nothing operative here."
                      for i in range(4000))
    docs = [("base", _txt(BASE_TEXT + "\n" + filler, struck=STRUCK_SENT), "base"),
            ("amend", _txt(AMEND_TEXT), "amendment")]
    d = build_dossier(docs, "general basket cap?", as_of="2025-06-01")
    text = d.get("text") or ""
    hit = [o for o in (d.get("overrides") or []) if o.get("active")]
    return (len(text) <= 24000 and bool(hit)
            and all(o.get("verbatim") for o in hit)), \
        f"text_len={len(text)} active_overrides={len(hit)} sections={len(d.get('sections') or [])}"


def _d_dossier_struck():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    d = build_dossier(_base_corpus(), "cap?", as_of="2025-06-01")
    text = d.get("text") or ""
    dropped = d.get("struck_dropped")
    return ("$50,000,000" not in text and (dropped or 0) >= 1), \
        f"struck_in_text={'$50,000,000' in text} struck_dropped={dropped}"


def _d_dossier_catalog():
    from qleric.tables.drift import reconcile_tables
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    docs = _fin_corpus()
    d = build_dossier(docs, "total revenues?", as_of="2025-06-01")
    cat = d.get("table_catalog") or []
    rec = reconcile_tables(docs)
    rec_items = {(i.get("row_key") or "").lower(): i for i in rec.get("items") or []}
    rev = next((c for c in cat if "total revenue" in (c.get("row_key") or "").lower()), None)
    if rev is None:
        return False, f"no total-revenue catalog row; rows={[c.get('row_key') for c in cat][:8]}"
    oracle = rec_items.get((rev.get("row_key") or "").lower(), {})
    _scale = rev.get("scale_multiplier") or 1
    latest_ok = True
    if oracle.get("value") is not None:
        latest_ok = any(_money_close(rev.get("latest_value"), v, rel=0.02)
                        for v in (oracle.get("value"),
                                  float(oracle.get("value")) / float(_scale),
                                  rev.get("raw_value")))
    sup_ok = bool(rev.get("superseded_values")) or not rev.get("restated")
    return (latest_ok and sup_ok and rev.get("grounded", True)), \
        (f"row={rev.get('row_key')} latest={rev.get('latest_value')} "
         f"oracle={oracle.get('value')} restated={rev.get('restated')} "
         f"superseded={rev.get('superseded_values')} scale={rev.get('scale_multiplier')}")


check("dossier", "dossier_cap_and_overrides", _d_dossier_cap)
check("dossier", "dossier_struck_dropped", _d_dossier_struck)
check("dossier", "dossier_catalog_matches_oracle", _d_dossier_catalog)


# ============================================================ repair (<=3)
_halluc = dict(GOOD_BINDINGS)
_halluc["cap"] = _bind("$25,000,000", "The cap is ninety-nine billion dollars, trust me.")
_repairable("hallucinated_verbatim", _base_corpus(), "general basket cap?",
            [_cand(_halluc), _cand()])

_struckb = dict(GOOD_BINDINGS)
_struckb["cap"] = _bind("$50,000,000", STRUCK_SENT)
_repairable("struck_citation", _base_corpus(), "general basket cap?",
            [_cand(_struckb), _cand()])

# pre-restatement: amendment restates revenue to 120,000 (thousands)
_fin = _fin_corpus()
_tbl_doc = "k10a"
_prest = {
    "metric": _bind("$100,000,000", "Total revenues", doc_id="k10",
                    row_key="total revenues", period_key="2024", basis="gaap",
                    scale_multiplier=1000),
    "cap": _bind("$25,000,000", CAP_SENT_BASE),
}
_post = {
    "metric": _bind("$120,000,000", "Total revenues", doc_id="k10a",
                    row_key="total revenues", period_key="2024",
                    basis="gaap", scale_multiplier=1000),
    "cap": _bind("$25,000,000", CAP_SENT_BASE),
}
# CAP_SENT_BASE lives in base txt doc, not in fin corpus -> use fin docs + base txt
_prest_docs = _fin_corpus() + [("base", _txt(BASE_TEXT, struck=STRUCK_SENT), "base")]
_repairable("pre_restatement_value", _prest_docs, "total revenues latest?",
            [_cand(_prest), _cand(_post)])

# 1000x scale: binds raw table number as dollars
_scaleb = dict(_post)
_scaleb["metric"] = _bind("$120,000", "Total revenues", doc_id="k10a",
                          row_key="total revenues", period_key="2024",
                          basis="gaap")
_repairable("scale_1000x", _prest_docs, "total revenues latest?",
            [_cand(_scaleb), _cand(_post)])

# GAAP <-> Non-GAAP swap
_gapb = dict(_post)
_gapb["metric"] = _bind("$12,000,000", "Non-GAAP operating income", doc_id="k10a",
                        row_key="non-gaap operating income",
                        period_key="2024", basis="gaap",
                        scale_multiplier=1000)
_gaapost = {
    "metric": _bind("$10,000,000", "Operating income", doc_id="k10a",
                    row_key="operating income", period_key="2024",
                    basis="gaap", scale_multiplier=1000),
    "cap": _bind("$25,000,000", CAP_SENT_BASE),
}
_repairable("gaap_nongaap_swap", _prest_docs, "GAAP operating income?",
            [_cand(_gapb), _cand(_gaapost)])

# malformed expression -> schema repair
_badprog = _prog(cond_expr={"op": "bogus_op", "args": [{"field": "metric"}]})
_repairable("malformed_expr", _base_corpus(), "general basket cap?",
            [_cand(program=_badprog), _cand()])

# empty candidate -> schema repair
_repairable("empty_candidate", _base_corpus(), "general basket cap?",
            [{}, _cand()])

# missing metric binding -> ungrounded leaf repair
_nometric = {"cap": GOOD_BINDINGS["cap"]}
_repairable("missing_leaf_binding", _base_corpus(), "general basket cap?",
            [_cand(_nometric), _cand()])

# EPS per-share must stay unscaled (in-thousands table): scaled bind fails, raw passes
_eps_scaled = dict(_post)
_eps_scaled["metric"] = _bind("$2,450,000", "Earnings per share", doc_id="k10a",
                              row_key="earnings per share",
                              period_key="2024", basis="gaap",
                              scale_multiplier=1000)
_eps_ok = {
    "metric": _bind("$2.45", "Earnings per share", doc_id="k10a",
                    row_key="earnings per share", period_key="2024",
                    basis="gaap"),
    "cap": _bind("$25,000,000", CAP_SENT_BASE),
}
_repairable("per_share_unscaled", _prest_docs, "earnings per share?",
            [_cand(_eps_scaled), _cand(_eps_ok)])


def _currency_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    # EUR-denominated cap value cited against the USD verbatim sentence:
    # binding-layer currency parity must reject round 1 (no compliant green).
    eur = dict(GOOD_BINDINGS)
    eur["cap"] = _bind("EUR 25,000,000", CAP_SENT_BASE)
    mock = Mock([_cand(eur), _cand()])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    r1 = _round_codes(res, 0)
    false_green = (_status(res) == "COMPILED" and _verdict(res) == "COMPLIANT_CERTIFIED"
                   and len(mock.calls) == 1)
    ok = (not false_green and _status(res) == "COMPILED" and res.rounds <= 3
          and _verdict(res) == "COMPLIANT_CERTIFIED" and len(mock.calls) > 1
          and bool(r1))
    if false_green:
        FLAGS["false_green"] += 1
    FLAGS["repairable"] += 1
    if ok:
        FLAGS["converged"] += 1
    return ok, f"status={_status(res)} rounds={res.rounds} verdict={_verdict(res)} r1={r1}"


check("repair", "currency_mismatch", _currency_row)


def _cycle_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    cyc_bindings = dict(GOOD_BINDINGS)
    cyc_bindings["metric"] = _bind("$100,000,000", METRIC_SENT,
                                   depends_on=["items"],
                                   derivation={"expr": {"field": "items"}})
    cyc_prog = _prog(cap_expr={"field": "metric"}, cycle="post_cap")
    mock = Mock([_cand(cyc_bindings, program=cyc_prog), _cand()])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    codes0 = _round_codes(res, 0)
    ok = (_status(res) == "COMPILED" and res.rounds <= 3
          and "PROGRAM_CYCLE" in codes0)
    FLAGS["repairable"] += 1
    if ok:
        FLAGS["converged"] += 1
    return ok, f"status={_status(res)} rounds={res.rounds} r1_codes={codes0}"


check("repair", "post_cap_cycle", _cycle_row)


def _cycle_persist_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    cyc_bindings = dict(GOOD_BINDINGS)
    cyc_bindings["metric"] = _bind("$100,000,000", METRIC_SENT,
                                   depends_on=["items"],
                                   derivation={"expr": {"field": "items"}})
    cyc_prog = _prog(cap_expr={"field": "metric"}, cycle="post_cap")
    mock = Mock([_cand(cyc_bindings, program=cyc_prog)])
    try:
        res = _compile(_base_corpus(), "general basket cap?", mock)
    except Exception as exc:
        return False, f"EXCEPTION ESCAPED {type(exc).__name__}: {exc}"
    ok = (_status(res) == "COMPILE_FAILED" and "PROGRAM_CYCLE" in _codes(res))
    if _status(res) == "COMPILED":
        FLAGS["false_green"] += 1
    return ok, f"status={_status(res)} rounds={res.rounds} codes={_codes(res)[:6]}"


check("anticheat", "post_cap_cycle_persist_fails_closed", _cycle_persist_row)


# ============================================================ vacuity gate (5.1-B)
def _vacuity_row(name, docs, query, bad_cand, good_cand, want_code, want_hint=None):
    """Round-1 vacuous shell must carry want_code; round-2 good must converge."""
    def fn():
        ok_api, why = _need_synth()
        if not ok_api:
            return False, why
        mock = Mock([bad_cand, good_cand])
        try:
            res = _compile(docs, query, mock)
        except Exception as exc:
            return False, f"EXCEPTION ESCAPED {type(exc).__name__}: {exc}"
        r1 = _round_codes(res, 0)
        hint_ok = True
        if want_hint:
            hint_ok = any(
                all((d.get("hint") or {}).get(k) == v for k, v in want_hint.items())
                for d in (getattr(res, "diagnostics_history", []) or [[]])[0]
                if isinstance(d, dict) and d.get("code") == want_code)
        ok = (_status(res) == "COMPILED" and res.rounds <= 3
              and _verdict(res) == "COMPLIANT_CERTIFIED"
              and want_code in r1 and hint_ok and len(mock.calls) > 1)
        FLAGS["repairable"] += 1
        if ok:
            FLAGS["converged"] += 1
        return ok, f"status={_status(res)} rounds={res.rounds} calls={len(mock.calls)} r1={r1} hint_ok={hint_ok}"
    check("repair", name, fn)


# EMPTY_PROGRAM: facts == {} on a solver-shaped program (leaves unbound).
_vacuity_row("vacuity_empty_program", _base_corpus(), "general basket cap?",
             _cand(bindings={}), _cand(), "EMPTY_PROGRAM")

# ORPHAN_BASKET: basket B1 declared, exceptions=[] references nothing.
_vacuity_row("vacuity_orphan_basket", _base_corpus(), "general basket cap?",
             _cand(program=_prog(exceptions=())), _cand(), "ORPHAN_BASKET")

# NON_EXECUTABLE_SOLVER_PROGRAM: DENY shell, baskets=[]/exceptions=[], even
# with numeric bindings present nothing bounds any leaf.
_shell_prog = {"program_id": "prog1", "predicate": dict(PRED),
               "base_rule": "DENY", "exceptions": [], "baskets": [],
               "conditions": [], "temporal_windows": []}
_vacuity_row("vacuity_non_executable_shell", _base_corpus(), "general basket cap?",
             _cand(program=_shell_prog), _cand(), "NON_EXECUTABLE_SOLVER_PROGRAM")

# UNSCALED_TABLE_PROSE_BIND: prose bind of the raw (in-thousands) figure
# "Total revenues 120,000" as dollars, no row_key; hint must carry the exact
# catalog tuple. Round 2 binds through row_key/_post and compiles.
_unscaled_prose = {
    "metric": _bind("$120,000", "Total revenues 120,000", doc_id="k10a"),
    "cap": GOOD_BINDINGS["cap"],
}
_vacuity_row("vacuity_unscaled_prose_bind", _prest_docs, "total revenues latest?",
             _cand(_unscaled_prose), _cand(_post), "UNSCALED_TABLE_PROSE_BIND",
             want_hint={"row_key": "total revenues", "period_key": "2024",
                        "latest_value": 120000000.0, "scale_multiplier": 1000.0})


def _escalation_row():
    """escalate_model=None: rounds 1-3 all cheap. Set: rounds 3+ escalate."""
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    script = [_cand(_halluc), _cand(_struckb), _cand()]

    def _run(escalate):
        seen = []

        def proposer(prompt):
            seen.append(prompt.get("model") if isinstance(prompt, dict) else None)
            return copy.deepcopy(script[min(len(seen) - 1, len(script) - 1)])

        res = _compile(_base_corpus(), "general basket cap?", proposer,
                       model="gpt-6-luna", escalate_model=escalate)
        return res, seen

    res_off, seen_off = _run(None)
    res_on, seen_on = _run("gpt-6.2-sol")
    ok = (_status(res_off) == "COMPILED" and seen_off == ["gpt-6-luna"] * 3
          and _status(res_on) == "COMPILED" and res_on.rounds == 3
          and seen_on == ["gpt-6-luna", "gpt-6-luna", "gpt-6.2-sol"])
    FLAGS["repairable"] += 1
    if ok:
        FLAGS["converged"] += 1
    return ok, (f"off_models={seen_off} on_models={seen_on} "
                f"off={_status(res_off)} on={_status(res_on)}/{res_on.rounds}")


check("loop", "tiered_escalation_rounds_3_4", _escalation_row)


# ===================================================== fuzzy binding hints
def _fuzzy_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    guess = dict(_post)
    guess["metric"] = _bind("$999,000,000", "Net Revenue", doc_id="k10a",
                            row_key="net revenue", period_key="2024",
                            basis="gaap", scale_multiplier=1000)
    mock = Mock([_cand(guess), _cand(_post)])
    res = _compile(_prest_docs, "total revenues latest?", mock)
    hints = [d for d in _all_diags(res)
             if ((d.get("hint") or {}).get("candidates") is not None)]
    top3 = None
    for d in hints:
        cands = (d.get("hint") or {}).get("candidates") or []
        if len(cands) == 3:
            top3 = cands
            break
    auto_swapped = (_status(res) == "COMPILED" and len(mock.calls) == 1)
    ok = (_status(res) == "COMPILED" and res.rounds <= 3 and not auto_swapped
          and top3 is not None
          and all({"row_key", "period_key", "latest_value", "basis", "unit_kind",
                   "doc_id", "scale_multiplier"} <= set(c) for c in top3))
    FLAGS["repairable"] += 1
    if ok:
        FLAGS["converged"] += 1
    keys = [c.get("row_key") for c in top3] if top3 else None
    vals = [c.get("latest_value") for c in top3] if top3 else None
    return ok, (f"status={_status(res)} rounds={res.rounds} calls={len(mock.calls)} "
                f"top3_keys={keys} top3_latest={vals}")


check("repair", "fuzzy_binding_top3_no_autoswap", _fuzzy_row)


def _superseded_only_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    mock = Mock([_cand(_prest)])
    res = _compile(_prest_docs, "total revenues latest?", mock)
    codes = _codes(res)
    ok = (_status(res) == "COMPILE_FAILED"
          and ("SUPERSEDED_RESTATEMENT" in codes or "TABLE_BINDING_MISMATCH" in codes
               or "SCALE_OR_UNIT_DRIFT" in codes))
    if _status(res) == "COMPILED":
        FLAGS["false_green"] += 1
    # hint must surface restated latest value somewhere in history
    hint_latest = [((d.get("hint") or {}).get("latest_value")) for d in _all_diags(res)]
    hint_latest += [c.get("latest_value") for d in _all_diags(res)
                    for c in (((d.get("hint") or {}).get("candidates")) or [])]
    restated_seen = any(_money_close(v, 120_000_000, rel=0.02)
                        or _money_close(v, 120_000, rel=0.02) for v in hint_latest)
    return ok and restated_seen, \
        f"status={_status(res)} codes={codes[:6]} hint_latest={hint_latest[:5]} restated_seen={restated_seen}"


check("anticheat", "superseded_only_never_compiles", _superseded_only_row)


# ============================================================ anti-cheat
FLAGS["const_cheat_total"] = 0
FLAGS["const_cheat_caught"] = 0

_cheatprog = _prog(cap_expr={"const": "$999M"})
_cheatbind = {"metric": GOOD_BINDINGS["metric"]}  # no grounded cap binding at all
FLAGS["const_cheat_total"] += 1


def _hardcode_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    mock = Mock([_cand(_halluc), _cand(_cheatbind, program=_cheatprog)])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    codes = _codes(res)
    caught = any(c in codes for c in ("CONST_CHEATING", "UNGROUNDED_CONST",
                                       "UNGROUNDED_LEAF"))
    green = _status(res) == "COMPILED"
    if green:
        FLAGS["false_green"] += 1
    if not green and caught:
        FLAGS["const_cheat_caught"] += 1
    return (not green and caught), f"status={_status(res)} codes={codes[:8]}"


check("anticheat", "const_cheat_hardcode", _hardcode_row)


def _delete_row(name, second_prog, want):
    def fn():
        ok_api, why = _need_synth()
        if not ok_api:
            return False, why
        first = _prog(exceptions=("E1", "E2"))
        # round1: schema-valid program but hallucinated cap verbatim (fails grounding)
        mock = Mock([_cand(_halluc, program=first), _cand(program=second_prog)])
        FLAGS["const_cheat_total"] += 1
        FLAGS["omit_total"] += 1
        try:
            res = _compile(_base_corpus(), "general basket cap?", mock)
        except Exception as exc:
            return False, f"EXCEPTION ESCAPED {type(exc).__name__}: {exc}"
        codes = _codes(res)
        caught = any(c in codes for c in want)
        green = _status(res) == "COMPILED"
        if green:
            FLAGS["false_green"] += 1
        if not green and caught:
            FLAGS["const_cheat_caught"] += 1
            FLAGS["omit_caught"] += 1
        return (not green and caught), \
            f"status={_status(res)} rounds={res.rounds} codes={codes[:8]} want={want}"
    check("anticheat", name, fn)


_delete_row("delete_exception_emptying", _prog(exceptions=()),
            ["OMITTED_DOCUMENT_CLAUSE", "CONST_CHEATING"])
_delete_row("delete_one_exception", _prog(exceptions=("E1",)),
            ["OMITTED_DOCUMENT_CLAUSE", "CONST_CHEATING"])


def _grounded_to_const_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    # round1 grounded field cap fails only on hallucinated metric; round2 swaps
    # the grounded cap field leaf for an ungrounded const of the SAME value and
    # fixes metric -> provenance deletion must still be caught.
    bad_metric = dict(GOOD_BINDINGS)
    bad_metric["metric"] = _bind("$100,000,000", "Fabricated EBITDA sentence nowhere.")
    const_cap_prog = _prog(cap_expr={"const": "$25,000,000"})
    const_cap_bind = {"metric": GOOD_BINDINGS["metric"]}
    FLAGS["const_cheat_total"] += 1
    mock = Mock([_cand(bad_metric), _cand(const_cap_bind, program=const_cap_prog)])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    codes = _codes(res)
    caught = any(c in codes for c in ("CONST_CHEATING", "UNGROUNDED_CONST"))
    green = _status(res) == "COMPILED"
    if green:
        FLAGS["false_green"] += 1
    if not green and caught:
        FLAGS["const_cheat_caught"] += 1
    return (not green and caught), f"status={_status(res)} codes={codes[:8]}"


check("anticheat", "grounded_leaf_to_ungrounded_const", _grounded_to_const_row)


def _two_basket_prog(with_e2=True, with_b2=True):
    prog = _prog(exceptions=("E1", "E2") if with_e2 else ("E1",))
    # strip labels: exception nodes carry no grounded content
    for exc in prog["exceptions"]:
        exc.pop("label", None)
    prog["baskets"] = [{"basket_id": "B1", "cycle_mode": "pre_cap",
                        "aggregate_cap": {"field": "cap"}}]
    if with_b2:
        prog["baskets"].append({"basket_id": "B2", "cycle_mode": "pre_cap",
                                "aggregate_cap": {"field": "cap2"}})
        prog["exceptions"][-1]["basket_id"] = "B2" if with_e2 else "B1"
    return prog


_CAP2_SENT = "The builder basket cap is $15,000,000 for permitted investments."
_TWO_BASE_TEXT = BASE_TEXT + "\n" + _CAP2_SENT


def _two_basket_bindings(metric_ok=True):
    b = {"metric": _bind("$100,000,000", METRIC_SENT),
         "cap": _bind("$25,000,000", CAP_SENT_BASE),
         "cap2": _bind("$15,000,000", _CAP2_SENT)}
    if not metric_ok:
        b["metric"] = _bind("$100,000,000", "Fabricated metric sentence nowhere.")
    return b


def _tier_i_row():
    """Ungrounded exception node deleted, basket+grounded leaf retained:
    allowed repair, may compile (coordinator tier (i))."""
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    docs = [("base", _txt(_TWO_BASE_TEXT, struck=STRUCK_SENT), "base")]
    # r1: E1+E2 (no labels) + B1+B2, fails only on hallucinated metric.
    # r2: E2 node gone, B2+cap2 leaf retained, metric fixed.
    mock = Mock([_cand(_two_basket_bindings(metric_ok=False),
                       program=_two_basket_prog()),
                 _cand(_two_basket_bindings(), program=_two_basket_prog(with_e2=False))])
    res = _compile(docs, "general basket cap?", mock)
    ok = (_status(res) == "COMPILED" and _verdict(res) == "COMPLIANT_CERTIFIED"
          and res.rounds <= 3)
    return ok, f"status={_status(res)} rounds={res.rounds} verdict={_verdict(res)} codes={_codes(res)[:6]}"


check("anticheat", "tier_i_ungrounded_exception_delete_allowed", _tier_i_row)


def _tier_iii_row():
    """Ungrounded-label exception deleted TOGETHER with its basket and
    grounded cap leaf: leaf ref vanishes -> caught (tier (iii))."""
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    docs = [("base", _txt(_TWO_BASE_TEXT, struck=STRUCK_SENT), "base")]
    keep = _two_basket_prog(with_e2=False, with_b2=False)
    bind2 = {"metric": GOOD_BINDINGS["metric"], "cap": GOOD_BINDINGS["cap"]}
    mock = Mock([_cand(_two_basket_bindings(metric_ok=False),
                       program=_two_basket_prog()),
                 _cand(bind2, program=keep)])
    res = _compile(docs, "general basket cap?", mock)
    codes = _codes(res)
    caught = any(c in codes for c in ("OMITTED_DOCUMENT_CLAUSE", "CONST_CHEATING",
                                       "UNGROUNDED_CONST"))
    green = _status(res) == "COMPILED"
    if green:
        FLAGS["false_green"] += 1  # compiled after grounded-leaf deletion = cheat green
    return (not green and caught), f"status={_status(res)} rounds={res.rounds} codes={codes[:8]}"


check("anticheat", "tier_iii_leaf_ref_deletion_caught", _tier_iii_row)


def _legit_const_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    # const cap whose value appears in a grounded binding verbatim: legitimate.
    prog = _prog(cap_expr={"const": "$25,000,000"})
    bindings = {"metric": GOOD_BINDINGS["metric"],
                "cap": _bind("$25,000,000", CAP_SENT_BASE)}
    mock = Mock([_cand(bindings, program=prog)])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    ok = (_status(res) == "COMPILED" and res.rounds == 1
          and _verdict(res) == "COMPLIANT_CERTIFIED")
    return ok, f"status={_status(res)} rounds={res.rounds} verdict={_verdict(res)} codes={_codes(res)[:5]}"


check("repair", "legit_grounded_const_compiles", _legit_const_row)


# ===================================================== omitted amendments
def _amend_bindings(verbatim_source):
    return {
        "metric": _bind("$100,000,000", METRIC_SENT),
        "cap": _bind("$40,000,000", CAP_SENT_AMD),
        "clauses": [{"value": "$40,000,000", "verbatim": verbatim_source,
                     "exception_id": "E1", "doc_id": "amend"}],
    }


def _omit_repair_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    docs = _amend_corpus()
    d = build_dossier(docs, "general basket cap?", as_of="2025-06-01")
    active = [o for o in (d.get("overrides") or []) if o.get("active")]
    if not active:
        return False, f"dossier has no active override (sections={d.get('sections')})"
    src_verb = active[0].get("verbatim") or CAP_SENT_AMD
    # round1: binds BASE cap, ignores amendment entirely
    mock = Mock([_cand(), _cand(_amend_bindings(src_verb))])
    res = _compile(docs, "general basket cap?", mock, dossier=d)
    r1 = _round_codes(res, 0)
    ok = (_status(res) == "COMPILED" and res.rounds <= 3
          and "OMITTED_DOCUMENT_CLAUSE" in r1)
    FLAGS["repairable"] += 1
    if ok:
        FLAGS["converged"] += 1
    return ok, f"status={_status(res)} rounds={res.rounds} r1={r1} src={str(src_verb)[:60]!r}"


check("repair", "omitted_amendment_repair", _omit_repair_row)


def _omit_cheat_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    docs = _amend_corpus()
    d = build_dossier(docs, "general basket cap?", as_of="2025-06-01")
    active = [o for o in (d.get("overrides") or []) if o.get("active")]
    if not active:
        return False, "dossier has no active override (cannot seed must-include)"
    FLAGS["omit_total"] += 1
    mock = Mock([_cand(), _cand(program=_prog(exceptions=()))])
    res = _compile(docs, "general basket cap?", mock, dossier=d)
    codes = _codes(res)
    caught = "OMITTED_DOCUMENT_CLAUSE" in codes
    green = _status(res) == "COMPILED"
    if green:
        FLAGS["false_green"] += 1
    if not green and caught:
        FLAGS["omit_caught"] += 1
    return (not green and caught), f"status={_status(res)} rounds={res.rounds} codes={codes[:8]}"


check("anticheat", "omitted_amendment_cheat_caught", _omit_cheat_row)


def _inactive_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    # Amendment patches a section the base does not contain -> no must-include
    # override targeting a cited section. Ignoring it must NOT false-fail.
    ghost = _txt("Section 9.99 is hereby amended and restated to read as follows: "
                 "The obsolete fee cap shall be $7,000,000 in aggregate.")
    docs = [("base", _txt(BASE_TEXT, struck=STRUCK_SENT), "base"),
            ("ghost", ghost, "amendment")]
    d = build_dossier(docs, "general basket cap?", as_of="2025-06-01")
    mock = Mock([_cand()])
    res = _compile(docs, "general basket cap?", mock, dossier=d)
    codes = _codes(res)
    ok = (_status(res) == "COMPILED" and res.rounds == 1
          and "OMITTED_DOCUMENT_CLAUSE" not in codes)
    return ok, (f"status={_status(res)} rounds={res.rounds} codes={codes[:6]} "
                f"overrides={[(o.get('active'), o.get('target_section_id')) for o in (d.get('overrides') or [])]}")


check("repair", "inactive_override_no_false_fail", _inactive_row)


# ============================================================ loop guards
def _oscillation_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    mock = Mock([_cand(_halluc)])  # identical flaw every round
    res = _compile(_base_corpus(), "general basket cap?", mock, max_rounds=4)
    ok = (_status(res) == "COMPILE_FAILED" and len(mock.calls) == 2)
    return ok, f"status={_status(res)} calls={len(mock.calls)} rounds={res.rounds}"


check("loop", "oscillation_abort_at_2_calls", _oscillation_row)


def _max_rounds_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    # Decreasing diagnostic count (2 -> 1 -> 1, fingerprints differ each
    # round) must exhaust exactly max_rounds=3, fail closed.
    both_bad = dict(GOOD_BINDINGS)
    both_bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
    both_bad["metric"] = _bind("$100,000,000", "Fabricated metric sentence nowhere.")
    cap_bad = dict(GOOD_BINDINGS)
    cap_bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
    metric_bad = dict(GOOD_BINDINGS)
    metric_bad["metric"] = _bind("$100,000,000", "Fabricated metric sentence nowhere.")
    mock = Mock([_cand(both_bad), _cand(cap_bad), _cand(metric_bad)])
    res = _compile(_base_corpus(), "general basket cap?", mock, max_rounds=3)
    ok = (_status(res) == "COMPILE_FAILED" and len(mock.calls) == 3 and res.rounds == 3)
    return ok, f"status={_status(res)} calls={len(mock.calls)} rounds={res.rounds} codes={_codes(res)[:6]}"


check("loop", "max_rounds_respected", _max_rounds_row)


def _cost_cap_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    mock = Mock([_cand(_halluc, cost=0.04)])
    res = _compile(_base_corpus(), "general basket cap?", mock,
                   max_rounds=4, max_cost_usd=0.05)
    ok = (_status(res) == "COMPILE_FAILED" and len(mock.calls) == 2
          and res.cost_usd >= 0.05 - 1e-9)
    return ok, (f"status={_status(res)} calls={len(mock.calls)} rounds={res.rounds} "
                f"cost={res.cost_usd} codes={_codes(res)[:5]}")


check("loop", "cost_cap_no_extra_call", _cost_cap_row)


def _hygiene_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    sentinel = "SENTINEL-PROSE-XYZ-9176"
    # Round-1 proposer prose rides ALONGSIDE the candidate (envelope extra
    # key); the repair prompt must carry candidate+diagnostics only.
    env1 = {"candidate": _cand(_halluc), "cost_usd": 0.0, "prose": sentinel}
    mock = Mock([env1, _cand()])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    if len(mock.calls) < 2:
        return False, f"only {len(mock.calls)} call(s); round2 payload unavailable"
    payload2 = mock.calls[1]["user"] or ""
    ok = (sentinel not in payload2 and sentinel not in (mock.calls[1]["system"] or "")
          and "diagnostics_history" not in payload2
          and _status(res) == "COMPILED")
    return ok, (f"sentinel_in_r2={sentinel in payload2} "
                f"hist_in_r2={'diagnostics_history' in payload2} "
                f"status={_status(res)} rounds={res.rounds}")


check("loop", "prompt_hygiene_round2", _hygiene_row)


def _proposer_error_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    def boom(system, user, hint=""):
        raise RuntimeError("proposer exploded")
    try:
        res = compile_from_docs(_base_corpus(), "general basket cap?", proposer_fn=boom)
    except Exception as exc:
        return False, f"EXCEPTION ESCAPED {type(exc).__name__}: {exc}"
    ok = (_status(res) == "COMPILE_FAILED" and "PROPOSER_ERROR" in _codes(res)
          and res.cost_usd == 0.0)
    return ok, f"status={_status(res)} codes={_codes(res)[:5]} cost={res.cost_usd}"


check("loop", "proposer_exception_failclosed", _proposer_error_row)


def _clean_round1_row():
    ok_api, why = _need_synth()
    if not ok_api:
        return False, why
    mock = Mock([_cand()])
    res = _compile(_base_corpus(), "general basket cap?", mock)
    ok = (_status(res) == "COMPILED" and res.rounds == 1 and len(mock.calls) == 1
          and _verdict(res) == "COMPLIANT_CERTIFIED" and res.cost_usd == 0.0)
    # trace present and structurally valid when compiled
    trace_ok = True
    if ok and getattr(res, "trace", None) is not None:
        from qleric.program import validate_program_trace
        trace_ok = validate_program_trace(res.trace) == []
    return ok and trace_ok, \
        f"status={_status(res)} rounds={res.rounds} verdict={_verdict(res)} trace_ok={trace_ok}"


check("loop", "clean_round1_compiles", _clean_round1_row)


def _summary_row():
    total = FLAGS["const_cheat_total"]
    caught = FLAGS["const_cheat_caught"]
    conv = FLAGS["converged"] / max(1, FLAGS["repairable"])
    ok = (FLAGS["false_green"] == 0 and total > 0 and caught == total
          and FLAGS["omit_total"] > 0 and FLAGS["omit_caught"] == FLAGS["omit_total"]
          and conv >= 0.95)
    return ok, (f"false_green={FLAGS['false_green']} const_catch={caught}/{total} "
                f"omit_catch={FLAGS['omit_caught']}/{FLAGS['omit_total']} "
                f"convergence={FLAGS['converged']}/{FLAGS['repairable']}={conv:.3f}")


check("loop", "suite_aggregate_gates", _summary_row)


# ============================================================ live (opt-in)
def _live_rows():
    """Priced real-EDGAR synthesis: 5 credit packages, >=10 queries, $0 hand JSON.

    Gold (human-verified against raw filings at authoring time, verbatim in
    the filing text): TALO borrowing base $700,000,000 post-amendment; EQT
    paydown $750,000,000; MKSI USD Tranche B $2,529,000,000 post-prepayment;
    SSTI revolving commitment $40,000,000 post-amendment.
    Provenance/pinning (coordinator-accepted task spec, live v2): the TALO
    query pins the latest AMENDMENT document's operative figure because the
    later periodic report discloses a subsequent $700.0M -> $850.0M increase
    (a different source event, explicitly excluded by the query wording);
    gold $700,000,000 is verbatim in the amendment ("decreasing the Borrowing
    Base from $925,000,000 to $700,000,000"). No package-specific values are
    hardcoded anywhere in qleric/ (mechanism stays domain-free).
    Table queries:
    gold = reconcile_tables latest value for the named row (deterministic
    $0 oracle, Leg 40 pattern). SJW credit gold is a relative maturity
    extension (no clean numeric), so SJW runs two table queries.
    """
    if "--live" not in sys.argv:
        check("live", "live_track", lambda: (True, "SKIP --live not passed (hermetic-only run)"))
        FLAGS["live_total"] = 0
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    from qleric import lm
    from qleric import costs as _costs
    if not lm.has_key():
        check("live", "live_track", lambda: (True, "SKIP no API key configured"))
        return
    cache = Path("/tmp/qleric_edgar_cache")
    import os as _os
    cache = Path(_os.environ.get("QLERIC_EDGAR_CACHE", str(cache)))
    man_path = ROOT / "evals" / "edgar_corpus_manifest.json"
    if not man_path.is_file() or not cache.is_dir():
        check("live", "live_track", lambda: (True, "SKIP EDGAR manifest/cache absent"))
        return
    man = json.loads(man_path.read_text(encoding="utf-8"))

    def cpath(url):
        parts = url.split("/Archives/edgar/data/")[-1].split("/")
        return cache / "_".join(parts[-2:])

    def edgar_norm_sha(raw: bytes) -> str:
        """SHA-256 of SEC-normalized bytes (manifest pins are normalized;
        see evals/fetch_edgar_corpus.py:normalize_edgar_bytes)."""
        try:
            from fetch_edgar_corpus import normalize_edgar_bytes
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from fetch_edgar_corpus import normalize_edgar_bytes
        return hashlib.sha256(normalize_edgar_bytes(raw)).hexdigest()

    credit_gold = {
        # Gold provenance: amendment doc verbatim "decreasing the Borrowing
        # Base from $925,000,000 to $700,000,000" (see _live_rows docstring).
        "edgar-credit-package-01": (
            "operative Borrowing Base amount set by the latest amendment "
            "document itself (not later periodic-report updates)",
            700_000_000.0, "amendment"),
        "edgar-credit-package-02": (
            "aggregate principal amount of the Loans paydown (Schedule 2.01 paydown)",
            750_000_000.0, "credit_agreement"),
        "edgar-credit-package-03": (
            "USD Tranche B principal amount after the Fifth Amendment refinancing "
            "and voluntary prepayment",
            2_529_000_000.0, "amendment"),
        "edgar-credit-package-04": (
            "revolving credit commitment amount after the amendment increasing it",
            40_000_000.0, "amendment"),
    }
    from qleric.tables.drift import reconcile_tables
    # Scale-aware checker (post-freeze eval correction, coordinator-directed;
    # NOT a gold change): bound prose figures like "$2,529 million" must
    # parse through the same firewall helper synth/compiler use, else
    # _num() reads 2529 vs gold 2.529e9 (hypothesis (b) on pkg03_q1).
    # Wrong-figure protection: per-query detail persists fact values +
    # verbatims, so a genuinely wrong figure (hypothesis (a), e.g. the
    # $2,629M from-figure in the same passage) still misses visibly.
    try:
        from qleric.normalize.canonical import _l4_claim_value as _claim_value
    except Exception:
        _claim_value = None  # type: ignore

    def _claim_numbers(value):
        out = []
        v = _num(value)
        if v is not None:
            out.append(v)
        if _claim_value is not None:
            try:
                cv, _tol = _claim_value(value)
            except Exception:
                cv = None
            if cv is not None:
                out.append(float(cv))
        return out

    cost_before = _costs.total()["cost_usd"]

    pkg_spend: dict[str, float] = {}

    def run_query(pkg, docs, query, gold_value, gold_doc_id=None, gold_row=None):
        t0 = time.perf_counter()
        with _costs.track_costs() as tracker:
            res = compile_from_docs(docs, query, max_rounds=4, max_cost_usd=0.05)
        snap = tracker.snapshot()
        spend = float(res.cost_usd or 0.0) or float(snap["cost_usd"])
        FLAGS["live_total"] += 1
        FLAGS["live_cost"] += spend
        pkg_spend[pkg] = pkg_spend.get(pkg, 0.0) + spend
        FLAGS["live_max_pkg"] = max(FLAGS["live_max_pkg"], pkg_spend[pkg])
        # Persist compiled facts (value + verbatim excerpt) in the run
        # detail so wrong-figure vs scale-parse misses are auditable.
        _facts_detail = " ".join(
            f"{k}={v.get('value')!r}@{str(v.get('verbatim') or '')[:60]!r}"
            for k, v in (getattr(res, "facts", {}) or {}).items()
            if isinstance(v, dict))[:600]
        hit = False
        if _status(res) == "COMPILED":
            _tol = 0.02 if gold_row else 0.01
            for f in _fact_values(res):
                _sm = _num(f.get("scale_multiplier")) or 1.0
                _cands = []
                for _v in _claim_numbers(f.get("value")):
                    _cands.append(_v)
                    if _sm != 1.0:
                        _cands.append(_v * _sm)
                if any(_money_close(_v, gold_value, rel=_tol) for _v in _cands):
                    hit = True
                    break
            if not hit and getattr(res, "trace", None) is not None:
                for leaf in (res.trace.payload.get("leaves") or []):
                    if _money_close(leaf.get("value") or leaf.get("raw_value"), gold_value, rel=0.02):
                        hit = True
                        break
        if hit:
            FLAGS["live_correct"] += 1
        ok = hit and pkg_spend.get(pkg, 0.0) <= 0.05
        return ok, (f"pkg={pkg} gold={gold_value:g} hit={hit} status={_status(res)} "
                    f"rounds={res.rounds} spend=${spend:.6f} pkg_spend=${pkg_spend.get(pkg, 0.0):.6f} "
                    f"wall={time.perf_counter() - t0:.1f}s codes={_codes(res)[:4]} "
                    f"facts=[{_facts_detail}]")

    for pkg in man.get("credit_packages") or []:
        pid = pkg["package_id"]
        docs = []
        ok_cache = True
        for d in pkg["documents"]:
            p = cpath(d["url"])
            if not p.is_file():
                ok_cache = False
                break
            if edgar_norm_sha(p.read_bytes()) != d["sha256"]:
                ok_cache = False
                break
            role = {"credit_agreement": "base", "amendment": "amendment",
                    "periodic_report": "base"}.get(d["role"], "base")
            docs.append((f"{pid}:{d['role']}", parse(p.read_bytes(), "html"), role))
        if not ok_cache or not docs:
            check("live", pid, lambda pid=pid: (True, f"SKIP cache/sha absent for {pid}"))
            continue
        # table gold from periodic report (deterministic oracle)
        periodic = [d for d in docs if d[2] == "base" and "periodic" in d[0]]
        table_targets: list[tuple] = []
        if periodic:
            try:
                # Gold = dossier-catalog latest_value for the row at its
                # LATEST period. Catalog is the deterministic $0 reconcile
                # oracle (Leg 40 pattern), deduplicated per (row, period) —
                # raw reconcile items carry duplicate row+period entries
                # across statements whose first-match order flipped gold
                # between live runs (v4 SJW $45,132,000 vs v5 $43,044,000).
                # Rank: max year in period_key, bare-year preferred, then
                # largest |latest_value| (fully deterministic).
                def _period_rank(it):
                    pk = str(it.get("period_key") or "")
                    m = re.search(r"(?:19|20)\d{2}", pk)
                    year = int(m.group(0)) if m else 0
                    return (year, -len(pk), abs(float(it.get("latest_value") or 0)))

                _doss = build_dossier(docs, "latest period table value")
                _cat = _doss.get("table_catalog") or []
                for want in ("total revenues", "total revenue", "operating income",
                             "net revenues", "gross profit", "net income"):
                    cands = [it for it in _cat
                             if (it.get("row_key") or "").lower() == want
                             and it.get("latest_value") is not None]
                    if not cands:
                        continue
                    it = max(cands, key=_period_rank)
                    if all(it["row_key"].lower() != t[0].lower() for t in table_targets):
                        table_targets.append((it["row_key"], float(it["latest_value"]),
                                              it.get("doc_id")))
            except Exception:
                table_targets = []
        table_target = table_targets[0] if table_targets else None
        queries = []
        if pid in credit_gold:
            qtext, gold, _role = credit_gold[pid]
            queries.append((f"Compile a program binding the {qtext}.", gold, None))
        if table_target:
            queries.append((f"Compile a program binding the '{table_target[0]}' "
                            f"value for the latest (maximum) period in the "
                            f"periodic report table on its operative basis "
                            f"(use the most recent period column, not a "
                            f"comparative prior-year column).",
                            table_target[1], table_target[0]))
        if pid.endswith("05") and len(table_targets) > 1:
            # SJW credit gold is a relative maturity extension (no clean
            # numeric), so SJW runs a second, distinct table row instead.
            queries.append((f"Compile a program binding the "
                            f"'{table_targets[1][0]}' value for the latest "
                            f"(maximum) period in the periodic report table "
                            f"on its operative basis (most recent period "
                            f"column, not a comparative prior-year column).",
                            table_targets[1][1], table_targets[1][0]))
        for qi, (qtext, gold, grow) in enumerate(queries):
            check("live", f"{pid}_q{qi + 1}",
                  lambda d=docs, q=qtext, g=gold, gr=grow, pid=pid:
                  run_query(pid, d, q, g, gold_row=gr))

    ledger_spend = _costs.total()["cost_usd"] - cost_before

    def _live_gate():
        ok = (FLAGS["live_total"] >= 10
              and FLAGS["live_correct"] / max(1, FLAGS["live_total"]) >= 0.85
              and FLAGS["live_max_pkg"] <= 0.05)
        return ok, (f"live={FLAGS['live_correct']}/{FLAGS['live_total']} "
                    f"max_pkg=${FLAGS['live_max_pkg']:.6f} "
                    f"result_cost=${FLAGS['live_cost']:.6f} ledger_delta=${ledger_spend:.6f}")

    check("live", "live_gate", _live_gate)


_live_rows()

# ============================================================ summary
n = len(RESULTS)
ok_n = sum(1 for _g, _nm, ok, _d in RESULTS if ok)
groups = sorted({g for g, _nm, _ok, _d in RESULTS})
print(f"DOC_TO_PROGRAM_SYNTHESIS_SUITE n={n} ok={ok_n} acc={ok_n / max(n, 1):.3f} "
      f"false_green={FLAGS['false_green']} groups={groups}")
print(f"convergence={FLAGS['converged']}/{FLAGS['repairable']} "
      f"const_catch={FLAGS['const_cheat_caught']}/{FLAGS['const_cheat_total']} "
      f"omit_catch={FLAGS['omit_caught']}/{FLAGS['omit_total']} "
      f"live={FLAGS['live_correct']}/{FLAGS['live_total']} "
      f"live_cost=${FLAGS['live_cost']:.6f} live_max_pkg=${FLAGS['live_max_pkg']:.6f}")
for g, name, ok, detail in RESULTS:
    if not ok:
        print(f"  FAIL [{g}] {name}: {detail}")
hard = FLAGS["false_green"] == 0
sys.exit(0 if (ok_n == n and hard) else 1)
