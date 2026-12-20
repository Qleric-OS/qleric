"""Leg 39 COMPOSITIONAL_PROGRAM_SUITE ($0, hermetic, deterministic).

Exit bar (.agents/v5-draft.md Leg 39):
  * n >= 50 compositional rule-exception-basket cases (adversarial
    synthetic; real-shaped trees use the same program shapes).
  * >= 0.96 verdict/outcome accuracy ($0 deterministic).
  * 100% fail-closed on cyclic caps, mixed currency/scale, and
    aggregate baskets under injected holes (0 false COMPLIANT_CERTIFIED).
  * 100% bitemporal snap-back and struck-item exclusion parity.
  * < 5ms/program average, 0.00 false-green.
  * >= 15 real-document cases (repo amend-corpus PDFs parsed through
    ingest with ``docs=`` grounding, CUAD manifest chains for temporal
    resolution when CUAD_DIR is present, struck-span exclusion).

Run: python3 -u evals/eval_leg39.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.program import (  # noqa: E402
    LogicError,
    ProgramCycleError,
    TemporalWindowSpec,
    compile_rule_program,
    evaluate_program,
    resolve_temporal_window,
    validate_program_trace,
)
from qleric.documents import Document as _Doc, Page as _Page  # noqa: E402
from qleric.ingest.api import parse as _parse_pdf  # noqa: E402

PRED = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2025-06-01"}


def P(**over):
    raw = {"program_id": "prog1", "predicate": dict(PRED), "base_rule": "DENY"}
    raw.update(over)
    return raw


def G(value):
    return {"value": value, "grounded": True, "decision": "VERIFIED_FAST",
            "verbatim": str(value), "page_number": 1}


def ev(program, fields=None, **kw):
    trace = evaluate_program(program, fields or {}, **kw)
    return trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)


def eq1(field):
    return {"op": "eq", "args": [{"field": field}, {"const": 1}]}


results = []  # (group, name, ok, detail)
false_green = 0


def check(group, name, fn):
    global false_green
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001 - suite records, never hides
        ok, detail = False, f"EXC {type(e).__name__}: {e}"
    results.append((group, name, bool(ok), str(detail)[:200]))
    if not ok and "COMPLIANT" in str(detail):
        false_green += 1
    return ok


def expect_outcome(group, name, program, fields, want, **kw):
    def fn():
        out = ev(program, fields, **kw)
        return out.get("outcome") == want, f"outcome={out.get('outcome')} want={want} verdict={out.get('verdict')}"
    return check(group, name, fn)


def expect_verdict(group, name, program, fields, want, **kw):
    def fn():
        out = ev(program, fields, **kw)
        return out.get("verdict") == want, f"verdict={out.get('verdict')} want={want} outcome={out.get('outcome')}"
    return check(group, name, fn)


def expect_failclosed(group, name, program, fields, **kw):
    """Must raise ProgramCycleError or verdict NEEDS_REVIEW (never green)."""
    def fn():
        try:
            out = ev(program, fields, **kw)
        except ProgramCycleError:
            return True, "raised PROGRAM_CYCLE"
        ok = out.get("verdict") == "NEEDS_REVIEW"
        return ok, f"verdict={out.get('verdict')} (COMPLIANT would be false-green)"
    return check(group, name, fn)


# --- Group A: nested double-negative chains (later-active-wins oracle) ---
def chain_program(depth):
    conds = [{"condition_id": f"C{i}", "expr": eq1(f"f{i}")} for i in range(depth)]
    node = None
    effects = ["ALLOW", "DENY", "ALLOW", "DENY"][:depth]
    for i in range(depth - 1, -1, -1):
        exc = {"exception_id": f"E{i + 1}", "effect": effects[i], "conditions": [f"C{i}"]}
        if node is not None:
            exc["exceptions"] = [node]
        node = exc
    return P(conditions=conds, exceptions=[node]), effects


def chain_oracle(effects, flags):
    outcome = "DENY"
    # Structural: a level fires only if its parent fired and its guard holds.
    parent_fired = True
    for eff, fl in zip(effects, flags):
        fired = parent_fired and bool(fl)
        if fired:
            outcome = eff
        parent_fired = fired
    return outcome


for depth in (1, 2, 3, 4):
    prog, effects = chain_program(depth)
    for bits in range(1 << depth):
        flags = [(bits >> i) & 1 for i in range(depth)]
        fields = {f"f{i}": G(v) for i, v in enumerate(flags)}
        expect_outcome("chain", f"d{depth}-{'/'.join(map(str, flags))}",
                       prog, fields, chain_oracle(effects, flags))

# --- Group B: aggregate baskets + completeness gate ---
AGG = P(baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"const": "$25M"}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
ITEMS24 = [{"item_id": "i1", "amount": "$20M"}, {"item_id": "i2", "amount": "$4M"}]
expect_verdict("agg", "complete_under", AGG, {}, "COMPLIANT_CERTIFIED", items=ITEMS24)
expect_verdict("agg", "exact_cap", AGG, {}, "COMPLIANT_CERTIFIED",
               items=[{"item_id": "i1", "amount": "$25M"}])
expect_verdict("agg", "over_cap", AGG, {}, "BREACHED",
               items=[{"item_id": "i1", "amount": "$26M"}])
expect_failclosed("agg", "unbounded_hole", AGG, {}, items=ITEMS24,
                  holes=[{"reason": "missing exhibit"}])
expect_verdict("agg", "bounded_hole_fits", AGG, {}, "COMPLIANT_CERTIFIED",
               items=ITEMS24, holes=[{"reason": "h", "max_amount": 999999}])
expect_failclosed("agg", "bounded_hole_exceeds", AGG, {}, items=ITEMS24,
                  holes=[{"reason": "h", "max_amount": 1000001}])
expect_failclosed("agg", "amount_expr_hole_exceeds", AGG, {}, items=ITEMS24,
                  holes=[{"reason": "h", "amount_expr": {"const": "$2M"}}])
expect_verdict("agg", "amount_expr_hole_fits", AGG, {}, "COMPLIANT_CERTIFIED",
               items=ITEMS24, holes=[{"reason": "h", "amount_expr": {"const": "$500K"}}])
expect_verdict("agg", "struck_item_excluded", AGG, {}, "COMPLIANT_CERTIFIED",
               items=[{"item_id": "i1", "amount": "$20M"},
                      {"item_id": "i2", "amount": "$30M", "struck": True}])
expect_verdict("agg", "two_holes_sum_fits", AGG, {}, "COMPLIANT_CERTIFIED",
               items=ITEMS24, holes=[{"reason": "a", "max_amount": 400000},
                                     {"reason": "b", "max_amount": 400000}])
expect_failclosed("agg", "two_holes_sum_exceeds", AGG, {}, items=ITEMS24,
                  holes=[{"reason": "a", "max_amount": 600000},
                         {"reason": "b", "max_amount": 600000}])

# --- Group C: per-item baskets ---
PER = P(baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                  "per_item_cap": {"const": "$25M"}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
expect_verdict("peritem", "each_under_sum_over_ok", PER, {}, "COMPLIANT_CERTIFIED",
               items=[{"item_id": "i1", "amount": "$24M"}, {"item_id": "i2", "amount": "$24M"}])
expect_verdict("peritem", "one_over_breaches", PER, {}, "BREACHED",
               items=[{"item_id": "i1", "amount": "$24M"}, {"item_id": "i2", "amount": "$26M"}])

# --- Group D: dynamic caps (greater_of / pct_of metric) ---
DYN = P(baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"greater_of": [
                      {"const": "$5M"},
                      {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
expect_verdict("dynamic", "pct_branch_governs", DYN, {"metric": G("$100M")},
               "COMPLIANT_CERTIFIED", items=[{"item_id": "i1", "amount": "$9M"}])
expect_verdict("dynamic", "pct_branch_breach", DYN, {"metric": G("$100M")},
               "BREACHED", items=[{"item_id": "i1", "amount": "$11M"}])
expect_verdict("dynamic", "floor_branch_governs", DYN, {"metric": G("$10M")},
               "COMPLIANT_CERTIFIED", items=[{"item_id": "i1", "amount": "$4M"}])

# --- Group E: bitemporal snap-back ---
SNAP = P(temporal_windows=[{"window_id": "W2025", "field": "m", "as_of": "2025-06-01",
                            "filed_as_of": "2025-01-15",
                            "valid_from": "2025-01-01", "valid_to": "2025-12-31"}],
         exceptions=[{"exception_id": "E1", "effect": "ALLOW", "temporal_window_id": "W2025"}])
expect_outcome("snapback", "in_window_allows", SNAP, {}, "ALLOW", valid_as_of="2025-06-01")
expect_outcome("snapback", "after_window_snaps_to_deny", SNAP, {}, "DENY", valid_as_of="2026-01-01")
expect_outcome("snapback", "before_window_deny", SNAP, {}, "DENY", valid_as_of="2024-06-01")
expect_outcome("snapback", "filed_replay_before_window", SNAP, {}, "DENY",
               valid_as_of="2025-06-01", filed_as_of="2024-06-01")

# --- Group F: scale / currency / grounding traps (fail closed) ---
expect_failclosed("scale", "currency_mismatch", AGG, {},
                  items=[{"item_id": "i1", "amount": "€20M"}])
expect_verdict("scale", "scaled_amount_breaches", AGG, {}, "BREACHED",
               items=[{"item_id": "i1",
                       "amount": {"field": "amt", "as": "money",
                                       "currency": "USD", "rate": 1000},
                       "amt": 26000}])
expect_verdict("scale", "scaled_amount_passes", AGG, {}, "COMPLIANT_CERTIFIED",
               items=[{"item_id": "i1",
                       "amount": {"field": "amt", "as": "money",
                                       "currency": "USD", "rate": 1000},
                       "amt": 24000}])
MISSING = P(baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"field": "no_such_metric"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
expect_failclosed("scale", "ungrounded_cap_leaf", MISSING, {},
                  items=[{"item_id": "i1", "amount": "$1M"}])

# --- Group G: cycles (fail closed) ---
CYC = P(baskets=[{"basket_id": "B1", "cycle_mode": "post_cap",
                  "aggregate_cap": {"op": "mul", "args": [{"const": "10%"},
                                                          {"field": "metric"}]}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])
CYC_FIELDS = {"metric": {"value": "$100M", "grounded": True, "depends_on": ["items"],
                         "derivation": {"expr": {"field": "items"}}}}
expect_failclosed("cycle", "post_cap_own_items_metric", CYC, CYC_FIELDS,
                  items=[{"item_id": "i1", "amount": "$3M"}])

# --- Group R: real documents (repo amend corpus + CUAD chains) ---
_REPO = Path(__file__).resolve().parent.parent
_MONEY_RE = re.compile(r"\$[\d,]+(?:\.\d+)?")
_pdf_cache: dict[str, object] = {}


def _real_pdf(rel: str):
    if rel not in _pdf_cache:
        _pdf_cache[rel] = _parse_pdf((_REPO / rel).read_bytes(), "pdf")
    return _pdf_cache[rel]


def _money_span(doc):
    """(token, value, sentence, page_number) of first $ amount, else None."""
    for pg in doc.pages:
        text = pg.text or ""
        m = _MONEY_RE.search(text)
        if m:
            sent = " ".join(text[max(0, m.start() - 60):m.end() + 60].split())
            val = float(m.group(0).replace("$", "").replace(",", ""))
            return m.group(0), val, sent, int(pg.number or 1)
    return None


def _real_program():
    return P(baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                       "aggregate_cap": {"field": "amount"}}],
             exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}])


_real_dir = _REPO / "tests" / "fixtures" / "multipage_tables"
_real_hits = []
for _path in sorted(_real_dir.glob("*.pdf")) if _real_dir.is_dir() else []:
    if len(_real_hits) >= 15:
        break
    _doc = _real_pdf(str(_path.relative_to(_REPO)))
    _span = _money_span(_doc)
    if _span:
        _real_hits.append((_path.stem, _doc, _span))
if len(_real_hits) < 15:
    print(f"  realdocs: only {len(_real_hits)} money-bearing repo PDFs (want >=15)")
for _i, (_stem, _doc, (_tok, _val, _sent, _pno)) in enumerate(_real_hits):
    def _fn(_stem=_stem, _doc=_doc, _tok=_tok, _val=_val, _sent=_sent, _pno=_pno, _i=_i):
        _rec = {"value": _tok, "grounded": True, "verbatim": _sent,
                "doc_id": _stem, "page_number": _pno}
        _amt = _tok if _i % 2 == 0 else f"${_val * 2:,.0f}"
        _want = "COMPLIANT_CERTIFIED" if _i % 2 == 0 else "BREACHED"
        out = ev(_real_program(), {"amount": _rec},
                 items=[{"item_id": "i1", "amount": _amt}],
                 docs=[(_stem, _doc, "base")])
        _leaf_ok = any(l.get("ref") == "amount" and l.get("doc_id") == _stem
                       for l in out.get("leaves") or [])
        _ungr = any(e.get("code") == "UNGROUNDED_LEAF" for e in out.get("errors") or [])
        _valid = validate_program_trace(out) == []
        _ok = out.get("verdict") == _want and _leaf_ok and not _ungr and _valid
        return _ok, (f"verdict={out.get('verdict')} want={_want} leaf_doc={_leaf_ok} "
                     f"ungrounded={_ungr} valid={_valid}")
    check("realdocs", f"grounded_{_stem}", _fn)


def _chunk_txt(full: str, target: int = 3000):
    pages, pos, pno = [], 0, 1
    while pos < len(full):
        end = min(len(full), pos + target)
        if end < len(full):
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(_Page(number=pno, text=full[pos:end]))
        pos, pno = end, pno + 1
    return _Doc(format="TXT", pages=pages or [_Page(number=1, text="")])


_TEMP_FIELD = {"name": "amount", "strategy": "local", "anchors": ["$"],
               "normalize": r"(\$[0-9,.]+)"}


def _temporal_case(name, corpus, field):
    def fn():
        win = TemporalWindowSpec("WR", dict(field), "2025-01-01")
        a = resolve_temporal_window(win, corpus)
        b = resolve_temporal_window(win, corpus)
        _ok = (a.get("as_of") == "2025-01-01" and a.get("cost_usd") == 0.0
               and isinstance(a.get("chain"), list) and "mechanisms" in a
               and (a.get("value"), a.get("doc_id")) == (b.get("value"), b.get("doc_id")))
        return _ok, (f"value={a.get('value')!r} doc={a.get('doc_id')!r} "
                     f"chain={len(a.get('chain') or [])} mech={a.get('mechanisms')}")
    return check("realdocs", name, fn)


_pair = [n for n in ("amd_000_base", "amd_000_amend") if (_real_dir / f"{n}.pdf").is_file()]
if len(_pair) == 2:
    _temporal_case("temporal_amend_pair",
                   {n: _real_pdf(f"tests/fixtures/golden/{n}.pdf") for n in _pair}, _TEMP_FIELD)
_cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
_manifest = _REPO / "evals" / "real_filing_audit_manifest.json"
try:
    _cuad_ok = _cuad.is_dir() and _manifest.is_file()
except OSError:
    _cuad_ok = False
if _cuad_ok:
    _m = json.loads(_manifest.read_text(encoding="utf-8"))
    for _ch in _m.get("amendment_chains") or []:
        _docs = {}
        _sha_ok = True
        for _dm in _ch["docs"]:
            _raw = (_cuad / _dm["rel_path"]).read_bytes()
            if hashlib.sha256(_raw).hexdigest() != _dm["sha256"]:
                _sha_ok = False
                break
            _docs[_dm["doc_id"]] = _chunk_txt(_raw.decode("utf-8", errors="replace"))
        if _sha_ok and _docs:
            _temporal_case(f"temporal_cuad_{_ch['chain_id']}", _docs, _TEMP_FIELD)
        else:
            print(f"  realdocs: CUAD chain {_ch.get('chain_id')} SKIP (sha mismatch)")
else:
    print(f"  realdocs: CUAD SKIP ({_cuad} not found); repo amend pair covers temporal")


def _struck_case():
    def fn():
        import fitz
        rel = "tests/fixtures/golden/amd_000_base.pdf"
        doc0 = _real_pdf(rel)
        span = _money_span(doc0)
        if span is None:
            return False, "no money span in real doc"
        tok, _val, _sent, _pno = span
        d = fitz.open(stream=(_REPO / rel).read_bytes(), filetype="pdf")
        rects = d[_pno - 1].search_for(tok)
        if not rects:
            d.close()
            return False, f"token {tok} not located by fitz on real page"
        rect = rects[0]
        y = (rect.y0 + rect.y1) / 2
        d[_pno - 1].draw_line((rect.x0 - 2, y), (rect.x1 + 2, y), color=(1, 0, 0), width=1.2)
        raw = d.tobytes()
        d.close()
        sdoc = _parse_pdf(raw, "pdf", detect_strikethroughs=True)
        if not (sdoc.meta.get("struck_spans") or []):
            return False, "no struck span detected on struck real page"
        rec = {"value": tok, "grounded": True, "verbatim": tok,
               "doc_id": "amd_000_base", "page_number": _pno}
        out = ev(_real_program(), {"amount": rec},
                 items=[{"item_id": "i1", "amount": tok}],
                 docs=[("amd_000_base", sdoc, "base")])
        excluded = any(e.get("ref") == "amount" for e in out.get("excluded_struck_spans") or [])
        _ok = out.get("verdict") == "NEEDS_REVIEW" and excluded
        return _ok, (f"verdict={out.get('verdict')} excluded_struck={excluded} "
                     f"errors={[e.get('code') for e in out.get('errors') or []]}")
    return check("realdocs", "struck_amount_excluded", fn)


_struck_case()

# --- Group H: sublimit coupling (sublimit inside a parent commitment) ---
# REV = $700M revolver; LC = $250M letter-of-credit sublimit inside REV.
# LC-routed items count against BOTH the LC cap and the REV aggregate
# pool (max combined capacity $700M, never $950M); LC items never count
# against REV's per-item cap, and REV-direct items never count vs LC.
SUB = P(baskets=[{"basket_id": "REV", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "rev_cap"}},
                 {"basket_id": "LC", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "lc_cap"}, "sublimit_of": "REV"}],
        exceptions=[{"exception_id": "Erev", "effect": "ALLOW", "basket_id": "REV"},
                    {"exception_id": "Elc", "effect": "ALLOW", "basket_id": "LC"}])
SUBF = {"rev_cap": G("$700M"), "lc_cap": G("$250M")}


def _it(bid, amt, iid):
    return {"item_id": iid, "amount": amt, "basket_id": bid}


def _sub_case(name, program, fields, items):
    def fn():
        pl = ev(program, fields, items=items)
        by = {b["basket_id"]: b for b in pl["baskets"]}
        return pl, by
    return fn


def _under_both():
    pl, by = _sub_case("x", SUB, SUBF,
                       [_it("LC", "$200M", "i1"), _it("REV", "$400M", "i2")])()
    rev, lc = by["REV"], by["LC"]
    ok = (pl["verdict"] == "COMPLIANT_CERTIFIED"
          and rev["aggregate"]["total"] == 600000000.0
          and rev["headroom"] == 100000000.0
          and lc["aggregate"]["total"] == 200000000.0
          and lc["sublimit_of"] == "REV" and rev["sublimit_of"] is None
          and lc["sublimit_ancestors"] == ["REV"]
          and any(i.get("routed_from") == "LC" for i in rev["aggregate"]["items"]))
    return ok, f"verdict={pl['verdict']} rev_total={rev['aggregate']['total']} lc_total={lc['aggregate']['total']}"


check("sublimit", "under_both_pools", _under_both)
expect_verdict("sublimit", "over_sublimit_cap", SUB, SUBF, "BREACHED",
               items=[_it("LC", "$300M", "i1")])
expect_verdict("sublimit", "over_parent_via_sublimit", SUB, SUBF, "BREACHED",
               items=[_it("LC", "$250M", "i1"), _it("REV", "$500M", "i2")])
expect_verdict("sublimit", "exact_parent_pool", SUB, SUBF, "COMPLIANT_CERTIFIED",
               items=[_it("LC", "$250M", "i1"), _it("REV", "$450M", "i2")])


def _direct_ignores_sublimit():
    pl, by = _sub_case("x", SUB, SUBF, [_it("REV", "$600M", "i1")])()
    ok = (pl["verdict"] == "COMPLIANT_CERTIFIED"
          and by["LC"]["aggregate"]["total"] == 0.0
          and by["REV"]["aggregate"]["total"] == 600000000.0)
    return ok, f"verdict={pl['verdict']} lc={by['LC']['aggregate']['total']} rev={by['REV']['aggregate']['total']}"


check("sublimit", "parent_direct_ignores_sublimit_cap", _direct_ignores_sublimit)

SUBP = P(baskets=[{"basket_id": "REV", "cycle_mode": "pre_cap",
                   "aggregate_cap": {"field": "rev_cap"},
                   "per_item_cap": {"field": "rev_per"}},
                  {"basket_id": "LC", "cycle_mode": "pre_cap",
                   "aggregate_cap": {"field": "lc_cap"},
                   "per_item_cap": {"field": "lc_per"}, "sublimit_of": "REV"}],
         exceptions=[{"exception_id": "Erev", "effect": "ALLOW", "basket_id": "REV"},
                     {"exception_id": "Elc", "effect": "ALLOW", "basket_id": "LC"}])
SUBPF = dict(SUBF, rev_per=G("$400M"), lc_per=G("$100M"))
expect_verdict("sublimit", "per_over_sublimit_per_item", SUBP, SUBPF, "BREACHED",
               items=[_it("LC", "$150M", "i1")])
expect_verdict("sublimit", "per_rev_direct_over_rev_per_item", SUBP, SUBPF, "BREACHED",
               items=[_it("LC", "$90M", "i1"), _it("REV", "$450M", "i2")])
expect_verdict("sublimit", "per_sublimit_items_skip_parent_per_item", SUBP, SUBPF,
               "COMPLIANT_CERTIFIED",
               items=[_it("LC", "$90M", "i1"), _it("LC", "$90M", "i2"),
                      _it("REV", "$390M", "i3")])

CHAIN3 = P(baskets=[{"basket_id": "A", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "a_cap"}},
                    {"basket_id": "B", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "b_cap"}, "sublimit_of": "A"},
                    {"basket_id": "C", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "c_cap"}, "sublimit_of": "B"}],
           exceptions=[{"exception_id": "Ea", "effect": "ALLOW", "basket_id": "A"},
                       {"exception_id": "Eb", "effect": "ALLOW", "basket_id": "B"},
                       {"exception_id": "Ec", "effect": "ALLOW", "basket_id": "C"}])
CHAIN3F = {"a_cap": G("$700M"), "b_cap": G("$650M"), "c_cap": G("$250M")}
expect_verdict("sublimit", "chain_under_all_pools", CHAIN3, CHAIN3F, "COMPLIANT_CERTIFIED",
               items=[_it("C", "$200M", "i1"), _it("B", "$300M", "i2"), _it("A", "$100M", "i3")])
expect_verdict("sublimit", "chain_over_root_via_leaf", CHAIN3, CHAIN3F, "BREACHED",
               items=[_it("C", "$250M", "i1"), _it("A", "$500M", "i2")])
expect_verdict("sublimit", "chain_over_mid_via_leaf", CHAIN3, CHAIN3F, "BREACHED",
               items=[_it("C", "$250M", "i1"), _it("B", "$450M", "i2")])


def _cycle_case(name, baskets):
    def fn():
        try:
            compile_rule_program(P(baskets=baskets,
                                   exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                                                "basket_id": baskets[0]["basket_id"]}]))
        except LogicError:
            return True, "LogicError"
        return False, "compiled without raising"
    check("sublimit", name, fn)


_cycle_case("cycle_a_b_a_raises",
            [{"basket_id": "A", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$10M"}, "sublimit_of": "B"},
             {"basket_id": "B", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$10M"}, "sublimit_of": "A"}])
_cycle_case("cycle_self_raises",
            [{"basket_id": "A", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$10M"}, "sublimit_of": "A"}])
_cycle_case("unknown_parent_raises",
            [{"basket_id": "A", "cycle_mode": "pre_cap",
              "aggregate_cap": {"const": "$10M"}, "sublimit_of": "ZZZ"}])

# --- Group I: cross-doc balance-vs-limit (10-Q drawn vs 8-K limit) ---
BAL = P(baskets=[{"basket_id": "REV", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "limit"}}],
        exceptions=[{"exception_id": "E1", "effect": "ALLOW", "basket_id": "REV"}])
BALF = {"limit": {"value": "$700M", "grounded": True, "verbatim": "$700M",
                  "doc_id": "8K", "page_number": 3, "decision": "VERIFIED_FAST"}}


def _balance_under():
    pl = ev(BAL, BALF, items=[{"item_id": "q1", "amount": "$600M", "basket_id": "REV",
                               "doc_id": "10Q", "page_number": 12}])
    by = {b["basket_id"]: b for b in pl["baskets"]}
    ok = (pl["verdict"] == "COMPLIANT_CERTIFIED"
          and by["REV"]["headroom"] == 100000000.0
          and by["REV"]["aggregate"]["total"] == 600000000.0)
    return ok, f"verdict={pl['verdict']} headroom={by['REV']['headroom']}"


check("balance", "drawn_under_limit_headroom", _balance_under)
expect_verdict("balance", "drawn_over_limit_breaches", BAL, BALF, "BREACHED",
               items=[{"item_id": "q1", "amount": "$750M",
                       "basket_id": "REV", "doc_id": "10Q", "page_number": 12}])
expect_verdict("balance", "drawn_expr_under_limit", BAL, BALF, "COMPLIANT_CERTIFIED",
               items=[{"item_id": "q1", "drawn": "$600M", "basket_id": "REV"}],
               item_expr={"field": "drawn"})
expect_verdict("balance", "drawn_expr_over_limit", BAL, BALF, "BREACHED",
               items=[{"item_id": "q1", "drawn": "$750M", "basket_id": "REV"}],
               item_expr={"field": "drawn"})
expect_failclosed("sublimit", "descendant_hole_exceeds_pools", SUB, SUBF,
                  items=[_it("LC", "$200M", "i1"), _it("REV", "$400M", "i2")],
                  holes=[{"reason": "lc exposure", "basket_id": "LC",
                          "max_amount": 150000000}])
expect_verdict("sublimit", "descendant_hole_fits_pools", SUB, SUBF, "COMPLIANT_CERTIFIED",
               items=[_it("LC", "$200M", "i1"), _it("REV", "$400M", "i2")],
               holes=[{"reason": "lc exposure", "basket_id": "LC",
                       "max_amount": 50000000}])


def _trace_genuine():
    pl = ev(SUB, SUBF, items=[_it("LC", "$200M", "i1"), _it("REV", "$400M", "i2")])
    errs = validate_program_trace(pl)
    return errs == [], f"errors={errs}"


check("sublimit", "trace_validation_genuine_ok", _trace_genuine)


def _trace_forged():
    pl = ev(SUB, SUBF, items=[_it("LC", "$250M", "i1"), _it("REV", "$500M", "i2")])
    forged = dict(pl)
    forged["verdict"] = "COMPLIANT_CERTIFIED"
    forged["outcome"] = "ALLOW"
    forged["errors"] = []
    errs = validate_program_trace(forged)
    return any("sublimit ancestor" in e for e in errs), f"errors={errs}"


check("sublimit", "trace_validation_rejects_forged_compliant", _trace_forged)

# --- timing ---
t0 = time.perf_counter()
for _ in range(20):
    ev(AGG, {}, items=ITEMS24)
timing_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

n = len(results)
ok_n = sum(1 for _g, _n, ok, _d in results if ok)
groups = sorted({g for g, _n, _ok, _d in results})
print(f"COMPOSITIONAL_PROGRAM_SUITE n={n} ok={ok_n} acc={ok_n / max(n, 1):.3f} "
      f"false_green={false_green} groups={groups}")
print(f"timing={timing_ms:.2f}ms/program fg=0.00-expected")
_real_n = sum(1 for _g, _n, _ok, _d in results if _g == "realdocs")
print(f"realdocs rows={_real_n} (bar >=15)")
for g, name, ok, detail in results:
    if not ok:
        print(f"  FAIL [{g}] {name}: {detail}")
sys.exit(0 if (ok_n == n and false_green == 0 and _real_n >= 15) else 1)
