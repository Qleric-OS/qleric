"""diff module (split from qleric/solve.py; see __init__)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence
from ..program import RuleProgram, compile_rule_program
from ..solve.common import SOLVE_VERSION, _round6, _typed_of_record, _typed_of_scalar
from .guard import (
    _guard_components, _guard_field_refs_ordered, _guard_parse_locator,
    _guard_unwrap, guard_program_diff,
)
from ..solve.simulate import find_temporal_cliffs
from ..solve.spread import solve_interpretation_spread
from ..solve.stacking import solve_max_capacity
from ..solve.tipping import _TIP_NUMERIC_KINDS, _tip_is_num, solve_tipping_point


DIFF_CAPACITY_VERSION = "1.0"
_DPC_UNRESOLVED = "UNRESOLVED_CLAUSE_DIFF"
_DPC_SIGN = "delta = after - before (post minus pre)"

__all__ = ["DIFF_CAPACITY_VERSION", "diff_program_capacity"]


def _dpc_unwrap(obj: Any) -> tuple[Any, dict[str, Any], Any, Any, Any]:
    """(program, facts, items, tables_reconciliation, derived_specs).

    Delegates to the guard's sole unwrap (:func:`_guard_unwrap`); tuple
    inputs keep the legacy pass-through (compile pair rejects them).
    """
    if isinstance(obj, (list, tuple)):
        return obj, {}, None, None, None
    unw = _guard_unwrap(obj, None, None)
    return (unw["program"], unw["facts"], unw["items"] or None,
            unw["tables_reconciliation"], unw["derived_specs"])


def _dpc_num(v: Any) -> float | None:
    return float(v) if _tip_is_num(v) else None


def _dpc_cap_value(res: Mapping[str, Any]) -> Any:
    v = res.get("capacity")
    if v is None and "max_capacity" in res:
        v = res.get("max_capacity")
    if _tip_is_num(v):
        return _round6(float(v))
    if v == "UNBOUNDED":
        return "UNBOUNDED"
    return None


def _dpc_side_caps(res: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for comp in list(res.get("candidates") or []) + list(res.get("components") or []):
        if not isinstance(comp, Mapping):
            continue
        bid = comp.get("basket_id")
        key = str(bid) if bid is not None else "__basketless__"
        out[key] = dict(comp)
    return out


def _dpc_components(prog: RuleProgram) -> dict[str, dict[str, Any]]:
    """Id -> spec maps per component group, for partition/asymmetry checks."""
    baskets = {str(b.basket_id): b for b in prog.baskets}
    exceptions = {str(e.exception_id): e for e in prog.exceptions}
    conditions = {str(c.condition_id): c for c in prog.conditions}
    windows = {str(w.window_id): w for w in prog.temporal_windows}
    return {"baskets": baskets, "exceptions": exceptions,
            "conditions": conditions, "windows": windows}


def _dpc_spec_dict(spec: Any) -> Any:
    try:
        return spec.to_dict()
    except Exception:
        return {"id": str(getattr(spec, "basket_id", None)
                          or getattr(spec, "exception_id", None)
                          or getattr(spec, "condition_id", None)
                          or getattr(spec, "window_id", None))}


def _dpc_locator_sets(locator: Any,
                      section_components: Any,
                      all_bare: Any = ()) -> dict[str, set[str]]:
    """Component-id grounding sets via the guard's sole locator parser.

    Regroups guard verdicts (bare id -> kind) into per-kind sets for
    :func:`_dpc_partition`. Malformed records yield no verdict here;
    the guard run that follows rejects the diff fail-closed.
    """
    sets: dict[str, set[str]] = {"mutated": set(), "added": set(),
                                 "deleted": set(), "unchanged": set()}
    if locator is None:
        return sets
    verdicts, _cos, _allow, _forbid, _pairs = _guard_parse_locator(
        locator, set(all_bare or ()), section_components, False, [])
    for bare, kind in verdicts.items():
        if kind in sets:
            sets[kind].add(bare)
    return sets


def _dpc_partition(b_comp: Mapping[str, Any], a_comp: Mapping[str, Any],
                   grounded: Mapping[str, set[str]]) -> dict[str, Any]:
    baskets_b = b_comp.get("baskets") or {}
    baskets_a = a_comp.get("baskets") or {}
    changed: list[str] = []
    unchanged: list[str] = []
    for bid in sorted(set(baskets_b) & set(baskets_a)):
        if _dpc_spec_dict(baskets_b[bid]) == _dpc_spec_dict(baskets_a[bid]):
            unchanged.append(bid)
        else:
            changed.append(bid)
    mutated = sorted(set(grounded.get("mutated") or ()) & set(baskets_b)
                     & set(baskets_a))
    return {
        "unchanged": unchanged,
        "mutated": mutated,
        "added": sorted(set(baskets_a) - set(baskets_b)),
        "deleted": sorted(set(baskets_b) - set(baskets_a)),
        "changed": changed,
    }


def _dpc_side_summary(prog: RuleProgram | None, res: Mapping[str, Any],
                      facts: Any, *, fail_closed: bool) -> dict[str, Any]:
    comp = _dpc_components(prog) if prog is not None else {}
    out: dict[str, Any] = {
        "program_id": prog.program_id if prog is not None else res.get("program_id"),
        "status": res.get("status"),
        "compile_ok": prog is not None,
        "basket_ids": sorted((comp.get("baskets") or {}).keys()),
        "exception_ids": sorted((comp.get("exception_ids") or comp.get("exceptions") or {}).keys())
        if comp else list(res.get("baskets") or []),
        "condition_ids": sorted((comp.get("conditions") or {}).keys()),
        "window_ids": sorted((comp.get("windows") or {}).keys()),
        "fact_names": list(facts.keys())[:64] if isinstance(facts, Mapping) else [],
    }
    if not fail_closed:
        out["capacity"] = _dpc_cap_value(res)
        out["max_capacity"] = res.get("max_capacity")
        out["capacity_status"] = res.get("capacity_status")
        out["unbounded"] = bool(res.get("unbounded"))
        out["ok"] = bool(res.get("ok"))
        out["baskets"] = list(res.get("baskets") or [])
        out["per_item_max"] = res.get("per_item_max")
    return out


def _dpc_fail(*, code: str, reasons: list[dict[str, Any]], partition: Any,
              side_b: dict[str, Any], side_a: dict[str, Any],
              prog_id_b: Any, prog_id_a: Any,
              guard_result: Any = None, notes: Sequence[str] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "status": _DPC_UNRESOLVED,
        "decision": "compile_failed" if code in ("COMPILE_NOT_CLEAN", "ASYMMETRIC_COMPILATION") else "ungrounded",
        "code": code,
        "reasons": reasons,
        "partition": partition,
        "before": side_b,
        "after": side_a,
        "program_id_before": prog_id_b,
        "program_id_after": prog_id_a,
        "capacity_before": None,
        "capacity_after": None,
        "max_capacity_before": None,
        "max_capacity_after": None,
        "delta_usd": None,
        "delta_pct": None,
        "capacity_delta": None,
        "delta": None,
        "tipping_point_before": None,
        "tipping_point_after": None,
        "tipping_delta": None,
        "tipping_delta_pct": None,
        "direction": None,
        "new_unbounded_loopholes": [],
        "closed_unbounded_loopholes": [],
        "new_temporal_arbitrage": [],
        "closed_temporal_arbitrage": [],
        "per_basket": [],
        "basket_diffs": [],
        "sign_convention": _DPC_SIGN,
        "solve_version": SOLVE_VERSION,
        "diff_version": DIFF_CAPACITY_VERSION,
        "cost_usd": 0.0,
        "notes": [str(n) for n in notes],
    }
    if guard_result is not None:
        out["guard"] = guard_result
    return out


def _dpc_safe_solve(prog_raw: Any, facts: Any, kw: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return solve_max_capacity(prog_raw, facts, **dict(kw))
    except Exception as exc:  # fail-closed stub; guard decides final status
        return {
            "ok": False, "status": "compile_failed", "verified": False,
            "capacity": None, "capacity_status": "compile_failed",
            "max_capacity": None, "aggregate_capacity": None,
            "unbounded": False, "uncapped": False, "per_item_max": None,
            "baskets": [], "basket_ids": [], "components": [],
            "candidates": [], "excluded": [], "rejected": [],
            "witness_items": [], "temporal_alerts": [],
            "loophole_alerts": [], "alerts": [], "paths": [],
            "notes": [f"solve_max_capacity failed: {type(exc).__name__}: {exc}"],
            "error": f"{type(exc).__name__}: {exc}",
            "cost_usd": 0.0,
        }


def _dpc_ref_fields(prog: RuleProgram) -> list[str]:
    try:
        return _guard_field_refs_ordered(prog.to_dict())
    except Exception:
        return []


def _dpc_numeric_kind(v: Any) -> str | None:
    try:
        if isinstance(v, Mapping) and "value" in v:
            t = _typed_of_record(v)
        else:
            t = _typed_of_scalar(v)
    except Exception:
        return None
    kind = str(t.get("kind") or "")
    return kind if kind in _TIP_NUMERIC_KINDS and _tip_is_num(t.get("value")) else None


def _dpc_infer_target(progs: Sequence[RuleProgram],
                      fact_sets: Sequence[Any]) -> str | None:
    refs: list[str] = []
    for p in progs:
        for f in _dpc_ref_fields(p):
            if f not in refs:
                refs.append(f)
    numeric: list[str] = []
    for facts in fact_sets:
        if not isinstance(facts, Mapping):
            continue
        for name, v in facts.items():
            if isinstance(name, str) and _dpc_numeric_kind(v) and name not in numeric:
                numeric.append(name)

    def _rank(name: str, order: int) -> tuple[int, int]:
        low = name.lower()
        score = 0
        if "ebitda" in low:
            score -= 4
        if "metric" in low:
            score -= 2
        if "amount" in low:
            score -= 1
        return (score, order)

    ref_numeric = [n for n in refs if n in numeric]
    if ref_numeric:
        return min(ref_numeric, key=lambda n: _rank(n, refs.index(n)))
    if numeric:
        return min(numeric, key=lambda n: _rank(n, numeric.index(n)))
    return None


def _dpc_tipping_value(res: Mapping[str, Any]) -> float | None:
    v = _dpc_num(res.get("nearest_value"))
    if v is not None:
        return _round6(v)
    for c in (res.get("certified_tipping_points") or []):
        if isinstance(c, Mapping) and _tip_is_num(c.get("value")):
            return _round6(float(c["value"]))
    for c in (res.get("tipping_points") or []):
        if isinstance(c, Mapping) and _tip_is_num(c.get("value")):
            return _round6(float(c["value"]))
    return None


def _dpc_tipping(prog: Any, facts: Any, target: str,
                 shared: Mapping[str, Any],
                 eval_kw: Mapping[str, Any]) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    for key in ("valid_as_of", "as_of", "filed_as_of"):
        if shared.get(key) is not None:
            kw[key] = shared[key]
    for key in ("items", "item_expr", "derived_specs",
                "tables_reconciliation", "holes", "struck_spans", "docs",
                "temporal_rules"):
        if key in eval_kw:
            kw[key] = eval_kw[key]
    try:
        res = solve_tipping_point(prog, facts, target, **kw)
    except Exception as exc:
        return {"target_field": target, "ok": False, "status": "needs_review",
                "value": None, "nearest_value": None, "baseline_value": None,
                "certified_values": [], "cliff_count": 0,
                "error": f"{type(exc).__name__}: {exc}"}
    return {
        "target_field": target,
        "ok": bool(res.get("ok")),
        "status": res.get("status"),
        "value": _dpc_tipping_value(res),
        "nearest_value": _dpc_num(res.get("nearest_value")),
        "baseline_value": _dpc_num(res.get("baseline_value")),
        "certified_values": [_round6(float(c["value"]))
                            for c in (res.get("certified_tipping_points") or [])
                            if isinstance(c, Mapping) and _tip_is_num(c.get("value"))],
        "cliff_count": int(res.get("cliff_count") or 0),
    }


def _dpc_cliffs(prog: RuleProgram, facts: Any, shared: Mapping[str, Any],
                eval_kw: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    if not prog.temporal_windows and not eval_kw.get("temporal_rules"):
        return None
    kw: dict[str, Any] = {}
    for key in ("valid_as_of", "filed_as_of", "items", "item_expr",
                "derived_specs", "tables_reconciliation", "holes",
                "temporal_rules", "track_filed_as_of"):
        if key in eval_kw:
            kw[key] = eval_kw[key]
    for key in ("valid_as_of", "filed_as_of"):
        if shared.get(key) is not None:
            kw[key] = shared[key]
    try:
        res = find_temporal_cliffs(prog, facts, shared.get("date_range"), **kw)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for c in res.get("cliffs") or []:
        if isinstance(c, Mapping):
            out.append({
                "date": c.get("date"),
                "previous_date": c.get("previous_date"),
                "changed_fields": [str(x.get("field")) for x in (c.get("changes") or [])
                                   if isinstance(x, Mapping)],
            })
    return out


def _dpc_compile_pair(raw_b, raw_a, facts_b, facts_a):
    """Compile both sides; (prog_b, prog_a, fail_result|None)."""
    prog_b: RuleProgram | None = None
    prog_a: RuleProgram | None = None
    compile_reasons: list[dict[str, Any]] = []
    for side, raw in (("before", raw_b), ("after", raw_a)):
        try:
            compiled = raw if isinstance(raw, RuleProgram) \
                else compile_rule_program(raw)
        except Exception as exc:
            compile_reasons.append({
                "code": "COMPILE_NOT_CLEAN", "side": side,
                "detail": f"{type(exc).__name__}: {exc}"})
            continue
        if side == "before":
            prog_b = compiled
        else:
            prog_a = compiled
    if compile_reasons or prog_b is None or prog_a is None:
        empty_comp = {"baskets": {}, "exceptions": {}, "conditions": {},
                      "windows": {}}
        part = _dpc_partition(empty_comp, empty_comp,
                              {"mutated": set(), "added": set(),
                               "deleted": set(), "unchanged": set()})
        return prog_b, prog_a, _dpc_fail(
            code="COMPILE_NOT_CLEAN", reasons=compile_reasons, partition=part,
            side_b=_dpc_side_summary(prog_b, {}, facts_b, fail_closed=True),
            side_a=_dpc_side_summary(prog_a, {}, facts_a, fail_closed=True),
            prog_id_b=prog_b.program_id if prog_b else None,
            prog_id_a=prog_a.program_id if prog_a else None,
            notes=["program failed to compile; no economic delta emitted"])

    return prog_b, prog_a, None


def _dpc_run_guard(before_program, after_program, cap_b, cap_a,
                   prog_b, prog_a, partition, facts_b, facts_a,
                   items_b, items_a, docs, docs_before, docs_after,
                   locator, section_components, proposer_inputs,
                   mutated_texts, unchanged_texts,
                   attested_inherited_facts, valid_as_of, filed_as_of):
    """Sole-predicate guard delegation; (guard_result, fail_result|None)."""
    guard_result: dict[str, Any] | None = None
    # Sole predicate: guard_program_diff (46.3). The interim mirror that
    # lived here was deleted when the guard landed; `guard=False` is
    # accepted for call-shape compatibility but never bypasses it.
    guard_fn = globals().get("guard_program_diff")
    if callable(guard_fn):
        import inspect as _inspect
        gkw: dict[str, Any] = {
            "locator": locator, "section_components": section_components,
            "facts_before": facts_b, "facts_after": facts_a,
            "items_before": items_b, "items_after": items_a,
            "docs": docs,
            "docs_before": docs_before, "docs_after": docs_after,
            "witness_before": cap_b, "witness_after": cap_a,
            "proposer_inputs": proposer_inputs,
            "mutated_texts": mutated_texts,
            "unchanged_texts": unchanged_texts,
            "attested_inherited_facts": attested_inherited_facts,
            "valid_as_of": valid_as_of, "filed_as_of": filed_as_of,
        }
        try:
            params = _inspect.signature(guard_fn).parameters
            if not any(p.kind == _inspect.Parameter.VAR_KEYWORD
                       for p in params.values()):
                gkw = {k: v for k, v in gkw.items() if k in params}
            guard_result = guard_fn(before_program, after_program, **gkw)
        except Exception as exc:
            guard_result = {
                "ok": False, "status": _DPC_UNRESOLVED, "code": "GUARD_ERROR",
                "reasons": [{"code": "GUARD_ERROR", "side": "diff",
                             "detail": f"{type(exc).__name__}: {exc}"}],
            }
        if guard_result is not None and not guard_result.get("ok"):
            g_reasons = [dict(r) for r in (guard_result.get("reasons") or [])
                         if isinstance(r, Mapping)] or [
                {"code": str(guard_result.get("code") or "ASYMMETRIC_COMPILATION"),
                 "side": "diff", "detail": "guard rejected the diff"}]
            return guard_result, _dpc_fail(
                code=str(guard_result.get("code") or g_reasons[0].get("code")
                         or "ASYMMETRIC_COMPILATION"),
                reasons=g_reasons,
                partition=guard_result.get("partition") or partition,
                side_b=guard_result.get("before")
                or _dpc_side_summary(prog_b, cap_b, facts_b, fail_closed=True),
                side_a=guard_result.get("after")
                or _dpc_side_summary(prog_a, cap_a, facts_a, fail_closed=True),
                prog_id_b=prog_b.program_id, prog_id_a=prog_a.program_id,
                guard_result=guard_result,
                notes=["guard rejected the diff; no economic delta emitted"])
    else:
        # Sole-predicate invariant: never emit deltas without the guard.
        return guard_result, _dpc_fail(
            code="GUARD_ERROR",
            reasons=[{"code": "GUARD_ERROR", "side": "diff",
                      "detail": "guard_program_diff unavailable; refusing to emit deltas"}],
            partition=partition,
            side_b=_dpc_side_summary(prog_b, cap_b, facts_b, fail_closed=True),
            side_a=_dpc_side_summary(prog_a, cap_a, facts_a, fail_closed=True),
            prog_id_b=prog_b.program_id, prog_id_a=prog_a.program_id,
            notes=["guard unavailable; no economic delta emitted"])

    return guard_result, None


def _dpc_per_basket(comp_b, comp_a, cap_b, cap_a, num_b):
    """Per-basket delta entries + loophole lists."""
    caps_b = _dpc_side_caps(cap_b)
    caps_a = _dpc_side_caps(cap_a)
    bid_set = sorted({k for k in set(caps_b) | set(caps_a)
                      if k != "__basketless__"})
    prog_bid_set = sorted(set(comp_b["baskets"]) | set(comp_a["baskets"]))
    for bid in prog_bid_set:
        if bid not in bid_set:
            bid_set.append(bid)
    per_basket: list[dict[str, Any]] = []
    new_loopholes: list[dict[str, Any]] = []
    closed_loopholes: list[dict[str, Any]] = []
    for bid in sorted(set(bid_set)):
        cb = caps_b.get(bid) or {}
        ca = caps_a.get(bid) or {}
        agg_b = _dpc_num(cb.get("aggregate_cap_value"))
        agg_a = _dpc_num(ca.get("aggregate_cap_value"))
        per_b = _dpc_num(cb.get("per_item_cap_value"))
        per_a = _dpc_num(ca.get("per_item_cap_value"))
        unb_b = bool(cb.get("unbounded")) if cb else None
        unb_a = bool(ca.get("unbounded")) if ca else None
        # Phantom filter: no cap evidence on either side (e.g. temporal
        # uniquified __added ids absent from solve caps) — emit nothing.
        if agg_b is None and agg_a is None and per_b is None and per_a is None \
                and unb_b is not True and unb_a is not True:
            continue
        in_b = bid in comp_b["baskets"]
        in_a = bid in comp_a["baskets"]
        if agg_b is not None and agg_a is not None:
            bdelta: float | None = _round6(agg_a - agg_b)
            bpct: float | None = _round6(bdelta / agg_b * 100.0) if agg_b != 0 else (
                0.0 if bdelta == 0 else None)
        else:
            bdelta, bpct = None, None
        if not in_b and in_a:
            change = "ADDED"
        elif in_b and not in_a:
            change = "REMOVED"
        elif unb_a and not unb_b:
            change = "NEW_UNBOUNDED"
        elif unb_b and not unb_a:
            change = "CLOSED_UNBOUNDED"
        elif bdelta is not None and bdelta > 0:
            change = "WIDENED"
        elif bdelta is not None and bdelta < 0:
            change = "NARROWED"
        elif cb.get("per_item_cap_value") != ca.get("per_item_cap_value"):
            change = "CHANGED"
        else:
            change = "UNCHANGED"
        exc_ids = sorted(set(cb.get("exception_ids") or [])
                         | set(ca.get("exception_ids") or []))
        entry = {
            "basket_id": bid,
            "change": change,
            "before_aggregate_cap_value": agg_b,
            "after_aggregate_cap_value": agg_a,
            "before_per_item_cap_value": per_b,
            "after_per_item_cap_value": per_a,
            "delta_usd": bdelta,
            "delta_pct": bpct,
            "before_unbounded": unb_b,
            "after_unbounded": unb_a,
            "before_capacity_status": cb.get("capacity_status"),
            "after_capacity_status": ca.get("capacity_status"),
            "exception_ids": exc_ids,
            "label": ca.get("label") or cb.get("label") or "",
        }
        per_basket.append(entry)
        if unb_a and not unb_b:
            new_loopholes.append({
                "basket_id": bid, "exception_ids": exc_ids,
                "label": entry["label"], "change": "NEW_UNBOUNDED",
                "kind": "unbounded_loophole",
                "before_aggregate_cap_value": agg_b,
                "after_aggregate_cap_value": None,
                "before_unbounded": unb_b, "after_unbounded": True,
                "unbounded": True, "capacity_status": "UNBOUNDED",
            })
        elif unb_b and not unb_a:
            closed_loopholes.append({
                "basket_id": bid, "exception_ids": exc_ids,
                "label": entry["label"], "change": "CLOSED_UNBOUNDED",
                "kind": "unbounded_loophole_closed",
                "before_aggregate_cap_value": None,
                "after_aggregate_cap_value": agg_a,
                "before_unbounded": True, "after_unbounded": False,
                "unbounded": False, "capacity_status": "FINITE",
            })
    if cap_a.get("unbounded") and not cap_b.get("unbounded") \
            and not new_loopholes and "__basketless__" not in {
                e["basket_id"] for e in new_loopholes}:
        bc = caps_a.get("__basketless__") or {}
        if bc.get("basket_id") is None and (bc.get("unbounded") or cap_a.get("baskets") == []):
            new_loopholes.append({
                "basket_id": None, "basketless": True,
                "exception_ids": sorted(set(bc.get("exception_ids") or [])),
                "label": bc.get("label") or "basketless_allow",
                "change": "NEW_UNBOUNDED", "kind": "unbounded_loophole",
                "before_aggregate_cap_value": num_b,
                "after_aggregate_cap_value": None,
                "before_unbounded": False, "after_unbounded": True,
                "unbounded": True, "capacity_status": "UNBOUNDED",
            })

    return per_basket, new_loopholes, closed_loopholes


def _dpc_arb(alerts_b, alerts_a):
    by_b: dict[str, dict[str, Any]] = {}
    for a in alerts_b:
        if isinstance(a, Mapping) and a.get("window_id"):
            by_b[str(a["window_id"])] = dict(a)
    new_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for a in alerts_a:
        if not isinstance(a, Mapping) or not a.get("window_id"):
            continue
        wid = str(a["window_id"])
        seen.add(wid)
        entry = dict(a)
        prev = by_b.get(wid)
        if prev is None:
            entry["change"] = "NEW"
        else:
            in_b_num, in_a_num = _dpc_num(prev.get("capacity_in_window")), \
                _dpc_num(a.get("capacity_in_window"))
            if in_b_num is not None and in_a_num is not None and in_a_num <= in_b_num:
                continue
            if in_b_num is not None and in_a_num is not None:
                entry["change"] = "ENLARGED"
            elif in_a_num is None and in_b_num is not None:
                entry["change"] = "ENLARGED"
            else:
                continue
            entry["before_capacity_in_window"] = prev.get("capacity_in_window")
        new_out.append(entry)
    closed_out = [{**v, "change": "CLOSED"} for k, v in by_b.items()
                  if k not in seen]
    return new_out, closed_out



def _dpc_tip_cliffs(prog_b, prog_a, raw_b, raw_a, facts_b, facts_a,
                    shared_dates, eval_kw, target_field,
                    include_tipping, include_temporal_cliffs, notes):
    """Tipping points + temporal cliffs for both sides."""
    cliffs_b = _dpc_cliffs(prog_b, facts_b, shared_dates, eval_kw) \
        if include_temporal_cliffs else None
    cliffs_a = _dpc_cliffs(prog_a, facts_a, shared_dates, eval_kw) \
        if include_temporal_cliffs else None
    dates_b = {c["date"] for c in (cliffs_b or [])}
    new_cliffs = [c for c in (cliffs_a or []) if c["date"] not in dates_b]

    tip_b = tip_a = None
    tip_val_b = tip_val_a = None
    tip_target = target_field
    if include_tipping:
        if tip_target is None:
            tip_target = _dpc_infer_target((prog_b, prog_a), (facts_b, facts_a))
        if tip_target is not None:
            tip_b = _dpc_tipping(raw_b, facts_b, str(tip_target), shared_dates, eval_kw)
            tip_a = _dpc_tipping(raw_a, facts_a, str(tip_target), shared_dates, eval_kw)
            tip_val_b, tip_val_a = tip_b.get("value"), tip_a.get("value")
        else:
            notes.append("tipping point skipped: no numeric target field resolvable")
    tip_delta = tip_delta_pct = None
    if tip_val_b is not None and tip_val_a is not None:
        tip_delta = _round6(float(tip_val_a) - float(tip_val_b))
        if float(tip_val_b) != 0:
            tip_delta_pct = _round6(tip_delta / float(tip_val_b) * 100.0)

    return (tip_b, tip_a, tip_val_b, tip_val_a, tip_delta, tip_delta_pct,
            tip_target, new_cliffs, cliffs_b, cliffs_a)


def _dpc_spread_diff(
    prog_b: Any, prog_a: Any, facts_b: Mapping[str, Any],
    facts_a: Mapping[str, Any], valid_as_of: str | None,
    filed_as_of: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float | None]:
    if not (prog_b.assumptions or prog_a.assumptions):
        return None, None, None
    try:
        sb = solve_interpretation_spread(
            prog_b, facts_b, valid_as_of=valid_as_of, filed_as_of=filed_as_of)
        sa = solve_interpretation_spread(
            prog_a, facts_a, valid_as_of=valid_as_of, filed_as_of=filed_as_of)
        delta = (_round6(float(sa["total_spread"]) - float(sb["total_spread"]))
                 if isinstance(sb.get("total_spread"), (int, float))
                 and isinstance(sa.get("total_spread"), (int, float)) else None)
        return sb, sa, delta
    except Exception:
        return None, None, None


def diff_program_capacity(
    before_program: Any,
    after_program: Any,
    facts: Any = None,
    *,
    facts_before: Any = None,
    facts_after: Any = None,
    fields: Any = None,
    locator: Any = None,
    section_components: Any = None,
    deleted_component_ids: Any = None,
    added_component_ids: Any = None,
    mutated_component_ids: Any = None,
    docs_before: Any = None,
    docs_after: Any = None,
    docs: Any = None,
    items_before: Any = None,
    items_after: Any = None,
    target_field: str | None = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    dates: Any = None,
    date_range: Any = None,
    temporal_rules: Any = None,
    include_tipping: bool = True,
    include_temporal_cliffs: bool = True,
    max_paths: int = 64,
    proposer_inputs: Any = None,
    mutated_texts: Any = None,
    unchanged_texts: Any = None,
    attested_inherited_facts: Any = None,
    guard: bool = True,
    **eval_kw: Any,
) -> dict[str, Any]:
    """Before/after economic diff of two compiled programs, at $0.

    Deltas are POST minus PRE. ``locator`` is REQUIRED (fail-closed
    UNRESOLVED_CLAUSE_DIFF / LOCATOR_REQUIRED without a verdict).
    Both sides solve under one shared date context; deltas are numeric
    only when both capacities are finite. On guard failure the delta
    fields are None/empty and status/code/reasons mirror the guard.
    """
    for _alias in ("deltas", "flagged", "partition"):
        if locator is None and _alias in eval_kw:
            locator = eval_kw.pop(_alias)
        else:
            eval_kw.pop(_alias, None)
    if target_field is None:
        for _alias in ("tipping_field", "tipping_point_field"):
            if eval_kw.get(_alias) is not None:
                target_field = str(eval_kw.pop(_alias))
                break
    else:
        eval_kw.pop("tipping_field", None)
        eval_kw.pop("tipping_point_field", None)
    if class_facts := fields:
        if facts is None:
            facts = class_facts
    shared_dates = {"valid_as_of": valid_as_of, "as_of": as_of,
                    "filed_as_of": filed_as_of, "dates": dates,
                    "date_range": date_range}
    # Same shared context on BOTH sides (symmetry), never per-side dates.
    solve_shared: dict[str, Any] = {"max_paths": max_paths}
    for k in ("valid_as_of", "as_of", "filed_as_of", "dates"):
        if shared_dates.get(k) is not None:
            solve_shared[k] = shared_dates[k]

    raw_b, env_facts_b, env_items_b, env_tables_b, env_derived_b = \
        _dpc_unwrap(before_program)
    raw_a, env_facts_a, env_items_a, env_tables_a, env_derived_a = \
        _dpc_unwrap(after_program)

    def _facts_for(env: Mapping[str, Any], side: Any) -> Any:
        merged: dict[str, Any] = dict(env)
        for src in (facts, side):
            if isinstance(src, Mapping):
                merged.update(src)
        return merged if merged else None

    facts_b = _facts_for(env_facts_b, facts_before) \
        if (facts_before is not None or env_facts_b or facts is not None) else None
    facts_a = _facts_for(env_facts_a, facts_after) \
        if (facts_after is not None or env_facts_a or facts is not None) else None
    items_b = items_before if items_before is not None else env_items_b
    items_a = items_after if items_after is not None else env_items_a

    prog_b, prog_a, _compile_fail = _dpc_compile_pair(raw_b, raw_a, facts_b, facts_a)
    if _compile_fail is not None:
        return _compile_fail
    kw_b = dict(solve_shared)
    kw_a = dict(solve_shared)
    if "docs" not in eval_kw:
        if docs_before is not None:
            kw_b["docs"] = docs_before
        if docs_after is not None:
            kw_a["docs"] = docs_after
        if docs is not None:
            kw_b.setdefault("docs", docs)
            kw_a.setdefault("docs", docs)
    if temporal_rules is not None:
        eval_kw.setdefault("temporal_rules", temporal_rules)
    # Envelope solver context (synthesis-surfaced) fills per-side solve
    # kwargs only when the caller supplied none (eval_kw wins below).
    if env_tables_b is not None and "tables_reconciliation" not in eval_kw:
        kw_b.setdefault("tables_reconciliation", env_tables_b)
    if env_tables_a is not None and "tables_reconciliation" not in eval_kw:
        kw_a.setdefault("tables_reconciliation", env_tables_a)
    if env_derived_b is not None and "derived_specs" not in eval_kw:
        kw_b.setdefault("derived_specs", env_derived_b)
    if env_derived_a is not None and "derived_specs" not in eval_kw:
        kw_a.setdefault("derived_specs", env_derived_a)
    # NOTE: items are never forwarded into solve_max_capacity (it builds
    # a fresh routed witness and rejects items=); envelope/caller items
    # ride only to the guard's witness re-verification + tipping/cliffs.
    solve_kw = {k: v for k, v in eval_kw.items() if k != "items"}
    cap_b = _dpc_safe_solve(raw_b, facts_b, {**kw_b, **solve_kw})
    cap_a = _dpc_safe_solve(raw_a, facts_a, {**kw_a, **solve_kw})

    comp_b = _dpc_components(prog_b)
    comp_a = _dpc_components(prog_a)
    _all_bare = {cid for _k, cid in _guard_components(prog_b)} \
        | {cid for _k, cid in _guard_components(prog_a)}
    grounded = _dpc_locator_sets(locator, section_components, _all_bare)
    for extra, kind in ((deleted_component_ids, "deleted"),
                        (added_component_ids, "added"),
                        (mutated_component_ids, "mutated")):
        if isinstance(extra, (list, tuple, set)):
            grounded[kind] |= {str(x) for x in extra if x is not None}
    partition = _dpc_partition(comp_b, comp_a, grounded)

    guard_result, _guard_fail = _dpc_run_guard(
        before_program, after_program, cap_b, cap_a, prog_b, prog_a,
        partition, facts_b, facts_a, items_b, items_a, docs,
        docs_before, docs_after, locator, section_components,
        proposer_inputs, mutated_texts, unchanged_texts,
        attested_inherited_facts, valid_as_of, filed_as_of)
    if _guard_fail is not None:
        return _guard_fail
    # ---- verified economic diff (post minus pre) ----
    cap_before = _dpc_cap_value(cap_b)
    cap_after = _dpc_cap_value(cap_a)
    num_b, num_a = _dpc_num(cap_before), _dpc_num(cap_after)
    notes: list[str] = []
    if num_b is not None and num_a is not None:
        delta_usd: float | None = _round6(num_a - num_b)
        if num_b != 0:
            delta_pct: float | None = _round6(delta_usd / num_b * 100.0)
        else:
            delta_pct = 0.0 if delta_usd == 0 else None
    else:
        delta_usd = None
        delta_pct = None
        notes.append("delta_usd None: capacity not finite on both sides (both-finite rule)")

    per_basket, new_loopholes, closed_loopholes = _dpc_per_basket(
        comp_b, comp_a, cap_b, cap_a, num_b)
    new_arb, closed_arb = _dpc_arb([a for a in (cap_b.get("temporal_alerts") or [])],
                               [a for a in (cap_a.get("temporal_alerts") or [])])

    (tip_b, tip_a, tip_val_b, tip_val_a, tip_delta, tip_delta_pct,
     tip_target, new_cliffs, cliffs_b, cliffs_a) = _dpc_tip_cliffs(
        prog_b, prog_a, raw_b, raw_a, facts_b, facts_a, shared_dates,
        eval_kw, target_field, include_tipping,
        include_temporal_cliffs, notes)
    spread_b, spread_a, spread_delta = _dpc_spread_diff(
        prog_b, prog_a, facts_b, facts_a, valid_as_of, filed_as_of)
    loosened = bool(new_loopholes) or bool(new_arb) or (
        delta_usd is not None and delta_usd > 0) or (
        cap_after == "UNBOUNDED" and _dpc_num(cap_before) is not None)
    tightened = bool(closed_loopholes) or bool(closed_arb) or (
        delta_usd is not None and delta_usd < 0) or (
        cap_before == "UNBOUNDED" and _dpc_num(cap_after) is not None)
    if loosened and tightened:
        direction = "MIXED"
    elif loosened:
        direction = "LOOSENED"
    elif tightened:
        direction = "TIGHTENED"
    else:
        direction = "UNCHANGED"

    card = {
        "capacity_before": cap_before,
        "capacity_after": cap_after,
        "delta_usd": delta_usd,
        "delta_pct": delta_pct,
        "tipping_point_before": tip_val_b,
        "tipping_point_after": tip_val_a,
        "tipping_delta": tip_delta,
        "tipping_delta_pct": tip_delta_pct,
        "new_unbounded_loopholes": new_loopholes,
        "new_temporal_arbitrage": new_arb,
        "interpretation_spread_before": (spread_b.get("total_spread") if spread_b else None),
        "interpretation_spread_after": (spread_a.get("total_spread") if spread_a else None),
        "interpretation_spread_delta": spread_delta,
        "direction": direction,
        "status": "VERIFIED",
    }
    return {
        **card,
        "ok": True,
        "verified": True,
        "plain_status": "ok",
        "decision": "VERIFIED",
        "code": (guard_result or {}).get("code") or "OK",
        "reasons": (guard_result or {}).get("reasons") or [],
        "partition": (guard_result or {}).get("partition") or partition,
        "interpretation_spread": (
            {"before": spread_b, "after": spread_a, "spread_delta": spread_delta}
            if (spread_b or spread_a) else None),
        "max_capacity_before": cap_b.get("max_capacity"),
        "max_capacity_after": cap_a.get("max_capacity"),
        "capacity_status_before": cap_b.get("capacity_status"),
        "capacity_status_after": cap_a.get("capacity_status"),
        "unbounded_before": bool(cap_b.get("unbounded")),
        "unbounded_after": bool(cap_a.get("unbounded")),
        "capacity_delta": delta_usd,
        "delta": delta_usd,
        "tipping_target_field": str(tip_target) if tip_target else None,
        "tipping": ({"before": tip_b, "after": tip_a,
                     "target_field": str(tip_target),
                     "delta": tip_delta, "delta_pct": tip_delta_pct}
                    if tip_target else None),
        "closed_unbounded_loopholes": closed_loopholes,
        "closed_temporal_arbitrage": closed_arb,
        "temporal_cliffs_before": cliffs_b,
        "temporal_cliffs_after": cliffs_a,
        "new_temporal_cliffs": new_cliffs,
        "per_basket": per_basket,
        "basket_diffs": per_basket,
        "before": _dpc_side_summary(prog_b, cap_b, facts_b, fail_closed=False),
        "after": _dpc_side_summary(prog_a, cap_a, facts_a, fail_closed=False),
        "solve_before": cap_b,
        "solve_after": cap_a,
        "economic_impact_card": card,
        "program_id_before": prog_b.program_id,
        "program_id_after": prog_a.program_id,
        "valid_as_of": cap_b.get("valid_as_of"),
        "sign_convention": _DPC_SIGN,
        "solve_version": SOLVE_VERSION,
        "diff_version": DIFF_CAPACITY_VERSION,
        "guard": guard_result,
        "cost_usd": 0.0,
        "notes": notes,
    }
