"""Causal event propagation over persistent ``IssuerState`` (Leg 50.2).

Given ``IssuerState(t_0)`` and a newly arrived filing (amendment,
quarterly update, or restatement):
1. Ingests & diffs same-statement financial lines and reconciliation
   bridges via Seam 1 (:func:`qleric.surface.diff_state`).
2. When prior documents are supplied, diffs defined terms
   (:func:`diff_defined_terms`) and covenant capacity
   (:func:`diff_covenant_capacity`) on mutated clauses only.
3. Re-binds updated grounded facts into every compiled ``RuleProgram``
   and runs ``evaluate_program``, ``solve_optimal_path``,
   ``solve_interpretation_spread``, and optional ``solve_tipping_point``
   at $0 in <20ms to emit a unified State Transition Card.

Domain-free mechanism: zero domain words, stdlib + internal modules only.
"""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from ..algebra import compile_expr, evaluate_compiled
from ..program import bind_state_facts, compile_rule_program, evaluate_program
from ..program_ir import _canon_field_key
from ..solve.common import _round6
from ..solve.paths import solve_optimal_path
from ..solve.spread import solve_interpretation_spread
from ..solve.tipping import solve_tipping_point
from ..state import IssuerState, record_history
from .pipeline import diff_covenant_capacity
from .terms import diff_defined_terms

__all__ = ["propagate_filing", "normalize_verdict"]


def normalize_verdict(raw: Any, *, outcome: Any = None, has_baskets: bool = True) -> str:
    """Map evaluator verdict strings onto plain v7 states."""
    v = str(raw or "").strip().upper()
    if v == "BREACHED":
        return "BREACHED"
    if v in ("COMPLIANT", "COMPLIANT_CERTIFIED", "OK", "VERIFIED"):
        if not has_baskets and str(outcome or "").strip().upper() == "DENY":
            return "BREACHED"
        return "COMPLIANT"
    return "UNRESOLVED"


def _condition_margin(expr: Any, facts: Mapping[str, Any]) -> float | None:
    if not isinstance(expr, Mapping):
        return None
    op = str(expr.get("op") or "").lower()
    args = expr.get("args")
    if op not in ("le", "lt", "ge", "gt") or not isinstance(args, list) or len(args) != 2:
        return None
    try:
        lv = evaluate_compiled(compile_expr(args[0]), facts)
        rv = evaluate_compiled(compile_expr(args[1]), facts)
        ln = float(lv["value"] if isinstance(lv, Mapping) else lv)
        rn = float(rv["value"] if isinstance(rv, Mapping) else rv)
        return _round6((rn - ln) if op in ("le", "lt") else (ln - rn))
    except Exception:
        return None


def _extract_headroom(trace: Mapping[str, Any], facts: Mapping[str, Any] | None = None,
                      items: Sequence[Any] | None = None) -> float | None:
    baskets = [b for b in (trace.get("baskets") or []) if isinstance(b, Mapping)]
    def _b_hr(b: Mapping[str, Any]) -> float | None:
        agg = b.get("aggregate") if isinstance(b.get("aggregate"), Mapping) else None
        per = b.get("per_item") if isinstance(b.get("per_item"), Mapping) else None
        for slot in (agg, per, b):
            if slot and isinstance(slot.get("headroom"), (int, float)):
                return _round6(float(slot["headroom"]))
        return None
    # Prefer baskets explicitly targeted by caller items (or breached baskets)
    target_bids = {
        str(it.get("basket_id")) for it in (items or [])
        if isinstance(it, Mapping) and it.get("basket_id")
    }
    if target_bids:
        t_vals = [h for b in baskets if str(b.get("basket_id") or "") in target_bids and (h := _b_hr(b)) is not None]
        if t_vals:
            return _round6(min(t_vals))
    breached_vals = [h for b in baskets if b.get("breached") and (h := _b_hr(b)) is not None]
    if breached_vals:
        return _round6(min(breached_vals))
    win = trace.get("winning_basket_id")
    if win:
        for b in baskets:
            if str(b.get("basket_id") or "") == str(win):
                h = _b_hr(b)
                if h is not None:
                    return h
    vals = [h for b in baskets if (h := _b_hr(b)) is not None]
    if vals:
        return _round6(min(vals))
    if facts:
        margins = [
            m for c in (trace.get("conditions") or [])
            if isinstance(c, Mapping)
            and (m := _condition_margin(c.get("expr"), facts)) is not None
        ]
        if margins:
            return _round6(min(margins))
    return None


def _sync_facts_from_new_docs(state: IssuerState, new_ids: Sequence[str],
                              fact_updates: Mapping[str, Any] | None = None) -> list[str]:
    """Refresh matching ``state.facts`` entries from newly ingested statements/bridges."""
    fresh: dict[str, dict[str, Any]] = {}
    fresh_ranks: dict[str, tuple[int, int, str]] = {}
    new_set = set(str(x) for x in new_ids)
    for did in new_ids:
        tables = state.statements.get(did) or []
        if isinstance(tables, Mapping):
            tables = tables.get("tables") or []
        for tbl in tables:
            if not isinstance(tbl, Mapping):
                continue
            for claim in tbl.get("claims") or []:
                if not isinstance(claim, Mapping):
                    continue
                rk = _canon_field_key(claim.get("row_key") or claim.get("row_label"))
                if not rk:
                    continue
                val = claim.get("normalized_value", claim.get("scaled_value"))
                if val is None or isinstance(val, bool):
                    continue
                pkey = str(claim.get("period_key") or "")
                cur = str(claim.get("currency") or "USD").strip().upper()
                uk = str(claim.get("unit_kind") or "currency").strip().lower()
                is_iso = 1 if (len(pkey) >= 4 and pkey[:4].isdigit()) else 0
                is_cur = 1 if uk in ("currency", "money") else 0
                rank = (is_cur, is_iso, pkey)
                prev_rank = fresh_ranks.get(rk)
                if prev_rank is None or rank >= prev_rank:
                    fresh_ranks[rk] = rank
                    is_money = uk in ("currency", "money") or (uk == "number" and bool(cur) and abs(float(val)) >= 1e5)
                    disp = f"{cur} {float(val):.6f}".rstrip("0").rstrip(".") if is_money else float(val)
                    fresh[rk] = {
                        "value": disp, "numeric_value": float(val),
                        "currency": cur if is_money else None,
                        "grounded": bool(claim.get("grounded", True)),
                        "verbatim": str(claim.get("verbatim") or ""),
                        "doc_id": str(claim.get("doc_id") or did),
                        "period_key": pkey, "source": "propagated_filing",
                    }
    for b in state.reconciliation_bridges:
        if not isinstance(b, Mapping) or str(b.get("doc_id") or "") not in new_set:
            continue
        hk = _canon_field_key(b.get("headline_key"))
        hv = b.get("headline_value")
        if hk and isinstance(hv, (int, float)) and not isinstance(hv, bool):
            fresh[hk] = {
                "value": f"USD {float(hv):.6f}".rstrip("0").rstrip("."),
                "numeric_value": float(hv), "currency": "USD",
                "grounded": True, "doc_id": str(b.get("doc_id") or ""),
                "period_key": str(b.get("period_key") or ""),
                "source": "propagated_bridge",
            }
    updated: list[str] = []
    existing_canon = {_canon_field_key(k): k for k in state.facts}
    for ck, rec in fresh.items():
        if ck in existing_canon:
            orig_k = existing_canon[ck]
            state.facts[orig_k] = rec
            updated.append(orig_k)
        elif ck not in state.facts:
            state.facts[ck] = rec
            updated.append(ck)
    if isinstance(fact_updates, Mapping):
        for k, v in fact_updates.items():
            state.facts[str(k)] = v
            if str(k) not in updated:
                updated.append(str(k))
    return updated


def _program_field_names(prog: Any) -> set[str]:
    names: set[str] = set()
    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            f = node.get("field")
            if isinstance(f, str) and f:
                names.add(f)
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _walk(v)
    raw = prog.to_dict() if hasattr(prog, "to_dict") else prog
    _walk(raw)
    return names


def _narrow_facts(prog: Any, facts: Mapping[str, Any], target_field: str | None) -> dict[str, Any]:
    needed = _program_field_names(prog)
    if target_field:
        needed.add(str(target_field))
    if not needed:
        return dict(facts)
    out = {k: v for k, v in facts.items() if k in needed}
    return out if out else dict(facts)


def _safe_tipping(prog: Any, facts: Mapping[str, Any], target_field: str | None,
                  items: Sequence[Any] | None, valid_as_of: str | None,
                  filed_as_of: str | None) -> float | None:
    if not target_field or target_field not in facts:
        return None
    try:
        res = solve_tipping_point(
            prog, facts, target_field, items=items,
            valid_as_of=valid_as_of, filed_as_of=filed_as_of)
        val = res.get("nearest_value")
        if val is None:
            val = res.get("tipping_point")
        if val is None and isinstance(res.get("tipping_points"), list) and res["tipping_points"]:
            val = res["tipping_points"][0]
        if isinstance(val, Mapping):
            val = val.get("value")
        return _round6(float(val)) if isinstance(val, (int, float)) else None
    except Exception:
        return None


def _propagate_one_program(
    pid: str,
    prog_before_raw: Any,
    prog_after_raw: Any,
    state_before: IssuerState,
    state_after: IssuerState,
    *,
    items: Sequence[Any] | None,
    target_field: str | None,
    objective_scope: str | None,
    objective_tier: int | str | None,
    valid_as_of: str | None,
    filed_as_of: str | None,
) -> dict[str, Any]:
    prog_b = compile_rule_program(prog_before_raw)
    prog_a = compile_rule_program(prog_after_raw)
    facts_b = _narrow_facts(prog_b, bind_state_facts(prog_b, state_before), target_field)
    facts_a = _narrow_facts(prog_a, bind_state_facts(prog_a, state_after), target_field)

    eff_items = list(items) if items is not None else []
    tr_b = evaluate_program(
        prog_b, facts_b, items=eff_items, valid_as_of=valid_as_of,
        filed_as_of=filed_as_of, summary_only=True).to_dict()
    tr_a = evaluate_program(
        prog_a, facts_a, items=eff_items, valid_as_of=valid_as_of,
        filed_as_of=filed_as_of, summary_only=True).to_dict()
    v_b = normalize_verdict(tr_b.get("verdict"), outcome=tr_b.get("outcome"), has_baskets=bool(prog_b.baskets))
    v_a = normalize_verdict(tr_a.get("verdict"), outcome=tr_a.get("outcome"), has_baskets=bool(prog_a.baskets))
    hr_b = _extract_headroom(tr_b, facts_b, items=eff_items)
    hr_a = _extract_headroom(tr_a, facts_a, items=eff_items)
    hr_delta = _round6(hr_a - hr_b) if (hr_b is not None and hr_a is not None) else None

    try:
        path_b = solve_optimal_path(
            prog_b, facts_b, objective_scope=objective_scope,
            objective_tier=objective_tier, valid_as_of=valid_as_of,
            filed_as_of=filed_as_of)
    except Exception:
        path_b = {}
    try:
        path_a = solve_optimal_path(
            prog_a, facts_a, objective_scope=objective_scope,
            objective_tier=objective_tier, valid_as_of=valid_as_of,
            filed_as_of=filed_as_of)
    except Exception:
        path_a = {}
    cap_b = path_b.get("objective_capacity")
    cap_a = path_a.get("objective_capacity")
    cap_delta = (_round6(float(cap_a) - float(cap_b))
                 if isinstance(cap_b, (int, float)) and isinstance(cap_a, (int, float))
                 else None)

    has_assumptions = bool(
        prog_b.assumptions or prog_a.assumptions
        or state_before.assumptions or state_after.assumptions
    )
    sp_b = sp_a = sp_delta = None
    if has_assumptions:
        try:
            sp_b = solve_interpretation_spread(
                prog_b, facts_b, objective_scope=objective_scope,
                objective_tier=objective_tier, state=state_before,
                valid_as_of=valid_as_of, filed_as_of=filed_as_of)
            sp_a = solve_interpretation_spread(
                prog_a, facts_a, objective_scope=objective_scope,
                objective_tier=objective_tier, state=state_after,
                valid_as_of=valid_as_of, filed_as_of=filed_as_of)
            if isinstance(sp_b.get("total_spread"), (int, float)) \
                    and isinstance(sp_a.get("total_spread"), (int, float)):
                sp_delta = _round6(float(sp_a["total_spread"]) - float(sp_b["total_spread"]))
        except Exception:
            sp_b = sp_a = sp_delta = None

    tip_b = _safe_tipping(prog_b, facts_b, target_field, items, valid_as_of, filed_as_of)
    tip_a = _safe_tipping(prog_a, facts_a, target_field, items, valid_as_of, filed_as_of)
    tip_delta = _round6(tip_a - tip_b) if (tip_b is not None and tip_a is not None) else None

    return {
        "program_id": pid,
        "verdict_before": v_b,
        "verdict_after": v_a,
        "flipped": v_b != v_a,
        "breach_triggered": (v_b == "COMPLIANT" and v_a == "BREACHED"),
        "headroom_before": hr_b,
        "headroom_after": hr_a,
        "headroom_delta": hr_delta,
        "capacity_before": cap_b,
        "capacity_after": cap_a,
        "capacity_delta": cap_delta,
        "optimal_path_after": {
            "max_capacity": cap_a,
            "steps": path_a.get("steps") or [],
            "witness_verified": bool(path_a.get("witness_verified")),
        },
        "tipping_before": tip_b,
        "tipping_after": tip_a,
        "tipping_delta": tip_delta,
        "interpretation_spread_before": (sp_b.get("total_spread") if sp_b else None),
        "interpretation_spread_after": (sp_a.get("total_spread") if sp_a else None),
        "interpretation_spread_delta": sp_delta,
        "per_assumption_impact": (sp_a.get("per_assumption_impact") if sp_a else []),
    }


def propagate_filing(
    state: Any,
    new_docs: Any,
    *,
    prior_docs: Any = None,
    items: Sequence[Any] | None = None,
    fact_updates: Mapping[str, Any] | None = None,
    target_field: str | None = None,
    objective_scope: str | None = None,
    objective_tier: int | str | None = None,
    query: str = "",
    program: Any = None,
    no_llm: bool = False,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    chat_fn: Any = None,
) -> dict[str, Any]:
    """Propagate a new filing through ``IssuerState(t_0) -> IssuerState(t_1)``.

    Returns a unified State Transition Card carrying financial/formula
    deltas, term/covenant deltas, and exact per-program compliance,
    headroom, capacity, tipping-point, and interpretation-spread shifts.
    """
    from ..surface import _doc_entries, diff_state, json_clean

    st_before = state if isinstance(state, IssuerState) else IssuerState.from_dict(state)
    st_before = IssuerState.from_dict(st_before.to_dict())

    diff_res = diff_state(
        st_before, new_docs, query=query, program=program,
        no_llm=no_llm, as_of=as_of, chat_fn=chat_fn)
    st_after = IssuerState.from_dict(diff_res["state"])
    updated_facts = _sync_facts_from_new_docs(
        st_after, diff_res.get("doc_ids") or [], fact_updates=fact_updates)

    term_deltas: list[dict[str, Any]] = []
    covenant_delta: dict[str, Any] | None = None
    if prior_docs is not None:
        prior_map = {did: doc for did, _b, doc, _p in _doc_entries(prior_docs)}
        new_map = {did: doc for did, _b, doc, _p in _doc_entries(new_docs)}
        if prior_map and new_map:
            try:
                td = diff_defined_terms(prior_map, new_map)
                term_deltas = list(
                    td.get("mutations") or td.get("transitions")
                    or td.get("findings") or []
                )
            except Exception:
                term_deltas = []
            try:
                cd = diff_covenant_capacity(
                    prior_map, new_map, deterministic=no_llm,
                    as_of=as_of, filed_as_of=filed_as_of)
                covenant_delta = cd
                if cd.get("ok") and cd.get("program_after") is not None:
                    prog_a = cd["program_after"]
                    pid_a = str(getattr(prog_a, "program_id", None) or "covenant")
                    st_after.programs[pid_a] = (
                        prog_a.to_dict() if hasattr(prog_a, "to_dict") else dict(prog_a)
                    )
                    if cd.get("program_before") is not None and pid_a not in st_before.programs:
                        prog_b = cd["program_before"]
                        st_before.programs[pid_a] = (
                            prog_b.to_dict() if hasattr(prog_b, "to_dict") else dict(prog_b)
                        )
                    env_b = cd.get("before_program")
                    env_a = cd.get("after_program")
                    before_facts = (
                        cd.get("facts_before")
                        or (getattr(env_b, "facts", None) if env_b is not None else None)
                        or ((cd.get("before") or {}).get("facts")
                            if isinstance(cd.get("before"), Mapping) else None)
                    )
                    after_facts = (
                        cd.get("facts_after")
                        or (getattr(env_a, "facts", None) if env_a is not None else None)
                        or ((cd.get("after") or {}).get("facts")
                            if isinstance(cd.get("after"), Mapping) else None)
                    )
                    if isinstance(before_facts, Mapping):
                        for fk, fv in before_facts.items():
                            st_before.facts.setdefault(str(fk), fv)
                    if isinstance(after_facts, Mapping):
                        st_after.facts.update({str(fk): fv for fk, fv in after_facts.items()})
            except Exception:
                covenant_delta = None

    # ---- Post-bind $0 causal propagation (<20ms) ----
    t_prop = time.perf_counter()
    transitions: list[dict[str, Any]] = []
    all_pids = list(dict.fromkeys(list(st_before.programs) + list(st_after.programs)))
    for pid in all_pids:
        pb = st_before.programs.get(pid, st_after.programs.get(pid))
        pa = st_after.programs.get(pid, st_before.programs.get(pid))
        if pb is None or pa is None:
            continue
        transitions.append(_propagate_one_program(
            pid, pb, pa, st_before, st_after,
            items=items, target_field=target_field,
            objective_scope=objective_scope, objective_tier=objective_tier,
            valid_as_of=as_of, filed_as_of=filed_as_of,
        ))
    propagation_ms = round((time.perf_counter() - t_prop) * 1000.0, 3)

    record_history(
        st_after, "propagate", doc_ids=diff_res.get("doc_ids") or [],
        financial_deltas=len(diff_res.get("findings") or []),
        formula_deltas=len(diff_res.get("bridge_deltas") or []),
        term_deltas=len(term_deltas),
        transitions=len(transitions),
        any_breach_flip=any(t.get("breach_triggered") for t in transitions),
    )

    return json_clean({
        "ok": bool(diff_res.get("ok", True)),
        "op": "propagate",
        "doc_ids": diff_res.get("doc_ids") or [],
        "financial_deltas": diff_res.get("findings") or [],
        "formula_deltas": diff_res.get("bridge_deltas") or [],
        "updated_facts": updated_facts,
        "term_deltas": term_deltas,
        "covenant_delta": covenant_delta,
        "program_transitions": transitions,
        "any_breach_flip": any(t.get("breach_triggered") for t in transitions),
        "propagation_ms": propagation_ms,
        "cost_usd": float((covenant_delta or {}).get("cost_usd") or 0.0),
        "state": st_after.to_dict(),
    })
