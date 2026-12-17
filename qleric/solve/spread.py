"""Interpretation-sensitivity solver over legal ambiguity branches (Leg 49.2).

Evaluates a program's ``assumptions`` hypercube (or per-assumption marginal
flips when ``|A| > 6``) at $0 in <10ms to quantify the exact dollar spread
controlled by each ambiguous clause.

Domain-free mechanism: zero domain words, stdlib + internal program/solve only.
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Mapping

from ..program import AssumptionSpec, RuleProgram, bind_state_facts, compile_rule_program
from .common import SOLVE_VERSION, _round6
from .paths import solve_optimal_path

_MAX_HYPERCUBE_CORNERS = 64

__all__ = ["solve_interpretation_spread"]


def _collect_assumptions(prog: RuleProgram, state: Any) -> list[AssumptionSpec]:
    by_id: dict[str, AssumptionSpec] = {a.assumption_id: a for a in prog.assumptions}
    if hasattr(state, "assumptions"):
        raw_assumps = getattr(state, "assumptions") or {}
    elif type(state) is dict or isinstance(state, Mapping):
        raw_assumps = state.get("assumptions") or {}
    elif hasattr(state, "to_dict"):
        raw_assumps = (state.to_dict() or {}).get("assumptions") or {}
    else:
        raw_assumps = {}
    for aid, raw in raw_assumps.items():
        if str(aid) in by_id or not isinstance(raw, Mapping):
            continue
        by_id[str(aid)] = AssumptionSpec(
            assumption_id=str(aid),
            default=bool(raw.get("default", False)),
            branches=tuple(bool(x) for x in (raw.get("branches") or (False, True))),
            section_id=str(raw.get("section_id") or ""),
            verbatim=str(raw.get("verbatim") or ""),
            doc_id=str(raw.get("doc_id") or ""),
            label=str(raw.get("label") or ""),
        )
    return list(by_id.values())


def _eval_corner(prog: RuleProgram, facts: Mapping[str, Any] | None,
                 assignment: Mapping[str, bool], *, metric: str,
                 objective_scope: str | None, objective_tier: int | str | None,
                 max_steps: int, state: Any, valid_as_of: str | None,
                 filed_as_of: str | None) -> tuple[float | None, bool]:
    res = solve_optimal_path(
        prog, facts, objective_scope=objective_scope,
        objective_tier=objective_tier, max_steps=max_steps,
        assumptions=assignment, state=state,
        valid_as_of=valid_as_of, filed_as_of=filed_as_of,
    )
    if res.get("unbounded"):
        return None, True
    val = res.get("objective_capacity")
    return (_round6(float(val)) if isinstance(val, (int, float)) else 0.0), False


def solve_interpretation_spread(
    program: Any,
    facts: Mapping[str, Any] | None = None,
    *,
    metric: str = "capacity",
    objective_scope: str | None = None,
    objective_tier: int | str | None = None,
    max_steps: int = 6,
    state: Any = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
) -> dict[str, Any]:
    """Quantify exact dollar spread across every declared ``AssumptionSpec`` at $0."""
    t0 = time.perf_counter()
    eff_valid = valid_as_of or as_of
    prog = compile_rule_program(program)
    assumptions = _collect_assumptions(prog, state)
    defaults = {a.assumption_id: a.default for a in assumptions}
    if state is not None:
        # Bind once: every corner re-binds inside solve_optimal_path,
        # and each bind rescans the state's claims. Corners only prune
        # the program further, so the bound superset stays valid.
        facts = bind_state_facts(prog, state, facts)
        state = None

    if not assumptions:
        val, unb = _eval_corner(
            prog, facts, {}, metric=metric, objective_scope=objective_scope,
            objective_tier=objective_tier, max_steps=max_steps, state=state,
            valid_as_of=eff_valid, filed_as_of=filed_as_of,
        )
        return {
            "ok": True, "solve_version": SOLVE_VERSION, "metric": metric,
            "default_value": val, "min_value": val, "max_value": val,
            "total_spread": (None if unb else 0.0), "unbounded_any": unb,
            "min_assignment": {}, "max_assignment": {},
            "per_assumption_impact": [], "corners_evaluated": 1,
            "exhaustive": True, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    total_combos = 1
    for a in assumptions:
        total_combos *= max(1, len(a.branches))
    exhaustive = total_combos <= _MAX_HYPERCUBE_CORNERS

    corners: list[dict[str, bool]] = []
    if exhaustive:
        keys = [a.assumption_id for a in assumptions]
        for prod in itertools.product(*(a.branches for a in assumptions)):
            corners.append(dict(zip(keys, prod)))
    else:
        seen_c: set[tuple[tuple[str, bool], ...]] = set()
        candidates = [
            dict(defaults),
            {a.assumption_id: False for a in assumptions},
            {a.assumption_id: True for a in assumptions},
        ]
        for a in assumptions:
            for br in a.branches:
                c = dict(defaults)
                c[a.assumption_id] = br
                candidates.append(c)
        for c in candidates:
            sig = tuple(sorted(c.items()))
            if sig not in seen_c:
                seen_c.add(sig)
                corners.append(c)

    results: dict[tuple[tuple[str, bool], ...], tuple[float | None, bool]] = {}
    for c in corners:
        sig = tuple(sorted(c.items()))
        results[sig] = _eval_corner(
            prog, facts, c, metric=metric, objective_scope=objective_scope,
            objective_tier=objective_tier, max_steps=max_steps, state=state,
            valid_as_of=eff_valid, filed_as_of=filed_as_of,
        )

    def_val, _ = results[tuple(sorted(defaults.items()))]
    unbounded_any = any(unb for _v, unb in results.values())
    finite_entries = [(c, v) for c in corners
                      for v, unb in [results[tuple(sorted(c.items()))]]
                      if not unb and v is not None]
    if finite_entries:
        min_assign, min_val = min(finite_entries, key=lambda kv: kv[1])
        max_assign, max_val = max(finite_entries, key=lambda kv: kv[1])
    else:
        min_assign, min_val = dict(defaults), None
        max_assign, max_val = dict(defaults), None
    total_spread = (
        None if (unbounded_any or min_val is None or max_val is None)
        else _round6(max_val - min_val)
    )

    impacts: list[dict[str, Any]] = []
    for a in assumptions:
        c_false = dict(defaults)
        c_false[a.assumption_id] = False
        c_true = dict(defaults)
        c_true[a.assumption_id] = True
        sf = tuple(sorted(c_false.items()))
        st_k = tuple(sorted(c_true.items()))
        if sf not in results:
            results[sf] = _eval_corner(
                prog, facts, c_false, metric=metric, objective_scope=objective_scope,
                objective_tier=objective_tier, max_steps=max_steps, state=state,
                valid_as_of=eff_valid, filed_as_of=filed_as_of,
            )
        if st_k not in results:
            results[st_k] = _eval_corner(
                prog, facts, c_true, metric=metric, objective_scope=objective_scope,
                objective_tier=objective_tier, max_steps=max_steps, state=state,
                valid_as_of=eff_valid, filed_as_of=filed_as_of,
            )
        vf, uf = results[sf]
        vt, ut = results[st_k]
        if uf or ut or vf is None or vt is None:
            marg: float | None = None
            abs_s: float = float("inf")
        else:
            marg = _round6(vt - vf)
            abs_s = abs(marg)
        impacts.append({
            "assumption_id": a.assumption_id,
            "section_id": a.section_id,
            "verbatim": a.verbatim,
            "doc_id": a.doc_id,
            "label": a.label,
            "default": a.default,
            "value_false": vf,
            "value_true": vt,
            "marginal_spread": marg,
            "abs_spread": (None if marg is None else _round6(abs_s)),
            "unbounded_flip": bool(uf != ut),
        })
    impacts.sort(
        key=lambda r: (
            -(float("inf") if r["abs_spread"] is None else float(r["abs_spread"])),
            r["assumption_id"],
        )
    )
    return {
        "ok": True,
        "solve_version": SOLVE_VERSION,
        "metric": metric,
        "default_value": def_val,
        "min_value": min_val,
        "max_value": max_val,
        "total_spread": total_spread,
        "unbounded_any": unbounded_any,
        "min_assignment": min_assign,
        "max_assignment": max_assign,
        "per_assumption_impact": impacts,
        "corners_evaluated": len(results),
        "exhaustive": exhaustive,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
