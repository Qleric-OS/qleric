"""Multi-instrument stack solver (v8 Slice 1): several compiled programs
over one shared fact view, each with its own derived definitions;
``stack_max_capacity`` is the minimum per-instrument capacity for the
*same* stack amount (never summed, so a shared pro-forma bound is
charged once). Domain-free mechanism; triggers are declared on the
affected program and name their source program.
"""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Any, Mapping, Sequence

from ..algebra import AlgebraError, evaluate_compiled
from ..program import (
    AssumptionSpec,
    RuleProgram,
    apply_assumptions,
    bind_state_facts,
    compile_rule_program,
    evaluate_program,
    materialize_derived_fields,
)
from .common import SOLVE_UNDERSPECIFIED, SOLVE_VERSION, _fail, _round6
from .paths import _env_for, solve_optimal_path

__all__ = ["solve_multi_instrument_stack"]

_MAX_STACK_CORNERS = 64
_EPS = 1e-6


def _as_program_map(programs: Any) -> dict[str, Any]:
    if isinstance(programs, Mapping):
        out = {str(k): v for k, v in programs.items()}
    elif isinstance(programs, Sequence) and not isinstance(programs, (str, bytes)):
        out = {}
        for raw in programs:
            pid = compile_rule_program(raw).program_id
            if pid in out:
                raise _fail(f"{SOLVE_UNDERSPECIFIED}: duplicate program_id {pid!r}")
            out[pid] = raw
    else:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: programs must be a mapping or sequence, "
                    f"got {type(programs).__name__}")
    if not out:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: no programs supplied")
    return out


def _select_ids(all_ids: list[str], program_ids: Sequence[str] | None) -> list[str]:
    if program_ids is None:
        return list(all_ids)
    wanted = [str(p) for p in program_ids]
    unknown = [p for p in wanted if p not in all_ids]
    if unknown:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: unknown program_ids {unknown!r}")
    seen: set[str] = set()
    out: list[str] = []
    for pid in wanted:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    if not out:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: program_ids must be non-empty")
    return out


def _binding_basket(steps: Sequence[Mapping[str, Any]]) -> str | None:
    best_id: str | None = None
    best_amt = 0.0
    for step in steps or ():
        if step.get("action") != "incur":
            continue
        amt = float(step.get("amount") or 0.0)
        if amt > best_amt + _EPS:
            best_amt = amt
            best_id = str(step.get("basket_id"))
    return best_id


def _capacity_entry(prog: RuleProgram, eff_facts: Mapping[str, Any], *,
                    objective_scope: str | None, objective_tier: int | str | None,
                    valid_as_of: str | None, filed_as_of: str | None) -> dict[str, Any]:
    res = solve_optimal_path(
        prog, eff_facts, state=None, objective_scope=objective_scope,
        objective_tier=objective_tier, valid_as_of=valid_as_of,
        filed_as_of=filed_as_of)
    unbounded = bool(res.get("unbounded"))
    raw_cap = res.get("objective_capacity")
    capacity = None if unbounded or raw_cap is None else _round6(float(raw_cap))
    steps = list(res.get("steps") or [])
    return {
        "capacity": capacity,
        "unbounded": unbounded,
        "feasible": unbounded or (capacity is not None and capacity > _EPS),
        "binding_basket_id": _binding_basket(steps),
        "steps": steps,
    }


def _stack_once(compiled: dict[str, RuleProgram], eff_by_pid: dict[str, Any],
                assignments_by_pid: Mapping[str, Mapping[str, bool] | None], *,
                ids: list[str], objective_scope: str | None,
                objective_tier: int | str | None, valid_as_of: str | None,
                filed_as_of: str | None, target_amount: float | None) -> dict[str, Any]:
    per_instrument: dict[str, Any] = {}
    caps: dict[str, float | None] = {}
    for pid in ids:
        prog = compiled[pid]
        assignment = assignments_by_pid.get(pid)
        if prog.assumptions or assignment:
            prog = apply_assumptions(prog, assignment)
        entry = _capacity_entry(
            prog, eff_by_pid[pid], objective_scope=objective_scope,
            objective_tier=objective_tier, valid_as_of=valid_as_of,
            filed_as_of=filed_as_of)
        derived_values: dict[str, Any] = {}
        for spec in compiled[pid].derived_fields:
            rec = eff_by_pid[pid].get(spec.name)
            if isinstance(rec, Mapping):
                derived_values[spec.name] = rec.get("value")
            else:
                derived_values[spec.name] = rec
        entry["derived_values"] = derived_values
        entry["instrument_meta"] = dict(compiled[pid].instrument_meta)
        per_instrument[pid] = entry
        caps[pid] = entry["capacity"]

    finite = [(pid, caps[pid]) for pid in ids if caps[pid] is not None]
    if finite:
        binding_id, stack_cap = min(finite, key=lambda kv: kv[1])
        binding_basket = per_instrument[binding_id]["binding_basket_id"]
    else:
        binding_id, stack_cap, binding_basket = None, None, None
    for pid in ids:
        cap = caps[pid]
        per_instrument[pid]["slack_above_binding"] = (
            None if cap is None or stack_cap is None
            else _round6(cap - stack_cap))

    target_feasible: bool | None = None
    shortfalls: dict[str, Any] = {}
    if target_amount is not None:
        tgt = float(target_amount)
        target_feasible = all(c is None or c >= tgt - _EPS for c in caps.values())
        shortfalls = {pid: _round6(tgt - caps[pid]) for pid in ids
                      if caps[pid] is not None and caps[pid] < tgt - _EPS}
    return {
        "per_instrument": per_instrument,
        "stack_max_capacity": stack_cap,
        "binding_instrument_id": binding_id,
        "binding_basket_id": binding_basket,
        "unbounded": not finite,
        "target_feasible": target_feasible,
        "shortfall_by_instrument": shortfalls,
    }


def _baseline_breached(prog: RuleProgram, eff_facts: Mapping[str, Any], *,
                       items: Any, assignment: Mapping[str, bool] | None,
                       valid_as_of: str | None, filed_as_of: str | None) -> bool:
    trace = evaluate_program(
        prog, eff_facts, items=items, assumptions=assignment,
        valid_as_of=valid_as_of, filed_as_of=filed_as_of, summary_only=True).payload
    return str(trace.get("verdict") or "") == "BREACHED"


def _threshold_gate(expr: dict[str, Any], source_prog: RuleProgram,
                    source_facts: Mapping[str, Any]) -> tuple[bool, Any]:
    env = _env_for(source_prog, source_facts)
    try:
        res = evaluate_compiled(expr, env, light=True)
    except AlgebraError as exc:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: threshold_expr evaluation failed: {exc}") from exc
    value = res.get("value")
    if isinstance(value, bool):
        return bool(value), value
    if isinstance(value, (int, float)):
        return float(value) > 0, value
    return False, value


def _run_cascade(ids: list[str], compiled: dict[str, RuleProgram],
                 eff_by_pid: dict[str, Any],
                 assignments_by_pid: Mapping[str, Mapping[str, bool] | None], *,
                 items: Any, valid_as_of: str | None,
                 filed_as_of: str | None) -> dict[str, Any]:
    """Deterministic fixpoint over cross triggers, ordered by day.

    A breach event fires same-day. An acceleration state becomes active
    on its deadline day (firing day + cure_days); triggers sourced on it
    cannot fire earlier. A trigger fires only when its source suffers
    exactly ``on_event`` — cross-acceleration never fires on a plain
    breach, and cross-default never fires on acceleration alone.
    ``threshold_expr`` gates its trigger in the affected program's fact
    view overlaid on the source view (the threshold is drafted in the
    affected instrument; bool -> truthiness, number -> ``> 0``).
    """
    for pid in ids:
        for trig in compiled[pid].cross_triggers:
            if trig.source_program_id not in ids:
                raise _fail(
                    f"{SOLVE_UNDERSPECIFIED}: cross trigger {trig.trigger_id!r} on {pid!r} "
                    f"names source {trig.source_program_id!r} outside the selected stack")

    breach_day: dict[str, int] = {}
    accel_day: dict[str, int] = {}
    baseline: list[str] = []
    heap: list[tuple[int, int, str, str]] = []
    seq = 0
    for pid in ids:
        if _baseline_breached(compiled[pid], eff_by_pid[pid], items=items,
                              assignment=assignments_by_pid.get(pid),
                              valid_as_of=valid_as_of, filed_as_of=filed_as_of):
            baseline.append(pid)
            breach_day[pid] = 0
            heapq.heappush(heap, (0, seq, pid, "breach"))
            seq += 1

    fired: set[tuple[str, str]] = set()
    trace: list[dict[str, Any]] = []
    while heap:
        day, _s, src_pid, kind = heapq.heappop(heap)
        for owner in ids:
            triggers = sorted(compiled[owner].cross_triggers, key=lambda t: t.trigger_id)
            for trig in triggers:
                if trig.source_program_id != src_pid:
                    continue
                key = (owner, trig.trigger_id)
                if key in fired:
                    continue
                if trig.on_event != kind:
                    continue
                gate_met: bool | None = None
                gate_val: Any = None
                if trig.threshold_expr is not None:
                    gate_met, gate_val = _threshold_gate(
                        trig.threshold_expr, compiled[owner],
                        {**eff_by_pid[src_pid], **eff_by_pid[owner]})
                    if not gate_met:
                        continue
                fired.add(key)
                deadline: int | None = None
                if trig.effect == "breach":
                    if owner not in breach_day:
                        breach_day[owner] = day
                        heapq.heappush(heap, (day, seq, owner, "breach"))
                        seq += 1
                else:
                    deadline = day + int(trig.cure_days or 0)
                    if owner not in accel_day:
                        accel_day[owner] = deadline
                        heapq.heappush(heap, (deadline, seq, owner, "accelerate"))
                        seq += 1
                trace.append({
                    "trigger_id": trig.trigger_id,
                    "source_program_id": src_pid,
                    "program_id": owner,
                    "on_event": trig.on_event,
                    "effect": trig.effect,
                    "day": day,
                    "cure_days": trig.cure_days,
                    "cure_deadline_day": deadline,
                    "threshold_met": gate_met,
                    "threshold_value": gate_val,
                })
    return {
        "trace": trace,
        "baseline_breached": baseline,
        "breached_programs": list(breach_day),
        "accelerated_programs": dict(accel_day),
    }


def _corner_assignments(pairs: list[tuple[str, Any]]) -> tuple[list[dict[tuple[str, str], bool]], bool]:
    total = 1
    for _pid, spec in pairs:
        total *= max(1, len(spec.branches))
    if total <= _MAX_STACK_CORNERS:
        keys = [(pid, spec.assumption_id) for pid, spec in pairs]
        corners = [dict(zip(keys, combo)) for combo in
                   itertools.product(*(spec.branches for _pid, spec in pairs))]
        return corners, True
    defaults = {(pid, spec.assumption_id): spec.default for pid, spec in pairs}
    candidates = [
        dict(defaults),
        {k: False for k in defaults},
        {k: True for k in defaults},
    ]
    for (pid, spec) in pairs:
        for branch in spec.branches:
            cand = dict(defaults)
            cand[(pid, spec.assumption_id)] = branch
            candidates.append(cand)
    seen: set[tuple[tuple[str, str, bool], ...]] = set()
    corners = []
    for cand in candidates:
        sig = tuple(sorted((p, a, v) for (p, a), v in cand.items()))
        if sig not in seen:
            seen.add(sig)
            corners.append(cand)
    return corners, False


def _state_assumption_map(state: Any) -> dict[str, Any]:
    if hasattr(state, "assumptions"):
        raw = getattr(state, "assumptions") or {}
    elif type(state) is dict or isinstance(state, Mapping):
        raw = state.get("assumptions") or {}
    elif hasattr(state, "to_dict"):
        raw = (state.to_dict() or {}).get("assumptions") or {}
    else:
        raw = {}
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, Mapping)}


def _referenced_assumption_ids(prog: RuleProgram) -> set[str]:
    out: set[str] = {a.assumption_id for a in prog.assumptions}

    def _add(when: str | None) -> None:
        if when:
            out.add(when[1:] if when.startswith("!") else when)

    for cond in prog.conditions:
        _add(cond.when_assumption)
    for basket in prog.baskets:
        _add(basket.when_assumption)
    for _depth, exc in prog.iter_exceptions():
        _add(exc.when_assumption)
    for rule in prog.governance_rules:
        _add(rule.bypass_assumption)
    return out


def _state_spec(aid: str, raw: Mapping[str, Any]) -> AssumptionSpec:
    branches = tuple(bool(x) for x in (raw.get("branches") or (False, True))) or (False, True)
    return AssumptionSpec(
        assumption_id=aid, default=bool(raw.get("default", False)),
        branches=branches, section_id=str(raw.get("section_id") or ""),
        verbatim=str(raw.get("verbatim") or ""), doc_id=str(raw.get("doc_id") or ""),
        label=str(raw.get("label") or ""))


def _spread_pairs(ids: list[str], compiled: dict[str, RuleProgram],
                  state: Any) -> list[tuple[str, Any]]:
    """Joint-spread variables: program-declared assumptions stay
    per-program; state-registry assumptions are a single shared variable
    (key ``"*"``, applied to every program) so corners never split one
    registry branch across programs. Shared aids are included only when
    at least one selected program references them."""
    state_raw = _state_assumption_map(state)
    pairs: list[tuple[str, Any]] = []
    shared_done: set[str] = set()
    for pid in ids:
        for spec in compiled[pid].assumptions:
            aid = spec.assumption_id
            if aid in state_raw:
                if aid not in shared_done:
                    shared_done.add(aid)
                    pairs.append(("*", _state_spec(aid, state_raw[aid])))
            else:
                pairs.append((pid, spec))
    if state_raw:
        referenced: set[str] = set()
        for pid in ids:
            referenced |= _referenced_assumption_ids(compiled[pid])
        for aid in sorted(state_raw):
            if aid not in shared_done and aid in referenced:
                pairs.append(("*", _state_spec(aid, state_raw[aid])))
    return pairs


def _joint_spread(pairs: list[tuple[str, Any]], compiled: dict[str, RuleProgram],
                  eff_by_pid: dict[str, Any], *,
                  ids: list[str], objective_scope: str | None,
                  objective_tier: int | str | None, valid_as_of: str | None,
                  filed_as_of: str | None,
                  user_assignment: Mapping[str, bool] | None,
                  default_capacity: float | None, default_unbounded: bool) -> dict[str, Any]:
    corners, exhaustive = _corner_assignments(pairs)
    defaults = {(pid, spec.assumption_id): spec.default for pid, spec in pairs}

    def _eval(corner: Mapping[tuple[str, str], bool]) -> tuple[float | None, bool]:
        by_pid: dict[str, dict[str, bool]] = {pid: dict(user_assignment or {}) for pid in ids}
        for (pid, aid), val in corner.items():
            if pid == "*":
                for target in ids:
                    by_pid[target][aid] = val
            else:
                by_pid.setdefault(pid, {})[aid] = val
        once = _stack_once(compiled, eff_by_pid, by_pid, ids=ids,
                           objective_scope=objective_scope, objective_tier=objective_tier,
                           valid_as_of=valid_as_of, filed_as_of=filed_as_of,
                           target_amount=None)
        return once["stack_max_capacity"], bool(once["unbounded"])

    results: dict[tuple[tuple[str, str, bool], ...], tuple[float | None, bool]] = {}
    for corner in corners:
        sig = tuple(sorted((p, a, v) for (p, a), v in corner.items()))
        results[sig] = _eval(corner)
    def_sig = tuple(sorted((p, a, v) for (p, a), v in defaults.items()))
    def_val, def_unb = results.get(def_sig, (default_capacity, default_unbounded))
    unbounded_any = any(unb for _v, unb in results.values())

    def _namespaced(corner: Mapping[tuple[str, str], bool]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for (pid, aid), val in sorted(corner.items()):
            for target in (ids if pid == "*" else [pid]):
                out.setdefault(target, {})[aid] = val
        return out

    finite = [(corner, results[tuple(sorted((p, a, v) for (p, a), v in corner.items()))][0])
              for corner in corners]
    finite = [(c, v) for c, v in finite if v is not None]
    if finite:
        min_corner, min_val = min(finite, key=lambda kv: kv[1])
        max_corner, max_val = max(finite, key=lambda kv: kv[1])
    else:
        min_corner = max_corner = dict(defaults)
        min_val = max_val = None
    total_spread = (None if unbounded_any or min_val is None or max_val is None
                    else _round6(max_val - min_val))
    return {
        "default_value": def_val,
        "min_value": min_val,
        "max_value": max_val,
        "total_spread": total_spread,
        "unbounded_any": unbounded_any,
        "min_assignment": _namespaced(min_corner),
        "max_assignment": _namespaced(max_corner),
        "corners_evaluated": len(corners),
        "exhaustive": exhaustive,
    }


def solve_multi_instrument_stack(
    programs: Any,
    facts: Mapping[str, Any] | None = None,
    *,
    state: Any = None,
    program_ids: Sequence[str] | None = None,
    items: Any = None,
    objective_scope: str | None = None,
    objective_tier: int | str | None = None,
    target_amount: float | None = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    assumptions: Mapping[str, bool] | None = None,
    include_spread: bool = False,
) -> dict[str, Any]:
    """Solve a multi-program stack at $0: tightest capacity + event cascade.

    ``programs``: mapping ``{program_id: raw-or-compiled}`` or sequence.
    Each selected program binds to ``state`` once and materializes its
    own derived definitions over shared facts; caller facts win.
    ``items`` feed only cascade baseline verdicts (capacities are gross
    incremental maxima). ``stack_spread`` is computed when
    ``include_spread`` or any selected program declares assumptions.
    """
    t0 = time.perf_counter()
    eff_valid = valid_as_of or as_of
    pmap = _as_program_map(programs)
    ids = _select_ids(list(pmap), program_ids)
    compiled = {pid: compile_rule_program(pmap[pid]) for pid in ids}

    eff_by_pid: dict[str, Any] = {}
    for pid in ids:
        if state is not None:
            bound = bind_state_facts(compiled[pid], state, facts)
        else:
            bound = dict(facts or {})
        # Only explicit caller facts override derived definitions; any
        # derived-name entry introduced by state binding is dropped.
        override_names = {d.name for d in compiled[pid].derived_fields
                          if facts and d.name in facts}
        eff_by_pid[pid] = (materialize_derived_fields(
            compiled[pid], bound, override_names=override_names)
            if compiled[pid].derived_fields else bound)

    user_assignment = dict(assumptions) if assumptions else {}
    assignments_by_pid = {pid: dict(user_assignment) for pid in ids}
    main = _stack_once(
        compiled, eff_by_pid, assignments_by_pid, ids=ids,
        objective_scope=objective_scope, objective_tier=objective_tier,
        valid_as_of=eff_valid, filed_as_of=filed_as_of,
        target_amount=target_amount)
    cascade = _run_cascade(
        ids, compiled, eff_by_pid, assignments_by_pid, items=items,
        valid_as_of=eff_valid, filed_as_of=filed_as_of)

    pairs = _spread_pairs(ids, compiled, state)
    spread = None
    if include_spread or pairs:
        spread = _joint_spread(
            pairs, compiled, eff_by_pid, ids=ids,
            objective_scope=objective_scope, objective_tier=objective_tier,
            valid_as_of=eff_valid, filed_as_of=filed_as_of,
            user_assignment=user_assignment,
            default_capacity=main["stack_max_capacity"],
            default_unbounded=bool(main["unbounded"]))

    return {
        "ok": True,
        "solve_version": SOLVE_VERSION,
        "program_ids": ids,
        "stack_max_capacity": main["stack_max_capacity"],
        "binding_instrument_id": main["binding_instrument_id"],
        "binding_basket_id": main["binding_basket_id"],
        "unbounded": main["unbounded"],
        "per_instrument": main["per_instrument"],
        "target_amount": (None if target_amount is None else float(target_amount)),
        "target_feasible": main["target_feasible"],
        "shortfall_by_instrument": main["shortfall_by_instrument"],
        "cascade": cascade,
        "stack_spread": spread,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
