"""Inverse amendment solver (v8 Slice 3): minimal verified edit sets.

Exact candidate edits per blocking program, ranked by consent threshold,
clause count, then relative change; emitted only after closed-loop
re-solve plus protected invariants pass. Domain-free; stdlib + internal.
"""
from __future__ import annotations
import copy
import itertools
import math
import re
import time
from datetime import date, timedelta
from typing import Any, Mapping
from ..algebra import evaluate_compiled
from ..program import RuleProgram, compile_rule_program, materialize_derived_fields
from .bind import bind_solver_facts
from .common import SOLVE_UNDERSPECIFIED, SOLVE_VERSION, _fail, _finite_float, _round6
from .consent import solve_consent_requirements, solve_lme_path
from .paths import _detect_debt_field, _env_for, _matches_objective, _norm_facts
from .stack import _as_program_map, solve_multi_instrument_stack

__all__ = ["solve_minimal_amendment"]
_EPS = 1e-6
_MAX_ROUNDS = 4
_MAX_COMBOS = 32
_PER_PID_KEEP = 4
_KIND_ORDER = {"cap_increase": 0, "ratio_relaxation": 1, "window_extend": 2, "assumption_confirm": 3}
_CMP_OPS = frozenset({"le", "lt", "ge", "gt"})
_BIND_KEYS = ("target_amount", "required_amount", "amount", "proposed_amount", "transaction_amount", "new_amount", "x")


def _eff_facts(prog: RuleProgram, facts: Any, state: Any) -> dict[str, Any]:
    bound = bind_solver_facts(prog, state, facts) if state is not None else dict(facts or {})
    if not prog.derived_fields:
        return bound
    overrides = {d.name for d in prog.derived_fields if facts and d.name in facts}
    return materialize_derived_fields(prog, bound, override_names=overrides)
def _eval_value(expr: Any, env: Mapping[str, Any]) -> Any:
    try:
        return evaluate_compiled(expr, env, light=True).get("value")
    except Exception:
        return None
def _num_value(expr: Any, env: Mapping[str, Any]) -> float | None:
    val = _eval_value(expr, env)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) else None
def _is_const(node: Any) -> bool:
    return isinstance(node, Mapping) and "const" in node and "op" not in node and "field" not in node
def _shift_day(value: Any, days: int) -> str:
    try:
        return (date.fromisoformat(str(value)[:10]) + timedelta(days=days)).isoformat()
    except ValueError:
        return str(value)
def _day_span(start: Any, end: Any) -> float:
    try:
        return float((date.fromisoformat(str(end)[:10]) - date.fromisoformat(str(start)[:10])).days)
    except (ValueError, TypeError):
        return 0.0
def _edit(kind: str, pid: str, target_id: Any, **kw: Any) -> dict[str, Any]:
    out = {"kind": kind, "program_id": pid, "target_id": target_id, "basket_id": None,
           "window_id": None, "assumption_id": None, "condition_id": None, "field": None,
           "old_value": None, "new_value": None, "old_expr": None, "new_expr": None,
           "delta": None, "relative_delta": 0.0, "section_id": "", "verbatim": "",
           "label": "", "required_threshold_pct": None, "tags": [kind]}
    out.update(kw)
    return out
def _cap_candidates(prog, pid, env, need, scope, tier):
    out, delta = [], _round6(need)
    for basket in prog.baskets:
        if not _matches_objective(basket, scope, tier):
            continue
        for fld in ("aggregate_cap", "per_item_cap"):
            expr = getattr(basket, fld)
            old_val = _num_value(expr, env) if expr is not None else None
            if old_val is None:
                continue
            new_expr = {"const": _round6(old_val + delta)} if _is_const(expr) else {
                "op": "add", "args": [copy.deepcopy(expr), {"const": delta}]}
            out.append(_edit("cap_increase", pid, basket.basket_id, basket_id=basket.basket_id,
                             field=fld, old_value=_round6(old_val), new_value=_round6(old_val + delta),
                             old_expr=copy.deepcopy(expr), new_expr=new_expr, delta=delta,
                             relative_delta=_round6(delta / max(1.0, abs(old_val))),
                             label=basket.label, tags=["cap_increase", "cap_edit"]))
    return out
def _shifted_fact(value: Any, offset: float) -> Any:
    """``value`` shifted by ``offset``, preserving money/numeric format (None if unparseable)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) + offset if math.isfinite(float(value)) else None
    if isinstance(value, Mapping):
        out = dict(value)
        base = value.get("numeric_value")
        if isinstance(base, (int, float)) and not isinstance(base, bool) and math.isfinite(float(base)):
            num = float(base) + offset
            currency = value.get("currency")
            out["value"] = f"{currency} {num:.6f}" if currency else num
            out["numeric_value"] = num
            return out
        shifted = _shifted_fact(value.get("value"), offset)
        if shifted is None:
            return None
        out["value"] = shifted
        out.pop("numeric_value", None)
        return out
    if isinstance(value, str):
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", value)
        if m is None:
            return None
        try:
            num = float(m.group(0).replace(",", "")) + offset
        except ValueError:
            return None
        if not math.isfinite(num):
            return None
        prefix = value[:m.start()]
        if prefix.strip():
            return f"{prefix}{num:.6f}{value[m.end():]}"
        return num
    return None
def _ratio_candidates(prog, pid, eff_facts, entry, required, scope, tier):
    out = []
    capacity = float(entry.get("capacity") or 0.0)
    step_amt: dict[str, float] = {}
    for step in entry.get("steps") or ():
        if step.get("action") == "incur":
            step_amt[str(step.get("basket_id"))] = step_amt.get(str(step.get("basket_id")), 0.0) + float(step.get("amount") or 0.0)
    for basket in prog.baskets:
        if basket.pro_forma is None or not _matches_objective(basket, scope, tier):
            continue
        base_amt = step_amt.get(basket.basket_id, 0.0)
        needed_amt = required - (capacity - base_amt)
        debt_offset = max(0.0, capacity - base_amt)
        if needed_amt <= base_amt + _EPS:
            continue
        pf_list = basket.pro_forma if isinstance(basket.pro_forma, list) else [basket.pro_forma]
        for idx, pf in enumerate(pf_list):
            expr, args = (pf or {}).get("expr"), ((pf or {}).get("expr") or {}).get("args")
            if not isinstance(expr, Mapping) or expr.get("op") not in _CMP_OPS or not isinstance(args, list) or len(args) != 2:
                continue
            c_idx = next((i for i, a in enumerate(args) if _is_const(a)), None)
            if c_idx is None or _is_const(args[1 - c_idx]):
                continue
            var_name, currency = str(pf.get("var") or "x"), pf.get("currency")
            facts2 = dict(eff_facts)
            debt_field = _detect_debt_field(expr, var_name)
            if debt_field and debt_offset > 0.0 and debt_field in facts2:
                shifted = _shifted_fact(facts2[debt_field], debt_offset)
                if shifted is not None:
                    facts2[debt_field] = shifted
            facts2[var_name] = f"{currency} {needed_amt:.6f}" if currency else float(needed_amt)
            env2 = _norm_facts(facts2)
            lhs_val, old_const = _num_value(args[1 - c_idx], env2), _num_value(args[c_idx], env2)
            if lhs_val is None or old_const is None or _eval_value(expr, env2) is True:
                continue
            eps = max(1e-6, abs(lhs_val) * 1e-7)
            new_const = new_expr = None
            for cand in (_round6(lhs_val), _round6(lhs_val + eps), _round6(lhs_val - eps),
                         _round6(lhs_val + 10 * eps), _round6(lhs_val - 10 * eps)):
                trial = copy.deepcopy(dict(expr))
                trial["args"][c_idx] = {"const": cand}
                if _eval_value(trial, env2) is True:
                    new_const, new_expr = cand, trial
                    break
            if new_const is None or abs(new_const - old_const) <= _EPS:
                continue
            out.append(_edit("ratio_relaxation", pid, basket.basket_id, basket_id=basket.basket_id,
                             field="pro_forma", old_value=_round6(old_const), new_value=new_const,
                             old_expr=copy.deepcopy(dict(expr)), new_expr=new_expr,
                             delta=_round6(new_const - old_const),
                             relative_delta=_round6(abs(new_const - old_const) / max(1.0, abs(old_const))),
                             label=basket.label, tags=["ratio_relaxation", "ratio_edit"],
                             pro_forma_index=(idx if isinstance(basket.pro_forma, list) else None),
                             pro_forma_var=var_name, comparison_op=str(expr["op"])))
    return out
def _window_candidates(prog, pid, valid_as_of):
    out = []
    if not valid_as_of:
        return out
    for win in prog.temporal_windows:
        if not win.valid_to or not str(win.valid_to) < str(valid_as_of):
            continue
        new_to = _shift_day(valid_as_of, 1)
        days = _day_span(win.valid_to, new_to)
        span = _day_span(win.valid_from, win.valid_to) if win.valid_from else days
        out.append(_edit("window_extend", pid, win.window_id, window_id=win.window_id,
                         field="valid_to", old_value=str(win.valid_to), new_value=new_to,
                         delta=days, relative_delta=_round6(days / max(1.0, span)) if days else 0.0,
                         label=win.label, tags=["window_extend", "temporal_edit"]))
    return out
def _assumption_candidates(prog, pid):
    out = []
    for spec in prog.assumptions:
        for branch in dict.fromkeys(spec.branches or (False, True)):
            if bool(branch) != bool(spec.default):
                out.append(_edit("assumption_confirm", pid, spec.assumption_id,
                                 assumption_id=spec.assumption_id, field="default",
                                 old_value=bool(spec.default), new_value=bool(branch),
                                 section_id=spec.section_id, verbatim=spec.verbatim,
                                 label=spec.label, tags=["assumption_confirm"]))
    return out
def _candidates_for_pid(pid, prog, facts, state, entry, required, scope, tier, valid_as_of):
    if entry.get("capacity") is None or required - float(entry["capacity"]) <= _EPS:
        return []
    eff_facts, env = _eff_facts(prog, facts, state), None
    env = _env_for(prog, eff_facts)
    need = required - float(entry["capacity"])
    cands = (_cap_candidates(prog, pid, env, need, scope, tier)
             + _ratio_candidates(prog, pid, eff_facts, entry, required, scope, tier)
             + _window_candidates(prog, pid, valid_as_of) + _assumption_candidates(prog, pid))
    binding_bid, seen, out = entry.get("binding_basket_id"), set(), []
    for cand in cands:
        cand["binding_basket"] = bool(binding_bid and cand.get("basket_id") == binding_bid)
        sig = (cand["kind"], cand.get("target_id"), cand.get("field"), cand.get("pro_forma_index"), str(cand.get("new_value")))
        if sig not in seen:
            seen.add(sig)
            out.append(cand)
    return out
def _apply_edits(raws, edits):
    out = copy.deepcopy(dict(raws))
    for edit in edits:
        raw = out.get(edit["program_id"])
        if not isinstance(raw, dict):
            continue
        if edit["kind"] == "cap_increase":
            for basket in raw.get("baskets") or []:
                if basket.get("basket_id") == edit.get("basket_id"):
                    basket[edit["field"]] = copy.deepcopy(edit["new_expr"])
        elif edit["kind"] == "ratio_relaxation":
            for basket in raw.get("baskets") or []:
                if basket.get("basket_id") != edit.get("basket_id"):
                    continue
                idx = edit.get("pro_forma_index")
                if idx is None:
                    basket["pro_forma"] = {**dict(basket.get("pro_forma") or {}), "expr": copy.deepcopy(edit["new_expr"])}
                else:
                    lst = [dict(c) for c in basket.get("pro_forma") or []]
                    lst[int(idx)]["expr"] = copy.deepcopy(edit["new_expr"])
                    basket["pro_forma"] = lst
        elif edit["kind"] == "window_extend":
            for win in raw.get("temporal_windows") or []:
                if win.get("window_id") == edit.get("window_id"):
                    win["valid_to"] = edit["new_value"]
        elif edit["kind"] == "assumption_confirm":
            lst, hit = raw.setdefault("assumptions", []), False
            for spec in lst:
                if spec.get("assumption_id") == edit.get("assumption_id"):
                    spec["default"], hit = edit["new_value"], True
            if not hit:
                lst.append({"assumption_id": edit.get("assumption_id"), "default": edit["new_value"],
                            "branches": [False, True], "section_id": edit.get("section_id") or "",
                            "verbatim": edit.get("verbatim") or "", "doc_id": edit.get("doc_id") or "",
                            "label": edit.get("label") or ""})
    return out
def _consent_for(raws, edits, state, assumptions=None):
    changes = [{"program_id": e["program_id"], "kind": e["kind"], "target_id": e.get("target_id"),
                "tags": list(e.get("tags") or [e["kind"]])} for e in edits]
    try:
        return solve_consent_requirements(raws, changes, state=state, assumptions=assumptions, strict=False)
    except Exception:
        return None
def _assumptions_for(base, edits):
    """Caller assumptions merged with assumption_confirm flips in ``edits`` (flips win)."""
    merged = dict(base or {})
    for e in edits or ():
        if e.get("kind") == "assumption_confirm" and e.get("assumption_id"):
            merged[str(e["assumption_id"])] = bool(e["new_value"])
    return merged or None
def _annotate_thresholds(edits, consent_res):
    if not isinstance(consent_res, Mapping):
        return
    by_index = {}
    for slot in (consent_res.get("per_instrument") or {}).values():
        if isinstance(slot, Mapping):
            for change in slot.get("changes") or ():
                if isinstance(change, Mapping) and isinstance(change.get("change_index"), int):
                    by_index[change["change_index"]] = change.get("required_threshold_pct")
    for idx, edit in enumerate(edits):
        if idx in by_index:
            edit["required_threshold_pct"] = by_index[idx]
def _money_currency(facts):
    for val in (facts or {}).values():
        rec = val.get("value") if isinstance(val, Mapping) else val
        if isinstance(val, Mapping) and val.get("currency"):
            return str(val["currency"]).upper()
        if isinstance(rec, str) and rec.strip()[:1] in "$€£":
            return {"$": "USD", "€": "EUR", "£": "GBP"}[rec.strip()[:1]]
        if isinstance(rec, str) and rec.strip().split()[:1] and rec.strip().split()[0].upper() in ("USD", "EUR", "GBP"):
            return rec.strip().split()[0].upper()
    return None
def _check_invariants(raws, facts, state, *, target_amount, required, protected):
    if not protected:
        return True, []
    compiled = {pid: compile_rule_program(raw) for pid, raw in raws.items()}
    eff_by_pid = {pid: _eff_facts(prog, facts, state) for pid, prog in compiled.items()}
    union: dict[str, Any] = dict(facts or {})
    for pid, prog in compiled.items():
        for spec in prog.derived_fields:
            if spec.name in eff_by_pid[pid]:
                union[spec.name] = eff_by_pid[pid][spec.name]
    bindings = {"target_amount": target_amount, "required_amount": required, "amount": target_amount,
                "proposed_amount": target_amount, "transaction_amount": target_amount, "new_amount": target_amount}
    union.update(bindings)
    union.setdefault("x", target_amount)
    failures: list[str] = []
    for idx, item in enumerate(protected):
        label = (item.get("label") or item.get("invariant_id") or f"protected_invariant_{idx}") if isinstance(item, Mapping) else str(item or f"protected_invariant_{idx}")
        if isinstance(item, str):
            expr, pid = {"field": item}, None
        elif isinstance(item, Mapping) and ("expr" in item or "expression" in item):
            expr, pid = item.get("expr", item.get("expression")), item.get("program_id")
        elif isinstance(item, Mapping) and ("op" in item or "const" in item or "field" in item):
            expr, pid = dict(item), item.get("program_id")
        else:
            failures.append(f"protected invariant {idx} has an unsupported shape")
            continue
        if pid is not None and pid not in eff_by_pid:
            failures.append(f"protected invariant {label!r} names unknown program_id {pid!r}")
            continue
        if pid is not None:
            base = dict(eff_by_pid[pid])
            for key, val in union.items():
                base.setdefault(key, val)
            base.update(bindings)
            base.setdefault("x", target_amount)
        else:
            base = union
        currency = _money_currency(base)
        money = {k: (f"{currency} {float(v):.6f}" if k in _BIND_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                 for k, v in base.items()} if currency else base
        val, eval_err = None, None
        for trial in ((base, money) if currency else (base,)):
            try:
                val, eval_err = evaluate_compiled(expr, _norm_facts(trial), light=True).get("value"), None
                break
            except Exception as exc:
                eval_err = exc
        if eval_err is not None:
            failures.append(f"protected invariant {label!r} could not be evaluated: {eval_err}")
            continue
        if not (val is True or (isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0)):
            failures.append(f"protected invariant {label!r} violated (value={val!r})")
    return not failures, failures
def _stack_call(raws, facts, state, required, scope, tier, valid_as_of, filed_as_of=None, assumptions=None, stacking_order=None):
    return solve_multi_instrument_stack(raws, facts, state=state, target_amount=required,
                                        objective_scope=scope, objective_tier=tier, valid_as_of=valid_as_of,
                                        filed_as_of=filed_as_of, assumptions=assumptions,
                                        stacking_order=stacking_order)
def _capacity_ok(res, required):
    if res.get("unbounded"):
        return True
    cap = res.get("stack_max_capacity")
    return cap is not None and float(cap) >= required - max(_EPS, abs(required) * 1e-6)

def _shortfall_total(res, required):
    if res.get("unbounded"):
        return 0.0
    return _round6(sum(max(0.0, required - float(e["capacity"]))
                       for e in (res.get("per_instrument") or {}).values()
                       if isinstance(e, Mapping) and e.get("capacity") is not None))

def _score_and_trim(cand_by_pid, blocking, raws, state, assumptions=None):
    flat = [c for pid in blocking for c in cand_by_pid.get(pid) or []]
    _annotate_thresholds(flat, _consent_for(raws, flat, state, assumptions=assumptions))
    lists = []
    for pid in blocking:
        ranked = sorted(cand_by_pid.get(pid) or [], key=lambda e: (
            (e.get("required_threshold_pct") or 0.0), 0 if e.get("binding_basket") else 1,
            float(e.get("relative_delta") or 0.0), _KIND_ORDER.get(str(e.get("kind")), 9),
            str(e.get("target_id") or ""), str(e.get("field") or "")))
        lists.append(ranked[:_PER_PID_KEEP])
    while lists and math.prod(len(x) for x in lists) > _MAX_COMBOS:
        longest = max(range(len(lists)), key=lambda i: len(lists[i]))
        if len(lists[longest]) <= 1:
            break
        lists[longest].pop()
    scored = []
    for combo in itertools.product(*lists) if lists else []:
        cres = _consent_for(raws, list(combo), state, assumptions=_assumptions_for(assumptions, combo))
        max_pct = cres.get("max_threshold_pct") if isinstance(cres, Mapping) else None
        key = ((0.0 if max_pct is None else float(max_pct)), len(combo),
               _round6(sum(float(e.get("relative_delta") or 0.0) for e in combo)),
               tuple(sorted((e["program_id"], e["kind"], str(e.get("target_id") or "")) for e in combo)))
        scored.append((key, tuple(combo), cres))
    scored.sort(key=lambda item: item[0])
    return scored


def solve_minimal_amendment(programs, facts=None, *, target_amount, objective_scope=None,
                            objective_tier=None, min_headroom=0.0, protected_invariants=None,
                            valid_as_of=None, state=None, filed_as_of=None,
                            assumptions=None, stacking_order=None) -> dict[str, Any]:
    """Minimal verified edit set clearing ``target_amount`` (+ headroom)."""
    t0 = time.perf_counter()
    target, headroom = _finite_float(target_amount, "target_amount"), _finite_float(min_headroom, "min_headroom")
    if target < 0 or headroom < 0:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: target_amount and min_headroom must be >= 0")
    if protected_invariants is not None and not isinstance(protected_invariants, (list, tuple)):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: protected_invariants must be a list")
    if assumptions is not None and not isinstance(assumptions, Mapping):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: assumptions must be a mapping")
    assumptions = dict(assumptions) if assumptions else None
    required = _round6(target + headroom)
    pmap, ids = _as_program_map(programs), None
    ids = list(pmap)
    current = {pid: compile_rule_program(pmap[pid]).to_dict() for pid in ids}
    orig_raws = copy.deepcopy(current)

    def _eval_stack(raws, edits=()):
        return _stack_call(raws, facts, state, required, objective_scope, objective_tier, valid_as_of,
                           filed_as_of=filed_as_of,
                           assumptions=_assumptions_for(assumptions, edits),
                           stacking_order=stacking_order)

    orig = _eval_stack(current)
    orig_per = orig.get("per_instrument") or {}

    def _shortfalls(amount):
        return {pid: _round6(amount - float(orig_per[pid]["capacity"])) for pid in ids
                if isinstance(orig_per.get(pid), Mapping) and orig_per[pid].get("capacity") is not None
                and float(orig_per[pid]["capacity"]) < amount - _EPS}

    shortfall_target, shortfall_required = _shortfalls(target), _shortfalls(required)

    def _finish(*, verified, already, edits, new_cap, consent_res, inv_ok, failures, reason, amended):
        lme_path = None
        if verified and edits:
            # Minimum-threshold path for the winning edit set across
            # instruments (bypass branches searched, citations kept).
            # Amend tolerates governance-less programs (non-strict, as
            # _consent_for); a reserved clause fails closed inside the
            # LME solver and is reported, not hidden.
            try:
                lme_path = solve_lme_path(orig_raws, list(edits), state=state,
                                          assumptions=_assumptions_for(assumptions, edits),
                                          strict=False)
            except Exception as exc:  # SolveError: reserved clause etc.
                lme_path = {"ok": False, "op": "lme", "error": str(exc),
                            "minimum_path": None}
        return {"ok": True, "solve_version": SOLVE_VERSION, "op": "amend", "target_amount": target, "min_headroom": headroom,
                "required_amount": required, "target_plus_headroom": required, "already_feasible": already,
                "feasible": bool(verified), "verified": bool(verified), "edits": edits if verified else [],
                "edit_count": len(edits) if verified else 0, "new_stack_capacity": new_cap if verified else None,
                "original_stack_capacity": orig.get("stack_max_capacity"), "binding_instrument_id": orig.get("binding_instrument_id"),
                "binding_basket_id": orig.get("binding_basket_id"), "shortfall_by_instrument": shortfall_target,
                "required_shortfall_by_instrument": shortfall_required, "blocking_program_ids": [p for p in ids if p in shortfall_required],
                "per_instrument": orig_per, "max_threshold_pct": consent_res.get("max_threshold_pct") if isinstance(consent_res, Mapping) else None,
                "consent": consent_res, "lme_path": lme_path,
                "minimum_threshold_pct": ((lme_path.get("minimum_path") or {}).get("max_threshold_pct")
                                          if isinstance(lme_path, Mapping) else None),
                "protected_invariants_ok": bool(inv_ok), "protected_invariant_failures": failures,
                "amended_programs": amended if verified else {}, "impossibility_reason": reason, "reason": reason, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def _inv_on(raws):
        return _check_invariants(raws, facts, state, target_amount=target,
                                 required=required, protected=protected_invariants)

    if not shortfall_required:
        inv_ok, failures = _inv_on(current)
        if inv_ok:
            return _finish(verified=True, already=True, edits=[], new_cap=orig.get("stack_max_capacity"),
                           consent_res=None, inv_ok=True, failures=[], reason=None, amended=current)
        return _finish(verified=False, already=True, edits=[], new_cap=None, consent_res=None,
                       inv_ok=False, failures=failures,
                       reason="already at required capacity but protected invariant(s) fail: " + "; ".join(failures),
                       amended={})
    edits_all: list[dict[str, Any]] = []
    reason: str | None = None
    best_cap_attempt: float | None = None
    for rnd in range(_MAX_ROUNDS):
        diag = orig if rnd == 0 else _eval_stack(current, edits_all)
        blocking = [pid for pid in ids if pid in (diag.get("shortfall_by_instrument") or {})]
        if not blocking:
            inv_ok, failures = _inv_on(current)
            if not inv_ok:
                reason = "protected invariant(s) violated: " + "; ".join(failures)
                break
            cres = (_consent_for(orig_raws, edits_all, state,
                                 assumptions=_assumptions_for(assumptions, edits_all))
                    if edits_all else None)
            _annotate_thresholds(edits_all, cres)
            return _finish(verified=True, already=False, edits=edits_all, new_cap=diag.get("stack_max_capacity"),
                           consent_res=cres, inv_ok=True, failures=[], reason=None, amended=current)
        cand_by_pid = {pid: _candidates_for_pid(pid, compile_rule_program(current[pid]), facts, state,
                                                (diag.get("per_instrument") or {})[pid], required,
                                                objective_scope, objective_tier, valid_as_of) for pid in blocking}
        missing = [pid for pid in blocking if not cand_by_pid.get(pid)]
        if missing:
            detail = ", ".join(f"{p!r} (capacity {(diag.get('per_instrument') or {})[p].get('capacity')!r} < required {required!r})" for p in missing)
            reason = (f"no candidate edit can clear blocking program(s) {detail}: no active fixed cap, "
                      f"affine threshold, lapsed window, or assumption flip available")
            break
        scored = _score_and_trim(cand_by_pid, blocking, current, state,
                                 assumptions=_assumptions_for(assumptions, edits_all))
        cur_short, winner, progress, inv_blocked = _shortfall_total(diag, required), None, [], []
        for _key, combo, cres in scored:
            applied = _apply_edits(current, combo)
            res = _eval_stack(applied, [*edits_all, *combo])
            if res.get("stack_max_capacity") is not None:
                cap_val = float(res["stack_max_capacity"])
                best_cap_attempt = cap_val if best_cap_attempt is None else max(best_cap_attempt, cap_val)
            inv_ok, failures = _inv_on(applied)
            if _capacity_ok(res, required) and inv_ok:
                winner = (combo, applied, res, cres)
                break
            if _capacity_ok(res, required) and not inv_ok:
                inv_blocked = failures
            elif inv_ok and _shortfall_total(res, required) < cur_short - _EPS:
                progress.append((_shortfall_total(res, required), _key, combo, applied))
        if winner is not None:
            combo, applied, res, _cres = winner
            edits_all += [copy.deepcopy(e) for e in combo]
            cres = _consent_for(orig_raws, edits_all, state,
                                assumptions=_assumptions_for(assumptions, edits_all))
            _annotate_thresholds(edits_all, cres)
            return _finish(verified=True, already=False, edits=edits_all, new_cap=res.get("stack_max_capacity"),
                           consent_res=cres, inv_ok=True, failures=[], reason=None, amended=applied)
        if inv_blocked and not progress:
            reason = "every capacity-clearing edit set violates protected invariant(s): " + "; ".join(inv_blocked)
            break
        if not progress:
            reason = (f"no candidate edit set reaches required amount {required!r} "
                      f"(best stack capacity after candidates: {best_cap_attempt!r}); blocking program(s): {blocking!r}")
            break
        progress.sort(key=lambda item: (item[0], item[1]))
        edits_all += [copy.deepcopy(e) for e in progress[0][2]]
        current = progress[0][3]
    if reason is None:
        reason = (f"no verified edit set found within {_MAX_ROUNDS} rounds; required amount "
                  f"{required!r} not reached (best stack capacity: {best_cap_attempt!r})")
    inv_ok, failures = _inv_on(current)
    return _finish(verified=False, already=False, edits=[], new_cap=None, consent_res=None,
                   inv_ok=inv_ok, failures=failures, reason=reason, amended={})
