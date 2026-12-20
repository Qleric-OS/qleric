"""Coupled pro-forma & multi-step legal path solver (Leg 49.2).

Solves two problems beyond single-step additive basket stacking:
1. Self-referential pro-forma incurrence constraints where the decision
   variable appears inside its own gating ratio (e.g. ``(debt + x) / ebitda <= 4.5``
   or coverage ``ebitda / (interest + rate * x) >= 2.0``).
2. Multi-step transaction sequences across entity/scope boundaries,
   nested sublimits, and basket reclassifications — returning a verified
   witness sequence or an impossibility certificate when no legal path
   within ``max_steps`` reaches ``target_amount``.

Domain-free mechanism: zero domain words, stdlib + internal algebra/program only.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

from ..algebra import (
    AlgebraError,
    _EvalContext,
    _eval_node,
    _typed_value,
    _tv_display,
    compile_expr,
    evaluate_compiled,
)
from ..program import (
    BasketSpec,
    RuleProgram,
    _referenced_field_names,
    _sublimit_maps,
    apply_assumptions,
    compile_rule_program,
    evaluate_program,
    materialize_derived_fields,
)
from .bind import bind_solver_facts
from .common import SOLVE_UNDERSPECIFIED, SOLVE_VERSION, _fail, _round6

STACKING_ORDERS = ("simultaneous", "ratio_first", "fixed_first")


def _norm_stacking_order(value: Any) -> str | None:
    """Normalize/validate ``stacking_order`` (``None`` = legacy max-over-orders)."""
    if value is None:
        return None
    mode = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if mode in STACKING_ORDERS:
        return mode
    raise _fail(f"{SOLVE_UNDERSPECIFIED}: unknown stacking_order {value!r} "
                f"(valid: {STACKING_ORDERS}, or None for legacy max-over-orders)")

_MAX_PF_BOUND = 1e13
_MAX_PATH_DEPTH = 6
_MAX_SEARCH_STATES = 512

__all__ = ["solve_pro_forma_capacity", "solve_optimal_path"]


_FIELD_LEAF_CACHE: dict[str, dict[str, Any]] = {}


def _compiled_field_leaf(name: str) -> dict[str, Any]:
    leaf = _FIELD_LEAF_CACHE.get(name)
    if leaf is None:
        leaf = compile_expr({"field": name})
        _FIELD_LEAF_CACHE[name] = leaf
    return leaf


def _env_for(prog: RuleProgram, eff_facts: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalized env restricted to the program's referenced fields.

    ``bind_state_facts`` returns every claim/canon/alias/LTM key; the
    solvers only ever evaluate program exprs, so wrapping/copying the
    full merged dict per solve (and per pro-forma bisection eval) is
    wasted work.
    """
    needed = _referenced_field_names(prog)
    if not needed:
        return _norm_facts(eff_facts)
    return _norm_facts({k: v for k, v in eff_facts.items() if k in needed})


def _wrap_fact(val: Any) -> dict[str, Any]:
    if isinstance(val, Mapping) and "value" in val:
        rec = dict(val)
        rec.setdefault("grounded", rec.get("value") is not None)
        return rec
    return {"value": val, "grounded": True}


def _norm_facts(facts: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {str(k): _wrap_fact(v) for k, v in (facts or {}).items()}


def _make_pf_evaluator(
    expr: dict[str, Any],
    var_name: str,
    base_facts: Mapping[str, dict[str, Any]],
    currency: str | None = None,
    debt_offset: float = 0.0,
    debt_field: str | None = None,
):
    """Build a reused fast evaluator for a pro-forma bisection/probe loop."""
    env = dict(base_facts)
    tv_cache: dict[str, dict[str, Any]] = {}
    if debt_offset > 0.0 and debt_field and debt_field in env:
        orig = env[debt_field]
        ov = orig.get("numeric_value")
        if ov is None:
            try:
                if orig.get("derived"):
                    ov = float(evaluate_compiled(_compiled_field_leaf(debt_field), {debt_field: orig}, light=True).get("value"))
                else:
                    ov = _typed_value(orig.get("value"), None, orig.get("verbatim")).get("num")
            except Exception:
                ov = None
        if isinstance(ov, (int, float)):
            cur = orig.get("currency") or currency
            nv = float(ov) + float(debt_offset)
            env[debt_field] = {
                **orig,
                "value": (f"{cur} {nv:.6f}" if cur else nv),
                "numeric_value": nv,
            }
            tv_cache[debt_field] = _typed_value(env[debt_field]["value"], None, orig.get("verbatim"))
    proto = _typed_value(f"{currency} 0.000000") if currency else _typed_value(0.0)
    is_money = proto.get("kind") == "money"
    direct_var = proto.get("kind") in ("money", "number")
    var_tv = dict(proto) if direct_var else None
    if direct_var and var_tv is not None:
        tv_cache[var_name] = var_tv
    ctx = _EvalContext(env, collect=False, tv_cache=tv_cache)

    def _ev_raw(x: float) -> bool:
        if var_tv is not None:
            var_tv["num"] = round(float(x), 2) if is_money else float(x)
        else:
            env[var_name] = {"value": (f"{currency} {x:.6f}" if currency else float(x)), "grounded": True}
            tv_cache.pop(var_name, None)
        result = _eval_node(expr, ctx)
        if isinstance(result, list) or not isinstance(result, dict) or result.get("kind") == "null":
            raise AlgebraError("pro_forma expression resolved to null")
        val = result["bool"] if result.get("kind") == "bool" else _tv_display(result)
        if not isinstance(val, bool):
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma expr must evaluate to bool, got {val!r}")
        return val

    return _ev_raw, ctx


def _analytic_pf_guess(expr: Mapping[str, Any], var_name: str, ctx: _EvalContext) -> float | None:
    """Closed-form root hint for affine comparisons in ``var_name`` (always verified by probes)."""
    if not isinstance(expr, dict) or expr.get("op") not in ("le", "lt", "ge", "gt"):
        return None
    args = expr.get("args")
    if not isinstance(args, list) or len(args) != 2:
        return None

    def _affine(node: Any) -> tuple[float, float] | None:
        if not isinstance(node, dict):
            return None
        if "field" in node:
            if node["field"] == var_name:
                return (1.0, 0.0)
            try:
                tv = _eval_node(node, ctx)
            except Exception:
                return None
            if isinstance(tv, dict) and tv.get("kind") in ("money", "number", "pct", "dur"):
                return (0.0, float(tv["num"]))
            return None
        if "const" in node:
            try:
                tv = _eval_node(node, ctx)
            except Exception:
                return None
            if isinstance(tv, dict) and tv.get("kind") in ("money", "number", "pct", "dur"):
                return (0.0, float(tv["num"]))
            return None
        op = node.get("op")
        sub = node.get("args")
        if not isinstance(sub, list):
            return None
        if op in ("add", "sum"):
            sa = sb = 0.0
            for child in sub:
                p = _affine(child)
                if p is None:
                    return None
                sa += p[0]
                sb += p[1]
            return (sa, sb)
        if op == "sub" and len(sub) == 2:
            p0, p1 = _affine(sub[0]), _affine(sub[1])
            if p0 is None or p1 is None:
                return None
            return (p0[0] - p1[0], p0[1] - p1[1])
        if op == "mul":
            cur = (0.0, 1.0)
            for child in sub:
                p = _affine(child)
                if p is None:
                    return None
                if cur[0] == 0.0:
                    cur = (cur[1] * p[0], cur[1] * p[1])
                elif p[0] == 0.0:
                    cur = (cur[0] * p[1], cur[1] * p[1])
                else:
                    return None
            return cur
        if op in ("div", "ratio") and len(sub) == 2:
            p0, p1 = _affine(sub[0]), _affine(sub[1])
            if p0 is None or p1 is None or p1[0] != 0.0 or p1[1] == 0.0:
                return None
            return (p0[0] / p1[1], p0[1] / p1[1])
        return None

    lhs = _affine(args[0])
    rhs = _affine(args[1])
    if lhs is None or rhs is None:
        return None
    da = lhs[0] - rhs[0]
    if abs(da) <= 1e-18:
        return None
    x0 = (rhs[1] - lhs[1]) / da
    return x0 if math.isfinite(x0) else None


def _eval_pf_bool(expr: dict[str, Any], var_name: str, x: float,
                  base_facts: Mapping[str, dict[str, Any]],
                  currency: str | None = None,
                  debt_offset: float = 0.0,
                  debt_field: str | None = None) -> bool:
    ev_fn, _ctx = _make_pf_evaluator(expr, var_name, base_facts, currency, debt_offset, debt_field)
    return ev_fn(x)


def _detect_debt_field(expr: Mapping[str, Any], var_name: str) -> str | None:
    """Find the field added directly to ``var_name`` in a pro-forma expr (if any)."""
    if not isinstance(expr, Mapping):
        return None
    if expr.get("op") == "add":
        args = expr.get("args") or []
        fields = [a.get("field") for a in args if isinstance(a, Mapping) and "field" in a]
        if var_name in fields:
            others = [f for f in fields if f != var_name]
            if others:
                return str(others[0])
    for v in expr.values():
        if isinstance(v, Mapping):
            hit = _detect_debt_field(v, var_name)
            if hit:
                return hit
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, Mapping):
                    hit = _detect_debt_field(item, var_name)
                    if hit:
                        return hit
    return None


def _eval_static_cap(basket: BasketSpec, env: Mapping[str, dict[str, Any]]) -> tuple[float | None, str | None]:
    caps: list[float] = []
    currency: str | None = None
    for expr in (basket.aggregate_cap, basket.per_item_cap):
        if expr is None:
            continue
        res = evaluate_compiled(expr, env, light=True)
        val = res.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: basket {basket.basket_id!r} cap resolved non-numeric {val!r}")
        caps.append(float(val))
        if currency is None and res.get("currency"):
            currency = str(res["currency"]).upper()
    if not caps:
        return None, currency
    return _round6(min(caps)), currency


def _pf_constraints(pf: Any) -> list[dict[str, Any]]:
    """Normalize pro_forma (dict | list[dict]) to a constraint list."""
    if pf is None:
        return []
    if isinstance(pf, list):
        return [dict(c) for c in pf]
    return [dict(pf)]


def _pf_currency(pf: Any) -> str | None:
    for c in _pf_constraints(pf):
        if c.get("currency"):
            return str(c["currency"]).upper()
    return None


def _solve_one_pf(
    pf: Mapping[str, Any],
    env: Mapping[str, dict[str, Any]],
    *,
    lo: float,
    hi: float | None,
    tol: float,
    debt_offset: float,
    static_cap: float | None,
    static_cur: str | None,
) -> dict[str, Any]:
    """Solve one pro-forma constraint; cap None = unbounded to max_bound.

    Bisection assumes the predicate is monotone decreasing in x (true up
    to the cap, false above). Verified by probes (interior points below
    the cap must hold, points above the bracket must fail); a
    non-monotone predicate fails closed instead of silently returning
    a wrong boundary.
    """
    var_name = str(pf.get("var") or "x")
    pf_expr = pf["expr"]
    currency = pf.get("currency") or static_cur
    max_bound = float(hi if hi is not None else pf.get("max_bound", _MAX_PF_BOUND))
    if max_bound < lo:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma hi ({max_bound}) < lo ({lo})")
    debt_field = _detect_debt_field(pf_expr, var_name)
    _ev_fast, _pf_ctx = _make_pf_evaluator(pf_expr, var_name, env, currency, debt_offset, debt_field)

    def _ev(x: float) -> bool:
        try:
            return _ev_fast(x)
        except AlgebraError as exc:
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma evaluation failed: {exc}") from exc

    if not _ev(float(lo)):
        return {"cap": 0.0, "feasible": False, "var": var_name, "currency": currency}
    rel_tol = min(abs(float(tol)) if tol else 1e-4, 1e-7)
    lo_ok = float(lo)
    hi_bad: float | None = None
    guess = _analytic_pf_guess(pf_expr, var_name, _pf_ctx)
    affine_hit = False
    if guess is not None and lo_ok <= guess <= max_bound:
        step_g = max(1.0, abs(guess) * 1e-4)
        g_lo = max(lo_ok, guess - step_g)
        g_hi = min(max_bound, guess + step_g)
        if g_hi > g_lo and _ev(g_lo) and not _ev(g_hi):
            lo_ok = g_lo
            hi_bad = g_hi
            affine_hit = True
    if hi_bad is None:
        step = max(1.0, abs(lo_ok) * 0.5, (static_cap or 0.0) * 0.5)
        probe = lo_ok + step
        while probe <= max_bound:
            if not _ev(probe):
                hi_bad = probe
                break
            lo_ok = probe
            if probe >= max_bound:
                break
            probe = min(max_bound, probe * 8.0)
        if hi_bad is None and not _ev(max_bound):
            hi_bad = max_bound
    if hi_bad is None:
        # Unbounded to max_bound: interior probes must all hold.
        for frac in (0.25, 0.5, 0.75):
            if not _ev(lo_ok + frac * (max_bound - lo_ok)):
                raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma predicate is non-monotone in {var_name!r}")
        return {"cap": None, "feasible": True, "var": var_name, "currency": currency}
    for _ in range(64):
        if hi_bad - lo_ok <= max(1e-6, rel_tol * max(1.0, abs(lo_ok))):
            break
        mid = 0.5 * (lo_ok + hi_bad)
        if _ev(mid):
            lo_ok = mid
        else:
            hi_bad = mid
    pf_cap = _round6(max(0.0, lo_ok))
    # Monotonicity verification: affine expressions are algebraically monotone
    # everywhere, so checking the upper endpoint suffices; non-affine predicates
    # run full interior + geometric above-bracket probes.
    if affine_hit:
        if hi_bad < max_bound and _ev(max_bound):
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma predicate is non-monotone in {var_name!r}")
    else:
        span = max(hi_bad - float(lo), 0.0)
        for frac in (0.125, 0.25, 0.5, 0.75, 0.875):
            if not _ev(float(lo) + frac * span):
                raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma predicate is non-monotone in {var_name!r}")
        above = {max_bound, hi_bad + 0.5 * span, hi_bad + 2.0 * span,
                 hi_bad + 4.0 * span, hi_bad + 16.0 * span}
        for extra in sorted(above):
            if hi_bad < extra <= max_bound and _ev(extra):
                raise _fail(f"{SOLVE_UNDERSPECIFIED}: pro_forma predicate is non-monotone in {var_name!r}")
    return {"cap": pf_cap, "feasible": True, "var": var_name, "currency": currency,
            "verified": _ev(pf_cap)}


def _solve_pf_inner(
    basket: BasketSpec,
    env: Mapping[str, dict[str, Any]],
    *,
    lo: float = 0.0,
    hi: float | None = None,
    tol: float = 1e-4,
    debt_offset: float = 0.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    def _done(**kw: Any) -> dict[str, Any]:
        kw.setdefault("wall_ms", round((time.perf_counter() - t0) * 1000.0, 3))
        return kw

    static_cap, static_cur = _eval_static_cap(basket, env)
    constraints = _pf_constraints(basket.pro_forma)
    if not constraints:
        return _done(
            ok=True, solve_version=SOLVE_VERSION, basket_id=basket.basket_id,
            pro_forma_cap=None, pro_forma_caps=[], static_cap=static_cap,
            binding_cap=static_cap, unbounded=static_cap is None,
            feasible=static_cap is None or static_cap >= 0.0, var=None,
            currency=static_cur, verified=True,
        )
    var_names = {str(c.get("var") or "x") for c in constraints}
    if len(var_names) != 1:
        raise _fail(
            f"{SOLVE_UNDERSPECIFIED}: simultaneous pro_forma constraints must "
            f"share one var, got {sorted(var_names)}")
    var_name = var_names.pop()
    currency = _pf_currency(basket.pro_forma) or static_cur
    results = [_solve_one_pf(c, env, lo=lo, hi=hi, tol=tol, debt_offset=debt_offset,
                             static_cap=static_cap, static_cur=static_cur)
               for c in constraints]
    caps: list[float | None] = [r["cap"] for r in results]
    if any(not r["feasible"] for r in results):
        return _done(
            ok=True, solve_version=SOLVE_VERSION, basket_id=basket.basket_id,
            pro_forma_cap=0.0, pro_forma_caps=caps, static_cap=static_cap,
            binding_cap=0.0, unbounded=False, feasible=False, var=var_name,
            currency=currency, verified=True,
        )
    finite = [c for c in caps if c is not None]
    pf_cap = min(finite) if finite else None
    verified = all(r.get("verified", True) for r in results)
    if pf_cap is not None and verified:
        # The binding cap must satisfy every simultaneous constraint.
        verified = all(
            _eval_pf_bool(c["expr"], str(c.get("var") or "x"), pf_cap, env,
                          c.get("currency") or static_cur, debt_offset,
                          _detect_debt_field(c["expr"], str(c.get("var") or "x")))
            for c in constraints)
    binding = pf_cap if static_cap is None else (
        static_cap if pf_cap is None else _round6(min(pf_cap, static_cap)))
    return _done(
        ok=True, solve_version=SOLVE_VERSION, basket_id=basket.basket_id,
        pro_forma_cap=pf_cap, pro_forma_caps=caps, static_cap=static_cap,
        binding_cap=binding, unbounded=binding is None, feasible=True,
        var=var_name, currency=currency, verified=verified,
    )


def solve_pro_forma_capacity(
    program: Any,
    facts: Mapping[str, Any] | None,
    basket_id: str,
    *,
    lo: float = 0.0,
    hi: float | None = None,
    tol: float = 1e-4,
    assumptions: Mapping[str, bool] | None = None,
    state: Any = None,
    debt_offset: float = 0.0,
) -> dict[str, Any]:
    """Solve a basket's coupled self-referential ``pro_forma`` incurrence bound at $0."""
    prog = compile_rule_program(program)
    if prog.assumptions or assumptions:
        prog = apply_assumptions(prog, assumptions)
    eff_facts = bind_solver_facts(prog, state, facts) if state is not None else dict(facts or {})
    if prog.derived_fields:
        eff_facts = materialize_derived_fields(prog, eff_facts)
    env = _env_for(prog, eff_facts)
    basket = prog.basket_by_id(str(basket_id))
    if basket is None:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: unknown basket_id {basket_id!r}")
    return _solve_pf_inner(basket, env, lo=lo, hi=hi, tol=tol, debt_offset=debt_offset)


# ---------------------------------------------------------------------------
# Multi-step legal transaction & reclassification path solver
# ---------------------------------------------------------------------------

def _active_basket_ids(prog: RuleProgram, env: Mapping[str, dict[str, Any]],
                       facts: Mapping[str, Any],
                       valid_as_of: str | None, filed_as_of: str | None) -> tuple[set[str], bool]:
    """Return ``(allowed_basket_ids, has_unbounded_allow)``."""
    if not prog.temporal_windows:
        cond_ok: dict[str, bool] = {}
        for c in prog.conditions:
            try:
                cond_ok[c.condition_id] = bool(evaluate_compiled(c.expr, env, light=True).get("value"))
            except Exception:
                cond_ok[c.condition_id] = False
        basket_ok = {
            b.basket_id: all(cond_ok.get(cid, False) for cid in b.condition_ids)
            for b in prog.baskets
        }
    else:
        trace = evaluate_program(
            prog, facts, items=[], valid_as_of=valid_as_of,
            filed_as_of=filed_as_of, summary_only=True
        ).payload
        cond_ok = {str(c.get("condition_id")): bool(c.get("value"))
                   for c in (trace.get("conditions") or []) if isinstance(c, Mapping)}
        _INACTIVE_STATUSES = {"inactive", "superseded", "not_yet_active", "out_of_window"}
        basket_ok = {str(b.get("basket_id")): str(b.get("status") or "").lower() not in _INACTIVE_STATUSES
                     for b in (trace.get("baskets") or []) if isinstance(b, Mapping)}
    allowed: set[str] = set()
    unbounded_allow = False

    def _walk(excs: Sequence[Any], parent_ok: bool) -> None:
        nonlocal unbounded_allow
        for exc in excs or ():
            c_pass = parent_ok and all(cond_ok.get(cid, False) for cid in exc.condition_ids)
            if not c_pass:
                continue
            if exc.effect == "ALLOW":
                if exc.basket_id is None:
                    unbounded_allow = True
                elif basket_ok.get(exc.basket_id, True):
                    allowed.add(exc.basket_id)
            _walk(exc.exceptions, c_pass)

    if prog.exceptions:
        _walk(prog.exceptions, True)
    else:
        for b in prog.baskets:
            if basket_ok.get(b.basket_id, True):
                allowed.add(b.basket_id)
    return allowed, unbounded_allow


def _matches_objective(b: BasketSpec, objective_scope: str | None,
                       objective_tier: int | str | None) -> bool:
    kind = b.action_kind or "incur"
    if kind not in ("incur",):
        return False
    if objective_scope is not None:
        sc = b.to_scope or b.from_scope or b.requires_scope_capacity
        if sc != objective_scope:
            return False
    if objective_tier is not None and b.tier != objective_tier:
        return False
    return True


def _remaining_for_basket(bid: str, caps: Mapping[str, float | None],
                          ancestors: Mapping[str, tuple[str, ...]],
                          used: Mapping[str, float]) -> float | None:
    limits: list[float] = []
    for x in (bid, *ancestors.get(bid, ())):
        c = caps.get(x)
        if c is not None:
            limits.append(max(0.0, c - used.get(x, 0.0)))
    return min(limits) if limits else None


def _is_interactive(b: BasketSpec, has_children: set[str],
                    funded_scopes: set[str], has_reclass_target: bool) -> bool:
    if (b.action_kind or "incur") in ("transfer", "designate", "reclassify"):
        return True
    if b.requires_scope_capacity is not None or b.pro_forma is not None:
        return True
    if b.sublimit_of is not None or b.basket_id in has_children:
        return True
    if b.reclassifiable and has_reclass_target:
        return True
    if b.to_scope and b.to_scope in funded_scopes:
        return True
    return False


def _verify_path_steps(prog: RuleProgram, facts: Mapping[str, Any],
                       steps: Sequence[Mapping[str, Any]],
                       valid_as_of: str | None, filed_as_of: str | None) -> bool:
    """Verify static/sublimit steps via ``evaluate_program`` and pro-forma bounds."""
    eval_items: list[dict[str, Any]] = []
    used_by_basket: dict[str, float] = {}
    for idx, st in enumerate(steps, 1):
        act = st["action"]
        bid = st["basket_id"]
        amt = float(st["amount"])
        if act == "incur":
            used_by_basket[bid] = used_by_basket.get(bid, 0.0) + amt
        elif act == "reclassify":
            src = st["from_basket_id"]
            used_by_basket[src] = max(0.0, used_by_basket.get(src, 0.0) - amt)
            used_by_basket[bid] = used_by_basket.get(bid, 0.0) + amt
    for idx, (bid, amt) in enumerate(sorted(used_by_basket.items()), 1):
        b = prog.basket_by_id(bid)
        if b is None or amt <= 1e-6:
            continue
        if b.aggregate_cap is not None or b.per_item_cap is not None:
            cur = _pf_currency(b.pro_forma)
            if cur is None:
                res = evaluate_compiled(b.aggregate_cap or b.per_item_cap, _norm_facts(facts))
                cur = res.get("currency")
            amt_s = f"{cur} {amt:.6f}" if cur else f"{amt:.6f}"
            eval_items.append({"item_id": f"w{idx}", "basket_id": bid, "amount": amt_s})
    if not eval_items:
        return True
    tr = evaluate_program(
        prog, facts, items=eval_items, valid_as_of=valid_as_of,
        filed_as_of=filed_as_of, summary_only=True
    ).payload
    return str(tr.get("verdict") or "") != "BREACHED"


def _phase_for(mode: str | None, basket: BasketSpec, pf_ids: Mapping[str, Any]) -> int:
    if mode is None or mode == "simultaneous":
        return 0
    is_pf = basket.basket_id in pf_ids
    if mode == "ratio_first":
        return 0 if is_pf else 1
    return 1 if is_pf else 0


def _collect_independent(independent: Sequence[BasketSpec],
                         static_caps: Mapping[str, float | None],
                         objective_scope: str | None,
                         objective_tier: int | str | None):
    """Pre-collect independent additive objective baskets (order-invariant).

    Returns ``(steps, objective, debt)`` or ``None`` when an objective
    basket is uncapped (unbounded).
    """
    steps: list[dict[str, Any]] = []
    obj = 0.0
    debt = 0.0
    for b in independent:
        if not _matches_objective(b, objective_scope, objective_tier):
            continue
        cap = static_caps.get(b.basket_id)
        if cap is None:
            return None
        if cap > 1e-6:
            obj = _round6(obj + cap)
            debt = _round6(debt + cap)
            steps.append({
                "action": "incur", "basket_id": b.basket_id, "amount": cap,
                "from_scope": b.from_scope, "to_scope": b.to_scope, "tier": b.tier,
            })
    return steps, obj, debt


def _coalesce_steps(raw_steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for st in raw_steps:
        if float(st.get("amount") or 0.0) <= 1e-6:
            continue
        if (out and st.get("action") == "incur" and out[-1].get("action") == "incur"
                and out[-1].get("basket_id") == st.get("basket_id")
                and out[-1].get("from_scope") == st.get("from_scope")
                and out[-1].get("to_scope") == st.get("to_scope")
                and out[-1].get("tier") == st.get("tier")):
            out[-1] = {**out[-1], "amount": _round6(float(out[-1]["amount"]) + float(st["amount"]))}
            continue
        out.append(dict(st))
    return [{"step": i, **st} for i, st in enumerate(out, 1)]


def solve_optimal_path(
    program: Any,
    facts: Mapping[str, Any] | None,
    *,
    objective_scope: str | None = None,
    objective_tier: int | str | None = None,
    max_steps: int = _MAX_PATH_DEPTH,
    target_amount: float | None = None,
    assumptions: Mapping[str, bool] | None = None,
    state: Any = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    stacking_order: str | None = None,
) -> dict[str, Any]:
    """Find an optimal verified multi-step legal transaction path at $0 (<25ms).

    ``stacking_order`` = ``ratio_first`` | ``fixed_first`` | ``simultaneous``
    constrains phase order (see module ``STACKING_ORDERS``); ``None`` = legacy.
    """
    t0 = time.perf_counter()
    mode = _norm_stacking_order(stacking_order)
    depth_cap = max(1, min(int(max_steps), _MAX_PATH_DEPTH))
    eff_valid = valid_as_of or as_of
    prog = compile_rule_program(program)
    if prog.assumptions or assumptions:
        prog = apply_assumptions(prog, assumptions)
    eff_facts = bind_solver_facts(prog, state, facts) if state is not None else dict(facts or {})
    if prog.derived_fields:
        eff_facts = materialize_derived_fields(prog, eff_facts)
    env = _env_for(prog, eff_facts)
    allowed_ids, unbounded_allow = _active_basket_ids(prog, env, eff_facts, eff_valid, filed_as_of)
    ancestors, descendants = _sublimit_maps(prog.baskets)
    has_children = {bid for bid, ds in descendants.items() if ds}
    active_baskets = [b for b in prog.baskets if b.basket_id in allowed_ids]
    static_caps: dict[str, float | None] = {}
    pf_baskets: dict[str, BasketSpec] = {}
    for b in active_baskets:
        sc, _ = _eval_static_cap(b, env)
        static_caps[b.basket_id] = sc
        if b.pro_forma is not None:
            pf_baskets[b.basket_id] = b

    if unbounded_allow and objective_scope is None and objective_tier is None:
        return {
            "ok": True, "solve_version": SOLVE_VERSION, "max_capacity": None,
            "objective_capacity": None, "unbounded": True, "steps": [],
            "witness_verified": True, "impossible": False,
            "impossibility_certificate": None, "states_explored": 1,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    funded_scopes = {b.requires_scope_capacity for b in active_baskets if b.requires_scope_capacity}
    has_reclass_target = bool(pf_baskets)
    interactive = [b for b in active_baskets
                   if _is_interactive(b, has_children, funded_scopes, has_reclass_target)]
    independent = [b for b in active_baskets if b not in interactive]

    collected = _collect_independent(independent, static_caps, objective_scope, objective_tier)
    if collected is None:
        return {
            "ok": True, "solve_version": SOLVE_VERSION, "max_capacity": None,
            "objective_capacity": None, "unbounded": True, "steps": [],
            "witness_verified": True, "impossible": False,
            "impossibility_certificate": None, "states_explored": 1,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    indep_steps, indep_obj, indep_debt = collected

    best_obj = 0.0
    best_steps: list[dict[str, Any]] = []
    visited: dict[tuple[Any, ...], float] = {}
    states_explored = 0
    budget_hit = False
    pf_cache: dict[tuple[str, float], float | None] = {}

    def _pf_cap(bid: str, debt_added: float) -> float | None:
        key = (bid, round(debt_added, 2))
        if key not in pf_cache:
            res = _solve_pf_inner(pf_baskets[bid], env, debt_offset=debt_added)
            pf_cache[key] = res["binding_cap"]
        return pf_cache[key]

    # Simultaneous incurrence visits pro-forma ratio baskets before fixed
    # baskets so the winning witness also satisfies sequential replay.
    iter_baskets = (
        [b for b in interactive if b.basket_id in pf_baskets]
        + [b for b in interactive if b.basket_id not in pf_baskets]
        if mode == "simultaneous" else interactive
    )

    def _dfs(step_idx: int, used: dict[str, float], pools: dict[str, float],
             debt_added: float, obj_total: float, steps: list[dict[str, Any]],
             phase: int = 0, pf_debt_added: float = 0.0) -> None:
        nonlocal best_obj, best_steps, states_explored, budget_hit
        if obj_total > best_obj + 1e-6:
            best_obj = obj_total
            best_steps = list(steps)
        if step_idx >= depth_cap:
            return
        if states_explored >= _MAX_SEARCH_STATES:
            budget_hit = True
            return
        states_explored += 1
        sig = (
            tuple(sorted((k, round(v, 2)) for k, v in used.items() if v > 1e-6)),
            tuple(sorted((k, round(v, 2)) for k, v in pools.items() if v > 1e-6)),
            round(debt_added, 2),
            round(pf_debt_added, 2),
            phase,
        )
        if visited.get(sig, -1.0) >= obj_total - 1e-6:
            return
        visited[sig] = obj_total

        for b in iter_baskets:
            if _phase_for(mode, b, pf_baskets) < phase:
                continue
            bid = b.basket_id
            kind = b.action_kind or "incur"
            rem = _remaining_for_basket(bid, static_caps, ancestors, used)
            if bid in pf_baskets:
                # Simultaneous: disregard concurrent fixed baskets, but keep
                # concurrent pro-forma ratio debt in the leverage offset so
                # multiple ratio baskets can never double-count the same room.
                pf_offset = pf_debt_added if mode == "simultaneous" else debt_added
                pfc = _pf_cap(bid, pf_offset)
                if pfc is not None:
                    rem = pfc if rem is None else min(rem, pfc)
            if kind in ("transfer", "designate"):
                if rem is None or rem <= 1e-6 or not b.to_scope:
                    continue
                n_used = dict(used)
                for x in (bid, *ancestors.get(bid, ())):
                    n_used[x] = _round6(n_used.get(x, 0.0) + rem)
                n_pools = dict(pools)
                n_pools[b.to_scope] = _round6(n_pools.get(b.to_scope, 0.0) + rem)
                _dfs(step_idx + 1, n_used, n_pools, debt_added, obj_total, steps + [{
                    "action": kind, "basket_id": bid, "amount": _round6(rem),
                    "from_scope": b.from_scope, "to_scope": b.to_scope, "tier": b.tier,
                }], phase=max(phase, _phase_for(mode, b, pf_baskets)), pf_debt_added=pf_debt_added)
            elif kind == "incur":
                if steps and steps[-1].get("action") == "incur" \
                        and steps[-1].get("basket_id") == bid:
                    continue
                avail = rem
                if b.requires_scope_capacity:
                    pool_avail = pools.get(b.requires_scope_capacity, 0.0)
                    avail = pool_avail if avail is None else min(avail, pool_avail)
                if avail is None or avail <= 1e-6:
                    continue
                n_used = dict(used)
                for x in (bid, *ancestors.get(bid, ())):
                    n_used[x] = _round6(n_used.get(x, 0.0) + avail)
                n_pools = dict(pools)
                if b.requires_scope_capacity:
                    n_pools[b.requires_scope_capacity] = _round6(
                        max(0.0, n_pools.get(b.requires_scope_capacity, 0.0) - avail))
                gain = avail if _matches_objective(b, objective_scope, objective_tier) else 0.0
                n_pf = _round6(pf_debt_added + avail) if bid in pf_baskets else pf_debt_added
                _dfs(step_idx + 1, n_used, n_pools, _round6(debt_added + avail),
                     _round6(obj_total + gain), steps + [{
                         "action": "incur", "basket_id": bid, "amount": _round6(avail),
                         "from_scope": b.from_scope, "to_scope": b.to_scope, "tier": b.tier,
                     }], phase=max(phase, _phase_for(mode, b, pf_baskets)), pf_debt_added=n_pf)

        for src in iter_baskets:
            s_used = used.get(src.basket_id, 0.0)
            if not src.reclassifiable or s_used <= 1e-6:
                continue
            for dst_id, dst in pf_baskets.items():
                if dst_id == src.basket_id:
                    continue
                cur_off = pf_debt_added if mode == "simultaneous" else debt_added
                src_off = s_used if (mode != "simultaneous" or src.basket_id in pf_baskets) else 0.0
                pf_head = _pf_cap(dst_id, max(0.0, cur_off - src_off))
                if pf_head is None:
                    continue
                dst_rem = _remaining_for_basket(dst_id, static_caps, ancestors, used)
                move = min(s_used, pf_head)
                if dst_rem is not None:
                    move = min(move, dst_rem)
                if move <= 1e-6:
                    continue
                n_used = dict(used)
                for x in (src.basket_id, *ancestors.get(src.basket_id, ())):
                    n_used[x] = _round6(max(0.0, n_used.get(x, 0.0) - move))
                for x in (dst_id, *ancestors.get(dst_id, ())):
                    n_used[x] = _round6(n_used.get(x, 0.0) + move)
                n_pf = (pf_debt_added if src.basket_id in pf_baskets
                        else _round6(pf_debt_added + move))
                _dfs(step_idx + 1, n_used, pools, debt_added, obj_total, steps + [{
                    "action": "reclassify", "from_basket_id": src.basket_id,
                    "basket_id": dst_id, "amount": _round6(move),
                    "from_scope": src.from_scope, "to_scope": dst.to_scope, "tier": dst.tier,
                }], phase=phase, pf_debt_added=n_pf)

    if interactive:
        _dfs(0, {}, {}, indep_debt if mode == "fixed_first" else 0.0, 0.0, [])

    all_steps = _coalesce_steps(best_steps + indep_steps)
    total_obj = _round6(best_obj + indep_obj)
    verified = (
        _verify_path_steps(prog, eff_facts, all_steps, eff_valid, filed_as_of)
        if interactive else True
    )
    impossible = False
    cert: dict[str, Any] | None = None
    if target_amount is not None and total_obj + 1e-6 < float(target_amount):
        impossible = True
        cert = {
            "target_amount": float(target_amount),
            "max_achievable": total_obj,
            "shortfall": _round6(float(target_amount) - total_obj),
            "depth_bound": depth_cap,
            "exhaustive": not budget_hit,
            "states_explored": states_explored,
        }
    return {
        "ok": True,
        "solve_version": SOLVE_VERSION,
        "max_capacity": total_obj,
        "objective_capacity": total_obj,
        "objective_scope": objective_scope,
        "objective_tier": objective_tier,
        "unbounded": False,
        "steps": all_steps,
        "witness_verified": verified,
        "impossible": impossible,
        "impossibility_certificate": cert,
        "states_explored": states_explored,
        "stacking_order": mode,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
