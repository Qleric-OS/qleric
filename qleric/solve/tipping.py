"""tipping module (split from qleric/solve.py; see __init__)."""
from __future__ import annotations

import copy
import json
import math
import time
from typing import Any, Mapping, Sequence
from ..algebra import collect_leaf_refs as _tip_collect_leaf_refs, compile_expr as _tip_compile_expr, evaluate, evaluate_derived_fields as _tip_evaluate_derived
from ..program import RuleProgram, compile_rule_program, evaluate_program
from .common import SOLVE_VERSION, SolveError, _apply_perturbations, _canonical_leaf, _fail, _finite_float, _item_id_of, _jsonable, _prepare_facts, _prepare_items, _probe_field, _prog_threshold_ast, _record_is_struck, _typed_of_record, _typed_of_scalar, _wrap_record
from .simulate import _axis_endpoint


TIPPING_POINT_VERSION = "1.0"

__all__ = [
    "TIPPING_POINT_VERSION",
    "solve_tipping_point",
    "solve_tipping_points",
    "find_tipping_points",
    "solve_drawn_tipping_point",
]

_TIP_NUMERIC_KINDS = frozenset({"money", "number", "pct", "dur"})
_TIP_COMPARISONS = frozenset({"gt", "ge", "lt", "le", "eq", "ne"})
_TIP_WATCH_ALIASES = {
    "both": ("outcome", "verdict", "winning_basket_id"),
    "any": ("outcome", "verdict", "winning_basket_id"),
    "outcome": ("outcome",),
    "verdict": ("verdict",),
    "outcome_verdict": ("outcome", "verdict"),
}


class _TipBudget(Exception):
    pass


def _tip_is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _tip_state(payload: Mapping[str, Any]) -> dict[str, Any]:
    winning = payload.get("winning_basket_id")
    cap_value = None
    headroom = None
    for b in payload.get("baskets") or []:
        if isinstance(b, Mapping) and b.get("basket_id") == winning:
            cap_value = b.get("cap_value")
            headroom = b.get("headroom")
            break
    return {
        "outcome": payload.get("outcome"),
        "verdict": payload.get("verdict"),
        "winning_basket_id": winning,
        "winning_node_id": payload.get("winning_node_id"),
        "cap_value": cap_value if _tip_is_num(cap_value) else None,
        "headroom": headroom if _tip_is_num(headroom) else None,
        "breached_any": bool(payload.get("breached_any")),
    }


def _tip_error_state(exc: Exception) -> dict[str, Any]:
    return {
        "outcome": None, "verdict": "NEEDS_REVIEW",
        "winning_basket_id": None, "winning_node_id": None,
        "cap_value": None, "headroom": None, "breached_any": False,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _tip_state_eq(a: Mapping[str, Any], b: Mapping[str, Any],
                  watch: Sequence[str], kind: str) -> bool:
    for f in watch:
        av, bv = a.get(f), b.get(f)
        if f in ("cap_value", "headroom") and _tip_is_num(av) and _tip_is_num(bv):
            ctol = 0.01 if kind == "money" else 1e-9
            if abs(float(av) - float(bv)) <= max(ctol, 1e-9 * max(abs(float(av)), abs(float(bv)))):
                continue
            return False
        if av != bv:
            return False
    return True


def _tip_public_state(st: Mapping[str, Any]) -> dict[str, Any]:
    return {"outcome": st.get("outcome"), "verdict": st.get("verdict")}


def _tip_cap_amounts(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for b in payload.get("baskets") or []:
        if not isinstance(b, Mapping):
            continue
        bid = str(b.get("basket_id"))
        per_item: list[float] = []
        sub = b.get("per_item") if isinstance(b.get("per_item"), Mapping) else {}
        for it in sub.get("items") or []:
            if isinstance(it, Mapping):
                amt = it.get("amount") if isinstance(it.get("amount"), Mapping) else {}
                if _tip_is_num(amt.get("value")):
                    per_item.append(float(amt["value"]))
        agg = b.get("aggregate") if isinstance(b.get("aggregate"), Mapping) else {}
        total = float(agg["total"]) if _tip_is_num(agg.get("total")) else None
        out[bid] = {"per_item_amounts": per_item, "aggregate_total": total}
    return out


def _tip_item_cap_candidates(prog: RuleProgram, baseline_payload: Mapping[str, Any],
                             eff_items: Any, matched_idx: Sequence[int],
                             target: str) -> list[tuple[float, str]]:
    """Exact cap-vs-drawn roots when the varying target is an item.

    For the matched drawn item: aggregate crossing =
    ``agg_cap - (agg_total - drawn)`` per routed basket (including
    sublimit ancestors); per-item crossing = ``per_cap`` for direct
    routing. Extra candidates are harmless: only roots whose left and
    right regimes actually differ become cliffs.
    """
    out: list[tuple[float, str]] = []
    if not eff_items or not matched_idx:
        return out
    first = eff_items[matched_idx[0]]
    if not isinstance(first, Mapping):
        return out
    raw = first.get(target)
    if raw is None:
        return out
    typed = _typed_of_record(_wrap_record(raw)) if isinstance(raw, Mapping) \
        and "value" in raw else _typed_of_scalar(raw)
    if not _tip_is_num(typed.get("value")):
        return out
    drawn_amt = float(typed["value"])
    ibid = str(first["basket_id"]) if first.get("basket_id") is not None else None
    ancestors: list[str] = []
    if ibid is not None:
        seen = {ibid}
        cur_b = prog.basket_by_id(ibid)
        cur = getattr(cur_b, "sublimit_of", None) if cur_b else None
        while cur is not None and str(cur) not in seen:
            seen.add(str(cur))
            ancestors.append(str(cur))
            anc_b = prog.basket_by_id(str(cur))
            cur = getattr(anc_b, "sublimit_of", None) if anc_b else None
    routed_bids = ([ibid] + ancestors) if ibid is not None else \
        [b.basket_id for b in prog.baskets]
    entries = {str(b.get("basket_id")): b for b in (baseline_payload.get("baskets") or [])
               if isinstance(b, Mapping)}
    for rbid in routed_bids:
        if rbid is None:
            continue
        ent = entries.get(str(rbid)) or {}
        agg = ent.get("aggregate") if isinstance(ent.get("aggregate"), Mapping) else None
        if agg is not None:
            acap = agg.get("cap") if isinstance(agg.get("cap"), Mapping) else {}
            if _tip_is_num(acap.get("value")) and _tip_is_num(agg.get("total")):
                root = float(acap["value"]) - (float(agg["total"]) - drawn_amt)
                out.append((float(root), f"basket:{rbid}.aggregate_cap_vs_drawn_item"))
        if ibid is None or str(rbid) == ibid:
            per = ent.get("per_item") if isinstance(ent.get("per_item"), Mapping) else None
            if per is not None:
                pcap = per.get("cap") if isinstance(per.get("cap"), Mapping) else {}
                if _tip_is_num(pcap.get("value")):
                    out.append((float(pcap["value"]),
                                f"basket:{rbid}.per_item_cap_vs_drawn_item"))
    return [(v, s) for v, s in out if math.isfinite(v)]


_tip_is_struck = _record_is_struck


def _tip_all_exprs(prog: RuleProgram, derived_specs: Any, item_expr: Any) -> list[tuple[str, Any]]:
    exprs: list[tuple[str, Any]] = []
    for cond in prog.conditions:
        exprs.append((f"condition:{cond.condition_id}", cond.expr))
    for basket in prog.baskets:
        if basket.per_item_cap is not None:
            exprs.append((f"basket:{basket.basket_id}.per_item_cap", basket.per_item_cap))
        if basket.aggregate_cap is not None:
            exprs.append((f"basket:{basket.basket_id}.aggregate_cap", basket.aggregate_cap))
    thr = _prog_threshold_ast(prog)
    if thr is not None:
        try:
            exprs.append(("predicate.threshold_ast", _tip_compile_expr(thr)))
        except Exception:
            pass
    for spec in derived_specs or []:
        if isinstance(spec, Mapping) and spec.get("expr") is not None:
            nm = str(spec.get("name") or spec.get("field") or "derived")
            try:
                exprs.append((f"derived:{nm}", _tip_compile_expr(spec["expr"])))
            except Exception:
                pass
    if item_expr is not None:
        try:
            exprs.append(("item_expr", _tip_compile_expr(item_expr)))
        except Exception:
            pass
    return exprs


def _tip_leaf_names(expr: Any) -> set[str]:
    names: set[str] = set()
    try:
        compiled = _tip_compile_expr(expr)
    except Exception:
        return names
    for leaf in _tip_collect_leaf_refs(compiled):
        nm = leaf.get("field") or leaf.get("table")
        if nm:
            names.add(str(nm))
    return names


def _tip_infer_typed(prog: RuleProgram, derived_specs: Any, item_expr: Any,
                     target: str) -> dict[str, Any]:
    """Typed view for a target absent from facts, from AST usage."""
    found_leaf_as = None
    sibling_typed = None
    for _src, expr in _tip_all_exprs(prog, derived_specs, item_expr):
        try:
            compiled = _tip_compile_expr(expr)
        except Exception:
            continue
        stack = [compiled]
        while stack:
            node = stack.pop()
            if not isinstance(node, Mapping):
                continue
            if node.get("field") == target and node.get("as") in _TIP_NUMERIC_KINDS \
                    and found_leaf_as is None:
                ask = str(node["as"])
                found_leaf_as = {"kind": ask, "value": 0.0,
                                 "currency": "USD" if ask == "money" else None,
                                 "unit": "USD" if ask == "money" else ("%" if ask == "pct" else "")}
            args = node.get("args") if isinstance(node.get("args"), list) else []
            if sibling_typed is None and len(args) >= 2:
                has_target = any(target in _tip_leaf_names(a) for a in args)
                if has_target:
                    for a in args:
                        if isinstance(a, Mapping) and "const" in a and target not in _tip_leaf_names(a):
                            t = _typed_of_scalar(a.get("const"))
                            if t.get("kind") in _TIP_NUMERIC_KINDS:
                                sibling_typed = t
                                break
            stack.extend(a for a in args if isinstance(a, Mapping))
    return found_leaf_as or sibling_typed or {"kind": "number", "value": 0.0,
                                              "currency": None, "unit": ""}


class _TipAnalytic:
    """Affine roots of every boundary subexpression in the program."""

    def __init__(self, prog: RuleProgram, records: Mapping[str, Any], target: str,
                 base_rec: Any, base_t: Mapping[str, Any], v0: float | None,
                 derived_specs: Any, tables_reconciliation: Any,
                 derived_names: Any = ()) -> None:
        self.prog = prog
        self.records = records
        self.target = target
        self.base_rec = base_rec
        self.base_t = dict(base_t)
        self.derived_names = {str(x) for x in (derived_names or ())}
        self.derived_specs = list(derived_specs) if derived_specs else None
        self.tables = tables_reconciliation
        self.derived_map: dict[str, Any] = {}
        for spec in derived_specs or []:
            if isinstance(spec, Mapping) and spec.get("expr") is not None and spec.get("name"):
                try:
                    self.derived_map[str(spec["name"])] = _tip_compile_expr(spec["expr"])
                except Exception:
                    pass
        self.derived_deps_target: dict[str, bool] = {}
        for _ in range(len(self.derived_map) + 1):
            changed = False
            for nm, ex in self.derived_map.items():
                dep = any((lf == target) or self.derived_deps_target.get(lf, False)
                          for lf in _tip_leaf_names(ex))
                if dep and not self.derived_deps_target.get(nm):
                    self.derived_deps_target[nm] = True
                    changed = True
            if not changed:
                break
        c = float(v0) if v0 is not None else 0.0
        d = abs(c) * 0.25 if c != 0 else 1.0
        d = max(d, 1e-12)
        self.center = c
        self.probes = [c, c + d, c - d, c + 2.5 * d]
        self._probe_records: dict[float, dict[str, Any]] = {}
        self._affine_cache: dict[str, Any] = {}
        self._pieces_cache: dict[str, Any] = {}
        self._leaf_cache: dict[str, set[str]] = {}
        self._eval_cache: dict[tuple[str, float], Any] = {}

    def _records_at(self, x: float) -> dict[str, Any]:
        key = round(float(x), 6)
        hit = self._probe_records.get(key)
        if hit is not None:
            return hit
        working, audit = _apply_perturbations(
            self.records, {self.target: float(x)}, derived_names=self.derived_names)
        if audit.get("errors"):
            raise _fail(f"perturbation refused: {audit['errors'][0]}")
        if self.derived_specs:
            try:
                derived = _tip_evaluate_derived(
                    list(self.derived_specs), copy.deepcopy(working),
                    tables_reconciliation=self.tables if isinstance(self.tables, dict) else None)
                working.update(derived)
            except Exception:
                pass
        self._probe_records[key] = working
        return working

    def _eval_numeric(self, node: Any, x: float) -> tuple[float, str] | None:
        cache_key = (self._key(node), round(float(x), 6))
        if cache_key in self._eval_cache:
            return self._eval_cache[cache_key]
        out: tuple[float, str] | None = None
        try:
            res = evaluate(node, self._records_at(x))
        except Exception:
            res = None
        if res is not None and _tip_is_num(res.get("value")):
            out = (float(res["value"]), str(res.get("kind") or ""))
        self._eval_cache[cache_key] = out
        return out

    def _depends(self, node: Any) -> bool:
        key = self._key(node)
        names = self._leaf_cache.get(key)
        if names is None:
            names = _tip_leaf_names(node)
            self._leaf_cache[key] = names
        for nm in names:
            if nm == self.target or self.derived_deps_target.get(nm):
                return True
        return False

    @staticmethod
    def _key(node: Any) -> str:
        try:
            return json.dumps(node, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return repr(node)

    def affine(self, node: Any) -> tuple[float, float, str] | None:
        if not isinstance(node, Mapping):
            return None
        op = str(node.get("op") or "")
        if op in ("min", "max", "if_else", "coalesce") or op in _TIP_COMPARISONS \
                or op in ("and", "or", "not"):
            return None
        key = self._key(node)
        if key in self._affine_cache:
            return self._affine_cache[key]
        out: tuple[float, float, str] | None = None
        if not self._depends(node):
            r = self._eval_numeric(node, self.center)
            out = (0.0, r[0], r[1]) if r else None
        else:
            vals: list[tuple[float, float, str]] = []
            seen_x: set[float] = set()
            for x in self.probes:
                if len(vals) >= 3:
                    break
                if round(float(x), 6) in seen_x:
                    continue
                seen_x.add(round(float(x), 6))
                r = self._eval_numeric(node, float(x))
                if r:
                    vals.append((float(x), r[0], r[1]))
            if len(vals) >= 3:
                x0, f0, kind0 = vals[0]
                x1, f1, _k1 = vals[1]
                if x1 != x0:
                    slope = (f1 - f0) / (x1 - x0)
                    intercept = f0 - slope * x0
                    quantum = 0.011 if kind0 == "money" else (1e-4 if kind0 == "pct" else 1e-9)
                    ok = True
                    for xv, fv, _kv in vals:
                        pred = slope * xv + intercept
                        tol_v = max(quantum, 1e-6 * max(abs(fv), abs(pred), 1.0))
                        if abs(pred - fv) > tol_v:
                            ok = False
                            break
                    if ok and math.isfinite(slope) and math.isfinite(intercept):
                        out = (slope, intercept, kind0)
        self._affine_cache[key] = out
        return out

    def pieces(self, node: Any) -> list[tuple[float, float, str]]:
        if not isinstance(node, Mapping):
            return []
        key = self._key(node)
        if key in self._pieces_cache:
            return list(self._pieces_cache[key])
        out: list[tuple[float, float, str]] = []
        op = str(node.get("op") or "")
        args = node.get("args") if isinstance(node.get("args"), list) else []
        if op in ("min", "max", "coalesce"):
            for a in args:
                out.extend(self.pieces(a))
        elif op == "if_else" and len(args) == 3:
            out.extend(self.pieces(args[1]))
            out.extend(self.pieces(args[2]))
        else:
            aff = self.affine(node)
            if aff is not None:
                out = [aff]
            elif op in ("add", "sum", "sub", "mul", "div") or op.startswith("convert"):
                out = self._pieces_via_const(node, op, args)
        self._pieces_cache[key] = list(out)
        return out

    def _pieces_via_const(self, node: Mapping[str, Any], op: str,
                          args: list[Any]) -> list[tuple[float, float, str]]:
        if op.startswith("convert"):
            if len(args) != 1:
                return []
            try:
                rate = float(node.get("rate"))
            except (TypeError, ValueError):
                return []
            return [(s * rate, b * rate, k) for s, b, k in self.pieces(args[0])]
        for i, arg in enumerate(args):
            pod = self.pieces(arg)
            if not pod:
                continue
            consts: list[tuple[float, str]] = []
            ok = True
            for j, other in enumerate(args):
                if j == i:
                    continue
                oa = self.affine(other)
                if oa is None or oa[0] != 0.0:
                    ok = False
                    break
                consts.append((oa[1], oa[2]))
            if not ok:
                continue
            if op in ("add", "sum"):
                off = sum(c for c, _k in consts)
                return [(s, b + off, k) for s, b, k in pod]
            if op == "sub" and len(args) == 2:
                if i == 0:
                    off = consts[0][0]
                    return [(s, b - off, k) for s, b, k in pod]
                off = consts[0][0]
                return [(-s, off - b, k) for s, b, k in pod]
            if op == "mul":
                factor = 1.0
                for c, ck in consts:
                    factor *= (c / 100.0 if ck == "pct" else c)
                return [(s * factor, b * factor, k) for s, b, k in pod]
            if op == "div" and i == 0 and len(consts) == 1 and not pod:
                pass
            if op == "div" and i == 0 and len(consts) == 1:
                c, ck = consts[0]
                denom = c / 100.0 if ck == "pct" else c
                if denom == 0:
                    return []
                return [(s / denom, b / denom, k) for s, b, k in pod]
        return []

    @staticmethod
    def _root(a: tuple[float, float, str], b: tuple[float, float, str]) -> float | None:
        ds = a[0] - b[0]
        scale = max(1.0, abs(a[0]), abs(b[0]))
        if abs(ds) <= 1e-15 * scale:
            return None
        x = (b[1] - a[1]) / ds
        return float(x) if math.isfinite(x) else None

    def expand(self, node: Any, _depth: int = 0, _path: frozenset = frozenset()) -> Any:
        if _depth > 8 or not isinstance(node, Mapping):
            return copy.deepcopy(node)
        if node.get("field") and str(node["field"]) in self.derived_map \
                and str(node["field"]) != self.target \
                and str(node["field"]) not in _path:
            nm = str(node["field"])
            return self.expand(self.derived_map[nm], _depth + 1, _path | {nm})
        out = {k: copy.deepcopy(v) for k, v in node.items() if k != "args"}
        if isinstance(node.get("args"), list):
            out["args"] = [self.expand(a, _depth + 1, _path) for a in node["args"]]
        return out

    def _walk(self, node: Any, source: str, out: list[tuple[float, str]]) -> None:
        if not isinstance(node, Mapping):
            return
        op = str(node.get("op") or "")
        args = node.get("args") if isinstance(node.get("args"), list) else []
        if op in _TIP_COMPARISONS and len(args) == 2:
            for pl in self.pieces(args[0]):
                for pr in self.pieces(args[1]):
                    r = self._root(pl, pr)
                    if r is not None:
                        out.append((r, f"{source}:{op}"))
        if op in ("min", "max"):
            per_arg = [self.pieces(a) for a in args]
            for i in range(len(per_arg)):
                for j in range(i + 1, len(per_arg)):
                    for pl in per_arg[i]:
                        for pr in per_arg[j]:
                            r = self._root(pl, pr)
                            if r is not None:
                                out.append((r, f"{source}:{op}_crossing"))
        if op in ("div", "ratio", "pct_of") and len(args) == 2 and self._depends(args[1]):
            for p in self.pieces(args[1]):
                r = self._root(p, (0.0, 0.0, p[2]))
                if r is not None:
                    out.append((r, f"{source}:{op}_denominator_zero"))
        for a in args:
            self._walk(a, source, out)

    def collect(self, cap_amounts: Mapping[str, Mapping[str, Any]]) -> list[tuple[float, str]]:
        out: list[tuple[float, str]] = []
        exprs: list[tuple[str, Any]] = []
        for cond in self.prog.conditions:
            exprs.append((f"condition:{cond.condition_id}", cond.expr, True))
        baskets_caps: list[tuple[str, str, Any]] = []
        for basket in self.prog.baskets:
            if basket.per_item_cap is not None:
                exprs.append((f"basket:{basket.basket_id}.per_item_cap", basket.per_item_cap, True))
                baskets_caps.append((basket.basket_id, "per_item_cap", basket.per_item_cap))
            if basket.aggregate_cap is not None:
                exprs.append((f"basket:{basket.basket_id}.aggregate_cap", basket.aggregate_cap, True))
                baskets_caps.append((basket.basket_id, "aggregate_cap", basket.aggregate_cap))
        thr = _prog_threshold_ast(self.prog)
        if thr is not None:
            try:
                exprs.append(("predicate.threshold_ast", _tip_compile_expr(thr), True))
            except Exception:
                pass
        for nm, ex in self.derived_map.items():
            exprs.append((f"derived:{nm}", ex, False))
        for source, expr, is_compiled in exprs:
            try:
                compiled = expr if is_compiled else _tip_compile_expr(expr)
            except Exception:
                continue
            self._walk(self.expand(compiled), source, out)
        for bid, cap_kind, cap_expr in baskets_caps:
            amounts = cap_amounts.get(bid) or {}
            targets: list[tuple[float, str]] = []
            for v in amounts.get("per_item_amounts") or []:
                if _tip_is_num(v):
                    targets.append((float(v), "per_item_amount"))
            if _tip_is_num(amounts.get("aggregate_total")):
                targets.append((float(amounts["aggregate_total"]), "aggregate_total"))
            if not targets:
                continue
            try:
                cap_compiled = self.expand(cap_expr)
            except Exception:
                continue
            cap_pieces = self.pieces(cap_compiled)
            for piece in cap_pieces:
                for amt, label in targets:
                    r = self._root(piece, (0.0, amt, piece[2]))
                    if r is not None:
                        out.append((r, f"basket:{bid}.{cap_kind}=cap_vs_{label}"))
        return [(v, s) for v, s in out if math.isfinite(v)]


def _tip_eps_preferred(tp: float, kind: str) -> float:
    if kind == "money":
        return min(0.10, max(0.02, abs(tp) * 1e-9))
    if kind == "pct":
        return max(1e-4 * max(1.0, abs(tp)), 1e-6)
    return max(1e-4 * max(1.0, abs(tp)), 1e-9)


def _tip_default_bounds(v0: float | None, candidates: Sequence[float]) -> tuple[float, float]:
    anchors = sorted({float(v) for v in candidates if math.isfinite(float(v))}
                     | ({float(v0)} if v0 is not None else set()))
    if not anchors:
        raise _fail("solve_tipping_point: cannot derive search bounds "
                    "(no baseline value and no analytic candidates); pass lo/hi")
    a, b = anchors[0], anchors[-1]
    if b > a:
        pad = max((b - a) * 0.5, abs(a) * 0.1, abs(b) * 0.1, 1e-9)
        return a - pad, b + pad
    v = a
    hw = max(abs(v) * 2.0, 1.0) if v != 0 else 1.0
    return v - hw, v + hw


class _TipSession:
    """Probe-evaluation session: payload eval, item variation, cached states."""

    def __init__(self, prog, prep, records, eff_items, target, base_rec,
                 derived_names, derived_list, valid_as_of, as_of,
                 filed_as_of, docs, temporal_rules, max_evaluations,
                 matched_set, items_target):
        self.prog, self.prep, self.records = prog, prep, records
        self.eff_items, self.target, self.base_rec = eff_items, target, base_rec
        self.derived_names, self.derived_list = derived_names, derived_list
        self.valid_as_of, self.as_of, self.filed_as_of = valid_as_of, as_of, filed_as_of
        self.docs, self.temporal_rules = docs, temporal_rules
        self.max_evaluations = max_evaluations
        self.matched_set, self.items_target = matched_set, items_target
        self.counter: dict[str, Any] = {"n": 0}
        self.cache: dict[float, tuple[dict[str, Any], dict[str, Any]]] = {}

    def eval_payload(self, probe_facts: Mapping[str, Any], probe_items: Any) -> dict[str, Any]:
        self.counter["n"] += 1
        trace = evaluate_program(
            self.prog, probe_facts, items=probe_items, item_expr=self.prep["item_expr"],
            derived_specs=self.derived_list,
            tables_reconciliation=self.prep["tables_reconciliation"],
            valid_as_of=self.valid_as_of, as_of=self.as_of, filed_as_of=self.filed_as_of,
            holes=self.prep["holes"], struck_spans=self.prep["struck_spans"], docs=self.docs,
            temporal_rules=self.temporal_rules, summary_only=True)
        return trace.payload


    def vary_items(self, x: float) -> Any:
        if not self.items_target or self.eff_items is None:
            return self.eff_items
        out = copy.deepcopy(self.eff_items)
        for _idx_it, it in enumerate(out):
            if _idx_it in self.matched_set and isinstance(it, Mapping) and self.target in it:
                raw = it[self.target]
                wrec = _wrap_record(raw)
                bt = _typed_of_record(wrec) if isinstance(raw, Mapping) and "value" in raw \
                    else _typed_of_scalar(raw)
                if bt.get("kind") in _TIP_NUMERIC_KINDS:
                    it[self.target] = _canonical_leaf(bt, float(x))
        return out


    def state_at(self, x: float) -> tuple[dict[str, Any], dict[str, Any]]:
        key = round(float(x), 6)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if self.counter["n"] >= self.max_evaluations:
            raise _TipBudget(f"evaluation budget {self.max_evaluations} exhausted")
        if self.base_rec is not None:
            # shallow: baseline records are read-only here and probes
            # evaluate summary-only (never mutates caller records), so
            # sharing unmutated recs avoids re-wrapping every field
            # on every probe.
            probe_facts, audit = _apply_perturbations(
                self.records, {self.target: float(x)}, derived_names=self.derived_names,
                shallow=True)
            if audit.get("errors"):
                err0 = audit["errors"][0]
                st_err = _tip_error_state(
                    SolveError(f"{err0.get('code')}: {err0.get('reason')}"))
                self.cache[key] = (st_err, {})
                return self.cache[key]
        else:
            probe_facts = self.records
        try:
            payload = self.eval_payload(probe_facts, self.vary_items(float(x)))
            pair = (_tip_state(payload), payload)
        except _TipBudget:
            raise
        except Exception as exc:  # per-probe cycle / algebra failure: error region
            pair = (_tip_error_state(exc), {})
        self.cache[key] = pair
        return pair



def _tip_bisect(state_at, eq, stop_at, a: float, sa: Mapping[str, Any],
                b: float, sb: Mapping[str, Any], depth: int = 0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    width = b - a
    mid = (a + b) / 2.0
    if width <= stop_at(mid) or mid <= a or mid >= b or depth >= 100:
        if not eq(sa, sb):
            at_s, _pl = state_at(mid)
            out.append({"value": float(mid), "left": dict(sa), "at": dict(at_s),
                        "right": dict(sb), "bracket": [float(a), float(b)],
                        "achieved_width": float(b - a), "analytic": False,
                        "sources": ["bisection"]})
        return out
    sm, _plm = state_at(mid)
    if eq(sm, sa):
        return _tip_bisect(state_at, eq, stop_at, mid, sm, b, sb, depth + 1)
    if eq(sm, sb):
        return _tip_bisect(state_at, eq, stop_at, a, sa, mid, sm, depth + 1)
    out.extend(_tip_bisect(state_at, eq, stop_at, a, sa, mid, sm, depth + 1))
    out.extend(_tip_bisect(state_at, eq, stop_at, mid, sm, b, sb, depth + 1))
    return out



def _tip_eps_candidates(tp: float, kind: str, stop_at) -> list[float]:
    pref = _tip_eps_preferred(tp, kind)
    min_eps = 0.005 if kind == "money" else max(stop_at(tp) * 0.5, 1e-12)
    seq: list[float] = []
    for mult in (1.0, 2.0, 4.0):
        cand = pref * mult
        if cand not in seq:
            seq.append(cand)
    e = pref / 2.0
    while e >= min_eps and len(seq) < 40:
        seq.append(e)
        e /= 2.0
    if min_eps not in seq:
        seq.append(min_eps)
    return seq



def _tip_verify(state_at, eq, tol_at, stop_at, cliff: dict[str, Any],
                others: Sequence[float], kind: str, lo_f: float, hi_f: float) -> tuple[bool, float, bool]:
    tp = float(cliff["value"])
    ls_want, rs_want = cliff["left"], cliff["right"]
    is_point = cliff.get("kind_point") or eq(ls_want, rs_want)
    seq = _tip_eps_candidates(tp, kind, stop_at)
    clustered_eps: float | None = None
    for idx, eps in enumerate(seq):
        e = float(eps)
        if tp - e < lo_f or tp + e > hi_f:
            e = min(tp - lo_f, hi_f - tp)
            if e <= 0:
                continue
        is_cluster = any(abs(float(o) - tp) > max(tol_at(tp) * 0.001, 1e-12)
                         and tp - e < float(o) < tp + e for o in others)
        if is_cluster and idx < len(seq) - 3:
            if clustered_eps is None:
                clustered_eps = e
            continue
        try:
            lstate, _lp = state_at(tp - e)
            rstate, _rp = state_at(tp + e)
        except _TipBudget:
            return False, float(eps), bool(is_cluster)
        if not (eq(lstate, ls_want) and eq(rstate, rs_want)):
            continue
        if is_point:
            at_s, _ap = state_at(tp)
            if eq(at_s, lstate):
                continue
        return True, float(e), bool(is_cluster)
    fallback = clustered_eps if clustered_eps is not None else seq[0]
    return False, float(fallback), clustered_eps is not None



def _tip_resolve_call(target_field, drawn_field, item_id, basket_id, fields,
                      facts, bounds, lo, hi, watch, samples, tol, rel_tol,
                      abs_tol, max_evaluations, _aliases):
    """Alias/bounds/watch/tolerance resolution for solve_tipping_point."""
    t_start = time.perf_counter()
    # --- aliases (bounds=, monitor=, samples spellings, ...) ---
    if fields is not None:
        facts = fields
    if target_field is None:
        for _k in ("target", "field", "field_name", "variable"):
            if _aliases.get(_k) is not None:
                target_field = _aliases.pop(_k)
                break
    if drawn_field is None:
        for _k in ("drawn", "drawn_amount_field"):
            if _aliases.get(_k) is not None:
                drawn_field = _aliases.pop(_k)
                break
    if item_id is None:
        for _k in ("target_item_id", "drawn_item_id"):
            if _aliases.get(_k) is not None:
                item_id = _aliases.pop(_k)
                break
    if basket_id is None:
        for _k in ("target_basket_id", "drawn_basket_id"):
            if _aliases.get(_k) is not None:
                basket_id = _aliases.pop(_k)
                break
    if target_field is None and drawn_field is not None:
        target_field = drawn_field
    if target_field is None and (item_id is not None or basket_id is not None):
        # Vary the selected item's amount (drawn balance) itself.
        target_field = "amount"
    if bounds is None:
        for _k in ("search_bounds", "range", "search_range"):
            if _aliases.get(_k) is not None:
                bounds = _aliases.pop(_k)
                break
    if isinstance(bounds, Mapping):
        lo = lo if lo is not None else bounds.get("lo", bounds.get("low", bounds.get("min")))
        hi = hi if hi is not None else bounds.get("hi", bounds.get("high", bounds.get("max")))
    elif isinstance(bounds, (list, tuple)) and len(bounds) == 2:
        lo = lo if lo is not None else bounds[0]
        hi = hi if hi is not None else bounds[1]
    for _k in ("monitor", "focus", "signature_fields", "watch_fields"):
        if _k in _aliases:
            watch = _aliases.pop(_k)
            break
    if samples is None:
        for _k in ("n_samples", "num_samples", "coarse_samples", "grid_size", "sample_count"):
            if _aliases.get(_k) is not None:
                samples = _aliases.pop(_k)
                break
    if tol is None and _aliases.get("precision") is not None:
        tol = _aliases.pop("precision")
    if _aliases.get("rel_tolerance") is not None:
        rel_tol = float(_aliases.pop("rel_tolerance"))
    if abs_tol is None and _aliases.get("abs_tolerance") is not None:
        abs_tol = float(_aliases.pop("abs_tolerance"))
    if _aliases.get("max_evals") is not None:
        max_evaluations = int(_aliases.pop("max_evals"))
    if not isinstance(target_field, str) or not target_field.strip():
        raise _fail("solve_tipping_point: target_field must be a non-empty string")
    target = target_field.strip()
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) \
            or max_evaluations < 1:
        raise _fail(f"solve_tipping_point: max_evaluations must be a positive int, got {max_evaluations!r}")
    rel_tol = _finite_float(rel_tol, "rel_tol")
    if rel_tol <= 0:
        raise _fail("solve_tipping_point: rel_tol must be > 0")
    lo_given = _axis_endpoint(lo, "lo") if lo is not None else None
    hi_given = _axis_endpoint(hi, "hi") if hi is not None else None
    if lo_given is not None and hi_given is not None and not lo_given < hi_given:
        raise _fail(f"solve_tipping_point: bounds must satisfy lo < hi, got [{lo_given!r}, {hi_given!r}]")
    if isinstance(watch, str):
        watch_fields = list(_TIP_WATCH_ALIASES.get(watch.strip().lower(),
                                                   (watch.strip(),)))
    elif isinstance(watch, (list, tuple, set, frozenset)):
        watch_fields = [str(w) for w in watch]
    else:
        raise _fail(f"solve_tipping_point: unsupported watch {watch!r}")
    if not watch_fields:
        raise _fail("solve_tipping_point: watch must name at least one field")

    return (target, drawn_field, item_id, basket_id, lo_given, hi_given,
            watch_fields, samples, tol, rel_tol, abs_tol, max_evaluations, t_start)


def _tip_abstain_reason(target, derived_names, base_rec, base_t,
                        items_target, item_id, basket_id):
    """First abstention reason for the target, or None."""
    if target in derived_names or (base_rec is not None and base_rec.get("derived")):
        return f"target_field {target!r} is a derived field; vary its inputs instead"
    if base_t is not None and base_t.get("kind") == "money" \
            and base_t.get("currency") in (None, "UNKNOWN"):
        return f"target_field {target!r} is money with UNKNOWN currency in the baseline"
    if base_rec is not None and _tip_is_struck(base_rec):
        return f"target_field {target!r} is struck in the baseline facts"
    if base_rec is not None and (base_rec.get("grounded") is False
                                  or str(base_rec.get("decision") or "") == "NEEDS_REVIEW"):
        return f"target_field {target!r} is ungrounded in the baseline facts"
    if base_rec is not None and base_t is not None \
            and base_t.get("kind") not in _TIP_NUMERIC_KINDS:
        return (f"target_field {target!r} is non-numeric (kind={base_t.get('kind')!r}); "
                "this solver varies numeric fields only")
    if base_rec is None and not items_target \
            and (item_id is not None or basket_id is not None):
        return (f"no basket item matches item_id={item_id!r} "
                f"basket_id={basket_id!r} with field {target!r}")
    if base_rec is None and not items_target:
        return f"target_field {target!r} is unknown: no base fact with that name"

        return None


def _tip_abstain_result(reason, program_id, target, kind, drawn_field,
                            item_id, basket_id, items_target,
                            baseline_state, v0, lo_given, hi_given,
                            counter, t_start, watch_fields,
                            max_evaluations) -> dict[str, Any]:
    empty: list[Any] = []
    return {
        "solve_version": SOLVE_VERSION,
        "tipping_version": TIPPING_POINT_VERSION,
        "program_id": program_id,
        "ok": False,
        "status": "needs_review",
        "verdict": "NEEDS_REVIEW",
        "target_field": target,
        "field": target,
        "kind": kind,
        "drawn_field": target if (drawn_field is not None or item_id is not None
                                 or basket_id is not None or items_target) else None,
        "target_item_id": item_id,
        "target_basket_id": basket_id,
        "baseline_headroom": baseline_state.get("headroom"),
        "baseline_value": v0,
        "baseline": _tip_public_state(baseline_state),
        "baseline_state": dict(baseline_state),
        "baseline_outcome": baseline_state.get("outcome"),
        "baseline_verdict": baseline_state.get("verdict"),
        "bounds": [lo_given, hi_given] if (lo_given is not None and hi_given is not None) else None,
        "lo": lo_given, "hi": hi_given,
        "tipping_points": empty, "cliffs": empty,
        "certified_tipping_points": [], "error_boundaries": [],
        "tipping_point_count": 0, "cliff_count": 0, "count": 0,
        "nearest_to_baseline": None, "nearest_value": None,
        "analytic_candidates": [], "analytic_details": [],
        "critical_points": [],
        "evaluations": counter["n"], "n_evaluations": counter["n"],
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        "perf": {"elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                 "evaluations": counter["n"], "max_evaluations": max_evaluations},
        "watch": list(watch_fields),
        "regimes": [], "scanned": {"probe_count": 0, "probe_values": []},
        "errors": [reason],
        "cost_usd": 0.0,
    }



def _tip_analytic_criticals(state_at, tol_at, prog, records, target,
                            base_rec, override_t, v0, derived_list,
                            prep_tables, derived_names, baseline_payload,
                            eff_items, matched_idx, items_target,
                            lo_given, hi_given, errors, max_evaluations):
    """Analytic roots -> merged candidates -> in-bounds criticals."""
    budget_hit = False
    # Analytic candidates (cap amounts from the baseline trace).
    cap_amounts = _tip_cap_amounts(baseline_payload)
    if not cap_amounts and eff_items:
        try:
            _st0, _pl0 = state_at(v0 if v0 is not None else 0.0)
            cap_amounts = _tip_cap_amounts(_pl0)
        except _TipBudget:
            budget_hit = True
            errors.append(f"evaluation budget {max_evaluations} exhausted")
    analytic = _TipAnalytic(prog, records, target, base_rec, override_t, v0,
                            derived_list, prep_tables,
                            derived_names=derived_names)
    raw_candidates = analytic.collect(cap_amounts) if not budget_hit else []
    if items_target and not budget_hit and matched_idx:
        # Varying the drawn item itself: cap-vs-drawn crossings are
        # affine in the item amount and need no fact perturbation.
        raw_candidates = list(raw_candidates) + _tip_item_cap_candidates(
            prog, baseline_payload, eff_items, matched_idx, target)
    # Merge near-duplicate roots (same algebra seen via several paths).
    merged_candidates: list[tuple[float, list[str]]] = []
    for val, src in sorted(raw_candidates, key=lambda t: t[0]):
        if merged_candidates and abs(val - merged_candidates[-1][0]) <= max(
                tol_at(val) * 0.001, abs(val) * 1e-12, 1e-12):
            if src not in merged_candidates[-1][1]:
                merged_candidates[-1][1].append(src)
        else:
            merged_candidates.append((float(val), [src]))

    if lo_given is None or hi_given is None:
        def_lo, def_hi = _tip_default_bounds(
            v0, [v for v, _s in merged_candidates])
        if lo_given is None:
            lo_given = def_lo
        if hi_given is None:
            hi_given = def_hi
        if not lo_given < hi_given:
            mid = (lo_given + hi_given) / 2.0
            lo_given, hi_given = min(lo_given, hi_given), max(lo_given, hi_given)
            if lo_given == hi_given:
                lo_given, hi_given = mid - 1.0, mid + 1.0
    lo_f2, hi_f2 = float(lo_given), float(hi_given)
    criticals: list[tuple[float, list[str]]] = [
        (v, s) for v, s in merged_candidates if lo_f2 <= v <= hi_f2]
    critical_values = [v for v, _s in criticals]
    sources_by_value = {round(v, 6): list(s) for v, s in criticals}
    return criticals, critical_values, sources_by_value, merged_candidates, lo_given, hi_given, budget_hit


def _tip_build_probes(lo_f, hi_f, critical_values, v0, kind,
                      merged_candidates, samples):
    """Probe grid: endpoints, roots +- delta, segment mids, coarse fallback."""
    # --- probes: endpoints, roots, root+-delta, segment mids, coarse grid ---
    probe_by_key: dict[float, float] = {}

    def _add_probe(x: float) -> None:
        if math.isfinite(float(x)) and lo_f <= float(x) <= hi_f:
            probe_by_key.setdefault(round(float(x), 6), float(x))

    _add_probe(lo_f)
    _add_probe(hi_f)
    for v in critical_values:
        _add_probe(v)
    if v0 is not None:
        _add_probe(v0)
    seg_bounds = [lo_f] + [v for v in critical_values if lo_f < v < hi_f] + [hi_f]
    for _c in critical_values:
        left_b = max([lo_f] + [v for v in critical_values if v < _c])
        right_b = min([hi_f] + [v for v in critical_values if v > _c])
        delta_pref = _tip_eps_preferred(_c, kind)
        delta = delta_pref
        if _c > left_b:
            delta = min(delta, (_c - left_b) * 0.25)
        if right_b > _c:
            delta = min(delta, (right_b - _c) * 0.25)
        if delta > 0:
            _add_probe(_c - delta)
            _add_probe(_c + delta)
    for a, b in zip(seg_bounds, seg_bounds[1:]):
        if b > a:
            _add_probe((a + b) / 2.0)
    if samples is None:
        # Analytic roots partition the domain: segment midpoints plus
        # per-segment bisection suffice. The fallback grid is only the
        # safety net when no analytic root was collected at all.
        n_coarse = 0 if merged_candidates else 17
    else:
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
            raise _fail(f"solve_tipping_point: samples must be an int >= 2, got {samples!r}")
        n_coarse = samples
    for i in range(n_coarse):
        _add_probe(lo_f + (hi_f - lo_f) * (i / (n_coarse - 1)) if n_coarse > 1 else lo_f)

    probe_xs = sorted(probe_by_key.values())
    critical_key_set = {round(v, 6) for v in critical_values}

    return probe_xs, n_coarse, critical_key_set


def _tip_collect_cliffs(state_at, state_of, eq, tol_at, stop_at,
                        probe_xs, critical_values, critical_key_set,
                        sources_by_value, states, lo_f, hi_f, errors,
                        max_evaluations):
    """Per-root cliffs + adjacent-pair bisection + dedupe."""
    budget_hit = False
    raw_cliffs: list[dict[str, Any]] = []
    # Per analytic root: immediate left / at / right regimes.
    for cval in critical_values:
        if not (lo_f < cval < hi_f):
            continue
        prev_b = max([lo_f] + [v for v in critical_values if v < cval])
        next_b = min([hi_f] + [v for v in critical_values if v > cval])
        left_mid = (prev_b + cval) / 2.0
        right_mid = (cval + next_b) / 2.0
        left_p = left_mid if round(float(left_mid), 6) in states else \
            max((x for x in probe_xs if x < cval), default=None)
        right_p = right_mid if round(float(right_mid), 6) in states else \
            min((x for x in probe_xs if x > cval), default=None)
        if left_p is None or right_p is None:
            continue
        if round(float(left_p), 6) not in states or round(float(right_p), 6) not in states \
                or round(float(cval), 6) not in states:
            continue
        ls, rs, ats = state_of(left_p), state_of(right_p), state_of(cval)
        if not eq(ls, rs):
            raw_cliffs.append({"value": float(cval), "left": dict(ls), "at": dict(ats),
                               "right": dict(rs), "bracket": [float(cval), float(cval)],
                               "achieved_width": 0.0, "analytic": True,
                               "sources": list(sources_by_value.get(round(float(cval), 6), [])),
                               "left_probe": float(left_p), "right_probe": float(right_p)})
        elif not eq(ats, ls):
            raw_cliffs.append({"value": float(cval), "left": dict(ls), "at": dict(ats),
                               "right": dict(rs), "bracket": [float(cval), float(cval)],
                               "achieved_width": 0.0, "analytic": True,
                               "kind_point": True,
                               "sources": list(sources_by_value.get(round(float(cval), 6), [])),
                               "left_probe": float(left_p), "right_probe": float(right_p)})
    # Adjacent probe pairs inside a segment with no root at either end.
    try:
        for a, b in zip(probe_xs, probe_xs[1:]):
            ka, kb = round(float(a), 6), round(float(b), 6)
            if ka not in states or kb not in states:
                continue
            if ka in critical_key_set or kb in critical_key_set:
                continue
            if any(a < cv < b for cv in critical_values):
                continue
            if any(min(abs(a - cv), abs(b - cv)) <= tol_at(cv)
                   for cv in critical_values):
                continue
            sa, sb = states[ka], states[kb]
            if eq(sa, sb):
                continue
            raw_cliffs.extend(_tip_bisect(state_at, eq, stop_at, float(a), sa, float(b), sb))
    except _TipBudget:
        budget_hit = True
        errors.append(f"evaluation budget {max_evaluations} exhausted during bisection")

    # Drop bisected duplicates that converged onto an analytic cliff.
    analytic_vals = [c["value"] for c in raw_cliffs if c.get("analytic")]
    deduped: list[dict[str, Any]] = []
    for c in sorted(raw_cliffs, key=lambda d: d["value"]):
        if not c.get("analytic") and any(abs(c["value"] - av) <= tol_at(av) * 0.1
                                         for av in analytic_vals):
            continue
        if deduped and abs(c["value"] - deduped[-1]["value"]) <= tol_at(c["value"]) * 0.1:
            continue
        deduped.append(c)
    raw_cliffs = deduped

    # --- verification at tp-eps / tp / tp+eps ---
    return raw_cliffs, budget_hit


def _tip_verify_all(raw_cliffs, state_at, eq, tol_at, stop_at,
                    verify_flag, budget_hit, errors, max_evaluations,
                    critical_values, sources_by_value, states,
                    lo_f, hi_f, kind, watch_fields):
    """Verify/snap/refine every raw cliff; returns (cliffs, budget_hit)."""
    cliffs: list[dict[str, Any]] = []
    other_values = list(critical_values)
    for cliff in raw_cliffs:
        tp = float(cliff["value"])
        verified = False
        eps_used = _tip_eps_preferred(tp, kind)
        is_cluster = False
        if verify_flag and not budget_hit and not cliff.get("analytic"):
            # Snap a bisected root onto a nearby analytic candidate when
            # the candidate verifies exactly (e.g. cap == total crossing
            # offset from the $0.01-tolerance verdict boundary).
            for cv in sorted((v for v in critical_values
                              if abs(v - tp) <= tol_at(tp)),
                             key=lambda v: abs(v - tp)):
                _orig = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                         for k, v in cliff.items()}
                try:
                    at_cand, _apl = state_at(cv)
                except _TipBudget:
                    budget_hit = True
                    errors.append(f"evaluation budget {max_evaluations} exhausted during verification")
                    break
                _is_pt = eq(cliff["left"], cliff["right"])
                if not _is_pt and not eq(at_cand, cliff["left"]) and not eq(at_cand, cliff["right"]):
                    continue
                cliff["value"] = float(cv)
                cliff["at"] = dict(at_cand)
                cliff["bracket"] = [float(cv), float(cv)]
                cliff["achieved_width"] = 0.0
                cliff["analytic"] = True
                for _ss in sources_by_value.get(round(float(cv), 6), []):
                    if _ss not in (cliff.get("sources") or []):
                        cliff.setdefault("sources", []).append(_ss)
                v2, e2, c2 = _tip_verify(state_at, eq, tol_at, stop_at, cliff, other_values, kind, lo_f, hi_f)
                if v2:
                    verified, eps_used, is_cluster = v2, e2, c2
                    tp = float(cv)
                    break
                cliff.clear()
                cliff.update(_orig)
                tp = float(_orig["value"])
        if verify_flag and not budget_hit and not verified:
            verified, eps_used, is_cluster = _tip_verify(state_at, eq, tol_at, stop_at, cliff, other_values, kind, lo_f, hi_f)
            if not verified and cliff.get("analytic") and cliff.get("left_probe") is not None:
                # Analytic root did not verify: refine the surrounding
                # interval by bisection and adopt a nearby root if found.
                try:
                    lp = float(cliff["left_probe"])
                    rp = float(cliff["right_probe"])
                    lraw = states.get(round(lp, 6)) or state_at(lp)[0]
                    rraw = states.get(round(rp, 6)) or state_at(rp)[0]
                    if not eq(lraw, rraw):
                        refined = _tip_bisect(state_at, eq, stop_at, lp, lraw, rp, rraw)
                        near = [r for r in refined
                                if abs(float(r["value"]) - tp) <= tol_at(tp) * 2.0]
                        if near:
                            pick = min(near, key=lambda r: abs(float(r["value"]) - tp))
                            cliff["value"] = float(pick["value"])
                            cliff["left"] = dict(pick["left"])
                            cliff["right"] = dict(pick["right"])
                            cliff["at"] = dict(pick["at"])
                            cliff["bracket"] = list(pick["bracket"])
                            cliff["achieved_width"] = float(pick["achieved_width"])
                            cliff["analytic"] = False
                            tp = float(cliff["value"])
                            verified, eps_used, is_cluster = _tip_verify(
                                state_at, eq, tol_at, stop_at, cliff, other_values,
                                kind, lo_f, hi_f)
                except _TipBudget:
                    budget_hit = True
                    errors.append(f"evaluation budget {max_evaluations} exhausted during verification")
        elif budget_hit:
            errors.append("verification skipped: evaluation budget exhausted") \
                if "verification skipped" not in errors else None
        left_s, right_s, at_s = cliff["left"], cliff["right"], cliff["at"]
        is_point = bool(cliff.get("kind_point")) or eq(left_s, right_s)
        touches_nr = any(
            (s.get("verdict") == "NEEDS_REVIEW") or ("error" in s)
            for s in (left_s, right_s, at_s))
        if touches_nr:
            category = "error_boundary"
            verified = False
        elif verified:
            category = "certified"
        else:
            category = "unverified"
            errors.append(f"cliff at {tp!r} unverified at tp-eps/tp/tp+eps "
                          f"(epsilon={eps_used!r}); reported unverified")
        changes = []
        for f in watch_fields:
            if left_s.get(f) != right_s.get(f):
                changes.append({"field": f, "from": _jsonable(left_s.get(f)),
                                "to": _jsonable(right_s.get(f))})
        if is_point and not changes:
            for f in watch_fields:
                if left_s.get(f) != at_s.get(f):
                    changes.append({"field": f, "from": _jsonable(left_s.get(f)),
                                    "to": _jsonable(at_s.get(f)), "at": True})
        near_sources = list(cliff.get("sources") or [])
        for cv in critical_values:
            if abs(cv - tp) <= tol_at(tp) * 0.001:
                for ssrc in sources_by_value.get(round(float(cv), 6), []):
                    if ssrc not in near_sources:
                        near_sources.append(ssrc)
        bracket = cliff.get("bracket") or [tp, tp]
        entry = {
            "value": float(tp),
            "left": _tip_public_state(left_s),
            "at": _tip_public_state(at_s),
            "right": _tip_public_state(right_s),
            "below": _tip_public_state(left_s),
            "above": _tip_public_state(right_s),
            "left_state": dict(left_s),
            "at_state": dict(at_s),
            "right_state": dict(right_s),
            "kind": "point" if is_point else "step",
            "category": category,
            "certified": category == "certified",
            "verified": bool(verified),
            "epsilon": float(eps_used),
            "eps": float(eps_used),
            "bracket": [float(bracket[0]), float(bracket[1])],
            "bracket_width": float(bracket[1]) - float(bracket[0]),
            "achieved_width": float(cliff.get("achieved_width") or 0.0),
            "verify_interval": [float(tp - eps_used), float(tp + eps_used)],
            "cluster": bool(is_cluster),
            "sources": near_sources,
            "analytic": bool(cliff.get("analytic")),
            "changes": changes,
            "tolerance_at": tol_at(tp),
        }
        cliffs.append(entry)

    return cliffs, budget_hit


def _tip_final_result(prog, target, kind, drawn_field, item_id,
                      basket_id, items_target, baseline_state, v0,
                      override_t, lo_f, hi_f, cliffs, criticals,
                      critical_values, counter, t_start, max_evaluations,
                      rel_tol, abs_tol, watch_fields, regimes, probe_xs,
                      n_coarse, errors, budget_hit, nearest):
    """Result dict assembly (certified/error/unverified partition)."""
    certified = [c for c in cliffs if c.get("certified")]
    error_bounds = [c for c in cliffs if c.get("category") == "error_boundary"]
    unverified = [c for c in cliffs if c.get("category") == "unverified"]
    elapsed = round((time.perf_counter() - t_start) * 1000.0, 3)
    ok = (not budget_hit) and not unverified
    if not ok and not errors:
        errors.append("solve_tipping_point failed verification or exhausted its evaluation budget")
    return {
        "solve_version": SOLVE_VERSION,
        "tipping_version": TIPPING_POINT_VERSION,
        "program_id": prog.program_id,
        "ok": bool(ok and not budget_hit),
        "status": "budget_exhausted" if budget_hit else "ok",
        "target_field": target,
        "field": target,
        "kind": kind,
        "drawn_field": target if (drawn_field is not None or item_id is not None
                                  or basket_id is not None or items_target) else None,
        "target_item_id": item_id,
        "target_basket_id": basket_id,
        "baseline_headroom": baseline_state.get("headroom"),
        "currency": override_t.get("currency") if kind == "money" else None,
        "unit": override_t.get("unit") or "",
        "baseline_value": v0,
        "baseline": _tip_public_state(baseline_state),
        "baseline_state": dict(baseline_state),
        "baseline_outcome": baseline_state.get("outcome"),
        "baseline_verdict": baseline_state.get("verdict"),
        "bounds": [lo_f, hi_f],
        "lo": lo_f, "hi": hi_f,
        "tipping_points": cliffs,
        "cliffs": cliffs,
        "certified_tipping_points": certified,
        "error_boundaries": error_bounds,
        "tipping_point_count": len(cliffs),
        "cliff_count": len(cliffs),
        "count": len(cliffs),
        "nearest_to_baseline": nearest,
        "nearest_value": float(nearest["value"]) if nearest else None,
        "analytic_candidates": [float(v) for v in critical_values],
        "analytic_details": [{"value": float(v), "sources": list(s)}
                             for v, s in criticals],
        "critical_points": [float(v) for v in critical_values],
        "evaluations": counter["n"],
        "n_evaluations": counter["n"],
        "elapsed_ms": elapsed,
        "perf": {"elapsed_ms": elapsed, "evaluations": counter["n"],
                 "max_evaluations": max_evaluations},
        "rel_tol": rel_tol,
        "abs_tol": abs_tol,
        "watch": list(watch_fields),
        "regimes": regimes,
        "scanned": {"probe_count": len(probe_xs), "probe_values": [float(x) for x in probe_xs],
                    "coarse_samples": n_coarse},
        "verified_count": sum(1 for c in cliffs if c.get("verified")),
        "errors": errors,
        "cost_usd": 0.0,
    }




def solve_tipping_point(
    program: Any,
    facts: Any = None,
    target_field: str | None = None,
    *,
    lo: Any = None,
    hi: Any = None,
    bounds: Any = None,
    fields: Mapping[str, Any] | None = None,
    watch: Any = "both",
    samples: int | None = None,
    tol: Any = None,
    rel_tol: float = 1e-4,
    abs_tol: float | None = None,
    max_evaluations: int = 10_000,
    verify: bool = True,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    items: Sequence[Any] | None = None,
    item_expr: Any = None,
    derived_specs: Sequence[dict[str, Any]] | None = None,
    tables_reconciliation: dict[str, Any] | None = None,
    holes: Any = None,
    struck_spans: Sequence[Any] | None = None,
    docs: Any = None,
    temporal_rules: Sequence[Any] | None = None,
    drawn_field: str | None = None,
    item_id: str | None = None,
    basket_id: str | None = None,
    **_aliases: Any,
) -> dict[str, Any]:
    """Exact cliffs of outcome/verdict as ``target_field`` varies, at $0.

    Analytic roots are collected from every comparison in conditions,
    every cap crossing against fixed item amounts, every min/max branch
    crossing, every if_else guard and every denominator zero (affine
    pieces solved exactly; pct/money semantics come from the algebra
    evaluator itself). The search interval is segmented at those roots;
    each segment is probed at its midpoint plus a coarse fallback grid.
    Adjacent probes with different signatures inside a segment are
    bisected (bounded, width <= max(rel_tol*|x|, abs_tol) with abs_tol
    $0.01 for money); cliffs at analytic roots need no bisection. Every
    cliff is verified at tp-eps / tp / tp+eps with a scaled eps (money
    0.02..0.10, else >= 1e-4*max(1,|tp|)), shrinking eps when another
    root lies strictly inside (tp-eps, tp+eps) and flagging clusters.

    Probes use the SIM canonical path, so bare numeric probes keep the
    base fact's kind/currency/unit. A derived, struck, explicitly
    ungrounded, non-numeric or unknown target abstains with a
    NEEDS_REVIEW result (no fake numbers). Cliffs touching a
    NEEDS_REVIEW region are reported under ``error_boundaries`` with
    ``verified=False``. ``watch`` selects signature fields: ``"both"``
    (outcome+verdict+winning basket), ``"outcome"``, ``"verdict"`` or
    an explicit iterable of trace state fields.
    """
    (target, drawn_field, item_id, basket_id, lo_given, hi_given,
     watch_fields, samples, tol, rel_tol, abs_tol, max_evaluations,
     t_start) = _tip_resolve_call(
        target_field, drawn_field, item_id, basket_id, fields, facts,
        bounds, lo, hi, watch, samples, tol, rel_tol, abs_tol,
        max_evaluations, _aliases)
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    prep = _prepare_facts(facts, items=items, item_expr=item_expr,
                          tables_reconciliation=tables_reconciliation,
                          holes=holes, struck_spans=struck_spans)
    records: dict[str, Any] = prep["records"]
    eff_items = _prepare_items(prep["items"])
    derived_list = list(derived_specs) if derived_specs else None
    derived_names = {str(s.get("name")) for s in (derived_list or [])
                     if isinstance(s, Mapping) and s.get("name")}


    base_rec = records.get(target)
    base_t = _probe_field(target, records) if target in records else None
    inferred_t: dict[str, Any] | None = None
    if base_t is None and target not in records:
        inferred_t = _tip_infer_typed(prog, derived_list, prep["item_expr"], target)
    override_t = base_t if base_t is not None else (inferred_t or
                                                    {"kind": "number", "value": 0.0,
                                                     "currency": None, "unit": ""})
    kind = str(override_t.get("kind") or "number")

    item_keys: set[str] = set()
    matched_idx: list[int] = []
    if eff_items:
        for _idx_it, it in enumerate(eff_items):
            if not isinstance(it, Mapping):
                continue
            item_keys.update(str(k) for k in it.keys())
            if target not in it:
                continue
            if isinstance(it[target], Mapping) and (
                    {"field", "op", "table", "const"} & set(it[target])):
                continue
            if item_id is not None and _item_id_of(it, _idx_it) != str(item_id):
                continue
            if basket_id is not None:
                _ibid = it.get("basket_id")
                if _ibid is not None and str(_ibid) != str(basket_id):
                    continue
            matched_idx.append(_idx_it)
    matched_set = set(matched_idx)
    items_target = bool(matched_idx)
    matched_typed: dict[str, Any] | None = None
    if matched_idx and eff_items is not None:
        _raw0 = eff_items[matched_idx[0]].get(target)
        if isinstance(_raw0, Mapping) and "value" in _raw0:
            matched_typed = _typed_of_record(_wrap_record(_raw0))
        elif _raw0 is not None:
            matched_typed = _typed_of_scalar(_raw0)
        if matched_typed is not None and not _tip_is_num(matched_typed.get("value")):
            matched_typed = None

    sess = _TipSession(prog, prep, records, eff_items, target, base_rec,
                       derived_names, derived_list, valid_as_of, as_of,
                       filed_as_of, docs, temporal_rules, max_evaluations,
                       matched_set, items_target)
    _state_at = sess.state_at
    counter = sess.counter
    # Baseline (original facts, no probe) + abstention checks.
    try:
        baseline_payload = sess.eval_payload(records, eff_items)
        baseline_state = _tip_state(baseline_payload)
    except Exception as exc:
        baseline_payload = {}
        baseline_state = _tip_error_state(exc)
    v0: float | None = None
    if base_t is not None and base_t.get("kind") in _TIP_NUMERIC_KINDS \
            and _tip_is_num(base_t.get("value")):
        v0 = float(base_t["value"])
    if v0 is None and items_target and matched_typed is not None \
            and matched_typed.get("kind") in _TIP_NUMERIC_KINDS \
            and _tip_is_num(matched_typed.get("value")):
        v0 = float(matched_typed["value"])
        if base_t is None:
            override_t = dict(matched_typed)
            kind = str(matched_typed.get("kind") or kind)

    def _abstain(reason: str) -> dict[str, Any]:
        return _tip_abstain_result(reason, prog.program_id, target, kind,
                                  drawn_field, item_id, basket_id, items_target,
                                  baseline_state, v0, lo_given, hi_given, counter,
                                  t_start, watch_fields, max_evaluations)
    _reason = _tip_abstain_reason(target, derived_names, base_rec, base_t,
                                  items_target, item_id, basket_id)
    if _reason is not None:
        return _abstain(_reason)
    # Tolerance plumbing: width <= max(abs_tol, rel_tol*|x|), bisected tighter.
    if tol is not None:
        tol_f = _axis_endpoint(tol, "tol")
        if abs_tol is None:
            abs_tol = tol_f
        if tol_f < 1.0:
            rel_tol = min(rel_tol, tol_f) if tol_f > 0 else rel_tol
    if abs_tol is None:
        abs_tol = 0.01 if kind == "money" else (1e-6 if kind == "pct" else 1e-9)
    abs_tol = _finite_float(abs_tol, "abs_tol")

    def _tol_at(x: float) -> float:
        return max(abs_tol, rel_tol * abs(float(x)))

    def _stop_at(x: float) -> float:
        stop = max(_tol_at(x) * 0.01, abs(float(x)) * 1e-13, 1e-13)
        if kind == "money" and abs_tol > 0:
            # Money plateaus ($0.01 within-tolerance) make a purely
            # relative stop far too wide at large magnitudes.
            stop = min(stop, abs_tol)
        return stop

    errors: list[str] = []
    budget_hit = False

    (criticals, critical_values, sources_by_value, merged_candidates,
     lo_given, hi_given, _bh) = _tip_analytic_criticals(
        _state_at, _tol_at, prog, records, target, base_rec, override_t,
        v0, derived_list, prep["tables_reconciliation"], derived_names,
        baseline_payload, eff_items, matched_idx, items_target,
        lo_given, hi_given, errors, max_evaluations)
    budget_hit = budget_hit or _bh
    lo_f, hi_f = float(lo_given), float(hi_given)

    probe_xs, n_coarse, critical_key_set = _tip_build_probes(
        lo_f, hi_f, critical_values, v0, kind, merged_candidates, samples)
    def _eq(a_s: Mapping[str, Any], b_s: Mapping[str, Any]) -> bool:
        return _tip_state_eq(a_s, b_s, watch_fields, kind)

    states: dict[float, dict[str, Any]] = {}
    try:
        for x in probe_xs:
            st, _pl = _state_at(x)
            states[round(float(x), 6)] = st
    except _TipBudget:
        budget_hit = True
        errors.append(f"evaluation budget {max_evaluations} exhausted during segmented scan")

    def _state_of(x: float) -> dict[str, Any]:
        return states[round(float(x), 6)]

    # --- bisection inside one segment (no analytic root inside) ---
    raw_cliffs, _bh2 = _tip_collect_cliffs(
        _state_at, _state_of, _eq, _tol_at, _stop_at, probe_xs,
        critical_values, critical_key_set, sources_by_value, states,
        lo_f, hi_f, errors, max_evaluations)
    budget_hit = budget_hit or _bh2
    cliffs, budget_hit = _tip_verify_all(
        raw_cliffs, _state_at, _eq, _tol_at, _stop_at, verify,
        budget_hit, errors, max_evaluations, critical_values,
        sources_by_value, states, lo_f, hi_f, kind, watch_fields)
    cliffs.sort(key=lambda d: d["value"])
    nearest: dict[str, Any] | None = None
    if cliffs and v0 is not None:
        nearest = min(cliffs, key=lambda d: (abs(d["value"] - v0), d["value"]))
    for c in cliffs:
        c["nearest_to_baseline"] = c is nearest

    regimes: list[dict[str, Any]] = []
    run_start: float | None = None
    run_state: dict[str, Any] | None = None
    prev_x: float | None = None
    for x in probe_xs:
        kx = round(float(x), 6)
        if kx not in states:
            continue
        st = states[kx]
        if run_state is None or not _eq(st, run_state):
            if run_state is not None and run_start is not None and prev_x is not None:
                regimes.append({"start": float(run_start), "end": float(prev_x),
                                "outcome": run_state.get("outcome"),
                                "verdict": run_state.get("verdict"),
                                "winning_basket_id": run_state.get("winning_basket_id")})
            run_start, run_state = float(x), st
        prev_x = float(x)
    if run_state is not None and run_start is not None and prev_x is not None:
        regimes.append({"start": float(run_start), "end": float(prev_x),
                        "outcome": run_state.get("outcome"),
                        "verdict": run_state.get("verdict"),
                        "winning_basket_id": run_state.get("winning_basket_id")})

    return _tip_final_result(
        prog, target, kind, drawn_field, item_id, basket_id, items_target,
        baseline_state, v0, override_t, lo_f, hi_f, cliffs, criticals,
        critical_values, counter, t_start, max_evaluations, rel_tol,
        abs_tol, watch_fields, regimes, probe_xs, n_coarse, errors,
        budget_hit, nearest)
def solve_tipping_points(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Plural alias for :func:`solve_tipping_point` (all cliffs)."""
    return solve_tipping_point(*args, **kwargs)


def find_tipping_points(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias for :func:`solve_tipping_point`."""
    return solve_tipping_point(*args, **kwargs)

def solve_drawn_tipping_point(
    program: Any,
    facts: Any = None,
    *,
    drawn_field: str | None = "drawn",
    item_id: str | None = None,
    basket_id: str | None = None,
    limit_field: str | None = None,
    lo: Any = None,
    hi: Any = None,
    bounds: Any = None,
    items: Sequence[Any] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """Drawn-balance tipping point vs a facility limit, at $0.

    Cross-document form: ``facts`` carry the facility limit (the
    1-basket program's cap expression reads it, e.g. ``{"field":
    "limit"}``) while the current drawn balance comes from a
    periodic filing —
    either as a fact named by ``drawn_field`` or as a basket item
    amount/field selected by ``item_id``/``basket_id`` (then
    ``drawn_field`` names the item field; pass ``drawn_field=None``
    with an item selector to vary the item ``amount`` itself).
    Derived headroom guards (``cap - drawn >= 0`` as a condition or
    derived spec over the drawn fact) tip at the same crossing,
    because the whole program is re-evaluated per probe. The result
    is the :func:`solve_tipping_point` dict plus
    ``target_kind="drawn"``, ``drawn_tipping_point`` (nearest tip to
    the baseline drawn value, else None) and ``baseline_headroom``.
    """
    res = solve_tipping_point(
        program, facts, drawn_field, lo=lo, hi=hi, bounds=bounds,
        drawn_field=drawn_field, item_id=item_id, basket_id=basket_id,
        items=items, **kw)
    res["target_kind"] = "drawn"
    if limit_field is not None:
        res["limit_field"] = limit_field
    nearest = res.get("nearest_value")
    res["drawn_tipping_point"] = float(nearest) if _tip_is_num(nearest) else None
    res["headroom_tipping_point"] = res["drawn_tipping_point"]
    return res
