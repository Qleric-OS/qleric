"""simulate module (split from qleric/solve.py; see __init__)."""
from __future__ import annotations

import copy
import datetime as _dt
import itertools
import math
import time
from typing import Any, Mapping, Sequence
from ..algebra import AlgebraError
from ..program import ProgramCycleError, RuleProgram, compile_rule_program, evaluate_program
from .common import SOLVE_MAX_POINTS, SOLVE_VERSION, SolveError, _NUMERIC_KINDS, _apply_item_changes, _apply_perturbations, _canonical_amount, _canonical_record, _eval_signature, _fail, _first_trip, _jsonable, _perturb_code, _prepare_facts, _prepare_items, _probe_field, _record_is_struck, _round6, _summarize_trace, _typed_of_scalar


def simulate_program(
    program: Any,
    facts: Any = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    deltas: Mapping[str, Any] | None = None,
    item_overrides: Mapping[str, Any] | None = None,
    item_deltas: Mapping[str, Any] | None = None,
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
    compare_baseline: bool = False,
) -> dict[str, Any]:
    """$0 counterfactual evaluation of ``program`` with overrides/deltas.

    ``overrides`` replace fact values absolutely; ``deltas`` follow the
    module-docstring grammar (bare number = relative fraction on
    money/number, points on pct, days on date; typed amounts absolute
    via ``{"add": ...}``). Ill-typed perturbations fail closed WITHOUT
    evaluating: the result has verdict/status NEEDS_REVIEW, a
    ``perturbation_errors`` audit list, and ``trace=None``. Structural
    misuse (non-mapping overrides/deltas/facts) raises SolveError.
    ``item_overrides``/``item_deltas`` map item ids to replacement
    amounts / amount deltas (same grammar; bare numeric amounts
    inherit the base amount's kind/currency). All other inputs pass
    through to ``evaluate_program`` unchanged. Returns a JSON dict:
    verdict/outcome/winning ids, per-basket headrooms, min headroom
    (only when all evaluated baskets are commensurate), first trip,
    applied-change audit, and the full ``trace``.
    """
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    if overrides is not None and not isinstance(overrides, Mapping):
        raise _fail(f"overrides must be a mapping, got {type(overrides).__name__}")
    if deltas is not None and not isinstance(deltas, Mapping):
        raise _fail(f"deltas must be a mapping, got {type(deltas).__name__}")
    derived_names = {str(s.get("name")) for s in (derived_specs or [])
                     if isinstance(s, Mapping) and s.get("name")}
    prep = _prepare_facts(facts, items=items, item_expr=item_expr,
                          tables_reconciliation=tables_reconciliation,
                          holes=holes, struck_spans=struck_spans)
    orig_records = copy.deepcopy(prep["records"])
    records, audit = _apply_perturbations(orig_records, overrides, deltas,
                                          derived_names=derived_names)
    errors: list[dict[str, Any]] = list(audit["errors"])
    applied: dict[str, Any] = dict(audit["applied"])
    eff_items = _prepare_items(prep["items"])
    orig_items = copy.deepcopy(eff_items)
    items_applied: dict[str, Any] = {}
    if not errors and (item_overrides or item_deltas):
        if eff_items is None:
            errors.append({"field": "items", "code": "NO_ITEMS",
                           "reason": "item_overrides/item_deltas require items "
                                     "(argument or facts['items'])"})
        else:
            try:
                items_applied = _apply_item_changes(eff_items, item_overrides,
                                                    item_deltas, orig_records)
            except SolveError as e:
                errors.append({"field": "items",
                               "code": _perturb_code(str(e), is_delta=True),
                               "reason": str(e)})
                eff_items = orig_items
    if errors:
        first = errors[0]
        return {
            "solve_version": SOLVE_VERSION,
            "program_id": prog.program_id,
            "verdict": "NEEDS_REVIEW",
            "status": "NEEDS_REVIEW",
            "outcome": None,
            "winning_node_id": None,
            "winning_basket_id": None,
            "breached_any": False,
            "headrooms": {},
            "min_headroom": None,
            "min_headroom_groups": {},
            "first_trip": {"kind": "error", "id": str(first.get("field") or ""),
                           "code": first.get("code"), "reason": first.get("reason")},
            "perturbation_errors": errors,
            "applied": {
                "overrides": _jsonable(dict(overrides or {})),
                "deltas": _jsonable(dict(deltas or {})),
                "fields": {},
                "items": {},
            },
            "trace": None,
            "cost_usd": 0.0,
        }

    def _run(recs: dict[str, Any], its: Any) -> Any:
        return evaluate_program(
            prog, recs, items=its, item_expr=prep["item_expr"],
            derived_specs=derived_specs,
            tables_reconciliation=prep["tables_reconciliation"],
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            holes=prep["holes"], struck_spans=prep["struck_spans"], docs=docs,
            temporal_rules=temporal_rules)

    try:
        trace = _run(records, eff_items)
    except (ProgramCycleError, AlgebraError) as e:
        code = "PROGRAM_CYCLE" if isinstance(e, ProgramCycleError) else "ALGEBRA_ERROR"
        return {
            "solve_version": SOLVE_VERSION,
            "program_id": prog.program_id,
            "verdict": "NEEDS_REVIEW",
            "status": "NEEDS_REVIEW",
            "outcome": None,
            "winning_node_id": None,
            "winning_basket_id": None,
            "breached_any": False,
            "headrooms": {},
            "min_headroom": None,
            "min_headroom_groups": {},
            "first_trip": {"kind": "error", "id": code, "code": code, "reason": str(e)},
            "perturbation_errors": [],
            "errors": [{"code": code, "reason": str(e)}],
            "applied": {
                "overrides": _jsonable(dict(overrides or {})),
                "deltas": _jsonable(dict(deltas or {})),
                "fields": applied,
                "items": items_applied,
            },
            "trace": None,
            "cost_usd": 0.0,
        }
    payload = trace.payload
    summary = _summarize_trace(payload)
    result: dict[str, Any] = {
        "solve_version": SOLVE_VERSION,
        "program_id": prog.program_id,
        "verdict": payload.get("verdict"),
        "status": payload.get("verdict"),
        "perturbation_errors": [],
        "outcome": payload.get("outcome"),
        "winning_node_id": payload.get("winning_node_id"),
        "winning_basket_id": payload.get("winning_basket_id"),
        "breached_any": bool(payload.get("breached_any")),
        "headrooms": summary["headrooms"],
        "min_headroom": summary["min_headroom"],
        "min_headroom_groups": summary["min_headroom_groups"],
        "first_trip": _first_trip(payload),
        "applied": {
            "overrides": _jsonable(dict(overrides or {})),
            "deltas": _jsonable(dict(deltas or {})),
            "fields": applied,
            "items": items_applied,
        },
        "trace": trace.to_dict(),
        "cost_usd": 0.0,
    }
    if compare_baseline:
        base_trace = _run(orig_records, orig_items)
        bp = base_trace.payload
        bs = _summarize_trace(bp)
        result["baseline"] = {
            "verdict": bp.get("verdict"), "outcome": bp.get("outcome"),
            "winning_node_id": bp.get("winning_node_id"),
            "winning_basket_id": bp.get("winning_basket_id"),
            "min_headroom": bs["min_headroom"],
            "min_headroom_groups": bs["min_headroom_groups"],
            "headrooms": bs["headrooms"],
            "first_trip": _first_trip(bp),
        }
        result["delta_vs_baseline"] = {
            "verdict_changed": bp.get("verdict") != payload.get("verdict"),
            "outcome_changed": bp.get("outcome") != payload.get("outcome"),
            "winning_node_changed":
                bp.get("winning_node_id") != payload.get("winning_node_id"),
            "min_headroom_from": bs["min_headroom"],
            "min_headroom_to": summary["min_headroom"],
        }
    return result


# ---------------------------------------------------------------------------
# sensitivity_sweep
# ---------------------------------------------------------------------------

def _axis_endpoint(v: Any, label: str) -> float:
    t = _typed_of_scalar(v)
    if t["kind"] not in _NUMERIC_KINDS or not isinstance(t["value"], (int, float)):
        raise _fail(f"{label}: range endpoints must be numeric/money/pct values, got {v!r}")
    return float(t["value"])


def _parse_axis(key: str, spec: Any) -> tuple[list[Any], str]:
    label = f"grid[{key!r}]"
    if isinstance(spec, (list, tuple)):
        vals = list(spec)
        if not vals:
            raise _fail(f"{label}: empty value list")
        return vals, "override"
    if isinstance(spec, Mapping):
        keys = {str(k).lower() for k in spec}
        low = {str(k).lower(): v for k, v in spec.items()}
        if "values" in keys:
            vals = low["values"]
            if not isinstance(vals, (list, tuple)) or not vals:
                raise _fail(f"{label}: 'values' must be a non-empty list")
            return list(vals), "override"
        if "deltas" in keys:
            vals = low["deltas"]
            if not isinstance(vals, (list, tuple)) or not vals:
                raise _fail(f"{label}: 'deltas' must be a non-empty list")
            return list(vals), "delta"
        if {"min", "max"} <= keys or {"start", "stop"} <= keys:
            lo = _axis_endpoint(low.get("min", low.get("start")), label)
            hi = _axis_endpoint(low.get("max", low.get("stop")), label)
            if "step" in keys:
                step = _axis_endpoint(low["step"], label)
                if step <= 0:
                    raise _fail(f"{label}: step must be > 0, got {step!r}")
                if hi < lo:
                    raise _fail(f"{label}: max {hi!r} < min {lo!r}")
                n = int(math.floor((hi - lo) / step + 1e-9)) + 1
                if n > SOLVE_MAX_POINTS:
                    raise _fail(f"{label}: range yields {n} points > {SOLVE_MAX_POINTS}")
                return [_round6(lo + i * step) for i in range(n)], "override"
            n_raw = low.get("num", low.get("count", low.get("n")))
            if n_raw is None:
                raise _fail(f"{label}: range axis needs 'step' or 'num'")
            if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw < 1:
                raise _fail(f"{label}: num must be a positive int, got {n_raw!r}")
            if n_raw == 1:
                return [lo], "override"
            step = (hi - lo) / (n_raw - 1)
            return [_round6(lo + i * step) for i in range(n_raw)], "override"
        raise _fail(f"{label}: unknown grid spec keys {sorted(keys)}; use a list, "
                    "{values}, {deltas}, {min,max,step} or {min,max,num}")
    return [spec], "override"


def _canonical_base_records(records: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], frozenset[str]]:
    """Pre-canonicalize numeric base records once for a sweep.

    Returns (records, typed_map, canonical_names): probe each field
    ONCE; grounded, non-struck, non-derived numeric records become
    canonical float leaves (no per-point string re-parse in the
    evaluator), preserving ``depends_on`` for cycle screening.
    Everything else shared as-is.
    """
    out: dict[str, Any] = {}
    typed_map: dict[str, Any] = {}
    canonical: set[str] = set()
    for name, rec in records.items():
        t = _probe_field(str(name), records)
        if t is not None:
            typed_map[str(name)] = t
        if (t is None or t.get("kind") not in _NUMERIC_KINDS
                or not isinstance(t.get("value"), (int, float))
                or isinstance(t.get("value"), bool)
                or not isinstance(rec, Mapping) or rec.get("grounded") is not True
                or _record_is_struck(rec)
                or rec.get("decision") in ("NEEDS_REVIEW", "STRUCK", "EXCLUDED_STRUCK")
                or rec.get("derived") or isinstance(rec.get("derivation"), Mapping)
                or rec.get("scale") not in (None, 1, 1.0)):
            out[str(name)] = rec
            continue
        extra: dict[str, Any] = {}
        if rec.get("depends_on"):
            extra["depends_on"] = copy.deepcopy(rec["depends_on"])
        out[str(name)] = _canonical_record(t, float(t["value"]), source="fact", extra=extra)
        canonical.add(str(name))
    return out, typed_map, frozenset(canonical)


def _canonicalize_item_amounts(items: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Canonicalize constant item amounts once (no per-point re-parse)."""
    if not items:
        return items
    out: list[dict[str, Any]] = []
    for it in items:
        it2 = dict(it)
        key = "amount" if "amount" in it2 else ("value" if "value" in it2 else None)
        if key is not None:
            try:
                it2[key] = _canonical_amount(it2[key], it2[key], "item_amount")
            except SolveError:
                pass
        out.append(it2)
    return out


def sensitivity_sweep(
    program: Any,
    facts: Any = None,
    *,
    grid: Mapping[str, Any] | None = None,
    valid_as_of: str | None = None,
    filed_as_of: str | None = None,
    items: Sequence[Any] | None = None,
    item_expr: Any = None,
    derived_specs: Sequence[dict[str, Any]] | None = None,
    tables_reconciliation: dict[str, Any] | None = None,
    holes: Any = None,
    temporal_rules: Sequence[Any] | None = None,
    max_points: int = SOLVE_MAX_POINTS,
    include_traces: bool = False,
) -> dict[str, Any]:
    """Evaluate a cartesian grid of counterfactuals at $0.

    ``grid`` maps fact names (or ``"items.<item_id>"``) to a value list,
    ``{"values": [...]}``, ``{"deltas": [...]}``, or a numeric range
    ``{"min", "max", "step"}`` / ``{"min", "max", "num"}`` (absolute
    values in the base fact's parsed units). Per point: verdict,
    outcome, winning ids, headrooms, min headroom, first trip and
    trace hash (``None`` unless ``include_traces=True`` — lazy hash,
    no SHA ceremony inside stress sweeps). Aggregates: by-verdict
    counts, trip counts, overall min headroom per commensurate group
    (with the point that attained it), first tripping point, and the
    compliance frontier (adjacent transitions in iteration order).
    Ill-typed points (perturbation audit errors, ProgramCycleError,
    AlgebraError) are recorded with verdict NEEDS_REVIEW and an error
    audit instead of aborting the sweep; malformed-program errors
    still raise before the loop. ``max_points`` (default 10,000) is
    enforced before any evaluation. Fast path: base facts probed and
    canonicalized once, shallow per-point perturbations, compiled
    RuleProgram expr cache, and evaluate_program ``summary_only``
    (identical verdict/outcome/baskets, no inputs snapshot) unless
    ``include_traces``. The result reports measured ``wall_ms``
    (perf_counter around the point loop) and ``eval_count``.
    """
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    if not isinstance(grid, Mapping) or not grid:
        raise _fail("grid must be a non-empty mapping of field -> values/range/{deltas}")
    if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 1:
        raise _fail(f"max_points must be a positive int, got {max_points!r}")
    if max_points > SOLVE_MAX_POINTS:
        raise _fail(f"max_points {max_points} exceeds hard cap {SOLVE_MAX_POINTS}")
    axes: list[tuple[str, str, list[Any]]] = []  # (key, mode, values)
    total = 1
    for key, spec in grid.items():
        key = str(key)
        if key.startswith("items.") and not key[len("items."):]:
            raise _fail(f"grid key {key!r}: 'items.<item_id>' needs an item id")
        vals, mode = _parse_axis(key, spec)
        axes.append((key, mode, vals))
        total *= len(vals)
        if total > max_points:
            raise _fail(f"grid yields > {max_points} points (at {key!r}: {total}); "
                        "narrow the grid or raise max_points (hard cap 10000)")
    # Hoisted one-time prep: probe/canonicalize base facts ONCE; per
    # point we shallow-copy records, apply perturbations to mutated
    # keys only, and evaluate via the summary_only fast path.
    prep = _prepare_facts(facts, items=items, item_expr=item_expr,
                          tables_reconciliation=tables_reconciliation,
                          holes=holes, struck_spans=None)
    orig_records, base_typed, canonical_fields = _canonical_base_records(prep["records"])
    base_items = _canonicalize_item_amounts(_prepare_items(prep["items"]))
    derived_names = {str(s.get("name")) for s in (derived_specs or [])
                     if isinstance(s, Mapping) and s.get("name")}
    points: list[dict[str, Any]] = []
    by_verdict: dict[str, int] = {}
    trips_by_id: dict[str, int] = {}
    frontier: list[dict[str, Any]] = []
    overall_groups: dict[str, Any] = {}
    first_trip_point: dict[str, Any] | None = None
    prev_sig: tuple[Any, ...] | None = None
    prev_point: dict[str, Any] | None = None
    eval_count = 0

    def _nr_point(idx: int, params: dict[str, Any], reason: str, code: str,
                  pert: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "index": idx, "params": params, "error": reason,
            "verdict": "NEEDS_REVIEW", "outcome": None, "winning_node_id": None,
            "winning_basket_id": None, "breached_any": False,
            "headrooms": {}, "min_headroom": None, "min_headroom_groups": {},
            "perturbation_errors": pert,
            "first_trip": {"kind": "error", "id": code, "code": code, "reason": reason},
        }

    t0 = time.perf_counter()
    for idx, combo in enumerate(itertools.product(*(a[2] for a in axes))):
        overrides: dict[str, Any] = {}
        deltas: dict[str, Any] = {}
        item_overrides: dict[str, Any] = {}
        item_deltas: dict[str, Any] = {}
        params: dict[str, Any] = {}
        for (key, mode, _vals), v in zip(axes, combo):
            params[key] = _jsonable(v)
            if key.startswith("items."):
                (item_overrides if mode == "override" else item_deltas)[key[6:]] = v
            else:
                (overrides if mode == "override" else deltas)[key] = v

        records2, audit = _apply_perturbations(orig_records, overrides, deltas,
                                               derived_names=derived_names,
                                               base_typed=base_typed, shallow=True,
                                               derived_ok=canonical_fields)
        pert_errors: list[dict[str, Any]] = list(audit["errors"])
        its2 = list(base_items) if base_items is not None else None
        if not pert_errors and (item_overrides or item_deltas):
            if its2 is None:
                pert_errors.append({"field": "items", "code": "NO_ITEMS",
                                    "reason": "grid targets items but no items supplied"})
            else:
                try:
                    _apply_item_changes(its2, item_overrides, item_deltas, orig_records)
                except SolveError as e:
                    pert_errors.append({"field": "items",
                                        "code": _perturb_code(str(e), is_delta=True),
                                        "reason": str(e)})
        point: dict[str, Any]
        if pert_errors:
            point = _nr_point(idx, params, str(pert_errors[0].get("reason")),
                              "NEEDS_REVIEW", pert_errors)
        else:
            eval_count += 1
            try:
                trace = evaluate_program(
                    prog, records2, items=its2, item_expr=prep["item_expr"],
                    derived_specs=derived_specs,
                    tables_reconciliation=prep["tables_reconciliation"],
                    valid_as_of=valid_as_of, filed_as_of=filed_as_of,
                    holes=prep["holes"], struck_spans=prep["struck_spans"],
                    temporal_rules=temporal_rules,
                    summary_only=not include_traces)
            except ProgramCycleError as e:
                point = _nr_point(idx, params, str(e), "PROGRAM_CYCLE", [])
            except AlgebraError as e:
                point = _nr_point(idx, params, str(e), "ALGEBRA_ERROR", [])
            else:
                payload = trace.payload
                summary = _summarize_trace(payload)
                point = {
                    "index": idx, "params": params, "error": None,
                    "verdict": payload.get("verdict"), "outcome": payload.get("outcome"),
                    "winning_node_id": payload.get("winning_node_id"),
                    "winning_basket_id": payload.get("winning_basket_id"),
                    "breached_any": bool(payload.get("breached_any")),
                    "headrooms": summary["headrooms"],
                    "min_headroom": summary["min_headroom"],
                    "min_headroom_groups": summary["min_headroom_groups"],
                    "perturbation_errors": [],
                    "first_trip": _first_trip(payload),
                }
                if include_traces:
                    point["trace"] = trace.to_dict()
        points.append(point)
        by_verdict[str(point["verdict"])] = by_verdict.get(str(point["verdict"]), 0) + 1
        trip = point.get("first_trip")
        if trip is not None:
            tkey = f"{trip.get('kind')}:{trip.get('id')}"
            trips_by_id[tkey] = trips_by_id.get(tkey, 0) + 1
            if first_trip_point is None:
                first_trip_point = {"index": idx, "params": params, "first_trip": trip,
                                    "verdict": point["verdict"], "outcome": point["outcome"]}
        for gkey, g in (point.get("min_headroom_groups") or {}).items():
            cur = overall_groups.get(gkey)
            if cur is None or float(g["value"]) < float(cur["value"]):
                overall_groups[gkey] = {**g, "point_index": idx, "params": params}
        sig = (point["verdict"], point["outcome"], point["winning_node_id"],
               point["winning_basket_id"],
               (trip or {}).get("kind"), (trip or {}).get("id"))
        if prev_sig is not None and sig != prev_sig and prev_point is not None:
            frontier.append({
                "index": idx, "params": params,
                "from": {"index": prev_point["index"], "verdict": prev_point["verdict"],
                         "outcome": prev_point["outcome"],
                         "winning_node_id": prev_point["winning_node_id"],
                         "winning_basket_id": prev_point["winning_basket_id"]},
                "to": {"verdict": point["verdict"], "outcome": point["outcome"],
                       "winning_node_id": point["winning_node_id"],
                       "winning_basket_id": point["winning_basket_id"]},
                "first_trip": trip,
                "min_headroom": point["min_headroom"],
            })
        prev_sig, prev_point = sig, point
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "solve_version": SOLVE_VERSION,
        "program_id": prog.program_id,
        "cost_usd": 0.0,
        "wall_ms": wall_ms,
        "eval_count": eval_count,
        "ms_per_point": round(wall_ms / len(points), 4) if points else 0.0,
        "point_count": len(points),
        "axes": {key: _jsonable(list(vals)) for key, _m, vals in axes},
        "modes": {key: mode for key, mode, _v in axes},
        "valid_as_of": valid_as_of,
        "filed_as_of": filed_as_of,
        "points": points,
        "frontier": frontier,
        "first_trip_point": first_trip_point,
        "trips_by_id": trips_by_id,
        "by_verdict": by_verdict,
        "min_headroom_groups": overall_groups,
        "min_headroom": next(iter(overall_groups.values())) if len(overall_groups) == 1 else None,
    }


# ---------------------------------------------------------------------------
# find_temporal_cliffs
# ---------------------------------------------------------------------------

def _norm_iso_date(raw: Any, label: str) -> str:
    if isinstance(raw, _dt.datetime):
        raw = raw.date().isoformat()
    elif isinstance(raw, _dt.date):
        raw = raw.isoformat()
    if not isinstance(raw, str) or not raw.strip():
        raise _fail(f"{label}: expected an ISO date, got {raw!r}")
    from ..temporal import normalize_as_of

    try:
        return normalize_as_of(raw)
    except Exception:
        raise _fail(f"{label}: unparseable date {raw!r}") from None


def _shift_iso(iso: str, days: int) -> str | None:
    try:
        return (_dt.date.fromisoformat(iso) + _dt.timedelta(days=days)).isoformat()
    except (ValueError, OverflowError):
        return None


def _rule_dict(r: Any, idx: int) -> dict[str, Any] | None:
    if hasattr(r, "to_dict"):
        try:
            return dict(r.to_dict())
        except Exception:
            return None
    if isinstance(r, Mapping):
        return dict(r)
    return None


def _extract_boundaries(prog: RuleProgram, temporal_rules: Any,
                        date_range: Any, anchor: str | None) -> tuple[list[dict[str, Any]], list[str]]:
    boundaries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    eval_dates: set[str] = set()

    def _add(kind: str, iso: str, source: str, probes: list[str | None]) -> None:
        key = (iso, kind, source)
        if key not in seen:
            seen.add(key)
            boundaries.append({"date": iso, "kind": kind, "source": source})
        for p in probes:
            if p:
                eval_dates.add(p)

    def _bounds(source: str, valid_from: Any, valid_to: Any, filed: Any) -> None:
        # probe triplet {d-1, d, d+1} around EVERY endpoint
        if valid_from:
            iso = _norm_iso_date(valid_from, f"{source}.valid_from")
            _add("valid_from", iso, source,
                 [_shift_iso(iso, -1), iso, _shift_iso(iso, 1)])
        if valid_to:
            iso = _norm_iso_date(valid_to, f"{source}.valid_to")
            nxt = _shift_iso(iso, 1)
            _add("valid_to", iso, source,
                 [_shift_iso(iso, -1), iso, nxt])
            if nxt:
                _add("valid_to_plus_1", nxt, source, [nxt])
        if filed:
            iso = _norm_iso_date(filed, f"{source}.filed_as_of")
            _add("filed_as_of", iso, source,
                 [_shift_iso(iso, -1), iso, _shift_iso(iso, 1)])

    for w in prog.temporal_windows:
        _bounds(f"window:{w.window_id}", w.valid_from, w.valid_to, w.filed_as_of)
    for i, r in enumerate(temporal_rules or []):
        rd = _rule_dict(r, i)
        if rd is None:
            raise _fail(f"temporal_rules[{i}]: expected a mapping or TemporalRule, "
                        f"got {type(r).__name__}")
        src_id = rd.get("candidate_id") or rd.get("window_id") or rd.get("node_id") \
            or rd.get("section_id") or f"temporal_rule:{i}"
        _bounds(f"temporal_rule:{src_id}", rd.get("valid_from"), rd.get("valid_to"),
                rd.get("filed_at", rd.get("filed_as_of")))
    if anchor:
        _add("anchor", anchor, "valid_as_of", [anchor])
    dates = sorted(eval_dates)
    if date_range is not None:
        if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
            raise _fail(f"date_range must be a (start, end) pair, got {date_range!r}")
        start = _norm_iso_date(date_range[0], "date_range.start")
        end = _norm_iso_date(date_range[1], "date_range.end")
        if start > end:
            raise _fail(f"date_range start {start} is after end {end}")
        boundaries = [b for b in boundaries if start <= b["date"] <= end]
        have = {b["date"] for b in boundaries}
        for d, kind in ((start, "range_start"), (end, "range_end")):
            if d not in have:
                boundaries.append({"date": d, "kind": kind, "source": "date_range"})
        dates = sorted({d for d in dates if start <= d <= end} | {start, end})
    boundaries.sort(key=lambda b: (b["date"], b["kind"], b["source"]))
    return boundaries, dates


def _regime_point(date_iso: str, sim: Mapping[str, Any]) -> dict[str, Any]:
    payload = sim.get("trace") or {}
    baskets: dict[str, Any] = {}
    active_caps: dict[str, Any] = {}
    for b in payload.get("baskets") or []:
        if not isinstance(b, Mapping):
            continue
        bid = str(b.get("basket_id"))
        cap = b.get("cap") if isinstance(b.get("cap"), Mapping) else {}
        temporal = b.get("temporal") if isinstance(b.get("temporal"), Mapping) else {}
        baskets[bid] = {
            "cap_value": b.get("cap_value"), "total": b.get("total"),
            "headroom": b.get("headroom"), "status": b.get("status"),
            "breached": bool(b.get("breached")), "kind": cap.get("kind"),
            "currency": cap.get("currency"), "unit": cap.get("unit") or "",
            "active": bool(b.get("status") in ("ok", "breached")),
            "temporal": {"candidate_id": temporal.get("candidate_id"),
                         "valid_from": temporal.get("valid_from"),
                         "valid_to": temporal.get("valid_to"),
                         "filed_at": temporal.get("filed_at"),
                         "reason": temporal.get("reason")},
        }
        active_caps[bid] = b.get("cap_value") if b.get("status") in ("ok", "breached") else None
    temporal_seen: dict[tuple[str, str], dict[str, Any]] = {}
    for coll in ("branches", "conditions"):
        for e in payload.get(coll) or []:
            if not isinstance(e, Mapping):
                continue
            t = e.get("temporal")
            if not isinstance(t, Mapping) or not t.get("candidate_id"):
                continue
            node = str(e.get("node_id") or e.get("condition_id") or t.get("window_id") or "")
            key = (node, str(t.get("candidate_id")))
            temporal_seen[key] = {"node_id": node, "candidate_id": t.get("candidate_id"),
                                  "reason": t.get("reason"),
                                  "valid_from": t.get("valid_from"),
                                  "valid_to": t.get("valid_to"),
                                  "filed_at": t.get("filed_at")}
    return {
        "date": date_iso,
        "verdict": payload.get("verdict"), "outcome": payload.get("outcome"),
        "winning_node_id": payload.get("winning_node_id"),
        "winning_basket_id": payload.get("winning_basket_id"),
        "breached_any": bool(payload.get("breached_any")),
        "active_caps": active_caps, "baskets": baskets,
        "min_headroom": sim.get("min_headroom"),
        "min_headroom_groups": sim.get("min_headroom_groups"),
        "first_trip": sim.get("first_trip"),
        "temporal": [temporal_seen[k] for k in sorted(temporal_seen)],
    }


def _error_regime_point(date_iso: str, exc: BaseException) -> dict[str, Any]:
    """NEEDS_REVIEW regime point for a probe date whose evaluation raised."""
    code = "PROGRAM_CYCLE" if isinstance(exc, ProgramCycleError) else \
        "ALGEBRA_ERROR" if isinstance(exc, AlgebraError) else "NEEDS_REVIEW"
    return {
        "date": date_iso, "verdict": "NEEDS_REVIEW", "outcome": None,
        "winning_node_id": None, "winning_basket_id": None, "breached_any": False,
        "active_caps": {}, "baskets": {}, "min_headroom": None,
        "min_headroom_groups": {}, "temporal": [],
        "error": str(exc),
        "first_trip": {"kind": "error", "id": code, "code": code, "reason": str(exc)},
    }


def _regime_light(p: Mapping[str, Any]) -> dict[str, Any]:
    mh = p.get("min_headroom")
    return {"verdict": p.get("verdict"), "outcome": p.get("outcome"),
            "winning_node_id": p.get("winning_node_id"),
            "winning_basket_id": p.get("winning_basket_id"),
            "active_caps": p.get("active_caps"),
            "min_headroom_value": mh.get("value") if isinstance(mh, Mapping) else None}


def find_temporal_cliffs(
    program: Any,
    facts: Any = None,
    date_range: Any = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    deltas: Mapping[str, Any] | None = None,
    item_overrides: Mapping[str, Any] | None = None,
    item_deltas: Mapping[str, Any] | None = None,
    valid_as_of: str | None = None,
    filed_as_of: str | None = None,
    track_filed_as_of: bool = True,
    items: Sequence[Any] | None = None,
    item_expr: Any = None,
    derived_specs: Sequence[dict[str, Any]] | None = None,
    tables_reconciliation: dict[str, Any] | None = None,
    holes: Any = None,
    temporal_rules: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Find every date where a program's outcome jumps, at $0.

    Extracts ``valid_from``, ``valid_to``, ``valid_to`` + 1 day and
    ``filed_as_of``/``filed_at`` boundaries from ``temporal_windows``
    and ``temporal_rules`` (optionally clipped to ``date_range``,
    whose endpoints are always probed), evaluates each boundary
    regime (probe dates are the {d-1, d, d+1} triplet around every
    endpoint), and reports cliffs: dates where the full regime
    signature changes vs the previous probe date (verdict, outcome,
    winning node/basket, active cap, basket status/headroom, or
    temporal winner candidate/reason — meta-only snap-backs count).
    A probe date whose evaluation raises (cycle/algebra) becomes a
    NEEDS_REVIEW point; later dates still evaluate.
    By default ``filed_as_of`` tracks the probe date (as-known-on-date,
    so filed boundaries are real cliffs); pass ``filed_as_of`` to
    freeze knowledge, or ``track_filed_as_of=False`` for unbounded
    filing knowledge. ``valid_as_of``, if given, adds an anchor probe.
    """
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    anchor = _norm_iso_date(valid_as_of, "valid_as_of") if valid_as_of else None
    frozen_filed = _norm_iso_date(filed_as_of, "filed_as_of") if filed_as_of else None
    boundaries, dates = _extract_boundaries(prog, temporal_rules, date_range, anchor)
    if not dates:
        raise _fail("no temporal boundaries found in temporal_windows/temporal_rules "
                    "(and no date_range/anchor probes); nothing to evaluate")
    points: list[dict[str, Any]] = []
    eval_count = 0
    t0 = time.perf_counter()
    for d in dates:
        eff_filed = frozen_filed if frozen_filed else (d if track_filed_as_of else None)
        try:
            sim = simulate_program(
                prog, facts, overrides=overrides, deltas=deltas,
                item_overrides=item_overrides, item_deltas=item_deltas,
                valid_as_of=d, filed_as_of=eff_filed, items=items, item_expr=item_expr,
                derived_specs=derived_specs, tables_reconciliation=tables_reconciliation,
                holes=holes, temporal_rules=temporal_rules)
        except (ProgramCycleError, AlgebraError) as e:
            points.append(_error_regime_point(d, e))
            continue
        eval_count += 1
        if sim.get("trace") is None:
            # refused perturbations / cycle: NEEDS_REVIEW audit point
            trip = sim.get("first_trip") or {}
            pt = _error_regime_point(d, SolveError(
                str(trip.get("reason") or "evaluation refused")))
            if trip.get("code"):
                pt["first_trip"] = {"kind": "error", "id": str(trip.get("code")),
                                    "code": trip.get("code"),
                                    "reason": trip.get("reason")}
            pt["perturbation_errors"] = sim.get("perturbation_errors")
            points.append(pt)
        else:
            points.append(_regime_point(d, sim))
    cliffs: list[dict[str, Any]] = []
    for prev, cur in zip(points, points[1:]):
        if _eval_signature(prev) == _eval_signature(cur) \
                and prev.get("temporal") == cur.get("temporal"):
            continue
        changes: list[dict[str, Any]] = []
        for field in ("verdict", "outcome", "winning_node_id", "winning_basket_id",
                      "breached_any"):
            if prev.get(field) != cur.get(field):
                changes.append({"field": field, "from": prev.get(field),
                                "to": cur.get(field)})
        for bid in sorted(set(prev["baskets"]) | set(cur["baskets"])):
            pb = prev["baskets"].get(bid) or {}
            cb = cur["baskets"].get(bid) or {}
            for sub in ("cap_value", "headroom", "status"):
                if pb.get(sub) != cb.get(sub):
                    changes.append({"field": f"basket:{bid}.{sub}",
                                    "from": pb.get(sub), "to": cb.get(sub)})
            pt_, ct_ = pb.get("temporal") or {}, cb.get("temporal") or {}
            for sub in ("candidate_id", "reason"):
                if pt_.get(sub) != ct_.get(sub):
                    changes.append({"field": f"basket:{bid}.temporal.{sub}",
                                    "from": pt_.get(sub), "to": ct_.get(sub)})
        if prev.get("temporal") != cur.get("temporal"):
            changes.append({"field": "temporal", "from": prev.get("temporal"),
                            "to": cur.get("temporal")})
        if changes or _eval_signature(prev) != _eval_signature(cur):
            cliffs.append({
                "date": cur["date"], "previous_date": prev["date"],
                "changes": changes,
                "from": _regime_light(prev), "to": _regime_light(cur),
                "first_trip": cur.get("first_trip"),
            })
    return {
        "solve_version": SOLVE_VERSION,
        "program_id": prog.program_id,
        "cost_usd": 0.0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "eval_count": eval_count,
        "date_range": (list(date_range) if date_range is not None else None),
        "boundaries": boundaries,
        "points": points,
        "cliffs": cliffs,
        "point_count": len(points),
        "cliff_count": len(cliffs),
        "filed_mode": ("frozen" if frozen_filed else
                       "tracked" if track_filed_as_of else "unbounded"),
        "filed_as_of": frozen_filed,
    }
