"""Counterfactual simulation, sensitivity sweeps & temporal cliffs.

Leg 42.1. Pure-Python, deterministic, $0 wrappers over
:func:`qleric.certify.logic.evaluate_program`:

* :func:`simulate_program` -- evaluate a RuleProgram against facts with
  absolute ``overrides`` and ``deltas`` applied first. Bare numeric
  overrides inherit the base fact's kind, currency and unit
  (canonical leaf records), so ``{"ebitda": 80_000_000}`` on a
  ``$100,000,000`` fact stays USD money. Bare numbers are absolute in
  the base fact's parsed units (``80`` on a ``$100M`` fact is $80, not
  $80M -- pass ``"$80M"`` or ``80_000_000``). Rewritten leaves are
  grounded caller assertions (``source="counterfactual"``) with stale
  provenance (verbatim/doc/page) dropped.
* :func:`sensitivity_sweep` -- cartesian ``grid`` over fact fields
  (``"field"``) or basket item amounts (``"items.<item_id>"``), each
  axis absolute values or ``{"deltas": [...]}``. Returns per-point
  verdict/outcome/headrooms/first-trip plus the compliance frontier
  (adjacent-point verdict/outcome/winning transitions in iteration
  order; exact tipping points for 1-D sweeps), overall min headroom
  per commensurate (kind/currency/unit) group, and trip counts.
  Default cap 10,000 points; exceeding it raises before evaluating.
* :func:`find_temporal_cliffs` -- extracts every exact boundary
  (``valid_from``, ``valid_to``, ``valid_to`` + 1 day, ``filed_as_of`` /
  ``filed_at``) from the program's ``temporal_windows`` and caller
  ``temporal_rules``, evaluates each boundary regime (``valid_as_of``
  = probe date; ``filed_as_of`` tracks the probe date unless frozen
  explicitly), and reports every date where outcome, verdict, active
  cap or headroom jumps between consecutive probe dates.

Delta forms (per field; units matter):
  bare number -- money/number/dur base: RELATIVE fraction
  ``new = base * (1 + v)`` (``-0.15`` = -15%); pct base: percentage
  points (``new = base + v``); date base: whole days.
  pct string ``"-15%"`` -- money/number/dur: relative -15%; pct base:
  -15 percentage points.
  ``{"pct"|"percent": x}`` -- x in PERCENT units (``-15`` or ``"-15%"``):
  relative -15% on any numeric base.
  ``{"add"|"amount"|"delta": amt}`` -- ABSOLUTE addition of a typed
  commensurate amount (pct-string amt keeps the pct semantics above).
  ``{"points"|"pts": x}`` -- pct base only, percentage points.
  ``{"days": n}`` -- date base (whole days) or dur base.
  ``{"scale"|"mult"|"factor": f}`` -- multiply by f.
  ``{"amount_expr"|"expr": {...}}`` -- evaluated against base facts;
  pct result = relative_pct/points as above, commensurate numeric
  result = absolute addition. Typed record deltas are absolute too.
A field may appear in ``overrides`` or ``deltas``, never both.
Fail-closed shape: ill-typed perturbations (unknown/derived/struck
field, overlap, kind/currency/unit mismatch, bare number on an
UNKNOWN-currency base, delta on a bool/str/table base, non-finite)
are collected atomically by ``_apply_perturbations``; ``simulate_program``
then returns a NEEDS_REVIEW result with ``perturbation_errors`` and
does not evaluate. Structural misuse (non-mapping inputs, malformed
program) raises instead.
"""
from __future__ import annotations

import copy
import datetime as _dt
import itertools
import json
import math
import time
from typing import Any, Mapping, Sequence

from .algebra import (
    AlgebraError,
    _typed_value,
    collect_leaf_refs as _tip_collect_leaf_refs,
    compile_expr as _tip_compile_expr,
    evaluate,
    evaluate_derived_fields as _tip_evaluate_derived,
)
from .certify.logic import (
    ProgramCycleError,
    RuleProgram,
    compile_rule_program,
    evaluate_program,
)

SOLVE_VERSION = "1.0"
SOLVE_UNDERSPECIFIED = "SOLVE_UNDERSPECIFIED"
SOLVE_MAX_POINTS = 10_000

__all__ = [
    "SOLVE_VERSION",
    "SOLVE_UNDERSPECIFIED",
    "SOLVE_MAX_POINTS",
    "SolveError",
    "simulate_program",
    "sensitivity_sweep",
    "find_temporal_cliffs",
    "solve_max_capacity",
    "find_stacking_paths",
]

_NUMERIC_KINDS = frozenset({"money", "number", "pct", "dur"})
_TYPED_KINDS = _NUMERIC_KINDS | {"date", "bool", "str"}


class SolveError(ValueError):
    """Raised when a counterfactual/sweep/cliff request is ill-typed (fail-closed)."""

    def __init__(self, message: str, *, code: str = SOLVE_UNDERSPECIFIED) -> None:
        super().__init__(message)
        self.code = code


def _fail(message: str) -> SolveError:
    return SolveError(message)


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat() if isinstance(v, _dt.date) else v.date().isoformat()
    try:
        return json.loads(json.dumps(v, default=str))
    except (TypeError, ValueError):
        return str(v)


def _finite_float(v: Any, label: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _fail(f"{label}: expected a finite number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise _fail(f"{label}: non-finite number {v!r}")
    return f


def _round6(f: float) -> float:
    return round(float(f), 6)


# ---------------------------------------------------------------------------
# Typed values (kind / currency / unit), via the algebra parser itself
# ---------------------------------------------------------------------------

def _tv_display_value(tv: Mapping[str, Any]) -> Any:
    kind = tv.get("kind")
    if kind in _NUMERIC_KINDS:
        v = tv.get("num")
        return _finite_float(v, "literal") if v is not None else None
    if kind == "date":
        d = tv.get("date")
        return d.isoformat() if isinstance(d, _dt.date) else d
    if kind == "bool":
        return bool(tv.get("bool"))
    if kind == "str":
        return tv.get("str")
    return None


def _typed_of_scalar(raw: Any, verbatim: Any = None) -> dict[str, Any]:
    """Typed view of a bare scalar via qleric.algebra._typed_value."""
    if isinstance(raw, (list, tuple)):
        return {"kind": "table", "value": _jsonable(list(raw)), "currency": None, "unit": ""}
    if raw is None:
        return {"kind": "null", "value": None, "currency": None, "unit": ""}
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        _finite_float(raw, "literal")
    if isinstance(raw, _dt.datetime):
        raw = raw.date()
    tv = _typed_value(raw, None, verbatim)
    return {"kind": tv.get("kind") or "str", "value": _tv_display_value(tv),
            "currency": tv.get("currency"), "unit": tv.get("unit") or ""}


def _typed_of_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Typed view of a grounded field record (derived records are exact)."""
    val = rec.get("value")
    deriv = rec.get("derivation") if isinstance(rec.get("derivation"), Mapping) else {}
    kind = deriv.get("kind") if rec.get("derived") else None
    if kind not in _TYPED_KINDS:
        kind = rec.get("kind") if rec.get("kind") in _TYPED_KINDS else None
    if kind == "date" and isinstance(val, (str, _dt.date, _dt.datetime)):
        t = _typed_of_scalar(val)
        return {"kind": "date", "value": t["value"], "currency": None, "unit": "date"}
    if kind == "bool" and isinstance(val, bool):
        return {"kind": "bool", "value": bool(val), "currency": None, "unit": "bool"}
    if kind in _NUMERIC_KINDS and isinstance(val, (int, float)) and not isinstance(val, bool):
        cur = deriv.get("currency") or rec.get("currency")
        unit = deriv.get("unit") or rec.get("unit") or ""
        if kind == "money":
            cur = cur or "UNKNOWN"
            unit = cur
        elif kind == "pct":
            unit = "%"
        elif kind == "dur":
            unit = "days"
        return {"kind": kind, "value": _finite_float(val, "record value"),
                "currency": cur if kind == "money" else None, "unit": unit}
    t = _typed_of_scalar(val, rec.get("verbatim"))
    if t["kind"] == "number" and isinstance(val, (int, float)):
        if rec.get("currency"):
            t = {"kind": "money", "value": t["value"],
                 "currency": str(rec["currency"]).strip().upper(),
                 "unit": str(rec["currency"]).strip().upper()}
        elif rec.get("unit"):
            t = {**t, "unit": str(rec["unit"]).strip().lower()}
    return t


def _wrap_record(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping) and "value" in value:
        rec = copy.deepcopy(dict(value))
        if "grounded" not in rec:
            rec["grounded"] = rec.get("value") is not None
        rec.setdefault("source", "fact")
        return rec
    return {"value": copy.deepcopy(value), "grounded": True, "source": "fact"}


def _probe_field(name: str, records: Mapping[str, Any]) -> dict[str, Any] | None:
    """Base fact's typed view: algebra field probe, record fallback."""
    rec = records.get(name)
    if not isinstance(rec, Mapping):
        return None
    if isinstance(rec.get("value"), list):
        return {"kind": "table", "value": _jsonable(rec.get("value")),
                "currency": None, "unit": ""}
    try:
        res = evaluate({"field": name}, dict(records))  # type: ignore[arg-type]
        return {"kind": res.get("kind") or "str", "value": res.get("value"),
                "currency": res.get("currency"), "unit": res.get("unit") or ""}
    except AlgebraError:
        return _typed_of_record(rec)


def _norm_unit(u: Any) -> str:
    s = str(u or "").strip().lower().rstrip(".")
    s = " ".join(s.split())
    if len(s) > 3 and s.endswith("s") and not s.endswith("ss"):
        s = s[:-1]
    return s


def _check_commensurate(base: Mapping[str, Any], cand: Mapping[str, Any],
                        label: str) -> str:
    """'exact' | 'inherit' for numeric cand vs numeric base; else SolveError."""
    bk, ck = base.get("kind"), cand.get("kind")
    if ck == "number" and not cand.get("currency") and not (cand.get("unit") or ""):
        return "inherit"  # plain number carries no type assertion
    if ck != bk:
        raise _fail(f"{label}: kind mismatch base={bk!r} candidate={ck!r}; "
                    "pass a value in the base kind (e.g. '$80M', '10%', '42 units')")
    if bk == "money":
        bc, cc = base.get("currency"), cand.get("currency")
        if cc and cc != "UNKNOWN" and bc and bc != "UNKNOWN" and cc != bc:
            raise _fail(f"{label}: currency mismatch base={bc!r} candidate={cc!r}")
        return "inherit" if not cc or cc == "UNKNOWN" else "exact"
    if bk == "number":
        bu, cu = _norm_unit(base.get("unit")), _norm_unit(cand.get("unit"))
        if cu and bu and cu != bu:
            raise _fail(f"{label}: unit mismatch base={bu!r} candidate={cu!r}")
        return "inherit" if not cu else "exact"
    return "exact"


_PROVENANCE_KEYS = frozenset({
    "verbatim", "doc_id", "page_number", "page", "unit_id", "section_id",
})


def _strip_provenance(rec: dict[str, Any]) -> dict[str, Any]:
    """Drop stale grounding provenance from a rewritten leaf (in place)."""
    for k in _PROVENANCE_KEYS:
        rec.pop(k, None)
    return rec


def _canonical_record(typed: Mapping[str, Any], numeric: float, *,
                      source: str = "counterfactual",
                      extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Grounded record carrying an exact kind/currency/unit (derived tag)."""
    kind = str(typed.get("kind"))
    deriv: dict[str, Any] = {"kind": kind, "op": "const", "args": [],
                             "expr": {"const": _jsonable(numeric)},
                             "unit": typed.get("unit") or "", "value": _round6(numeric)}
    rec: dict[str, Any] = {"value": _round6(numeric), "grounded": True,
                           "derived": True, "derivation": deriv, "source": source}
    if kind == "money":
        cur = typed.get("currency") or "UNKNOWN"
        rec["currency"] = cur
        rec["unit"] = cur
        deriv["currency"] = cur
    elif kind == "number":
        rec["unit"] = typed.get("unit") or ""
    elif kind == "pct":
        rec["unit"] = "%"
    elif kind == "dur":
        rec["unit"] = "days"
    if extra:
        for k, v in extra.items():
            if k not in ("value", "derived", "derivation", "grounded") \
                    and k not in _PROVENANCE_KEYS:
                rec[k] = copy.deepcopy(v)
    return rec


def _canonical_leaf(typed: Mapping[str, Any], value: float, *,
                    source: str = "counterfactual",
                    extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Canonical grounded leaf record for a numeric counterfactual value.

    Carries the base fact's kind/currency/unit exactly (derived tag
    read by qleric.algebra), grounded=True, no stale provenance.
    Shared helper for TIP/STACK — do not redefine in those slices.
    """
    if typed.get("kind") not in _NUMERIC_KINDS:
        raise _fail(f"canonical leaf needs a numeric typed base, got {typed.get('kind')!r}")
    return _canonical_record(typed, _finite_float(value, "canonical leaf value"),
                             source=source, extra=extra)


def _applied_info(rec: Mapping[str, Any], typed: Mapping[str, Any] | None = None) -> dict[str, Any]:
    t = typed or _typed_of_record(rec)
    return {"value": _jsonable(rec.get("value")), "kind": t.get("kind"),
            "currency": t.get("currency"), "unit": t.get("unit") or ""}


# ---------------------------------------------------------------------------
# Overrides / deltas
# ---------------------------------------------------------------------------

def _apply_override(field: str, raw: Any, base_rec: Any,
                    base_t: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    label = f"override {field!r}"
    if isinstance(raw, Mapping) and "value" in raw:
        rec = copy.deepcopy(dict(raw))
        cand_t = _typed_of_record(rec)
        if base_t is not None and base_t["kind"] in _NUMERIC_KINDS:
            mode = _check_commensurate(base_t, cand_t, label)
            if mode == "inherit" and cand_t["kind"] == "number":
                if base_t["kind"] == "money" and base_t.get("currency") in (None, "UNKNOWN"):
                    raise _fail(f"{label}: bare number on UNKNOWN-currency base; "
                                "pass an explicit currency value")
                rec = _canonical_record(base_t, float(cand_t["value"]),
                                        extra={k: v for k, v in rec.items()
                                               if k not in ("value", "derived", "derivation")})
                return rec, _applied_info(rec, base_t)
            if mode == "inherit" and base_t["kind"] == "money" and cand_t["kind"] == "money":
                rec = _canonical_record(base_t, float(cand_t["value"]),
                                        extra={k: v for k, v in rec.items()
                                               if k not in ("value", "derived", "derivation")})
                return rec, _applied_info(rec, base_t)
        elif base_t is not None and cand_t["kind"] != base_t["kind"] \
                and base_t["kind"] not in ("table",):
            raise _fail(f"{label}: kind mismatch base={base_t['kind']!r} "
                        f"candidate={cand_t['kind']!r}")
        _strip_provenance(rec)
        rec["grounded"] = True
        rec["source"] = "counterfactual"
        return rec, _applied_info(rec, cand_t if base_t is None else base_t)
    if isinstance(raw, Mapping):
        raise _fail(f"{label}: mapping overrides must be records with a 'value' key "
                    "(or a bare scalar); got keys {sorted(raw)}")
    cand_t = _typed_of_scalar(raw)
    if base_t is None or base_t["kind"] == "table":
        rec = {"value": copy.deepcopy(raw), "grounded": True, "source": "counterfactual"}
        return rec, _applied_info(rec, cand_t)
    bk = base_t["kind"]
    if bk in _NUMERIC_KINDS:
        if bk == "money" and cand_t["kind"] == "number" \
                and base_t.get("currency") in (None, "UNKNOWN"):
            raise _fail(f"{label}: bare number on UNKNOWN-currency base; "
                        "pass an explicit currency value")
        _check_commensurate(base_t, cand_t, label)
        rec = _canonical_record(base_t, float(cand_t["value"]))
        return rec, _applied_info(rec, base_t)
    if bk == "bool":
        if cand_t["kind"] != "bool":
            raise _fail(f"{label}: base is bool, candidate kind={cand_t['kind']!r}")
        rec = {"value": bool(cand_t["value"]), "grounded": True, "source": "counterfactual"}
        return rec, _applied_info(rec, base_t)
    if bk == "date":
        if cand_t["kind"] != "date":
            raise _fail(f"{label}: base is date, candidate kind={cand_t['kind']!r}")
        rec = {"value": cand_t["value"], "grounded": True, "source": "counterfactual"}
        return rec, _applied_info(rec, base_t)
    if bk == "str":
        if cand_t["kind"] == "str":
            rec = {"value": str(raw), "grounded": True, "source": "counterfactual"}
            return rec, _applied_info(rec, base_t)
        raise _fail(f"{label}: base is text, candidate kind={cand_t['kind']!r}")
    rec = {"value": copy.deepcopy(raw), "grounded": True, "source": "counterfactual"}
    return rec, _applied_info(rec, cand_t)


def _pct_number(x: Any, label: str) -> float:
    if isinstance(x, bool):
        raise _fail(f"{label}: bad percent {x!r}")
    if isinstance(x, (int, float)):
        return _finite_float(x, label)
    if isinstance(x, str):
        t = _typed_of_scalar(x)
        if t["kind"] in ("pct", "number") and isinstance(t["value"], (int, float)):
            return float(t["value"])
    raise _fail(f"{label}: bad percent {x!r}")


def _delta_from_typed(base_t: Mapping[str, Any], cand_t: Mapping[str, Any],
                      label: str) -> tuple[str, float]:
    """(mode, amount) for a typed delta candidate against a numeric/date base."""
    bk, ck = base_t.get("kind"), cand_t.get("kind")
    if bk == "date":
        raise _fail(f"{label}: date deltas need a number of days, got kind={ck!r}")
    if bk == "pct":
        if ck == "pct":
            return "points", float(cand_t["value"])
        if ck == "number" and not cand_t.get("unit"):
            return "points", float(cand_t["value"])
        raise _fail(f"{label}: pct base needs a pct/points delta, got kind={ck!r}")
    if bk in _NUMERIC_KINDS:
        if ck == "pct":
            return "relative_pct", float(cand_t["value"])
        _check_commensurate(base_t, cand_t, label)
        return "absolute", float(cand_t["value"])
    raise _fail(f"{label}: deltas need a numeric base, got kind={bk!r}")


def _parse_delta(spec: Any, base_t: Mapping[str, Any], label: str,
                 expr_fields: Mapping[str, Any] | None = None) -> tuple[str, float]:
    bk = base_t.get("kind")
    if isinstance(spec, bool):
        raise _fail(f"{label}: bool delta is meaningless")
    if isinstance(spec, Mapping):
        keys = {str(k).lower() for k in spec}
        low = {str(k).lower(): v for k, v in spec.items()}
        if keys & {"pct", "percent", "relative_pct", "relative_percent"}:
            if len(keys) != 1:
                raise _fail(f"{label}: ambiguous delta keys {sorted(keys)}")
            if bk not in _NUMERIC_KINDS:
                raise _fail(f"{label}: relative-pct delta needs a numeric base, got {bk!r}")
            k = next(iter(keys))
            return "relative_pct", _pct_number(low[k], label)
        if keys & {"points", "pts", "pp"}:
            if bk != "pct":
                raise _fail(f"{label}: points delta needs a pct base, got {bk!r}")
            k = next(iter(keys))
            return "points", _pct_number(low[k], label)
        if keys == {"days"}:
            if bk not in ("date", "dur"):
                raise _fail(f"{label}: days delta needs a date/duration base, got {bk!r}")
            return "days", _finite_float(low["days"], label)
        if keys & {"scale", "mult", "multiplier", "factor"}:
            if bk not in _NUMERIC_KINDS:
                raise _fail(f"{label}: scale delta needs a numeric base, got {bk!r}")
            k = next(iter(keys)) if len(keys) == 1 else None
            if k is None:
                raise _fail(f"{label}: ambiguous delta keys {sorted(keys)}")
            return "scale", _finite_float(low[k], label)
        if keys & {"amount_expr", "expr"}:
            if expr_fields is None:
                raise _fail(f"{label}: expr delta needs base facts to evaluate against")
            k = next(iter(keys & {"amount_expr", "expr"}))
            try:
                res = evaluate(low[k], dict(expr_fields))  # type: ignore[arg-type]
            except AlgebraError as e:
                raise _fail(f"{label}: delta expr failed: {e}") from e
            cand_t = {"kind": res.get("kind"), "value": res.get("value"),
                      "currency": res.get("currency"), "unit": res.get("unit") or ""}
            return _delta_from_typed(base_t, cand_t, label)
        if keys & {"relative", "fraction"} and len(keys) == 1:
            if bk not in _NUMERIC_KINDS:
                raise _fail(f"{label}: relative delta needs a numeric base, got {bk!r}")
            k = next(iter(keys))
            return "relative_fraction", _finite_float(low[k], label)
        if keys & {"add", "amount", "delta", "value"} and len(keys) == 1:
            k = next(iter(keys))
            inner = low[k]
            if isinstance(inner, Mapping) and "value" in inner:
                return _delta_from_typed(base_t, _typed_of_record(inner), label)
            if isinstance(inner, Mapping):
                return _parse_delta(inner, base_t, label, expr_fields)
            if isinstance(inner, bool):
                raise _fail(f"{label}: bool delta is meaningless")
            if isinstance(inner, (int, float)):
                # explicit add-form: ABSOLUTE in base parsed units
                v = _finite_float(inner, label)
                if bk == "date":
                    return "days", v
                if bk == "pct":
                    return "points", v
                if bk in _NUMERIC_KINDS:
                    return "absolute", v
                raise _fail(f"{label}: deltas need a numeric/date base, got {bk!r}")
            if isinstance(inner, str):
                return _delta_from_typed(base_t, _typed_of_scalar(inner), label)
            return _parse_delta(inner, base_t, label, expr_fields)
        raise _fail(f"{label}: unknown delta keys {sorted(keys)}; use a number, "
                    "pct string, or {add|pct|points|days|scale|amount_expr}")
    if isinstance(spec, (int, float)):
        v = _finite_float(spec, label)
        if bk == "date":
            return "days", v
        if bk == "pct":
            return "points", v
        if bk in _NUMERIC_KINDS:
            # bare scalar number = RELATIVE fraction (spec example:
            # deltas={"ebitda": -0.15} is -15%, NOT -$0.15)
            return "relative_fraction", v
        raise _fail(f"{label}: deltas need a numeric/date base, got {bk!r}")
    if isinstance(spec, str):
        cand_t = _typed_of_scalar(spec)
        if bk == "date":
            raise _fail(f"{label}: date deltas use a day count, got {spec!r}")
        return _delta_from_typed(base_t, cand_t, label)
    raise _fail(f"{label}: unsupported delta {spec!r}")


def _apply_delta(field: str, spec: Any, base_t: Mapping[str, Any],
                 expr_fields: Mapping[str, Any] | None = None,
                 *, source: str = "counterfactual") -> tuple[dict[str, Any], dict[str, Any]]:
    label = f"delta {field!r}"
    mode, amt = _parse_delta(spec, base_t, label, expr_fields)
    if mode == "days" and base_t.get("kind") == "date":
        if not float(amt).is_integer():
            raise _fail(f"{label}: date delta must be whole days, got {amt!r}")
        try:
            d0 = _dt.date.fromisoformat(str(base_t["value"]))
            d1 = d0 + _dt.timedelta(days=int(amt))
        except (ValueError, OverflowError) as e:
            raise _fail(f"{label}: bad date delta: {e}") from e
        rec = {"value": d1.isoformat(), "grounded": True, "source": source}
        return rec, _applied_info(rec, base_t)
    base_v = base_t.get("value")
    if not isinstance(base_v, (int, float)) or isinstance(base_v, bool):
        raise _fail(f"{label}: base {field!r} has no numeric value")
    b = float(base_v)
    if mode == "absolute" or mode == "points" or mode == "days":
        new = b + amt
    elif mode == "relative_fraction":
        new = b * (1.0 + amt)
    elif mode == "relative_pct":
        new = b * (1.0 + amt / 100.0)
    elif mode == "scale":
        new = b * amt
    else:  # pragma: no cover - modes exhaustive above
        raise _fail(f"{label}: unknown delta mode {mode!r}")
    if not math.isfinite(new):
        raise _fail(f"{label}: delta result is non-finite")
    rec = _canonical_record(base_t, new, source=source)
    return rec, _applied_info(rec, base_t)


def _record_is_struck(rec: Mapping[str, Any]) -> bool:
    s = rec.get("struck")
    if s is True or (isinstance(s, str) and s.strip().lower() in ("true", "yes", "struck", "exclude")):
        return True
    return str(rec.get("decision") or "") in ("STRUCK", "EXCLUDED_STRUCK")


def _perturb_code(message: str, *, is_delta: bool) -> str:
    low = message.lower()
    if "unknown-currency" in low or "unknown currency" in low:
        return "UNKNOWN_CURRENCY"
    if "non-finite" in low:
        return "NON_FINITE"
    if "currency" in low:
        return "CURRENCY_MISMATCH"
    if "unit" in low:
        return "UNIT_MISMATCH"
    if "kind mismatch" in low:
        return "KIND_MISMATCH"
    return "DELTA_KIND" if is_delta else "KIND_MISMATCH"


def _apply_perturbations(facts: Any, overrides: Any = None, deltas: Any = None,
                         *, derived_names: Any = (), base_typed: Any = None,
                         shallow: bool = False, derived_ok: Any = ()) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply overrides/deltas to facts atomically; never mutates the caller.

    ``facts`` may be raw facts (bare values / records) or prepared
    records. Returns ``(records, audit)`` where audit is
    ``{"applied": {field: info}, "errors": [{"field","code","reason"}]}``.
    On ANY error the returned records are an untouched deepcopy of the
    baseline and ``applied`` is empty (atomic refusal). Shared helper
    for TIP/STACK — do not redefine in those slices.

    ``base_typed`` (optional field->typed map) skips per-field probing;
    ``shallow=True`` shares unmutated record dicts with the baseline
    (only mutated keys are rebuilt) — safe when the result goes
    straight to evaluate_program, which copies before mutating.
    ``derived_ok`` names fields whose derived tag is a sweep-internal
    canonicalization (not a real derived spec output) — exempt from
    the DERIVED_FIELD refusal; explicit derived_names still refuse.
    """
    if overrides is not None and not isinstance(overrides, Mapping):
        raise _fail(f"overrides must be a mapping, got {type(overrides).__name__}")
    if deltas is not None and not isinstance(deltas, Mapping):
        raise _fail(f"deltas must be a mapping, got {type(deltas).__name__}")
    raw: Any = facts if facts is not None else {}
    if isinstance(raw, Mapping) and isinstance(raw.get("fields"), Mapping) \
            and set(raw) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
        raw = raw["fields"]
    if not isinstance(raw, Mapping):
        raise _fail(f"facts must be a mapping, got {type(raw).__name__}")
    if shallow:
        records = {str(k): (v if isinstance(v, Mapping) and "value" in v
                            else _wrap_record(v))
                   for k, v in dict(raw).items()}
    else:
        records = {str(k): _wrap_record(v) for k, v in dict(raw).items()}

    def _base_t(field: str) -> dict[str, Any] | None:
        if base_typed is not None and field in base_typed:
            return base_typed[field]
        return _probe_field(field, records)

    derived = {str(x) for x in (derived_names or ())}
    derived_ok_set = {str(x) for x in (derived_ok or ())}
    errors: list[dict[str, Any]] = []
    applied: dict[str, Any] = {}
    pending: dict[str, dict[str, Any]] = {}
    ov = {str(k): v for k, v in dict(overrides or {}).items()}
    dl = {str(k): v for k, v in dict(deltas or {}).items()}
    overlap = sorted(set(ov) & set(dl))
    for field in overlap:
        errors.append({"field": field, "code": "OVERLAP",
                       "reason": f"field {field!r} in both overrides and deltas; pick one"})
    for field, raw_v in ov.items():
        if field in overlap:
            continue
        base_rec = records.get(field)
        if base_rec is None:
            errors.append({"field": field, "code": "UNKNOWN_FIELD",
                           "reason": f"override {field!r}: no base fact with that name"})
            continue
        if field in derived or (base_rec.get("derived") and field not in derived_ok_set):
            errors.append({"field": field, "code": "DERIVED_FIELD",
                           "reason": f"override {field!r}: derived fields are recomputed "
                                     "by evaluate_program; perturb their inputs instead"})
            continue
        if _record_is_struck(base_rec):
            errors.append({"field": field, "code": "STRUCK_FIELD",
                           "reason": f"override {field!r}: base fact is struck/excluded"})
            continue
        try:
            bt = _base_t(field)
            if bt is not None and bt.get("kind") in _NUMERIC_KINDS \
                    and isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) \
                    and not (bt["kind"] == "money" and bt.get("currency") in (None, "UNKNOWN")):
                # fast path: plain number inherits base kind/currency/unit
                rec = _canonical_record(bt, _finite_float(raw_v, f"override {field!r}"))
                info = _applied_info(rec, bt)
            else:
                rec, info = _apply_override(field, raw_v, base_rec, bt)
        except SolveError as e:
            errors.append({"field": field, "code": _perturb_code(str(e), is_delta=False),
                           "reason": str(e)})
            continue
        pending[field] = rec
        applied[field] = info
    for field, spec in dl.items():
        if field in overlap:
            continue
        base_rec = records.get(field)
        if base_rec is None:
            errors.append({"field": field, "code": "UNKNOWN_FIELD",
                           "reason": f"delta {field!r}: no base fact to delta"})
            continue
        if field in derived or (base_rec.get("derived") and field not in derived_ok_set):
            errors.append({"field": field, "code": "DERIVED_FIELD",
                           "reason": f"delta {field!r}: derived fields are recomputed "
                                     "by evaluate_program; perturb their inputs instead"})
            continue
        if _record_is_struck(base_rec):
            errors.append({"field": field, "code": "STRUCK_FIELD",
                           "reason": f"delta {field!r}: base fact is struck/excluded"})
            continue
        base_t = _base_t(field)
        if base_t is None:
            errors.append({"field": field, "code": "DELTA_KIND",
                           "reason": f"delta {field!r}: base fact is not typed"})
            continue
        try:
            rec, info = _apply_delta(field, spec, base_t, records)
        except SolveError as e:
            errors.append({"field": field, "code": _perturb_code(str(e), is_delta=True),
                           "reason": str(e)})
            continue
        pending[field] = rec
        applied[field] = info
    if errors:
        return (dict(records) if shallow else copy.deepcopy(records)), \
            {"applied": {}, "errors": errors}
    merged = dict(records)
    merged.update(pending)
    return merged, {"applied": applied, "errors": []}


# ---------------------------------------------------------------------------
# Facts / items preparation (mirrors evaluate_program input handling)
# ---------------------------------------------------------------------------

def _prepare_facts(facts: Any, *, items: Any, item_expr: Any,
                   tables_reconciliation: Any, holes: Any,
                   struck_spans: Any) -> dict[str, Any]:
    raw: Any = facts if facts is not None else {}
    wrapped_items = None
    if isinstance(raw, Mapping) and isinstance(raw.get("fields"), Mapping) \
            and set(raw) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
        if items is None and isinstance(raw.get("items"), list):
            wrapped_items = raw["items"]
        if item_expr is None and raw.get("item_expr") is not None:
            item_expr = raw["item_expr"]
        if tables_reconciliation is None and raw.get("tables_reconciliation") is not None:
            tables_reconciliation = raw["tables_reconciliation"]
        raw = raw["fields"]
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise _fail(f"facts must be a mapping, got {type(raw).__name__}")
    fields_in: dict[str, Any] = dict(raw)
    if holes is None:
        for k in ("blocking_holes", "_blocking_holes", "holes"):
            if k in fields_in:
                holes = fields_in.pop(k)
                break
    if struck_spans is None:
        for k in ("struck_spans", "_struck_spans"):
            if k in fields_in:
                struck_spans = fields_in.pop(k)
                break
    items_from_facts = wrapped_items
    if items is None and isinstance(fields_in.get("items"), list) and fields_in["items"] \
            and all(isinstance(x, Mapping)
                    and ({"amount", "value", "item_id", "id"} & set(x))
                    for x in fields_in["items"]):
        items_from_facts = fields_in.pop("items")
    records = {str(k): _wrap_record(v) for k, v in fields_in.items()}
    return {"records": records, "items": items if items is not None else items_from_facts,
            "item_expr": item_expr, "tables_reconciliation": tables_reconciliation,
            "holes": holes, "struck_spans": struck_spans}


def _item_id_of(item: Mapping[str, Any], idx: int) -> str:
    for k in ("item_id", "id", "name"):
        if item.get(k) is not None:
            return str(item[k])
    return f"item{idx}"


def _prepare_items(items: Any) -> list[dict[str, Any]] | None:
    if items is None:
        return None
    out: list[dict[str, Any]] = []
    for x in items:
        out.append(copy.deepcopy(dict(x)) if isinstance(x, Mapping) else {"value": copy.deepcopy(x)})
    return out


def _find_item(items: list[dict[str, Any]], iid: str, label: str) -> int:
    hits = [i for i, it in enumerate(items) if _item_id_of(it, i) == iid]
    if not hits:
        raise _fail(f"{label}: no item with id {iid!r}")
    if len(hits) > 1:
        raise _fail(f"{label}: item id {iid!r} is ambiguous ({len(hits)} items)")
    return hits[0]


def _canonical_amount(base_amt: Any, repl_amt: Any, label: str) -> Any:
    """Canonicalize a replacement item amount against the base amount's type.

    Bare numeric amounts inherit the base amount's kind/currency/unit
    (canonical leaf), exactly like fact overrides; explicit mismatches
    raise SolveError. Expression amounts pass through for the evaluator.
    """
    if isinstance(base_amt, Mapping) and "value" in base_amt:
        base_t = _typed_of_record(base_amt)
    elif isinstance(base_amt, Mapping):
        return copy.deepcopy(repl_amt)
    else:
        base_t = _typed_of_scalar(base_amt)
    if isinstance(repl_amt, Mapping) and {"field", "op", "table", "const"} & set(repl_amt) \
            and "value" not in repl_amt:
        return copy.deepcopy(repl_amt)
    if isinstance(repl_amt, Mapping) and "value" in repl_amt:
        cand_t = _typed_of_record(repl_amt)
        if base_t["kind"] in _NUMERIC_KINDS:
            _check_commensurate(base_t, cand_t, label)
            rec = _canonical_record(base_t, float(cand_t["value"]),
                                    extra={k: v for k, v in repl_amt.items()
                                           if k not in ("value", "derived", "derivation")})
            return rec
        rec = copy.deepcopy(dict(repl_amt))
        _strip_provenance(rec)
        rec["grounded"] = True
        rec["source"] = "counterfactual"
        return rec
    if isinstance(repl_amt, Mapping):
        return copy.deepcopy(repl_amt)
    cand_t = _typed_of_scalar(repl_amt)
    if base_t["kind"] in _NUMERIC_KINDS:
        if base_t["kind"] == "money" and cand_t["kind"] == "number" \
                and base_t.get("currency") in (None, "UNKNOWN"):
            raise _fail(f"{label}: bare number on UNKNOWN-currency base amount; "
                        "pass an explicit currency value")
        _check_commensurate(base_t, cand_t, label)
        return _canonical_record(base_t, float(cand_t["value"]))
    if cand_t["kind"] != base_t["kind"]:
        raise _fail(f"{label}: kind mismatch base={base_t['kind']!r} "
                    f"candidate={cand_t['kind']!r}")
    return copy.deepcopy(repl_amt)


def _amount_audit(amt: Any) -> dict[str, Any]:
    if isinstance(amt, Mapping) and "value" in amt:
        t = _typed_of_record(amt)
        return {"value": _jsonable(amt.get("value")), "kind": t.get("kind"),
                "currency": t.get("currency"), "unit": t.get("unit") or ""}
    t = _typed_of_scalar(amt)
    return {"value": _jsonable(t.get("value")), "kind": t.get("kind"),
            "currency": t.get("currency"), "unit": t.get("unit") or ""}


def _apply_item_changes(items: list[dict[str, Any]], overrides: Any, deltas: Any,
                        base_records: Mapping[str, Any]) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    if overrides is not None and not isinstance(overrides, Mapping):
        raise _fail(f"item_overrides must be a mapping, got {type(overrides).__name__}")
    if deltas is not None and not isinstance(deltas, Mapping):
        raise _fail(f"item_deltas must be a mapping, got {type(deltas).__name__}")
    for iid, repl in (overrides or {}).items():
        iid = str(iid)
        idx = _find_item(items, iid, "item_override")
        item = copy.deepcopy(items[idx])  # copy-on-write: callers may share
        items[idx] = item
        base_key = "amount" if "amount" in item else ("value" if "value" in item else None)
        base_amt = item.get(base_key) if base_key else None
        label = f"item_override {iid!r}"
        if isinstance(repl, Mapping) and set(repl) == {"amount"}:
            new_amt = _canonical_amount(base_amt, repl["amount"], label)
            key = base_key or "amount"
            item[key] = new_amt
        elif isinstance(repl, Mapping) and "value" in repl \
                and not ({"amount"} & set(repl)) \
                and set(repl) - {"value", "grounded", "derived", "derivation",
                                 "currency", "unit", "verbatim", "source", "kind",
                                 "doc_id", "page_number", "unit_id"}:
            # a bare amount record (not a full item): canonicalize vs base amount
            key = base_key or "amount"
            item[key] = _canonical_amount(base_amt, repl, label)
        elif isinstance(repl, Mapping):
            # full-item merge; canonicalize its amount against the base amount
            merged = dict(item)
            merged.update(copy.deepcopy(dict(repl)))
            mkey = "amount" if "amount" in merged else ("value" if "value" in merged else None)
            if mkey is not None and base_amt is not None:
                merged[mkey] = _canonical_amount(base_amt, merged[mkey], label)
            items[idx] = merged
            item = merged
        else:
            key = base_key or "amount"
            item[key] = _canonical_amount(base_amt, repl, label)
        _strip_provenance(item)
        applied[iid] = _amount_audit(item.get("amount", item.get("value")))
    for iid, spec in (deltas or {}).items():
        iid = str(iid)
        idx = _find_item(items, iid, "item_delta")
        item = copy.deepcopy(items[idx])  # copy-on-write
        items[idx] = item
        key = "amount" if "amount" in item else ("value" if "value" in item else None)
        if key is None:
            raise _fail(f"item_delta {iid!r}: item holds no amount/value")
        amt = item[key]
        label = f"item_delta {iid!r}"
        if isinstance(amt, Mapping) and "value" in amt:
            base_t = _typed_of_record(amt)
            merged_fields = dict(base_records)
            for k, v in item.items():
                if k not in ("amount", "value", "item_id", "id", "name", "basket_id",
                             "scale", "struck", "active"):
                    merged_fields[str(k)] = _wrap_record(v)
            rec, info = _apply_delta(iid, spec, base_t, merged_fields)
            item[key] = rec
            applied[iid] = info
        elif isinstance(amt, Mapping):
            raise _fail(f"{label}: amount is an expression; use item_overrides instead")
        else:
            base_t = _typed_of_scalar(amt)
            if isinstance(amt, (int, float)) and not isinstance(amt, bool):
                # preserve bare numeric representation
                mode, val = _parse_delta(spec, base_t, label, dict(base_records))
                b = float(base_t["value"])
                if mode in ("absolute", "points", "days"):
                    new = b + val
                elif mode == "relative_fraction":
                    new = b * (1.0 + val)
                elif mode == "relative_pct":
                    new = b * (1.0 + val / 100.0)
                else:
                    new = b * val
                if not math.isfinite(new):
                    raise _fail(f"{label}: delta result is non-finite")
                item[key] = _round6(new)
                applied[iid] = {"value": _round6(new), "kind": "number",
                                "currency": None, "unit": ""}
            else:
                merged_fields = dict(base_records)
                rec, info = _apply_delta(iid, spec, base_t, merged_fields)
                item[key] = rec
                applied[iid] = info
    return applied


# ---------------------------------------------------------------------------
# Trace summarisation
# ---------------------------------------------------------------------------

def _group_key(kind: Any, currency: Any, unit: Any) -> str:
    if kind == "money":
        return f"money|{currency or 'UNKNOWN'}"
    if kind == "number":
        return f"number|{_norm_unit(unit)}"
    return f"{kind or 'unknown'}|{unit or ''}"


def _summarize_trace(payload: Mapping[str, Any]) -> dict[str, Any]:
    headrooms: dict[str, Any] = {}
    groups: dict[str, Any] = {}
    for b in payload.get("baskets") or []:
        bid = str(b.get("basket_id"))
        cap = b.get("cap") if isinstance(b.get("cap"), Mapping) else {}
        entry = {"value": b.get("headroom"), "kind": cap.get("kind"),
                 "currency": cap.get("currency"), "unit": cap.get("unit") or "",
                 "cap_value": b.get("cap_value"), "total": b.get("total"),
                 "utilization": b.get("utilization"), "breached": bool(b.get("breached")),
                 "status": b.get("status")}
        headrooms[bid] = entry
        if isinstance(b.get("headroom"), (int, float)) and not isinstance(b.get("headroom"), bool):
            key = _group_key(cap.get("kind"), cap.get("currency"), cap.get("unit"))
            cur = groups.get(key)
            if cur is None or float(b["headroom"]) < float(cur["value"]):
                groups[key] = {"basket_id": bid, "value": b["headroom"],
                               "kind": cap.get("kind"), "currency": cap.get("currency"),
                               "unit": cap.get("unit") or ""}
    min_headroom = next(iter(groups.values())) if len(groups) == 1 else None
    return {"headrooms": headrooms, "min_headroom_groups": groups,
            "min_headroom": min_headroom}


def _first_trip(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    baskets = [b for b in (payload.get("baskets") or []) if isinstance(b, Mapping)]
    winning_basket = payload.get("winning_basket_id")
    breached = [b for b in baskets if b.get("breached")]
    if breached:
        pick = next((b for b in breached if b.get("basket_id") == winning_basket),
                    breached[0])
        return {"kind": "basket", "id": str(pick.get("basket_id")),
                "basket_id": str(pick.get("basket_id")), "reason": "breached",
                "headroom": pick.get("headroom"), "cap_value": pick.get("cap_value"),
                "total": pick.get("total")}
    errors = [e for e in (payload.get("errors") or []) if isinstance(e, Mapping)]
    if errors:
        e0 = errors[0]
        return {"kind": "error", "id": str(e0.get("node_id") or e0.get("code") or ""),
                "code": e0.get("code"), "node_id": e0.get("node_id"),
                "reason": e0.get("reason")}
    if not payload.get("winning_node_id"):
        for br in payload.get("branches") or []:
            if br.get("depth") != 1 or br.get("status") not in ("inactive", "needs_review"):
                continue
            reason = str(br.get("reason") or "")
            if reason.startswith("condition_false:"):
                cid = reason.split(":", 1)[1]
                return {"kind": "condition", "id": cid, "condition_id": cid,
                        "node_id": br.get("node_id"), "reason": reason}
            if reason.startswith("temporal_"):
                return {"kind": "temporal", "id": str(br.get("node_id")),
                        "node_id": br.get("node_id"), "reason": reason}
            if reason.startswith("basket_"):
                return {"kind": "basket", "id": str(br.get("basket_id") or br.get("node_id")),
                        "basket_id": br.get("basket_id"), "node_id": br.get("node_id"),
                        "reason": reason}
    if winning_basket:
        win = next((b for b in baskets if b.get("basket_id") == winning_basket), None)
        if win is not None and win.get("status") not in (None, "ok", "breached"):
            errs = win.get("errors") or []
            reason = (errs[0].get("reason") if errs and isinstance(errs[0], Mapping)
                      else f"basket_status:{win.get('status')}")
            return {"kind": "basket", "id": str(winning_basket),
                    "basket_id": str(winning_basket), "status": win.get("status"),
                    "reason": reason}
    return None


def _eval_signature(trace: Any) -> tuple[Any, ...]:
    """Hashable full regime signature of one evaluation.

    Accepts a ProgramTrace, a trace payload dict, a simulate_program
    result dict, or a cliff regime point. Includes verdict, outcome,
    winning node/basket and per-basket cap_value/headroom/status/
    breached plus temporal candidate_id+reason (snap-back meta counts
    even at identical cap/headroom). Shared helper — do not redefine.
    """
    if hasattr(trace, "payload"):
        payload = trace.payload
    elif isinstance(trace, Mapping) and isinstance(trace.get("trace"), Mapping) \
            and "baskets" not in trace:
        payload = trace["trace"]
    elif isinstance(trace, Mapping):
        payload = trace
    else:
        raise _fail(f"_eval_signature needs a trace/payload/result, got {type(trace).__name__}")
    basket_sig = []
    raw_baskets = payload.get("baskets") or []
    if isinstance(raw_baskets, Mapping):
        basket_iter = [(str(k), v) for k, v in raw_baskets.items()]
    else:
        basket_iter = [(str(b.get("basket_id")), b) for b in raw_baskets
                       if isinstance(b, Mapping)]
    for bid, b in basket_iter:
        if not isinstance(b, Mapping):
            continue
        temporal = b.get("temporal") if isinstance(b.get("temporal"), Mapping) else {}
        basket_sig.append((
            bid, b.get("cap_value"), b.get("headroom"),
            b.get("status"), bool(b.get("breached")),
            temporal.get("candidate_id"), temporal.get("reason"),
        ))
    basket_sig.sort(key=lambda t: t[0])
    return (payload.get("verdict"), payload.get("outcome"),
            payload.get("winning_node_id"), payload.get("winning_basket_id"),
            tuple(basket_sig))


# ---------------------------------------------------------------------------
# simulate_program
# ---------------------------------------------------------------------------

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
            "trace_sha256": None,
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
            "trace_sha256": None,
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
        "trace_sha256": trace.trace_sha256,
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
            "trace_sha256": base_trace.trace_sha256,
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
    (identical verdict/outcome/baskets, no replay snapshot) unless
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
            "trace_sha256": None,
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
                    # lazy hash: no SHA ceremony unless traces requested
                    "trace_sha256": trace.trace_sha256 if include_traces else None,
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
    from .temporal import normalize_as_of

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
        "trace_sha256": sim.get("trace_sha256"),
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
        "trace_sha256": None,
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


# ---------------------------------------------------------------------------
# solve_tipping_point (Leg 42.2)
#
# Exact cliffs of (outcome, verdict, winning basket) as one numeric fact
# varies: analytic roots from every comparison / cap crossing / min-max
# crossing / if_else guard / denominator zero, a segmented scan between
# those roots, bisection only inside a segment with no analytic root,
# then tp-eps / tp / tp+eps verification per cliff. Probes go through
# the SIM canonical path (_prepare_facts + _apply_override), never a
# bare splice. NEEDS_REVIEW regions are reported as unverified error
# boundaries, never as certified flips.
# ---------------------------------------------------------------------------

TIPPING_POINT_VERSION = "1.0"

__all__ += [
    "TIPPING_POINT_VERSION",
    "solve_tipping_point",
    "solve_tipping_points",
    "find_tipping_points",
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


def _tip_is_struck(rec: Any) -> bool:
    if not isinstance(rec, Mapping):
        return False
    s = rec.get("struck")
    if s is True or (isinstance(s, str) and s.strip().lower() in ("true", "yes", "struck", "exclude")):
        return True
    return str(rec.get("decision") or "") in ("STRUCK", "EXCLUDED_STRUCK")


def _tip_all_exprs(prog: RuleProgram, derived_specs: Any, item_expr: Any) -> list[tuple[str, Any]]:
    exprs: list[tuple[str, Any]] = []
    for cond in prog.conditions:
        exprs.append((f"condition:{cond.condition_id}", cond.expr))
    for basket in prog.baskets:
        if basket.per_item_cap is not None:
            exprs.append((f"basket:{basket.basket_id}.per_item_cap", basket.per_item_cap))
        if basket.aggregate_cap is not None:
            exprs.append((f"basket:{basket.basket_id}.aggregate_cap", basket.aggregate_cap))
    thr = getattr(prog.predicate, "threshold_ast", None)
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
            exprs.append((f"condition:{cond.condition_id}", cond.expr))
        baskets_caps: list[tuple[str, Any]] = []
        for basket in self.prog.baskets:
            if basket.per_item_cap is not None:
                exprs.append((f"basket:{basket.basket_id}.per_item_cap", basket.per_item_cap))
                baskets_caps.append((basket.basket_id, "per_item_cap", basket.per_item_cap))
            if basket.aggregate_cap is not None:
                exprs.append((f"basket:{basket.basket_id}.aggregate_cap", basket.aggregate_cap))
                baskets_caps.append((basket.basket_id, "aggregate_cap", basket.aggregate_cap))
        thr = getattr(self.prog.predicate, "threshold_ast", None)
        if thr is not None:
            try:
                exprs.append(("predicate.threshold_ast", _tip_compile_expr(thr)))
            except Exception:
                pass
        for nm, ex in self.derived_map.items():
            exprs.append((f"derived:{nm}", ex))
        for source, expr in exprs:
            try:
                compiled = _tip_compile_expr(expr)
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
                cap_compiled = self.expand(_tip_compile_expr(cap_expr))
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
    t_start = time.perf_counter()
    # --- aliases (bounds=, monitor=, samples spellings, ...) ---
    if fields is not None:
        facts = fields
    if target_field is None:
        for _k in ("target", "field", "field_name", "variable"):
            if _aliases.get(_k) is not None:
                target_field = _aliases.pop(_k)
                break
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

    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    prep = _prepare_facts(facts, items=items, item_expr=item_expr,
                          tables_reconciliation=tables_reconciliation,
                          holes=holes, struck_spans=struck_spans)
    records: dict[str, Any] = prep["records"]
    eff_items = _prepare_items(prep["items"])
    derived_list = list(derived_specs) if derived_specs else None
    derived_names = {str(s.get("name")) for s in (derived_list or [])
                     if isinstance(s, Mapping) and s.get("name")}

    counter = {"n": 0}
    cache: dict[float, tuple[dict[str, Any], dict[str, Any]]] = {}

    def _eval_payload(probe_facts: Mapping[str, Any], probe_items: Any) -> dict[str, Any]:
        counter["n"] += 1
        trace = evaluate_program(
            prog, probe_facts, items=probe_items, item_expr=prep["item_expr"],
            derived_specs=derived_list,
            tables_reconciliation=prep["tables_reconciliation"],
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            holes=prep["holes"], struck_spans=prep["struck_spans"], docs=docs,
            temporal_rules=temporal_rules)
        return trace.payload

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
    items_target = False
    if eff_items:
        for it in eff_items:
            if isinstance(it, Mapping):
                item_keys.update(str(k) for k in it.keys())
                if target in it and not (isinstance(it[target], Mapping)
                                         and ({"field", "op", "table", "const"} & set(it[target]))):
                    items_target = True

    def _vary_items(x: float) -> Any:
        if not items_target or eff_items is None:
            return eff_items
        out = copy.deepcopy(eff_items)
        for it in out:
            if isinstance(it, Mapping) and target in it:
                raw = it[target]
                wrec = _wrap_record(raw)
                bt = _typed_of_record(wrec) if isinstance(raw, Mapping) and "value" in raw \
                    else _typed_of_scalar(raw)
                if bt.get("kind") in _TIP_NUMERIC_KINDS:
                    it[target] = _canonical_leaf(bt, float(x))
        return out

    def _state_at(x: float) -> tuple[dict[str, Any], dict[str, Any]]:
        key = round(float(x), 6)
        hit = cache.get(key)
        if hit is not None:
            return hit
        if counter["n"] >= max_evaluations:
            raise _TipBudget(f"evaluation budget {max_evaluations} exhausted")
        if base_rec is not None:
            probe_facts, audit = _apply_perturbations(
                records, {target: float(x)}, derived_names=derived_names)
            if audit.get("errors"):
                err0 = audit["errors"][0]
                st_err = _tip_error_state(
                    SolveError(f"{err0.get('code')}: {err0.get('reason')}"))
                cache[key] = (st_err, {})
                return cache[key]
        else:
            probe_facts = records
        try:
            payload = _eval_payload(probe_facts, _vary_items(float(x)))
            pair = (_tip_state(payload), payload)
        except _TipBudget:
            raise
        except Exception as exc:  # per-probe cycle / algebra failure: error region
            pair = (_tip_error_state(exc), {})
        cache[key] = pair
        return pair

    # Baseline (original facts, no probe) + abstention checks.
    try:
        baseline_payload = _eval_payload(records, eff_items)
        baseline_state = _tip_state(baseline_payload)
    except Exception as exc:
        baseline_payload = {}
        baseline_state = _tip_error_state(exc)
    v0: float | None = None
    if base_t is not None and base_t.get("kind") in _TIP_NUMERIC_KINDS \
            and _tip_is_num(base_t.get("value")):
        v0 = float(base_t["value"])

    def _abstain(reason: str) -> dict[str, Any]:
        empty: list[Any] = []
        return {
            "solve_version": SOLVE_VERSION,
            "tipping_version": TIPPING_POINT_VERSION,
            "program_id": prog.program_id,
            "ok": False,
            "status": "needs_review",
            "verdict": "NEEDS_REVIEW",
            "target_field": target,
            "field": target,
            "kind": kind,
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

    if target in derived_names or (base_rec is not None and base_rec.get("derived")):
        return _abstain(f"target_field {target!r} is a derived field; vary its inputs instead")
    if base_t is not None and base_t.get("kind") == "money" \
            and base_t.get("currency") in (None, "UNKNOWN"):
        return _abstain(f"target_field {target!r} is money with UNKNOWN currency in the baseline")
    if base_rec is not None and _tip_is_struck(base_rec):
        return _abstain(f"target_field {target!r} is struck in the baseline facts")
    if base_rec is not None and (base_rec.get("grounded") is False
                                  or str(base_rec.get("decision") or "") == "NEEDS_REVIEW"):
        return _abstain(f"target_field {target!r} is ungrounded in the baseline facts")
    if base_rec is not None and base_t is not None \
            and base_t.get("kind") not in _TIP_NUMERIC_KINDS:
        return _abstain(f"target_field {target!r} is non-numeric (kind={base_t.get('kind')!r}); "
                        "this solver varies numeric fields only")
    if base_rec is None and not items_target:
        return _abstain(f"target_field {target!r} is unknown: no base fact with that name")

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

    # Analytic candidates (cap amounts from the baseline trace).
    cap_amounts = _tip_cap_amounts(baseline_payload)
    if not cap_amounts and eff_items:
        try:
            _st0, _pl0 = _state_at(v0 if v0 is not None else 0.0)
            cap_amounts = _tip_cap_amounts(_pl0)
        except _TipBudget:
            budget_hit = True
            errors.append(f"evaluation budget {max_evaluations} exhausted")
    analytic = _TipAnalytic(prog, records, target, base_rec, override_t, v0,
                            derived_list, prep["tables_reconciliation"],
                            derived_names=derived_names)
    raw_candidates = analytic.collect(cap_amounts) if not budget_hit else []
    # Merge near-duplicate roots (same algebra seen via several paths).
    merged_candidates: list[tuple[float, list[str]]] = []
    for val, src in sorted(raw_candidates, key=lambda t: t[0]):
        if merged_candidates and abs(val - merged_candidates[-1][0]) <= max(
                _tol_at(val) * 0.001, abs(val) * 1e-12, 1e-12):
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
    lo_f, hi_f = float(lo_given), float(hi_given)
    criticals: list[tuple[float, list[str]]] = [
        (v, s) for v, s in merged_candidates if lo_f <= v <= hi_f]
    critical_values = [v for v, _s in criticals]
    sources_by_value = {round(v, 6): list(s) for v, s in criticals}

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
    def _bisect(a: float, sa: Mapping[str, Any], b: float, sb: Mapping[str, Any],
                depth: int = 0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        width = b - a
        mid = (a + b) / 2.0
        if width <= _stop_at(mid) or mid <= a or mid >= b or depth >= 100:
            if not _eq(sa, sb):
                at_s, _pl = _state_at(mid)
                out.append({"value": float(mid), "left": dict(sa), "at": dict(at_s),
                            "right": dict(sb), "bracket": [float(a), float(b)],
                            "achieved_width": float(b - a), "analytic": False,
                            "sources": ["bisection"]})
            return out
        sm, _plm = _state_at(mid)
        if _eq(sm, sa):
            return _bisect(mid, sm, b, sb, depth + 1)
        if _eq(sm, sb):
            return _bisect(a, sa, mid, sm, depth + 1)
        out.extend(_bisect(a, sa, mid, sm, depth + 1))
        out.extend(_bisect(mid, sm, b, sb, depth + 1))
        return out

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
        ls, rs, ats = _state_of(left_p), _state_of(right_p), _state_of(cval)
        if not _eq(ls, rs):
            raw_cliffs.append({"value": float(cval), "left": dict(ls), "at": dict(ats),
                               "right": dict(rs), "bracket": [float(cval), float(cval)],
                               "achieved_width": 0.0, "analytic": True,
                               "sources": list(sources_by_value.get(round(float(cval), 6), [])),
                               "left_probe": float(left_p), "right_probe": float(right_p)})
        elif not _eq(ats, ls):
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
            if any(min(abs(a - cv), abs(b - cv)) <= _tol_at(cv)
                   for cv in critical_values):
                continue
            sa, sb = states[ka], states[kb]
            if _eq(sa, sb):
                continue
            raw_cliffs.extend(_bisect(float(a), sa, float(b), sb))
    except _TipBudget:
        budget_hit = True
        errors.append(f"evaluation budget {max_evaluations} exhausted during bisection")

    # Drop bisected duplicates that converged onto an analytic cliff.
    analytic_vals = [c["value"] for c in raw_cliffs if c.get("analytic")]
    deduped: list[dict[str, Any]] = []
    for c in sorted(raw_cliffs, key=lambda d: d["value"]):
        if not c.get("analytic") and any(abs(c["value"] - av) <= _tol_at(av) * 0.1
                                         for av in analytic_vals):
            continue
        if deduped and abs(c["value"] - deduped[-1]["value"]) <= _tol_at(c["value"]) * 0.1:
            continue
        deduped.append(c)
    raw_cliffs = deduped

    # --- verification at tp-eps / tp / tp+eps ---
    def _eps_candidates(tp: float) -> list[float]:
        pref = _tip_eps_preferred(tp, kind)
        min_eps = 0.005 if kind == "money" else max(_stop_at(tp) * 0.5, 1e-12)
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

    def _verify(cliff: dict[str, Any], others: Sequence[float]) -> tuple[bool, float, bool]:
        tp = float(cliff["value"])
        ls_want, rs_want = cliff["left"], cliff["right"]
        is_point = cliff.get("kind_point") or _eq(ls_want, rs_want)
        seq = _eps_candidates(tp)
        clustered_eps: float | None = None
        for idx, eps in enumerate(seq):
            e = float(eps)
            if tp - e < lo_f or tp + e > hi_f:
                e = min(tp - lo_f, hi_f - tp)
                if e <= 0:
                    continue
            is_cluster = any(abs(float(o) - tp) > max(_tol_at(tp) * 0.001, 1e-12)
                             and tp - e < float(o) < tp + e for o in others)
            if is_cluster and idx < len(seq) - 3:
                if clustered_eps is None:
                    clustered_eps = e
                continue
            try:
                lstate, _lp = _state_at(tp - e)
                rstate, _rp = _state_at(tp + e)
            except _TipBudget:
                return False, float(eps), bool(is_cluster)
            if not (_eq(lstate, ls_want) and _eq(rstate, rs_want)):
                continue
            if is_point:
                at_s, _ap = _state_at(tp)
                if _eq(at_s, lstate):
                    continue
            return True, float(e), bool(is_cluster)
        fallback = clustered_eps if clustered_eps is not None else seq[0]
        return False, float(fallback), clustered_eps is not None

    cliffs: list[dict[str, Any]] = []
    other_values = list(critical_values)
    for cliff in raw_cliffs:
        tp = float(cliff["value"])
        verified = False
        eps_used = _tip_eps_preferred(tp, kind)
        is_cluster = False
        if verify and not budget_hit and not cliff.get("analytic"):
            # Snap a bisected root onto a nearby analytic candidate when
            # the candidate verifies exactly (e.g. cap == total crossing
            # offset from the $0.01-tolerance verdict boundary).
            for cv in sorted((v for v in critical_values
                              if abs(v - tp) <= _tol_at(tp)),
                             key=lambda v: abs(v - tp)):
                _orig = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                         for k, v in cliff.items()}
                try:
                    at_cand, _apl = _state_at(cv)
                except _TipBudget:
                    budget_hit = True
                    errors.append(f"evaluation budget {max_evaluations} exhausted during verification")
                    break
                _is_pt = _eq(cliff["left"], cliff["right"])
                if not _is_pt and not _eq(at_cand, cliff["left"]) and not _eq(at_cand, cliff["right"]):
                    continue
                cliff["value"] = float(cv)
                cliff["at"] = dict(at_cand)
                cliff["bracket"] = [float(cv), float(cv)]
                cliff["achieved_width"] = 0.0
                cliff["analytic"] = True
                for _ss in sources_by_value.get(round(float(cv), 6), []):
                    if _ss not in (cliff.get("sources") or []):
                        cliff.setdefault("sources", []).append(_ss)
                v2, e2, c2 = _verify(cliff, other_values)
                if v2:
                    verified, eps_used, is_cluster = v2, e2, c2
                    tp = float(cv)
                    break
                cliff.clear()
                cliff.update(_orig)
                tp = float(_orig["value"])
        if verify and not budget_hit and not verified:
            verified, eps_used, is_cluster = _verify(cliff, other_values)
            if not verified and cliff.get("analytic") and cliff.get("left_probe") is not None:
                # Analytic root did not verify: refine the surrounding
                # interval by bisection and adopt a nearby root if found.
                try:
                    lp = float(cliff["left_probe"])
                    rp = float(cliff["right_probe"])
                    lraw = states.get(round(lp, 6)) or _state_at(lp)[0]
                    rraw = states.get(round(rp, 6)) or _state_at(rp)[0]
                    if not _eq(lraw, rraw):
                        refined = _bisect(lp, lraw, rp, rraw)
                        near = [r for r in refined
                                if abs(float(r["value"]) - tp) <= _tol_at(tp) * 2.0]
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
                            verified, eps_used, is_cluster = _verify(
                                cliff, other_values)
                except _TipBudget:
                    budget_hit = True
                    errors.append(f"evaluation budget {max_evaluations} exhausted during verification")
        elif budget_hit:
            errors.append("verification skipped: evaluation budget exhausted") \
                if "verification skipped" not in errors else None
        left_s, right_s, at_s = cliff["left"], cliff["right"], cliff["at"]
        is_point = bool(cliff.get("kind_point")) or _eq(left_s, right_s)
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
            if abs(cv - tp) <= _tol_at(tp) * 0.001:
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
            "tolerance_at": _tol_at(tp),
        }
        cliffs.append(entry)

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


def solve_tipping_points(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Plural alias for :func:`solve_tipping_point` (all cliffs)."""
    return solve_tipping_point(*args, **kwargs)


def find_tipping_points(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias for :func:`solve_tipping_point`."""
    return solve_tipping_point(*args, **kwargs)

# ---------------------------------------------------------------------------
# Leg 42.3: basket stacking & loophole capacity
# ---------------------------------------------------------------------------
# Winner-takes-all trap (certify/logic.py): evaluate_program's verdict
# and outcome reflect only the LAST active top-level exception (nested
# children override their parent). A non-winning basket can breach
# while verdict == COMPLIANT_CERTIFIED. So a path here is claimed
# verified only when ONE evaluate_program call over the routed witness
# shows, in the same trace: outcome ALLOW + verdict
# COMPLIANT_CERTIFIED + every claimed basket entry ok/not breached +
# every claimed exception branch active with subtree outcome ALLOW.
# Items with basket_id None count toward EVERY basket in the engine,
# so every witness item for a claimed basket carries an explicit
# basket_id and each claimed basket gets >= 1 item. Untagged items are
# never emitted. Search cost: one probe evaluation per regime date
# (all branches/caps extracted at once), then at most one verification
# evaluation per candidate subset, budgeted; never one call per node.
#
# Frozen result keys
# -------------------
# solve_max_capacity(...) -> dict with keys:
#   ok, status, verified, program_id, solve_version, valid_as_of,
#   dates_evaluated, capacity, max_capacity, aggregate_capacity,
#   stacked_capacity, total_capacity, capacity_status, unbounded,
#   uncapped, per_item_max, max_single_transaction, kind, currency, unit,
#   baskets, basket_ids, path, paths, stacking_paths, components,
#   per_basket, basket_caps, headrooms, heads, witness_items, witness,
#   items, anchor_threshold, alerts, temporal_alerts, loophole_alerts,
#   regimes, temporal_regimes, candidates, excluded, notes, cost_usd.
#   ``capacity``/``max_capacity`` are numeric when the best verified
#   stack total is finite, else capacity == "UNBOUNDED" with
#   max_capacity None and unbounded True (when a verified path exists),
#   else max_capacity None under NEEDS_REVIEW, else 0.0 with no path.
# find_stacking_paths(...) -> list of path dicts (a list subclass also
#   carrying .alerts/.regimes/.max_capacity/.unbounded/.valid_as_of/
#   .best_path attributes). Path-dict keys:
#   path_id, basket_ids, baskets, exception_ids, components, size,
#   basket_count, per_item_max, per_item_capacity, max_single_transaction,
#   aggregate_capacity, aggregate_max, stacked_capacity, total_capacity,
#   max_capacity, capacity (numeric or "UNBOUNDED"), unbounded, uncapped,
#   kind, currency, unit, items, witness_items, witness, sub_witnesses,
#   witness_mode, verified, verification, valid_as_of, caps, headrooms.
# UNBOUNDED placement: per basket in each component (aggregate_capacity
#   None + unbounded/uncapped True + capacity_status "UNBOUNDED") AND at
#   path/top level in capacity (max_capacity None) when the claimed
#   stack includes an aggregate-uncapped component. Per-item-only
#   baskets still report a finite per_item_max (max single transaction)
#   while their aggregate total is unbounded (unbounded item count).
#   A basketless ALLOW carve-out is unbounded: items [], no finite
#   witness is claimed for its total.


class _StackingPathList(list):
    """list of path dicts carrying solve metadata as attributes."""


_STK_EVAL_KEYS = frozenset({
    "tables_reconciliation", "item_expr", "derived_specs", "holes",
    "struck_spans", "temporal_rules", "docs",
})
_STK_DEFAULT_MAX_VERIFICATIONS = 512


def _stk_fail(message: str) -> SolveError:
    return _fail(f"{SOLVE_UNDERSPECIFIED}: {message}")


def _stk_cap_sig(cap: Any) -> tuple[str | None, str | None, str | None]:
    if not isinstance(cap, Mapping):
        return (None, None, None)
    kind = cap.get("kind") or None
    currency = cap.get("currency") or None
    if kind == "money" and currency is None:
        currency = cap.get("unit") or None
    if currency is not None:
        currency = str(currency).strip().upper() or None
    unit = cap.get("unit") if kind == "number" else None
    if unit is not None:
        unit = str(unit).strip() or None
    return (str(kind) if kind else None, currency, unit)


def _stk_fmt_num(value: float) -> str:
    s = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def _stk_format_amount(value: float, cap: Any) -> str:
    """Amount string the algebra parser reads back at the cap's type."""
    num = _stk_fmt_num(value)
    if not isinstance(cap, Mapping):
        return num
    kind = cap.get("kind")
    if kind == "money":
        currency = str(cap.get("currency") or cap.get("unit") or "USD").strip().upper()
        return f"{currency} {num}"
    if kind == "pct":
        return f"{num}%"
    if kind == "dur":
        unit = str(cap.get("unit") or "days").strip() or "days"
        return f"{num} {unit}"
    if kind == "number":
        unit = str(cap.get("unit") or "").strip()
        return f"{num} {unit}".strip()
    return num


def _stk_parse_anchor(raw: Any) -> tuple[float | None, tuple[str | None, str | None, str | None] | None]:
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        raise _stk_fail(f"anchor threshold must be numeric, got {raw!r}")
    if isinstance(raw, (int, float)):
        return _round6(_finite_float(raw, "anchor_threshold")), None
    if isinstance(raw, Mapping) and "value" in raw \
            and not ({"op", "const", "field", "table"} & set(raw)):
        val = raw.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise _stk_fail(f"anchor threshold record needs a numeric value, got {raw!r}")
        sig = _stk_cap_sig({"kind": raw.get("kind"), "currency": raw.get("currency"),
                            "unit": raw.get("unit")})
        return _round6(float(val)), (sig if sig != (None, None, None) else None)
    expr = raw if isinstance(raw, Mapping) else {"const": raw}
    try:
        res = evaluate(expr, {})
    except Exception as exc:
        raise _stk_fail(f"anchor threshold {raw!r} does not resolve: {exc}") from exc
    val = res.get("value")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _stk_fail(f"anchor threshold {raw!r} resolved to non-numeric {val!r}")
    sig = _stk_cap_sig(res)
    return _round6(float(val)), (sig if sig != (None, None, None) else None)


def _stk_setup(program: Any, facts: Any, fields: Any, valid_as_of: Any, as_of: Any,
               filed_as_of: Any, anchor_threshold: Any, root_threshold: Any,
               threshold: Any, dates: Any, max_paths: Any, eval_kw: dict[str, Any],
               max_verifications: Any) -> dict[str, Any]:
    kw = dict(eval_kw)
    if anchor_threshold is None:
        anchor_threshold = root_threshold
    if anchor_threshold is None:
        anchor_threshold = threshold
    for alias in ("root_cap", "anchor_cap"):
        if anchor_threshold is None and alias in kw:
            anchor_threshold = kw.pop(alias)
        else:
            kw.pop(alias, None)
    if dates is None:
        for alias in ("regime_dates", "valid_as_ofs"):
            if alias in kw:
                dates = kw.pop(alias)
                break
    if max_paths is None or isinstance(max_paths, bool) \
            or not isinstance(max_paths, (int, float)):
        for alias in ("limit", "top_k"):
            if alias in kw:
                max_paths = kw.pop(alias)
                break
        else:
            kw.pop("limit", None)
            kw.pop("top_k", None)
    max_paths_v: int | None
    if max_paths is None:
        max_paths_v = 64
    elif isinstance(max_paths, bool) or not isinstance(max_paths, (int, float)) \
            or int(max_paths) != max_paths or int(max_paths) < 0:
        raise _stk_fail(f"max_paths must be a non-negative integer or None, got {max_paths!r}")
    else:
        max_paths_v = int(max_paths)
    if max_verifications is None:
        for alias in ("verification_budget",):
            if alias in kw:
                max_verifications = kw.pop(alias)
                break
    if max_verifications is None:
        max_verifications_v = _STK_DEFAULT_MAX_VERIFICATIONS
    elif isinstance(max_verifications, bool) or not isinstance(max_verifications, (int, float)) \
            or int(max_verifications) < 0:
        raise _stk_fail(f"max_verifications must be a non-negative integer, got {max_verifications!r}")
    else:
        max_verifications_v = int(max_verifications)
    base_items = kw.pop("items", None)
    if base_items:
        raise _stk_fail("items= is not accepted here: capacity is computed from an "
                        "empty base and a fresh routed witness is built per path")
    kw.pop("date_range", None)
    unknown = sorted(set(kw) - _STK_EVAL_KEYS)
    if unknown:
        raise _stk_fail(f"unknown argument(s) {unknown}")
    eval_pass = {k: kw[k] for k in kw if k in _STK_EVAL_KEYS}
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    eff_facts = facts if facts is not None else fields
    explicit_date: str | None = None
    explicit_dates: list[str | None] | None = None
    if dates is not None:
        if not isinstance(dates, (list, tuple)):
            raise _stk_fail(f"dates must be a list of dates, got {dates!r}")
        explicit_dates = [None if d is None else _norm_iso_date(d, "dates entry")
                          for d in dates]
    raw_date = valid_as_of if valid_as_of is not None else as_of
    if isinstance(raw_date, (list, tuple)):
        if explicit_dates is None:
            explicit_dates = [None if d is None else _norm_iso_date(d, "valid_as_of entry")
                              for d in raw_date]
    elif raw_date is not None:
        explicit_date = _norm_iso_date(raw_date, "valid_as_of")
    filed = _norm_iso_date(filed_as_of, "filed_as_of") if filed_as_of is not None else None
    anchor_val, anchor_sig = _stk_parse_anchor(anchor_threshold)
    return {
        "prog": prog, "facts": eff_facts if eff_facts is not None else {},
        "explicit_date": explicit_date, "explicit_dates": explicit_dates,
        "filed_as_of": filed, "anchor_value": anchor_val, "anchor_sig": anchor_sig,
        "max_paths": max_paths_v, "max_verifications": max_verifications_v,
        "eval_kw": eval_pass,
    }


def _stk_regime_dates(cfg: Mapping[str, Any]) -> list[str | None]:
    if cfg.get("explicit_dates") is not None:
        seen: list[str | None] = []
        for d in cfg["explicit_dates"]:
            if d not in seen:
                seen.append(d)
        return seen if seen else [None]
    if cfg.get("explicit_date") is not None:
        return [cfg["explicit_date"]]
    _boundaries, dates = _extract_boundaries(
        cfg["prog"], cfg["eval_kw"].get("temporal_rules"), None, None)
    return list(dates) if dates else [None]


def _stk_parent_map(prog: RuleProgram) -> dict[str, str | None]:
    parent: dict[str, str | None] = {}

    def _walk(nodes: tuple[Any, ...], par: str | None) -> None:
        for n in nodes:
            parent[n.exception_id] = par
            _walk(n.exceptions, n.exception_id)

    _walk(prog.exceptions, None)
    return parent


def _stk_subtree_ids(prog: RuleProgram) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}

    def _walk(node: Any) -> frozenset[str]:
        ids = {node.exception_id}
        for child in node.exceptions:
            ids |= _walk(child)
        out[node.exception_id] = frozenset(ids)
        return out[node.exception_id]

    for top in prog.exceptions:
        _walk(top)
    return out


def _stk_chunks(aggregate: float | None, per_item: float | None) -> list[float]:
    if aggregate is None:
        return [per_item if per_item is not None else 1.0]
    if aggregate <= 0:
        return [0.0]
    if per_item is None or per_item <= 0:
        return [aggregate]
    if aggregate / per_item > 1000:
        return [aggregate]
    out: list[float] = []
    remaining = float(aggregate)
    while remaining > 1e-9:
        take = _round6(min(float(per_item), remaining))
        out.append(take)
        remaining = _round6(remaining - take)
        if len(out) > 10000:  # pragma: no cover - guarded by the ratio check
            break
    return out or [0.0]


def _stk_item_expr_fields(eval_kw: Mapping[str, Any]) -> set[str]:
    expr = eval_kw.get("item_expr")
    if expr is None:
        return set()
    try:
        from .algebra import collect_leaf_refs, compile_expr

        compiled = compile_expr(expr)
        return {str(x.get("field") or x.get("table"))
                for x in collect_leaf_refs(compiled)
                if (x.get("field") or x.get("table"))}
    except Exception:
        return set()


def _stk_fact_keys(facts: Any) -> set[str]:
    if isinstance(facts, Mapping):
        inner = facts.get("fields")
        if isinstance(inner, Mapping) and set(facts) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
            return {str(k) for k in inner}
        return {str(k) for k in facts}
    return set()


def _stk_component_items(cand: Mapping[str, Any], item_fields: set[str],
                         fact_keys: set[str]) -> list[dict[str, Any]]:
    bid = cand.get("basket_id")
    if bid is None:
        return []
    cap = cand.get("_agg_cap") or cand.get("_per_cap")
    amounts = _stk_chunks(cand.get("_aggregate_value"), cand.get("_per_item_value"))
    extra = {name for name in item_fields if name not in fact_keys}
    items: list[dict[str, Any]] = []
    for i, amt in enumerate(amounts):
        item: dict[str, Any] = {
            "item_id": f"{bid}-{i + 1}",
            "amount": _stk_format_amount(float(amt), cap),
            "basket_id": bid,
        }
        for name in sorted(extra):
            item[name] = _stk_format_amount(float(amt), cap)
        items.append(item)
    return items


def _stk_public_component(cand: Mapping[str, Any]) -> dict[str, Any]:
    per_v = cand.get("_per_item_value")
    agg_v = cand.get("_aggregate_value")
    single = cand.get("_max_single")
    sig = cand.get("_sig") or (None, None, None)
    uncapped = bool(cand.get("basket_id") is None or agg_v is None)
    return {
        "basket_id": cand.get("basket_id"),
        "exception_id": cand.get("exception_id"),
        "exception_ids": list(cand.get("exception_ids") or []),
        "label": cand.get("label") or "",
        "cycle_mode": cand.get("cycle_mode"),
        "per_item_cap": per_v,
        "per_item_cap_value": per_v,
        "aggregate_cap": agg_v,
        "aggregate_cap_value": agg_v,
        "per_item_max": single,
        "max_single": single,
        "max_single_transaction": single,
        "aggregate_capacity": agg_v,
        "capacity": agg_v if agg_v is not None else "UNBOUNDED",
        "capacity_status": "UNBOUNDED" if agg_v is None else "FINITE",
        "unbounded": agg_v is None,
        "uncapped": uncapped,
        "kind": sig[0], "currency": sig[1], "unit": sig[2],
        "cap": (cand.get("_agg_cap") or cand.get("_per_cap")),
        "per_item_cap_expr": cand.get("_per_expr"),
        "aggregate_cap_expr": cand.get("_agg_expr"),
        "witness_total": None, "witness_headroom": None, "witness_cap_value": None,
    }


def _stk_probe_candidates(prog: RuleProgram, payload: Mapping[str, Any],
                          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    branches = {str(b.get("node_id")): b for b in (payload.get("branches") or [])
                if isinstance(b, Mapping)}
    basket_entries = {str(b.get("basket_id")): b for b in (payload.get("baskets") or [])
                      if isinstance(b, Mapping)}
    candidates: list[dict[str, Any]] = []
    by_basket: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []
    notes: list[str] = []
    if prog.base_rule == "ALLOW" and not payload.get("winning_node_id"):
        # Un-overridden base ALLOW is an uncapped permission, exactly
        # like a basketless ALLOW exception. An active winning
        # exception (allow or deny) means the base rule does not govern.
        if str(payload.get("outcome") or "") == "ALLOW" \
                and str(payload.get("verdict") or "") == "COMPLIANT_CERTIFIED" \
                and not payload.get("errors"):
            candidates.append({
                "exception_id": prog.program_id,
                "exception_ids": [prog.program_id],
                "basket_id": None, "label": "base_rule", "cycle_mode": None,
                "_per_item_value": None, "_aggregate_value": None, "_max_single": None,
                "_per_cap": None, "_agg_cap": None, "_per_expr": None, "_agg_expr": None,
                "_sig": (None, None, None),
            })
        elif str(payload.get("outcome") or "") == "ALLOW":
            excluded.append({"exception_id": prog.program_id, "basket_id": None,
                             "reason": f"base_rule_uncertified:{payload.get('verdict')}",
                             "status": "NEEDS_REVIEW", "capacity": None})
    for _depth, exc in prog.iter_exceptions():
        if exc.effect != "ALLOW":
            continue
        branch = branches.get(exc.exception_id)
        base_excl = {"exception_id": exc.exception_id, "basket_id": exc.basket_id}
        if branch is None:
            excluded.append({**base_excl, "reason": "missing_branch",
                             "status": "NEEDS_REVIEW", "capacity": None})
            continue
        bstatus = str(branch.get("status") or "")
        if bstatus == "needs_review":
            # Uncertified guard leaf: distinct from a guard that is false.
            excluded.append({**base_excl, "reason": f"guard_uncertified:{branch.get('reason')}",
                             "status": "NEEDS_REVIEW", "capacity": None})
            continue
        if bstatus != "active":
            excluded.append({**base_excl, "reason": f"branch_{bstatus}:{branch.get('reason')}",
                             "status": "INACTIVE", "capacity": 0.0})
            continue
        if str(branch.get("outcome_effect") or "") != "ALLOW":
            excluded.append({**base_excl,
                             "reason": f"descendant_overrides_to_{branch.get('outcome_effect')}",
                             "status": "INACTIVE", "capacity": 0.0})
            continue
        if exc.basket_id is None:
            cand = {
                "exception_id": exc.exception_id, "exception_ids": [exc.exception_id],
                "basket_id": None, "label": exc.label, "cycle_mode": None,
                "_per_item_value": None, "_aggregate_value": None, "_max_single": None,
                "_per_cap": None, "_agg_cap": None, "_per_expr": None, "_agg_expr": None,
                "_sig": (None, None, None),
            }
            candidates.append(cand)
            continue
        basket = prog.basket_by_id(exc.basket_id)
        entry = basket_entries.get(exc.basket_id) or {}
        per_sub = entry.get("per_item") if isinstance(entry.get("per_item"), Mapping) else None
        agg_sub = entry.get("aggregate") if isinstance(entry.get("aggregate"), Mapping) else None
        per_cap = per_sub.get("cap") if per_sub else None
        agg_cap = agg_sub.get("cap") if agg_sub else None
        if basket is not None and basket.per_item_cap is not None and per_cap is None:
            excluded.append({**base_excl, "reason": "per_item_cap_unresolved",
                             "status": "NEEDS_REVIEW", "capacity": None})
            continue
        if basket is not None and basket.aggregate_cap is not None and agg_cap is None:
            excluded.append({**base_excl, "reason": "aggregate_cap_unresolved",
                             "status": "NEEDS_REVIEW", "capacity": None})
            continue
        per_v = _round6(float(per_cap["value"])) if isinstance(per_cap, Mapping) else None
        agg_v = _round6(float(agg_cap["value"])) if isinstance(agg_cap, Mapping) else None
        if (per_v is not None and per_v < 0) or (agg_v is not None and agg_v < 0):
            excluded.append({**base_excl, "reason": "negative_cap",
                             "status": "NEEDS_REVIEW", "capacity": 0.0,
                             "note": "negative cap clamped to zero capacity; no negative witness"})
            notes.append(f"basket {exc.basket_id}: negative cap -> zero capacity, excluded")
            continue
        per_sig = _stk_cap_sig(per_cap)
        agg_sig = _stk_cap_sig(agg_cap)
        if per_cap is not None and agg_cap is not None and per_sig != agg_sig:
            excluded.append({**base_excl, "reason": "per_item_aggregate_kind_mismatch",
                             "status": "NEEDS_REVIEW", "capacity": None})
            continue
        sig = agg_sig if agg_cap is not None else per_sig
        cand = {
            "exception_id": exc.exception_id, "exception_ids": [exc.exception_id],
            "basket_id": exc.basket_id,
            "label": (basket.label if basket else "") or exc.label,
            "cycle_mode": basket.cycle_mode if basket else None,
            "_per_item_value": per_v, "_aggregate_value": agg_v,
            "_max_single": per_v if per_v is not None else agg_v,
            "_per_cap": dict(per_cap) if isinstance(per_cap, Mapping) else None,
            "_agg_cap": dict(agg_cap) if isinstance(agg_cap, Mapping) else None,
            "_per_expr": basket.per_item_cap if basket else None,
            "_agg_expr": basket.aggregate_cap if basket else None,
            "_sig": sig,
        }
        existing = by_basket.get(exc.basket_id)
        if existing is not None:
            # Shared basket_id: one capacity pool, counted once.
            existing["exception_ids"].append(exc.exception_id)
            notes.append(f"basket {exc.basket_id}: shared by {existing['exception_ids']}, counted once")
            continue
        by_basket[exc.basket_id] = cand
        candidates.append(cand)
    return candidates, excluded, notes


def _stk_verify(prog: RuleProgram, facts: Any, items: list[dict[str, Any]],
                subset: Sequence[Mapping[str, Any]], valid_as_of: str | None,
                filed_as_of: str | None, eval_kw: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    claimed_baskets = [c["basket_id"] for c in subset if c.get("basket_id") is not None]
    claimed_exceptions: list[str] = []
    for c in subset:
        claimed_exceptions.extend(c.get("exception_ids") or [])
    counts: dict[str, int] = {}
    for it in items:
        if it.get("basket_id") is not None:
            counts[str(it["basket_id"])] = counts.get(str(it["basket_id"]), 0) + 1
    try:
        trace = evaluate_program(
            prog, facts, items=[dict(i) for i in items],
            valid_as_of=valid_as_of, filed_as_of=filed_as_of, **dict(eval_kw))
        payload = trace.payload
    except Exception as exc:
        return False, {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                       "outcome": None, "verdict": None,
                       "witness_mode": "single_call_strong"}
    by_basket = {str(b.get("basket_id")): b for b in (payload.get("baskets") or [])
                 if isinstance(b, Mapping)}
    by_branch = {str(b.get("node_id")): b for b in (payload.get("branches") or [])
                 if isinstance(b, Mapping)}
    basket_details: dict[str, Any] = {}
    baskets_ok = True
    for bid in claimed_baskets:
        entry = by_basket.get(str(bid)) or {}
        basket_details[str(bid)] = {
            "status": entry.get("status"), "breached": bool(entry.get("breached")),
            "cap_value": entry.get("cap_value"), "total": entry.get("total"),
            "headroom": entry.get("headroom"),
            "item_count": counts.get(str(bid), 0),
        }
        if entry.get("status") != "ok" or entry.get("breached") \
                or counts.get(str(bid), 0) < 1:
            baskets_ok = False
    branch_details: dict[str, Any] = {}
    branches_ok = True
    for eid in claimed_exceptions:
        br = by_branch.get(str(eid)) or {}
        branch_details[str(eid)] = {"status": br.get("status"),
                                    "outcome_effect": br.get("outcome_effect")}
        if br.get("status") != "active" or str(br.get("outcome_effect") or "") != "ALLOW":
            branches_ok = False
    ok = bool(payload.get("outcome") == "ALLOW"
              and payload.get("verdict") == "COMPLIANT_CERTIFIED"
              and baskets_ok and branches_ok
              and not payload.get("errors"))
    mode = "single_call_strong" if claimed_baskets else "uncapped_no_items"
    return ok, {
        "ok": ok, "outcome": payload.get("outcome"), "verdict": payload.get("verdict"),
        "winning_basket_id": payload.get("winning_basket_id"),
        "winning_node_id": payload.get("winning_node_id"),
        "baskets": basket_details, "branches": branch_details,
        "witness_mode": mode, "errors": payload.get("errors") or [],
    }


def _stk_subset_sort_key(subset: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    agg_unbounded = any(c.get("_aggregate_value") is None for c in subset)
    agg_sum = sum(float(c["_aggregate_value"]) for c in subset
                  if c.get("_aggregate_value") is not None)
    per_unbounded = any(c.get("_max_single") is None for c in subset)
    per_max = max((float(c["_max_single"]) for c in subset
                   if c.get("_max_single") is not None), default=0.0)
    ids = tuple(str(c.get("basket_id") or c.get("exception_id")) for c in subset)
    return (1 if agg_unbounded else 0, agg_sum, 1 if per_unbounded else 0,
            per_max, len(subset), ids)


def _stk_make_path(subset: Sequence[Mapping[str, Any]], items: list[dict[str, Any]],
                   detail: Mapping[str, Any], valid_as_of: str | None) -> dict[str, Any]:
    components: list[dict[str, Any]] = []
    for cand in subset:
        comp = _stk_public_component(cand)
        bid = cand.get("basket_id")
        if bid is not None:
            det = (detail.get("baskets") or {}).get(str(bid)) or {}
            comp["witness_total"] = det.get("total")
            comp["witness_headroom"] = det.get("headroom")
            comp["witness_cap_value"] = det.get("cap_value")
            comp["headroom"] = det.get("headroom")
        components.append(comp)
    agg_unbounded = any(c.get("_aggregate_value") is None for c in subset)
    agg_total = None if agg_unbounded else _round6(sum(
        float(c["_aggregate_value"]) for c in subset if c.get("_aggregate_value") is not None))
    per_unbounded = any(c.get("_max_single") is None for c in subset)
    per_max = None if per_unbounded else _round6(max(
        float(c["_max_single"]) for c in subset if c.get("_max_single") is not None))
    sig = subset[0].get("_sig") or (None, None, None) if subset else (None, None, None)
    basket_ids = [c["basket_id"] for c in subset if c.get("basket_id") is not None]
    exception_ids: list[str] = []
    for c in subset:
        exception_ids.extend(c.get("exception_ids") or [])
    uncapped = any(comp["uncapped"] for comp in components)
    sub_witnesses: dict[str, Any] = {}
    for cand in subset:
        key = str(cand.get("basket_id") or f"basketless:{cand.get('exception_id')}")
        sub_witnesses[key] = [dict(i) for i in items
                              if str(i.get("basket_id")) == key] \
            if cand.get("basket_id") is not None else []
    heads = {str(c["basket_id"]): c.get("headroom") for c in components
             if c.get("basket_id") is not None}
    caps = {str(c["basket_id"]): {
        "per_item_cap": c.get("per_item_cap"), "aggregate_cap": c.get("aggregate_cap"),
        "cap": c.get("cap"), "witness_total": c.get("witness_total"),
        "headroom": c.get("headroom"), "cap_value": c.get("witness_cap_value"),
    } for c in components if c.get("basket_id") is not None}
    path_key = "+".join(str(b) for b in basket_ids) or "+".join(exception_ids)
    return {
        "path_id": path_key,
        "basket_ids": basket_ids, "baskets": list(basket_ids),
        "exception_ids": exception_ids,
        "components": components, "per_basket": components,
        "size": len(subset), "basket_count": len(basket_ids),
        "per_item_max": per_max, "per_item_capacity": per_max,
        "max_single_transaction": per_max,
        "aggregate_capacity": agg_total, "aggregate_max": agg_total,
        "stacked_capacity": agg_total, "total_capacity": agg_total,
        "max_capacity": agg_total,
        "capacity": agg_total if agg_total is not None else "UNBOUNDED",
        "capacity_status": "UNBOUNDED" if agg_total is None else "FINITE",
        "unbounded": agg_total is None,
        "unbounded_aggregate": agg_total is None,
        "uncapped": uncapped,
        "kind": sig[0], "currency": sig[1], "unit": sig[2],
        "items": [dict(i) for i in items],
        "witness_items": [dict(i) for i in items],
        "witness": [dict(i) for i in items],
        "sub_witnesses": sub_witnesses,
        "witness_mode": detail.get("witness_mode") or "single_call_strong",
        "verified": True, "verification": detail,
        "valid_as_of": valid_as_of,
        "caps": caps, "headrooms": heads, "heads": dict(heads),
    }


def _stk_path_agg_key(path: Mapping[str, Any] | None) -> float:
    if not path:
        return 0.0
    return math.inf if path.get("aggregate_capacity") is None else float(path["aggregate_capacity"])


def _stk_path_per_key(path: Mapping[str, Any] | None) -> float:
    if not path:
        return 0.0
    return math.inf if path.get("per_item_max") is None else float(path["per_item_max"])


def _stk_compute_regime(cfg: Mapping[str, Any], valid_as_of: str | None) -> dict[str, Any]:
    prog: RuleProgram = cfg["prog"]
    facts = cfg["facts"]
    filed = cfg["filed_as_of"]
    eval_kw: dict[str, Any] = dict(cfg["eval_kw"])
    probe_items = [{"item_id": f"__probe_{b.basket_id}", "amount": 0,
                    "basket_id": b.basket_id} for b in prog.baskets]
    try:
        probe = evaluate_program(prog, facts, items=probe_items,
                                 valid_as_of=valid_as_of, filed_as_of=filed, **eval_kw)
        payload = probe.payload
    except Exception as exc:
        return {
            "valid_as_of": valid_as_of, "filed_as_of": filed, "status": "NEEDS_REVIEW",
            "paths": [], "best_path": None, "candidates": [],
            "excluded": [{"exception_id": None, "basket_id": None,
                          "reason": f"probe_failed:{type(exc).__name__}:{exc}",
                          "status": "NEEDS_REVIEW", "capacity": None}],
            "notes": [f"probe evaluation failed closed: {type(exc).__name__}: {exc}"],
            "verification_count": 0, "truncated": False,
            "probe_outcome": None, "probe_verdict": None,
        }
    candidates, excluded, notes = _stk_probe_candidates(prog, payload)
    unresolved = any(e.get("status") == "NEEDS_REVIEW" for e in excluded)
    item_fields = _stk_item_expr_fields(eval_kw)
    fact_keys = _stk_fact_keys(facts)
    for cand in candidates:
        cand["_items"] = _stk_component_items(cand, item_fields, fact_keys)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for cand in candidates:
        groups.setdefault(tuple(cand.get("_sig") or (None, None, None)), []).append(cand)
    subsets: list[tuple[dict[str, Any], ...]] = []
    for group in groups.values():
        n = len(group)
        if n <= 12:
            combos: list[tuple[int, ...]] = []
            for r in range(1, n + 1):
                combos.extend(itertools.combinations(range(n), r))
        else:
            seen_idx: set[tuple[int, ...]] = set()

            def _add_idx(idxs: tuple[int, ...]) -> None:
                key = tuple(sorted(idxs))
                if key and key not in seen_idx:
                    seen_idx.add(key)
                    combos.append(key)

            combos = []
            for i in range(n):
                _add_idx((i,))
            for i, j in itertools.combinations(range(n), 2):
                _add_idx((i, j))
            _add_idx(tuple(range(n)))
            for i in range(n):
                _add_idx(tuple(k for k in range(n) if k != i))
            by_agg = sorted(range(n), key=lambda i: (
                group[i].get("_aggregate_value") is None,
                group[i].get("_aggregate_value") or 0.0), reverse=True)
            for k in range(3, n + 1):
                _add_idx(tuple(by_agg[:k]))
        for combo in combos:
            if len(combo) == 1 and not cfg.get("include_singles", True):
                continue
            subsets.append(tuple(group[i] for i in combo))
    subsets.sort(key=_stk_subset_sort_key, reverse=True)
    paths: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    verifications = 0
    truncated = False
    max_paths: int | None = cfg.get("max_paths")
    max_verifications: int = int(cfg.get("max_verifications") or 0)
    for subset in subsets:
        if max_paths is not None and len(paths) >= max_paths:
            truncated = True
            break
        if verifications >= max_verifications:
            truncated = True
            break
        verifications += 1
        items: list[dict[str, Any]] = []
        for cand in subset:
            items.extend(dict(i) for i in (cand.get("_items") or []))
        ok, detail = _stk_verify(prog, facts, items, subset, valid_as_of, filed, eval_kw)
        if not ok:
            if len(rejected) < 8:
                rejected.append({
                    "basket_ids": [c.get("basket_id") for c in subset],
                    "exception_ids": [e for c in subset for e in (c.get("exception_ids") or [])],
                    "outcome": detail.get("outcome"), "verdict": detail.get("verdict"),
                    "error": detail.get("error"),
                    "baskets": detail.get("baskets"),
                })
            continue
        paths.append(_stk_make_path(subset, items, detail, valid_as_of))
    paths.sort(key=lambda p: (_stk_path_agg_key(p), _stk_path_per_key(p), p.get("size") or 0),
               reverse=True)
    uncertain = unresolved or any(r.get("verdict") == "NEEDS_REVIEW" for r in rejected)
    if paths:
        status = "NEEDS_REVIEW" if uncertain else "OK"
    else:
        status = "NEEDS_REVIEW" if uncertain else "NO_ALLOW_PATH"
    if truncated:
        notes.append("subset search truncated by budget; results are the best verified so far")
    return {
        "valid_as_of": valid_as_of, "filed_as_of": filed, "status": status,
        "paths": paths, "best_path": paths[0] if paths else None,
        "candidates": [_stk_public_component(c) for c in candidates],
        "excluded": excluded, "notes": notes, "rejected": rejected,
        "verification_count": verifications, "truncated": truncated,
        "probe_outcome": payload.get("outcome"), "probe_verdict": payload.get("verdict"),
        "unresolved": unresolved,
    }


def _stk_regime_summary(regime: Mapping[str, Any]) -> dict[str, Any]:
    best = regime.get("best_path") or {}
    agg = best.get("aggregate_capacity") if best else None
    has_path = bool(regime.get("best_path"))
    return {
        "valid_as_of": regime.get("valid_as_of"), "filed_as_of": regime.get("filed_as_of"),
        "status": regime.get("status"),
        "max_capacity": agg if has_path else (None if regime.get("status") == "NEEDS_REVIEW" else 0.0),
        "capacity": (agg if agg is not None else "UNBOUNDED") if has_path
                    else (None if regime.get("status") == "NEEDS_REVIEW" else 0.0),
        "per_item_max": best.get("per_item_max") if has_path else 0.0,
        "unbounded": bool(best.get("unbounded")) if has_path else False,
        "uncapped": bool(best.get("uncapped")) if has_path else False,
        "path_count": len(regime.get("paths") or []),
        "best_basket_ids": best.get("basket_ids") or [],
        "best_path_id": best.get("path_id"),
        "verified": has_path,
    }


def _stk_build_alerts(cfg: Mapping[str, Any], regimes: Sequence[Mapping[str, Any]],
                      cache: dict[str | None, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    prog: RuleProgram = cfg["prog"]
    anchor_val: float | None = cfg.get("anchor_value")
    anchor_sig = cfg.get("anchor_sig")

    def _capacity_at(date_iso: str) -> dict[str, Any]:
        hit = cache.get(date_iso)
        if hit is None:
            hit = _stk_compute_regime(cfg, date_iso)
            cache[date_iso] = hit
        return hit

    temporal: list[dict[str, Any]] = []
    seen_t: set[tuple[str, str]] = set()
    for w in prog.temporal_windows:
        if not w.valid_to:
            continue
        post = _shift_iso(w.valid_to, 1)
        if not post:
            continue
        key = (w.window_id, post)
        if key in seen_t:
            continue
        seen_t.add(key)
        r_in = _capacity_at(w.valid_to)
        r_post = _capacity_at(post)
        agg_in = _stk_path_agg_key(r_in.get("best_path"))
        agg_post = _stk_path_agg_key(r_post.get("best_path"))
        per_in = _stk_path_per_key(r_in.get("best_path"))
        per_post = _stk_path_per_key(r_post.get("best_path"))
        if agg_in > agg_post or per_in > per_post:
            both_finite = math.isfinite(agg_in) and math.isfinite(agg_post)
            temporal.append({
                "code": "TEMPORAL_ARBITRAGE",
                "type": "TEMPORAL_ARBITRAGE",
                "alert_type": "TEMPORAL_ARBITRAGE",
                "kind": "temporary_window_leakage",
                "window_id": w.window_id,
                "date_in_window": w.valid_to,
                "in_window_date": w.valid_to,
                "valid_to": w.valid_to,
                "post_snapback_date": post,
                "date_after_window": post,
                "capacity_in_window": (agg_in if math.isfinite(agg_in) else "UNBOUNDED"),
                "max_capacity_in_window": (agg_in if math.isfinite(agg_in) else "UNBOUNDED"),
                "capacity_post_snapback": (agg_post if math.isfinite(agg_post) else "UNBOUNDED"),
                "max_capacity_post_snapback": (agg_post if math.isfinite(agg_post) else "UNBOUNDED"),
                "per_item_max_in_window": (per_in if math.isfinite(per_in) else "UNBOUNDED"),
                "per_item_max_post_snapback": (per_post if math.isfinite(per_post) else "UNBOUNDED"),
                "delta": _round6(agg_in - agg_post) if both_finite else None,
                "excess": _round6(agg_in - agg_post) if both_finite else None,
                "capacity_delta": _round6(agg_in - agg_post) if both_finite else None,
                "basket_ids_in_window": (r_in.get("best_path") or {}).get("basket_ids") or [],
                "basket_ids_post_snapback": (r_post.get("best_path") or {}).get("basket_ids") or [],
                "message": (f"window {w.window_id}: capacity at {w.valid_to} "
                            f"({agg_in}) exceeds capacity at {post} ({agg_post})"),
            })
    stacking: list[dict[str, Any]] = []
    seen_s: dict[tuple[Any, ...], dict[str, Any]] = {}
    subtrees = _stk_subtree_ids(prog)
    for regime in regimes:
        best = regime.get("best_path")
        if not best:
            continue
        agg = best.get("aggregate_capacity")
        comps = best.get("components") or []
        finite_aggs = [float(c["aggregate_cap_value"]) for c in comps
                       if isinstance(c.get("aggregate_cap_value"), (int, float))]
        sig = (best.get("kind"), best.get("currency"), best.get("unit"))

        def _sig_ok() -> bool:
            if anchor_sig is None:
                return True
            return tuple(anchor_sig) == tuple(sig) or anchor_sig[0] is None \
                or sig[0] is None

        def _add_stacking(alert: dict[str, Any]) -> None:
            # Dedupe identical stacking alerts across probe dates by
            # (code, basket_ids, capacity); first date is representative.
            key = (alert.get("code"), tuple(alert.get("basket_ids") or []),
                   alert.get("capacity"))
            kept = seen_s.get(key)
            if kept is None:
                seen_s[key] = alert
                stacking.append(alert)
                return
            seen_on = kept.setdefault("also_on_dates", [])
            seen_date = alert.get("valid_as_of")
            if seen_date and seen_date != kept.get("valid_as_of") \
                    and seen_date not in seen_on:
                seen_on.append(seen_date)

        if anchor_val is not None and _sig_ok() and (agg is None or float(agg) > anchor_val):
            _add_stacking({
                "code": "STACKING_EXCEEDS_ANCHOR", "type": "STACKING_EXCEEDS_ANCHOR",
                "alert_type": "STACKING_EXCEEDS_ANCHOR",
                "kind": "basket_stacking_loophole", "loophole": True,
                "valid_as_of": regime.get("valid_as_of"),
                "anchor_threshold": anchor_val, "anchor": anchor_val,
                "root_threshold": anchor_val,
                "stacked_capacity": agg if agg is not None else "UNBOUNDED",
                "capacity": agg if agg is not None else "UNBOUNDED",
                "excess": _round6(float(agg) - anchor_val) if agg is not None else None,
                "basket_ids": best.get("basket_ids") or [],
                "exception_ids": best.get("exception_ids") or [],
                "path_id": best.get("path_id"),
                "message": f"stacked capacity {agg} exceeds anchor threshold {anchor_val}",
            })
        elif len(comps) >= 2 and finite_aggs:
            anchor_imp = max(finite_aggs)
            if agg is None or float(agg) > anchor_imp:
                _add_stacking({
                    "code": "STACKING_EXCEEDS_ANCHOR", "type": "STACKING_EXCEEDS_ANCHOR",
                    "alert_type": "STACKING_EXCEEDS_ANCHOR",
                    "kind": "basket_stacking_loophole", "loophole": True,
                    "valid_as_of": regime.get("valid_as_of"),
                    "anchor_threshold": anchor_imp, "anchor": anchor_imp,
                    "implicit_anchor": True,
                    "largest_single_basket": anchor_imp,
                    "stacked_capacity": agg if agg is not None else "UNBOUNDED",
                    "capacity": agg if agg is not None else "UNBOUNDED",
                    "excess": _round6(float(agg) - anchor_imp) if agg is not None else None,
                    "basket_ids": best.get("basket_ids") or [],
                    "exception_ids": best.get("exception_ids") or [],
                    "path_id": best.get("path_id"),
                    "message": f"stacking {best.get('basket_ids')} totals {agg}, "
                               f"above the largest single basket {anchor_imp}",
                })
        cand_by_basket = {str(c.get("basket_id")): c
                          for c in (regime.get("candidates") or [])
                          if c.get("basket_id") is not None}
        for comp in comps:
            for eid in (comp.get("exception_ids") or []):
                for anc_id, subtree in subtrees.items():
                    if eid == anc_id or eid not in subtree:
                        continue
                    anc_exc = prog.find_exception(anc_id)
                    if anc_exc is None or anc_exc.basket_id is None:
                        continue
                    anc_cand = cand_by_basket.get(str(anc_exc.basket_id))
                    anc_agg = anc_cand.get("aggregate_capacity") if anc_cand else None
                    if not isinstance(anc_agg, (int, float)):
                        continue
                    desc = [c for c in comps
                            if any(e in subtree and e != anc_id
                                   for e in (c.get("exception_ids") or []))]
                    if not desc:
                        continue
                    desc_agg_vals = [c.get("aggregate_cap_value") for c in desc]
                    desc_unbounded = any(v is None for v in desc_agg_vals)
                    desc_sum = None if desc_unbounded else _round6(sum(float(v) for v in desc_agg_vals))
                    if desc_unbounded or desc_sum > float(anc_agg):
                        _add_stacking({
                            "code": "STACKING_EXCEEDS_ANCHOR", "type": "STACKING_EXCEEDS_ANCHOR",
                            "alert_type": "STACKING_EXCEEDS_ANCHOR",
                            "kind": "basket_stacking_loophole", "loophole": True,
                            "valid_as_of": regime.get("valid_as_of"),
                            "anchor_basket_id": anc_exc.basket_id,
                            "anchor_exception_id": anc_id,
                            "anchor_threshold": float(anc_agg), "anchor": float(anc_agg),
                            "descendant_basket_ids": [c.get("basket_id") for c in desc],
                            "stacked_capacity": desc_sum if desc_sum is not None else "UNBOUNDED",
                            "capacity": desc_sum if desc_sum is not None else "UNBOUNDED",
                            "path_capacity": agg if agg is not None else "UNBOUNDED",
                            "excess": _round6(desc_sum - float(anc_agg)) if desc_sum is not None else None,
                            "basket_ids": best.get("basket_ids") or [],
                            "exception_ids": best.get("exception_ids") or [],
                            "path_id": best.get("path_id"),
                            "message": f"descendant baskets under {anc_id} stack to "
                                       f"{desc_sum}, above ancestor basket "
                                       f"{anc_exc.basket_id} cap {anc_agg}",
                        })
    return temporal + stacking, temporal, stacking


def _stk_only_maximal(paths: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    def _keys(p: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(str(c.get("basket_id") or c.get("exception_id"))
                         for c in (p.get("components") or []))

    keyed = [(p, _keys(p)) for p in paths]
    return [p for p, k in keyed
            if not any(k < other for _q, other in keyed)]


def _stk_run(cfg: dict[str, Any], only_maximal: bool) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str | None, dict[str, Any]]]:
    dates = _stk_regime_dates(cfg)
    regimes = [_stk_compute_regime(cfg, d) for d in dates]
    cache: dict[str | None, dict[str, Any]] = {r.get("valid_as_of"): r for r in regimes}
    alerts_all, temporal_alerts, stacking_alerts = _stk_build_alerts(cfg, regimes, cache)
    if cfg.get("explicit_date") is not None or cfg.get("explicit_dates") is not None:
        main = regimes[0] if regimes else _stk_compute_regime(cfg, None)
        if cfg.get("explicit_dates") is not None and len(regimes) > 1:
            main = max(regimes, key=lambda r: (
                _stk_path_agg_key(r.get("best_path")), _stk_path_per_key(r.get("best_path"))))
    else:
        main = max(regimes, key=lambda r: (
            _stk_path_agg_key(r.get("best_path")), _stk_path_per_key(r.get("best_path")))) \
            if regimes else _stk_compute_regime(cfg, None)
    paths = list(main.get("paths") or [])
    if only_maximal:
        paths = _stk_only_maximal(paths)
    return main, paths, alerts_all, temporal_alerts, stacking_alerts, cache


def find_stacking_paths(program, facts=None, *, fields=None, valid_as_of=None,
                        as_of=None, filed_as_of=None, anchor_threshold=None,
                        root_threshold=None, threshold=None, max_paths=64,
                        include_singles=True, only_maximal=False, dates=None,
                        **eval_kw) -> list[dict[str, Any]]:
    """Enumerate verified basket-stacking paths at $0.

    Signature (frozen): find_stacking_paths(program, facts=None, *,
    fields=None, valid_as_of=None, as_of=None, filed_as_of=None,
    anchor_threshold=None, root_threshold=None, threshold=None,
    max_paths=64, include_singles=True, only_maximal=False, dates=None,
    **eval_kw), where eval_kw passes tables_reconciliation, item_expr,
    derived_specs, holes, struck_spans, temporal_rules, docs through
    to evaluate_program. ``program`` is a RuleProgram or raw dict;
    ``facts`` maps names to grounded records or bare values.

    Returns a list of path dicts for the best regime (the requested
    date, or the highest-capacity regime date when none is given),
    ordered by descending aggregate capacity. Path-dict keys:
    path_id, basket_ids, baskets, exception_ids, components, size,
    basket_count, per_item_max, per_item_capacity,
    max_single_transaction, aggregate_capacity, aggregate_max,
    stacked_capacity, total_capacity, max_capacity, capacity (numeric
    or "UNBOUNDED"), unbounded, uncapped, kind, currency, unit, items,
    witness_items, witness, sub_witnesses, witness_mode, verified,
    verification, valid_as_of, caps, headrooms. Every returned path
    verified in one evaluate_program call: outcome ALLOW, verdict
    COMPLIANT_CERTIFIED, every claimed basket ok/not breached, every
    claimed branch active with subtree outcome ALLOW. The returned
    list also carries .alerts/.regimes/.max_capacity/.capacity/
    .unbounded/.valid_as_of/.best_path attributes.
    """
    cfg = _stk_setup(program, facts, fields, valid_as_of, as_of, filed_as_of,
                     anchor_threshold, root_threshold, threshold, dates,
                     max_paths, eval_kw, None)
    cfg["include_singles"] = bool(include_singles)
    main, paths, alerts_all, temporal_alerts, stacking_alerts, _cache = \
        _stk_run(cfg, bool(only_maximal))
    out = _StackingPathList(paths)
    best = paths[0] if paths else None
    out.alerts = alerts_all
    out.temporal_alerts = temporal_alerts
    out.loophole_alerts = stacking_alerts
    out.regimes = [_stk_regime_summary(r) for r in _stk_run_regimes(cfg, _cache)]
    out.max_capacity = best.get("aggregate_capacity") if best else \
        (None if main.get("status") == "NEEDS_REVIEW" else 0.0)
    out.capacity = best.get("capacity") if best else out.max_capacity
    out.unbounded = bool(best.get("unbounded")) if best else False
    out.valid_as_of = main.get("valid_as_of")
    out.best_path = best
    return out


def _stk_run_regimes(cfg: Mapping[str, Any],
                     cache: Mapping[str | None, Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    dates = _stk_regime_dates(cfg)
    return [cache[d] for d in dates if d in cache]


def solve_max_capacity(program, facts=None, *, fields=None, valid_as_of=None,
                       as_of=None, filed_as_of=None, anchor_threshold=None,
                       root_threshold=None, threshold=None, max_paths=64,
                       include_singles=True, dates=None, **eval_kw) -> dict[str, Any]:
    """Maximum permitted transfer/debt capacity under stacking, at $0.

    Signature (frozen): solve_max_capacity(program, facts=None, *,
    fields=None, valid_as_of=None, as_of=None, filed_as_of=None,
    anchor_threshold=None, root_threshold=None, threshold=None,
    max_paths=64, include_singles=True, dates=None, **eval_kw), where
    eval_kw passes tables_reconciliation, item_expr, derived_specs,
    holes, struck_spans, temporal_rules, docs through to
    evaluate_program. ``program`` is a RuleProgram or raw dict;
    ``facts`` maps names to grounded records or bare values.

    Result keys: ok, status, verified, program_id, solve_version,
    valid_as_of, dates_evaluated, capacity, max_capacity,
    aggregate_capacity, stacked_capacity, total_capacity,
    capacity_status, unbounded, uncapped, per_item_max,
    max_single_transaction, kind, currency, unit, baskets, basket_ids,
    path, paths, stacking_paths, components, per_basket, basket_caps,
    headrooms, heads, witness_items, witness, items,
    anchor_threshold, alerts, temporal_alerts, loophole_alerts,
    regimes, temporal_regimes, candidates, excluded, notes, cost_usd.
    UNBOUNDED placement: per-basket components carry unbounded=True
    with aggregate_capacity None; the top level mirrors this as
    capacity="UNBOUNDED", max_capacity=None, unbounded=True when the
    best verified stack is aggregate-uncapped. Finite stacks report
    numeric capacity. NEEDS_REVIEW (unresolved cap, uncertified guard,
    probe failure) never claims a numeric capacity for the affected
    pool. Temporal alerts fire per window when capacity on the last
    in-window date exceeds capacity at valid_to + 1 day; stacking
    alerts fire when a verified multi-basket stack exceeds the anchor
    threshold (explicit, else the largest single basket, else an
    ancestor basket cap over its descendant stack).
    """
    cfg = _stk_setup(program, facts, fields, valid_as_of, as_of, filed_as_of,
                     anchor_threshold, root_threshold, threshold, dates,
                     max_paths, eval_kw, None)
    cfg["include_singles"] = bool(include_singles)
    main, paths, alerts_all, temporal_alerts, stacking_alerts, cache = \
        _stk_run(cfg, False)
    best = paths[0] if paths else None
    status = str(main.get("status") or "NO_ALLOW_PATH")
    agg = best.get("aggregate_capacity") if best else None
    if best and agg is not None:
        capacity: Any = agg
        capacity_status = "FINITE"
    elif best:
        capacity = "UNBOUNDED"
        capacity_status = "UNBOUNDED"
    elif status == "NEEDS_REVIEW":
        capacity = None
        capacity_status = "NEEDS_REVIEW"
    else:
        capacity = 0.0
        capacity_status = "ZERO"
    per_max = best.get("per_item_max") if best else (None if status == "NEEDS_REVIEW" else 0.0)
    notes: list[str] = []
    for regime in _stk_run_regimes(cfg, cache):
        for n in (regime.get("notes") or []):
            if n not in notes:
                notes.append(str(n))
    if main.get("truncated"):
        msg = "search truncated by budget in the selected regime"
        if msg not in notes:
            notes.append(msg)
    regimes = [_stk_regime_summary(r) for r in _stk_run_regimes(cfg, cache)]
    return {
        "ok": best is not None,
        "status": status,
        "verified": best is not None,
        "program_id": cfg["prog"].program_id,
        "solve_version": SOLVE_VERSION,
        "valid_as_of": main.get("valid_as_of"),
        "as_of": main.get("valid_as_of"),
        "filed_as_of": main.get("filed_as_of"),
        "dates_evaluated": [r.get("valid_as_of") for r in _stk_run_regimes(cfg, cache)],
        "capacity": capacity,
        "capacity_status": capacity_status,
        "max_capacity": agg if best else capacity,
        "aggregate_capacity": agg if best else (None if status == "NEEDS_REVIEW" else 0.0),
        "stacked_capacity": agg if best else (None if status == "NEEDS_REVIEW" else 0.0),
        "total_capacity": agg if best else (None if status == "NEEDS_REVIEW" else 0.0),
        "unbounded": bool(best.get("unbounded")) if best else False,
        "uncapped": bool(best.get("uncapped")) if best else False,
        "per_item_max": per_max,
        "per_item_capacity": per_max,
        "max_single_transaction": per_max,
        "kind": best.get("kind") if best else None,
        "currency": best.get("currency") if best else None,
        "unit": best.get("unit") if best else None,
        "baskets": (best or {}).get("basket_ids") or [],
        "basket_ids": (best or {}).get("basket_ids") or [],
        "path": best,
        "best_path": best,
        "paths": paths,
        "stacking_paths": paths,
        "components": (best or {}).get("components") or [],
        "per_basket": (best or {}).get("components") or [],
        "basket_caps": (best or {}).get("caps") or {},
        "headrooms": (best or {}).get("headrooms") or {},
        "heads": (best or {}).get("headrooms") or {},
        "witness_items": (best or {}).get("witness_items") or [],
        "witness": (best or {}).get("witness_items") or [],
        "items": (best or {}).get("witness_items") or [],
        "witness_mode": best.get("witness_mode") if best else None,
        "anchor_threshold": cfg.get("anchor_value"),
        "alerts": alerts_all,
        "temporal_alerts": temporal_alerts,
        "loophole_alerts": stacking_alerts,
        "regimes": regimes,
        "temporal_regimes": regimes,
        "candidates": main.get("candidates") or [],
        "excluded": main.get("excluded") or [],
        "rejected": main.get("rejected") or [],
        "notes": notes,
        "cost_usd": 0.0,
    }
