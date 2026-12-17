"""common module (split from qleric/solve.py; see __init__)."""
from __future__ import annotations

import copy
import datetime as _dt
import json
import math
from typing import Any, Mapping
from ..algebra import AlgebraError, _typed_value, evaluate


SOLVE_VERSION = "1.0"
SOLVE_UNDERSPECIFIED = "SOLVE_UNDERSPECIFIED"
SOLVE_MAX_POINTS = 10_000

_NUMERIC_KINDS = frozenset({"money", "number", "pct", "dur"})
_TYPED_KINDS = _NUMERIC_KINDS | {"date", "bool", "str"}

class SolveError(ValueError):
    """Raised when a counterfactual/sweep/cliff request is ill-typed (fail-closed)."""

    def __init__(self, message: str, *, code: str = SOLVE_UNDERSPECIFIED) -> None:
        super().__init__(message)
        self.code = code


def _fail(message: str) -> SolveError:
    return SolveError(message)


def _prog_threshold_ast(prog: Any) -> Any:
    pred = getattr(prog, "predicate", None)
    if isinstance(pred, Mapping):
        return pred.get("threshold_ast")
    return getattr(pred, "threshold_ast", None)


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


def _record_is_struck(rec: Any) -> bool:
    if not isinstance(rec, Mapping):
        return False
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
    if overrides is not None and type(overrides) is not dict and not isinstance(overrides, Mapping):
        raise _fail(f"overrides must be a mapping, got {type(overrides).__name__}")
    if deltas is not None and type(deltas) is not dict and not isinstance(deltas, Mapping):
        raise _fail(f"deltas must be a mapping, got {type(deltas).__name__}")
    raw: Any = facts if facts is not None else {}
    if (type(raw) is dict or isinstance(raw, Mapping)) and (type(raw.get("fields")) is dict or isinstance(raw.get("fields"), Mapping)) \
            and set(raw) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
        raw = raw["fields"]
    if type(raw) is not dict and not isinstance(raw, Mapping):
        raise _fail(f"facts must be a mapping, got {type(raw).__name__}")
    if shallow:
        records = {str(k): (v if (type(v) is dict or isinstance(v, Mapping)) and "value" in v
                            else _wrap_record(v))
                   for k, v in raw.items()}
    else:
        records = {str(k): _wrap_record(v) for k, v in raw.items()}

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
