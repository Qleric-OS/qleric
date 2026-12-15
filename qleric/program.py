"""Compositional rule-exception-basket programs: pure-data AST + compiler.

Leg 39.1. Typed, JSON-portable nodes for nested legal/financial rules of the form
"prohibited unless Exception E, capped at the greater of $X and Y% of
Metric M as measured before giving effect to E, provided Condition C
holds as of Date D":

* ``base_rule``: ``ALLOW`` | ``DENY`` | ``REQUIRE`` at the root.
* ``exceptions``: ordered hierarchical carve-outs (and
  carve-outs-of-carve-outs) via nesting; each carries an explicit
  ``effect``, ``condition_ids`` guards, an optional ``basket_id`` cap,
  and an optional ``temporal_window_id``.
* ``baskets``: ``per_item_cap`` and/or ``aggregate_cap`` expression
  trees over ``qleric.algebra`` plus sugar ``greater_of`` (-> ``max``),
  ``lesser_of`` (-> ``min``), and cap-only ``pct_of``
  (``[pct_expr, base_expr]`` -> ``mul``; distinct from the algebra
  ``pct_of`` ratio op). ``cycle_mode`` is required and explicit:
  ``pre_cap`` measures cap metrics before the guarded item is applied,
  ``post_cap`` measures them after. Aggregation/evaluation of baskets
  is a later slice; this compiler only validates and stores it.
* ``conditions``: boolean/comparison guard expressions over algebra.
* ``temporal_windows``: ``as_of``/``filed_as_of`` stamps plus optional
  ``valid_from``/``valid_to`` bounds, normalized through
  ``qleric.temporal.normalize_as_of``; :func:`resolve_temporal_window`
  wires a window to ``qleric.temporal.resolve_as_of``.

Fail-closed: unknown keys, duplicate ids, unresolved references,
missing ``cycle_mode``/caps/effects, and arithmetic (non-boolean)
condition roots all raise :class:`LogicError` at compile time. The
program carries only lightweight optional metadata (``predicate``
dict: ``predicate_id``/``name``/``statement``/``as_of_date``/
``threshold_ast``); legacy ``{predicate: {...}}`` fixtures are
accepted and reduced to that metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
import re
import time
from typing import Any, Iterator, Mapping, Sequence

from .algebra import (
    AlgebraError,
    collect_leaf_refs,
    compile_expr,
    evaluate_compiled,
    evaluate_derived_fields,
)

RULE_PROGRAM_VERSION = "1.0"
RULE_UNDERSPECIFIED = "RULE_UNDERSPECIFIED"

BASE_RULES = frozenset({"ALLOW", "DENY", "REQUIRE"})
CYCLE_MODES = frozenset({"pre_cap", "post_cap"})

MAX_EXCEPTION_DEPTH = 8
_MAX_EXCEPTIONS = 64
_MAX_BASKETS = 32
_MAX_CONDITIONS = 64
_MAX_WINDOWS = 32
_MAX_REFS = 16
_MAX_LABEL_LEN = 200

_BOOL_OPS = frozenset({"gt", "ge", "lt", "le", "eq", "ne", "and", "or", "not"})

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")

_PROGRAM_KEYS = frozenset({
    "program_id", "base_rule", "exceptions", "baskets", "conditions",
    "temporal_windows", "name", "statement", "as_of_date", "threshold_ast",
    "predicate_id",
})
# Flat metadata beside a rule_program fragment, plus legacy predicate
# fields accepted (and dropped) for backwards-compatible fixtures.
_PREDICATE_KEYS = (
    "predicate_id", "name", "statement", "polarity_mode", "target_entities",
    "deontic_scope", "as_of_date", "threshold_ast", "exclusion_criteria",
    "human_kappa_floor", "predicate_version",
)

__all__ = [
    "RULE_PROGRAM_VERSION",
    "RULE_UNDERSPECIFIED",
    "BASE_RULES",
    "CYCLE_MODES",
    "MAX_EXCEPTION_DEPTH",
    "LogicError",
    "RuleProgramError",
    "ConditionSpec",
    "TemporalWindowSpec",
    "BasketSpec",
    "ExceptionSpec",
    "RuleProgram",
    "compile_rule_program",
    "validate_rule_program",
    "resolve_temporal_window",
]


class LogicError(ValueError):
    """Raised when a rule program fails compile-time validation (fail-closed)."""

    def __init__(self, message: str, *, code: str = RULE_UNDERSPECIFIED) -> None:
        super().__init__(message)
        self.code = code


RuleProgramError = LogicError


# ---------------------------------------------------------------------------
# Typed nodes (pure data, JSON-portable)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConditionSpec:
    """One boolean/comparison guard over an algebra expression."""

    condition_id: str
    expr: dict[str, Any]
    label: str = ""
    temporal_window_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "expr": self.expr,
            "label": self.label,
            "temporal_window_id": self.temporal_window_id,
        }


@dataclass(frozen=True)
class TemporalWindowSpec:
    """One bitemporal resolution window for ``qleric.temporal.resolve_as_of``."""

    window_id: str
    field: dict[str, Any]
    as_of: str
    filed_as_of: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "field": dict(self.field),
            "as_of": self.as_of,
            "filed_as_of": self.filed_as_of,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "label": self.label,
        }


@dataclass(frozen=True)
class BasketSpec:
    """Per-item and/or aggregate cap with an explicit measurement cycle.

    ``sublimit_of`` names a parent basket when this basket is a
    sublimit carved out of the parent commitment (e.g. a $250M
    letter-of-credit sublimit inside a $700M revolver): items routed
    here also count against every ancestor's ``aggregate_cap`` (see
    :func:`evaluate_program`), never in place of the parent pool.
    """

    basket_id: str
    cycle_mode: str
    per_item_cap: dict[str, Any] | None = None
    aggregate_cap: dict[str, Any] | None = None
    condition_ids: tuple[str, ...] = ()
    temporal_window_id: str | None = None
    label: str = ""
    sublimit_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "label": self.label,
            "per_item_cap": self.per_item_cap,
            "aggregate_cap": self.aggregate_cap,
            "cycle_mode": self.cycle_mode,
            "conditions": list(self.condition_ids),
            "temporal_window_id": self.temporal_window_id,
            "sublimit_of": self.sublimit_of,
        }


@dataclass(frozen=True)
class ExceptionSpec:
    """One ordered carve-out; ``exceptions`` nests carve-out-of-carve-outs."""

    exception_id: str
    effect: str
    condition_ids: tuple[str, ...] = ()
    basket_id: str | None = None
    temporal_window_id: str | None = None
    exceptions: tuple["ExceptionSpec", ...] = ()
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "exception_id": self.exception_id,
            "label": self.label,
            "effect": self.effect,
            "conditions": list(self.condition_ids),
            "basket_id": self.basket_id,
            "temporal_window_id": self.temporal_window_id,
            "exceptions": [e.to_dict() for e in self.exceptions],
        }


@dataclass(frozen=True)
class RuleProgram:
    """Compiled compositional rule program with optional metadata."""

    program_id: str
    predicate: dict[str, Any] = field(default_factory=dict)
    base_rule: str = ""
    exceptions: tuple[ExceptionSpec, ...] = ()
    baskets: tuple[BasketSpec, ...] = ()
    conditions: tuple[ConditionSpec, ...] = ()
    temporal_windows: tuple[TemporalWindowSpec, ...] = ()
    # id(expr) -> (expr_ref, compiled_expr). Holding expr_ref prevents id
    # reuse; compiled program exprs are treated as immutable. compare/
    # repr excluded so equality/to_dict are unaffected.
    _expr_cache: dict[int, tuple[Any, dict[str, Any]]] = field(
        default_factory=dict, compare=False, repr=False)
    _static_refs: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicate", _compile_metadata(self.predicate))
        _validate_sublimit_links(self.baskets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_version": RULE_PROGRAM_VERSION,
            "program_id": self.program_id,
            "predicate": copy.deepcopy(self.predicate),
            "base_rule": self.base_rule,
            "exceptions": [e.to_dict() for e in self.exceptions],
            "baskets": [b.to_dict() for b in self.baskets],
            "conditions": [c.to_dict() for c in self.conditions],
            "temporal_windows": [w.to_dict() for w in self.temporal_windows],
        }

    def window_by_id(self, window_id: str) -> TemporalWindowSpec | None:
        for w in self.temporal_windows:
            if w.window_id == window_id:
                return w
        return None

    def condition_by_id(self, condition_id: str) -> ConditionSpec | None:
        for c in self.conditions:
            if c.condition_id == condition_id:
                return c
        return None

    def basket_by_id(self, basket_id: str) -> BasketSpec | None:
        for b in self.baskets:
            if b.basket_id == basket_id:
                return b
        return None

    def iter_exceptions(self) -> Iterator[tuple[int, ExceptionSpec]]:
        """Yield ``(depth, spec)`` preorder; top-level exceptions are depth 1."""

        def _walk(nodes: tuple[ExceptionSpec, ...], depth: int) -> Iterator[tuple[int, ExceptionSpec]]:
            for node in nodes:
                yield depth, node
                yield from _walk(node.exceptions, depth + 1)

        return _walk(self.exceptions, 1)

    def find_exception(self, exception_id: str) -> ExceptionSpec | None:
        for _, node in self.iter_exceptions():
            if node.exception_id == exception_id:
                return node
        return None


def resolve_temporal_window(window: TemporalWindowSpec, corpus: Any) -> dict[str, Any]:
    """Resolve one compiled window via ``qleric.temporal.resolve_as_of``."""
    from .temporal import resolve_as_of

    return resolve_as_of(corpus, dict(window.field), window.as_of,
                         filed_as_of=window.filed_as_of)


# ---------------------------------------------------------------------------
# Compiler helpers (fail-closed)
# ---------------------------------------------------------------------------

def _fail(reason: str) -> LogicError:
    return LogicError(f"{RULE_UNDERSPECIFIED}: {reason}")


def _check_id(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not _ID_RE.match(raw):
        raise _fail(f"{label} must match [A-Za-z0-9._-]{{1,64}}, got {raw!r}")
    return raw


def _check_label(raw: Any, label: str) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise _fail(f"{label} must be a string, got {type(raw).__name__}")
    out = " ".join(raw.strip().split())
    if len(out) > _MAX_LABEL_LEN:
        raise _fail(f"{label} exceeds {_MAX_LABEL_LEN} chars")
    return out


def _check_effect(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or raw.strip().upper() not in BASE_RULES:
        raise _fail(f"{label} must be one of {sorted(BASE_RULES)}, got {raw!r}")
    return raw.strip().upper()


def _check_date(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise _fail(f"{label} must be a date string, got {raw!r}")
    from .temporal import normalize_as_of

    try:
        return normalize_as_of(raw)
    except ValueError:
        raise _fail(f"{label} must be a parseable date, got {raw!r}") from None


def _compile_metadata(raw: Any) -> dict[str, Any]:
    """Lightweight optional ``RuleProgram.predicate`` metadata dict.

    Keeps only ``predicate_id``/``name``/``statement``/``as_of_date``/
    ``threshold_ast``. Legacy predicate dicts and objects with
    ``to_dict()`` (old PredicateSpec) are reduced to those keys; all
    other legacy fields are dropped, never validated.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        if hasattr(raw, "to_dict"):
            raw = raw.to_dict()
        else:
            raise _fail(f"predicate metadata must be an object, got {type(raw).__name__}")
    if not isinstance(raw, Mapping):
        raise _fail(f"predicate metadata must be an object, got {type(raw).__name__}")
    out: dict[str, Any] = {}
    if raw.get("predicate_id") is not None:
        out["predicate_id"] = _check_id(raw.get("predicate_id"), "predicate_id")
    for key in ("name", "statement"):
        val = raw.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            raise _fail(f"predicate {key} must be a string, got {type(val).__name__}")
        collapsed = " ".join(val.strip().split())
        if collapsed:
            out[key] = collapsed
    if raw.get("as_of_date") is not None:
        out["as_of_date"] = _check_date(raw.get("as_of_date"), "predicate as_of_date")
    thr = raw.get("threshold_ast")
    if thr is not None:
        if not isinstance(thr, dict):
            raise _fail(f"predicate threshold_ast must be an algebra expression object, got {type(thr).__name__}")
        try:
            out["threshold_ast"] = compile_expr(thr)
        except AlgebraError as e:
            raise _fail(f"predicate threshold_ast is not algebra-compatible: {e}") from e
    return out


def _node_dict(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _fail(f"{label} must be a JSON object/dict, got {type(raw).__name__}")
    return raw


def _unknown_keys(raw: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise _fail(f"{label} has unknown keys {sorted(unknown)}")


def _check_list(raw: Any, label: str, cap: int) -> list[Any]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail(f"{label} must be a list, got {type(raw).__name__}")
    if len(raw) > cap:
        raise _fail(f"{label} exceeds {cap} entries")
    return raw


def _check_ref_list(raw: Any, label: str, *, known: frozenset[str] | set[str]) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise _fail(f"{label} must be a list of id references, got {type(raw).__name__}")
    if len(raw) > _MAX_REFS:
        raise _fail(f"{label} exceeds {_MAX_REFS} references")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        ref = _check_id(item, f"{label} reference")
        if ref in seen:
            raise _fail(f"{label} duplicates reference {ref!r}")
        if ref not in known:
            raise _fail(f"{label} references unknown id {ref!r}")
        seen.add(ref)
        out.append(ref)
    return tuple(out)


def _check_ref(raw: Any, label: str, *, known: frozenset[str] | set[str]) -> str | None:
    if raw is None:
        return None
    ref = _check_id(raw, label)
    if ref not in known:
        raise _fail(f"{label} references unknown id {ref!r}")
    return ref


def _claim_id(raw_id: str, seen: set[str], label: str) -> None:
    if raw_id in seen:
        raise _fail(f"duplicate {label} id {raw_id!r}")
    seen.add(raw_id)


def _sublimit_maps(baskets: Any) -> tuple[dict[str, tuple[str, ...]], dict[str, frozenset[str]]]:
    """(ancestors, descendants) per basket from ``sublimit_of`` links.

    Ancestors are ordered parent-first up to the root commitment.
    Unknown parents and cycles (including self-reference) fail closed
    with :class:`LogicError` at compile time.
    """
    basket_list = list(baskets or ())
    by_id: dict[str, Any] = {}
    for b in basket_list:
        bid = getattr(b, "basket_id", None)
        if bid is not None:
            by_id[str(bid)] = b
    ancestors: dict[str, tuple[str, ...]] = {}
    for b in basket_list:
        bid = str(getattr(b, "basket_id", ""))
        chain: list[str] = []
        seen = {bid}
        cur = getattr(b, "sublimit_of", None)
        while cur is not None:
            cur_s = str(cur)
            if cur_s in seen:
                raise _fail(
                    f"basket {bid!r} sublimit_of cycle detected at {cur_s!r}")
            parent = by_id.get(cur_s)
            if parent is None:
                raise _fail(
                    f"basket {bid!r} sublimit_of references unknown id {cur_s!r}")
            seen.add(cur_s)
            chain.append(cur_s)
            cur = getattr(parent, "sublimit_of", None)
        ancestors[bid] = tuple(chain)
    descendants: dict[str, set[str]] = {bid: set() for bid in by_id}
    for bid, chain in ancestors.items():
        for anc in chain:
            descendants.setdefault(anc, set()).add(bid)
    return ancestors, {k: frozenset(v) for k, v in descendants.items()}


def _validate_sublimit_links(baskets: Any) -> None:
    """Fail closed on dangling or cyclic ``sublimit_of`` links."""
    if any(getattr(b, "sublimit_of", None) is not None for b in (baskets or ())):
        _sublimit_maps(baskets)


def _expand_cap_sugar(node: Any, label: str) -> Any:
    """Expand basket-cap sugar (``greater_of``/``lesser_of``/cap ``pct_of``)."""
    if not isinstance(node, dict):
        return node
    keys = set(node)
    if keys == {"greater_of"} or keys == {"lesser_of"}:
        sugar = next(iter(keys))
        args = node[sugar]
        if not isinstance(args, list) or not args:
            raise _fail(f"{label}: {sugar} requires a non-empty list of expressions")
        return {"op": "max" if sugar == "greater_of" else "min",
                "args": [_expand_cap_sugar(a, label) for a in args]}
    if keys == {"pct_of"}:
        val = node["pct_of"]
        if isinstance(val, dict):
            if set(val) - {"pct", "percent", "of", "base"}:
                raise _fail(f"{label}: pct_of object form takes 'pct'/'percent' and 'of'/'base'")
            pct = val.get("pct", val.get("percent"))
            base = val.get("of", val.get("base"))
            if pct is None or base is None:
                raise _fail(f"{label}: pct_of object form requires a pct and a base expression")
        elif isinstance(val, list) and len(val) == 2:
            pct, base = val
        else:
            raise _fail(f"{label}: pct_of requires [pct_expr, base_expr] or {{pct, of}}")
        # Cap sugar means "pct of base" (a product), unlike algebra pct_of.
        return {"op": "mul", "args": [_expand_cap_sugar(pct, label),
                                       _expand_cap_sugar(base, label)]}
    out = dict(node)
    if isinstance(out.get("args"), list):
        out["args"] = [_expand_cap_sugar(a, label) for a in out["args"]]
    for key in ("cond", "then", "else"):
        if key in out:
            out[key] = _expand_cap_sugar(out[key], label)
    if len(out) == 1:
        only = next(iter(out))
        if isinstance(out[only], list):
            out[only] = [_expand_cap_sugar(a, label) for a in out[only]]
        elif isinstance(out[only], dict):
            out[only] = _expand_cap_sugar(out[only], label)
    return out


def _compile_cap_expr(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _fail(f"{label} must be an algebra expression object, got {type(raw).__name__}")
    try:
        compiled = compile_expr(_expand_cap_sugar(raw, label))
    except AlgebraError as e:
        raise _fail(f"{label} is not algebra-compatible: {e}") from e
    if compiled.get("op") in _BOOL_OPS:
        raise _fail(f"{label} must be a numeric cap expression, got boolean op {compiled.get('op')!r}")
    if "const" in compiled and (compiled["const"] is None or isinstance(compiled["const"], bool)):
        raise _fail(f"{label} must be a numeric cap expression, got const {compiled['const']!r}")
    return compiled


def _compile_condition_expr(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _fail(f"{label} must be an algebra expression object, got {type(raw).__name__}")
    try:
        compiled = compile_expr(raw)
    except AlgebraError as e:
        raise _fail(f"{label} is not algebra-compatible: {e}") from e
    if compiled.get("op") in _BOOL_OPS:
        return compiled
    if "const" in compiled and isinstance(compiled["const"], bool):
        return compiled
    if "field" in compiled or "table" in compiled:
        return compiled
    raise _fail(f"{label} must be a boolean/comparison guard, got {compiled!r}")


def _compile_window(raw: Any, seen: set[str]) -> TemporalWindowSpec:
    node = _node_dict(raw, "temporal_windows entry")
    _unknown_keys(node, frozenset({
        "window_id", "field", "as_of", "filed_as_of", "valid_from", "valid_to", "label",
    }), "temporal window")
    window_id = _check_id(node.get("window_id"), "temporal window window_id")
    _claim_id(window_id, seen, "temporal window")
    field_raw = node.get("field")
    if isinstance(field_raw, str):
        if not field_raw.strip():
            raise _fail("temporal window field must be a non-empty name or field object")
        field: dict[str, Any] = {"name": field_raw.strip()}
    elif isinstance(field_raw, dict):
        if not isinstance(field_raw.get("name"), str) or not field_raw.get("name", "").strip():
            raise _fail("temporal window field object requires a non-empty 'name'")
        field = dict(field_raw)
    else:
        raise _fail(f"temporal window field must be a name or field object, got {field_raw!r}")
    as_of = _check_date(node.get("as_of"), "temporal window as_of")
    filed_raw = node.get("filed_as_of")
    filed_as_of = _check_date(filed_raw, "temporal window filed_as_of") if filed_raw is not None else None
    from_raw = node.get("valid_from")
    valid_from = _check_date(from_raw, "temporal window valid_from") if from_raw is not None else None
    to_raw = node.get("valid_to")
    valid_to = _check_date(to_raw, "temporal window valid_to") if to_raw is not None else None
    if valid_from is not None and valid_to is not None and valid_from > valid_to:
        raise _fail(f"temporal window {window_id!r}: valid_from {valid_from} after valid_to {valid_to}")
    return TemporalWindowSpec(
        window_id=window_id,
        field=field,
        as_of=as_of,
        filed_as_of=filed_as_of,
        valid_from=valid_from,
        valid_to=valid_to,
        label=_check_label(node.get("label"), "temporal window label"),
    )


def _compile_condition(raw: Any, seen: set[str], window_ids: set[str]) -> ConditionSpec:
    node = _node_dict(raw, "conditions entry")
    _unknown_keys(node, frozenset({
        "condition_id", "expr", "label", "temporal_window_id",
    }), "condition")
    condition_id = _check_id(node.get("condition_id"), "condition condition_id")
    _claim_id(condition_id, seen, "condition")
    if "expr" not in node:
        raise _fail(f"condition {condition_id!r} requires an 'expr' boolean/comparison guard")
    return ConditionSpec(
        condition_id=condition_id,
        expr=_compile_condition_expr(node["expr"], f"condition {condition_id!r} expr"),
        label=_check_label(node.get("label"), "condition label"),
        temporal_window_id=_check_ref(
            node.get("temporal_window_id"), "condition temporal_window_id", known=window_ids),
    )


def _compile_basket(
    raw: Any,
    seen: set[str],
    condition_ids: set[str],
    window_ids: set[str],
) -> BasketSpec:
    node = _node_dict(raw, "baskets entry")
    _unknown_keys(node, frozenset({
        "basket_id", "label", "per_item_cap", "aggregate_cap", "cycle_mode",
        "conditions", "temporal_window_id", "sublimit_of",
    }), "basket")
    basket_id = _check_id(node.get("basket_id"), "basket basket_id")
    _claim_id(basket_id, seen, "basket")
    cycle_raw = node.get("cycle_mode")
    if not isinstance(cycle_raw, str) or cycle_raw.strip().lower() not in CYCLE_MODES:
        raise _fail(
            f"basket {basket_id!r} requires explicit cycle_mode one of "
            f"{sorted(CYCLE_MODES)}, got {cycle_raw!r}")
    per_item = node.get("per_item_cap")
    aggregate = node.get("aggregate_cap")
    if per_item is None and aggregate is None:
        raise _fail(f"basket {basket_id!r} requires at least one of per_item_cap/aggregate_cap")
    sublimit_raw = node.get("sublimit_of")
    sublimit_of = (
        _check_id(sublimit_raw, f"basket {basket_id!r} sublimit_of")
        if sublimit_raw is not None else None)
    return BasketSpec(
        basket_id=basket_id,
        cycle_mode=cycle_raw.strip().lower(),
        per_item_cap=(
            _compile_cap_expr(per_item, f"basket {basket_id!r} per_item_cap")
            if per_item is not None else None),
        aggregate_cap=(
            _compile_cap_expr(aggregate, f"basket {basket_id!r} aggregate_cap")
            if aggregate is not None else None),
        condition_ids=_check_ref_list(
            node.get("conditions"), f"basket {basket_id!r} conditions", known=condition_ids),
        temporal_window_id=_check_ref(
            node.get("temporal_window_id"), f"basket {basket_id!r} temporal_window_id",
            known=window_ids),
        sublimit_of=sublimit_of,
        label=_check_label(node.get("label"), "basket label"),
    )


def _compile_exception(
    raw: Any,
    *,
    depth: int,
    seen: set[str],
    condition_ids: set[str],
    basket_ids: set[str],
    window_ids: set[str],
    counter: list[int],
) -> ExceptionSpec:
    if depth > MAX_EXCEPTION_DEPTH:
        raise _fail(f"exception nesting exceeds depth {MAX_EXCEPTION_DEPTH}")
    counter[0] += 1
    if counter[0] > _MAX_EXCEPTIONS:
        raise _fail(f"exceptions exceed {_MAX_EXCEPTIONS} nodes")
    node = _node_dict(raw, "exceptions entry")
    _unknown_keys(node, frozenset({
        "exception_id", "label", "effect", "conditions", "basket_id",
        "temporal_window_id", "exceptions",
    }), "exception")
    exception_id = _check_id(node.get("exception_id"), "exception exception_id")
    _claim_id(exception_id, seen, "exception")
    if "effect" not in node:
        raise _fail(f"exception {exception_id!r} requires an explicit effect (ALLOW | DENY | REQUIRE)")
    nested_raw = _check_list(node.get("exceptions"), f"exception {exception_id!r} exceptions",
                             _MAX_EXCEPTIONS)
    return ExceptionSpec(
        exception_id=exception_id,
        effect=_check_effect(node.get("effect"), f"exception {exception_id!r} effect"),
        condition_ids=_check_ref_list(
            node.get("conditions"), f"exception {exception_id!r} conditions",
            known=condition_ids),
        basket_id=_check_ref(
            node.get("basket_id"), f"exception {exception_id!r} basket_id", known=basket_ids),
        temporal_window_id=_check_ref(
            node.get("temporal_window_id"), f"exception {exception_id!r} temporal_window_id",
            known=window_ids),
        exceptions=tuple(
            _compile_exception(
                child, depth=depth + 1, seen=seen, condition_ids=condition_ids,
                basket_ids=basket_ids, window_ids=window_ids, counter=counter)
            for child in nested_raw),
        label=_check_label(node.get("label"), "exception label"),
    )


# ---------------------------------------------------------------------------
# Compiler entry points
# ---------------------------------------------------------------------------

def compile_rule_program(raw: Any) -> RuleProgram:
    """Validate a raw dict into a ``RuleProgram``; fail closed.

    Accepts the canonical ``{program_id, predicate, base_rule, ...}``
    shape, a clean flat shape (``statement``/``as_of_date``/
    ``threshold_ast`` beside ``base_rule``), flat fields beside a
    ``rule_program`` fragment, or an already-compiled ``to_dict()``
    payload (recompilation is idempotent). Predicate metadata is
    optional and reduced by :func:`_compile_metadata`.
    """
    if isinstance(raw, RuleProgram):
        return raw
    if not isinstance(raw, dict):
        raise _fail(f"rule program must be a JSON object/dict, got {type(raw).__name__}")
    work: dict[str, Any] = dict(raw)
    frag = work.pop("rule_program", None)
    if frag is not None:
        if not isinstance(frag, dict):
            raise _fail(f"rule_program must be a JSON object/dict, got {type(frag).__name__}")
        merged: dict[str, Any] = dict(frag)
        for key in (*_PROGRAM_KEYS, "program_version", "predicate"):
            if key in work:
                merged[key] = work.pop(key)
        if any(key in work for key in _PREDICATE_KEYS):
            # Flat top-level predicate fields win over an embedded copy.
            merged.pop("predicate", None)
        work = {**work, **merged}
    predicate_present = "predicate" in work
    if predicate_present:
        predicate_raw = work.pop("predicate")
        if any(key in work for key in _PREDICATE_KEYS):
            raise _fail("'predicate' object and flat predicate fields are ambiguous; send one")
    else:
        predicate_raw = {key: work.pop(key) for key in _PREDICATE_KEYS if key in work}
    version = work.pop("program_version", None)
    if version is not None and version != RULE_PROGRAM_VERSION:
        raise _fail(f"unsupported program_version {version!r}")
    unknown = set(work) - _PROGRAM_KEYS
    if unknown:
        raise _fail(f"rule program has unknown keys {sorted(unknown)}")
    metadata = _compile_metadata(predicate_raw)
    program_id = _check_id(work.get("program_id", metadata.get("predicate_id")), "program_id")
    if "base_rule" not in work:
        raise _fail("base_rule is required (ALLOW | DENY | REQUIRE)")
    base_rule = _check_effect(work.get("base_rule"), "base_rule")

    seen_windows: set[str] = set()
    windows = tuple(
        _compile_window(w, seen_windows)
        for w in _check_list(work.get("temporal_windows"), "temporal_windows", _MAX_WINDOWS))
    seen_conditions: set[str] = set()
    conditions = tuple(
        _compile_condition(c, seen_conditions, seen_windows)
        for c in _check_list(work.get("conditions"), "conditions", _MAX_CONDITIONS))
    seen_baskets: set[str] = set()
    baskets = tuple(
        _compile_basket(b, seen_baskets, seen_conditions, seen_windows)
        for b in _check_list(work.get("baskets"), "baskets", _MAX_BASKETS))
    # Parent refs may point at later-declared baskets; validate the
    # whole link graph (unknown ids, self-loops, cycles) now that every
    # basket id is known.
    _validate_sublimit_links(baskets)
    seen_exceptions: set[str] = set()
    counter = [0]
    exceptions = tuple(
        _compile_exception(
            e, depth=1, seen=seen_exceptions, condition_ids=seen_conditions,
            basket_ids=seen_baskets, window_ids=seen_windows, counter=counter)
        for e in _check_list(work.get("exceptions"), "exceptions", _MAX_EXCEPTIONS))

    return RuleProgram(
        program_id=program_id,
        predicate=metadata,
        base_rule=base_rule,
        exceptions=exceptions,
        baskets=baskets,
        conditions=conditions,
        temporal_windows=windows,
    )


def validate_rule_program(raw: Any) -> dict[str, Any]:
    """Non-raising validation: {ok, code, reason, program?}."""
    try:
        program = compile_rule_program(raw)
    except LogicError as e:
        return {"ok": False, "code": e.code, "reason": str(e)}
    except ValueError as e:
        return {"ok": False, "code": RULE_UNDERSPECIFIED, "reason": str(e)}
    return {"ok": True, "code": "RULE_OK", "reason": "", "program": program.to_dict()}

# ---------------------------------------------------------------------------
# Slice 39.2: deterministic $0 evaluator, ProgramTrace
# ---------------------------------------------------------------------------
# Structural bottom-up evaluation over the slice-1 AST above: nested
# carve-outs override their parent only when their own guards hold,
# later active siblings override earlier ones, and every declared
# branch is recorded. Basket caps/items and condition guards resolve
# through qleric.algebra (fail-closed unit/currency/scale checks).
# Bitemporal gating uses each node's TemporalWindowSpec bounds against
# (valid_as_of, filed_as_of), defaulting to the window's own stamps;
# a lapsed newer window snaps back to the next active older candidate.
# Metric caps require the slice-1 cycle_mode: pre_cap reads cap metrics
# from base facts (before derived specs and item overrides), post_cap
# reads caller-supplied post-effect facts; a post_cap metric derived
# from the basket's own items raises ProgramCycleError.

PROGRAM_TRACE_VERSION = "1.0"
PROGRAM_CYCLE = "PROGRAM_CYCLE"
PROGRAM_VERDICTS = frozenset({
    "COMPLIANT_CERTIFIED", "BREACHED", "NEEDS_REVIEW", "CONDITIONAL",
})
_BRANCH_STATUSES = frozenset({
    "active", "inactive", "superseded", "needs_review", "excluded_struck",
})
_ITEM_RESERVED = frozenset({"item_id", "id", "name", "amount", "value", "basket_id",
                            "struck", "active", "scale", "kind"})
_ITEM_META_KEYS = frozenset({"item_id", "id", "name", "doc_id", "page_number",
                             "unit_id", "section_id", "verbatim", "struck",
                             "active", "scale", "kind", "basket_id", "source"})


class ProgramCycleError(LogicError):
    """Unresolved cyclic basket/metric dependency (fail-closed)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=PROGRAM_CYCLE)


def _jsonable(v: Any) -> Any:
    try:
        return json.loads(json.dumps(v, default=str))
    except (TypeError, ValueError):
        return str(v)


def _is_struck_record(rec: Any) -> bool:
    if not isinstance(rec, Mapping):
        return False
    s = rec.get("struck")
    if s is True or (isinstance(s, str) and s.strip().lower() in ("true", "yes", "struck", "exclude")):
        return True
    return str(rec.get("decision") or "") in ("STRUCK", "EXCLUDED_STRUCK")


def _wrap_record(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping) and "value" in value:
        rec = copy.deepcopy(dict(value))
        if "grounded" not in rec:
            rec["grounded"] = rec.get("value") is not None
        rec.setdefault("source", "fact")
        return rec
    return {"value": copy.deepcopy(value), "grounded": True, "source": "fact"}


def _normalize_holes(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, bool):
        return [{"reason": "blocking_holes_asserted"}] if raw else []
    if isinstance(raw, int):
        return [{"reason": "blocking_hole"} for _ in range(max(0, raw))]
    if isinstance(raw, Mapping):
        inner = raw.get("blocking_holes", raw.get("holes", raw.get("items")))
        if isinstance(inner, list):
            return _normalize_holes(inner)
        return [dict(raw)] if raw else []
    if isinstance(raw, (list, tuple)):
        out: list[dict[str, Any]] = []
        for h in raw:
            if isinstance(h, Mapping):
                out.append({k: _jsonable(v) for k, v in dict(h).items()})
            else:
                out.append({"reason": str(h)})
        return out
    return [{"reason": str(raw)}]


class _Ctx:
    def __init__(self, prog: RuleProgram, fields: dict[str, dict[str, Any]], *,
                 base_fields: dict[str, dict[str, Any]], tables: Any,
                 valid_as_of: str | None, filed_as_of: str | None,
                 holes: list[dict[str, Any]], docs_by_id: dict[str, Any] | None,
                 temporal_rules: dict[str, list[dict[str, Any]]],
                 static_condition_refs: frozenset[str],
                 items: list[dict[str, Any]] | None = None,
                 summary_only: bool = False) -> None:
        self.summary_only = summary_only
        self.prog = prog
        self.fields = fields
        self.base_fields = base_fields
        self.tables = tables if isinstance(tables, dict) else None
        self.valid_as_of = valid_as_of
        self.filed_as_of = filed_as_of
        self.holes = holes
        self.docs_by_id = docs_by_id
        self.temporal_rules = temporal_rules
        self.static_condition_refs = static_condition_refs
        self.items = list(items) if items else []
        self.branches: list[dict[str, Any]] = []
        self.basket_results: list[dict[str, Any]] = []
        self.superseded: list[dict[str, Any]] = []
        self.excluded_struck: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.leaves: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.condition_entries: list[dict[str, Any]] = []
        self._condition_cache: dict[str, tuple[bool | None, dict[str, Any]]] = {}
        self._window_cache: dict[tuple[str | None, str], tuple[bool, str, dict[str, Any]]] = {}
        if any(getattr(b, "sublimit_of", None) is not None for b in prog.baskets):
            self.sublimit_ancestors, self.sublimit_descendants = _sublimit_maps(prog.baskets)
        else:
            self.sublimit_ancestors: dict[str, tuple[str, ...]] = {}
            self.sublimit_descendants: dict[str, frozenset[str]] = {}

    def error(self, code: str, reason: str, node_id: str | None = None) -> None:
        entry = {"code": code, "reason": reason}
        if node_id:
            entry["node_id"] = node_id
        if entry not in self.errors:
            self.errors.append(entry)

    def add_leaf(self, resolved: Mapping[str, Any],
                 fields: Mapping[str, Any]) -> None:
        kind = str(resolved.get("kind") or "field")
        ref = str(resolved.get("ref") or "")
        if not ref:
            return
        key = (kind, ref, json.dumps(resolved.get("raw_value"), default=str, sort_keys=True))
        if key in self.leaves:
            return
        rec = fields.get(ref) or {}
        if kind == "table":
            rec = fields.get(ref.split(".", 1)[0]) or {}
        self.leaves[key] = {
            "kind": kind, "ref": ref,
            "raw_value": _jsonable(resolved.get("raw_value")),
            "parsed": _jsonable(resolved.get("parsed")),
            "unit": resolved.get("unit"), "currency": resolved.get("currency"),
            "doc_id": rec.get("doc_id"), "page_number": rec.get("page_number"),
            "unit_id": rec.get("unit_id") or rec.get("unit"),
            "section_id": rec.get("section_id"),
            "verbatim": (str(rec.get("verbatim"))[:300] if rec.get("verbatim") else None),
        }

    def eval_expr(self, expr: Any, fields: dict[str, dict[str, Any]] | None = None
                  ) -> tuple[dict[str, Any] | None, str | None]:
        use_fields = fields if fields is not None else self.fields
        try:
            cache = self.prog._expr_cache
            hit = cache.get(id(expr))
            if hit is not None and hit[0] is expr:
                compiled = hit[1]
            else:
                compiled = compile_expr(expr)
                if len(cache) > 512:
                    cache.clear()
                cache[id(expr)] = (expr, compiled)
            res = evaluate_compiled(compiled, use_fields,
                                    tables_reconciliation=self.tables,
                                    light=self.summary_only)
        except AlgebraError as e:
            return None, str(e)
        if not self.summary_only:
            for r in res.get("resolved_operands") or []:
                self.add_leaf(r, use_fields)
        return res, None


def _normalize_doc_entries(docs: Any) -> list[tuple[str, Any]]:
    """Accept Document | CorpusGraph | {id: Document} | sequence shapes."""
    from .ingest.types import Document

    if isinstance(docs, Document):
        return [("doc_0", docs)]
    if hasattr(docs, "ordered_doc_ids") and hasattr(docs, "docs"):
        out: list[tuple[str, Any]] = []
        for did in docs.ordered_doc_ids:
            cdoc = docs.docs[did]
            out.append((str(did), cdoc.doc))
        return out
    if isinstance(docs, dict):
        return [(str(k), v) for k, v in docs.items() if isinstance(v, Document)]
    out = []
    if isinstance(docs, (list, tuple)):
        for i, entry in enumerate(docs):
            if isinstance(entry, Document):
                out.append((f"doc_{i}", entry))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2 \
                    and isinstance(entry[1], Document):
                out.append((str(entry[0]), entry[1]))
            elif isinstance(entry, dict) and isinstance(
                    entry.get("doc", entry.get("document")), Document):
                out.append((str(entry.get("doc_id", entry.get("id", f"doc_{i}"))),
                            entry.get("doc", entry.get("document"))))
    return out


def _doc_map(docs: Any) -> dict[str, Any] | None:
    if docs is None:
        return None
    try:
        return dict(_normalize_doc_entries(docs))
    except Exception:
        return {}


def _prescan_docs(ctx: _Ctx) -> None:
    """With docs supplied: drop struck / unlocated leaves before evaluation."""
    if not ctx.docs_by_id:
        return
    from .grounding import locate

    try:
        from .struck import _span_is_struck
    except Exception:
        _span_is_struck = None  # type: ignore[assignment]
    for name in list(ctx.fields):
        rec = ctx.fields[name]
        verb, doc_id = rec.get("verbatim"), rec.get("doc_id")
        doc = ctx.docs_by_id.get(str(doc_id)) if doc_id else None
        if doc is None or not verb:
            continue
        struck = False
        if _span_is_struck is not None:
            try:
                struck = bool(_span_is_struck(doc, str(verb)))
            except Exception:
                struck = False
        if struck:
            ctx.excluded_struck.append({
                "ref": name, "doc_id": doc_id, "page_number": rec.get("page_number"),
                "unit_id": rec.get("unit_id"), "verbatim": str(verb)[:300],
                "source": "docs_struck_scan",
            })
            del ctx.fields[name]
            ctx.base_fields.pop(name, None)
            continue
        try:
            loc = locate(str(verb), doc.pages, exact=True)
        except Exception:
            loc = None
        if not loc:
            ctx.error("UNGROUNDED_LEAF", f"leaf {name!r} verbatim not located in doc {doc_id!r}", name)
            rec = dict(rec)
            rec["grounded"] = False
            ctx.fields[name] = rec
    for idx, item in enumerate(getattr(ctx, "items", None) or []):
        if not isinstance(item, dict):
            continue
        verb, doc_id = item.get("verbatim"), item.get("doc_id")
        doc = ctx.docs_by_id.get(str(doc_id)) if doc_id else None
        if doc is None or not verb:
            continue
        iid = _item_id_of(item, idx)
        struck = False
        if _span_is_struck is not None:
            try:
                struck = bool(_span_is_struck(doc, str(verb)))
            except Exception:
                struck = False
        if struck:
            ctx.excluded_struck.append({
                "ref": iid, "source": "docs_struck_scan_item",
                "basket_id": item.get("basket_id"), "doc_id": doc_id,
                "page_number": item.get("page_number"),
                "verbatim": str(verb)[:300],
            })
            item["struck"] = True
            continue
        try:
            loc = locate(str(verb), doc.pages, exact=True)
        except Exception:
            loc = None
        if not loc:
            ctx.error("UNGROUNDED_ITEM",
                      f"basket item {iid!r} verbatim not located in doc {doc_id!r}", iid)
            ctx.excluded_struck.append({
                "ref": iid, "source": "docs_unlocated_item",
                "basket_id": item.get("basket_id"), "doc_id": doc_id,
                "page_number": item.get("page_number"),
                "verbatim": str(verb)[:300],
            })
            item["struck"] = True


def _window_candidates(ctx: _Ctx, window_id: str | None, node_id: str) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    if window_id:
        win = ctx.prog.window_by_id(window_id)
        if win is not None:
            cands.append({"candidate_id": window_id, "valid_from": win.valid_from,
                          "valid_to": win.valid_to, "filed_at": win.filed_as_of,
                          "as_of": win.as_of, "filed_as_of": win.filed_as_of})
    for key in {node_id, window_id or ""} - {""}:
        for r in ctx.temporal_rules.get(key) or []:
            cands.append({
                "candidate_id": str(r.get("candidate_id") or r.get("window_id")
                                    or f"temporal:{len(cands)}"),
                "valid_from": r.get("valid_from"), "valid_to": r.get("valid_to"),
                "filed_at": r.get("filed_at", r.get("filed_as_of")),
                "as_of": r.get("as_of"), "filed_as_of": r.get("filed_as_of", r.get("filed_at")),
            })
    return cands


def _window_gate(ctx: _Ctx, window_id: str | None, node_id: str
                 ) -> tuple[bool, str, dict[str, Any]]:
    key = (window_id, node_id)
    hit = ctx._window_cache.get(key)
    if hit is not None:
        return hit
    result = _window_gate_uncached(ctx, window_id, node_id)
    ctx._window_cache[key] = result
    return result


def _window_gate_uncached(ctx: _Ctx, window_id: str | None, node_id: str
                 ) -> tuple[bool, str, dict[str, Any]]:
    """Bitemporal gate. Returns (active, state, meta).

    state in active | inactive | conflict | missing_date. Eval dates
    default per candidate: caller (valid_as_of, filed_as_of), then the
    candidate window's own as_of/filed stamps. Bounds are inclusive;
    a lapsed newer candidate snaps back to the next active older one.
    """
    cands = _window_candidates(ctx, window_id, node_id)
    meta: dict[str, Any] = {"window_id": window_id, "valid_from": None, "valid_to": None,
                            "filed_at": None, "valid_as_of": ctx.valid_as_of,
                            "filed_as_of": ctx.filed_as_of, "reason": "unbounded"}
    if not cands:
        return True, "active", meta
    evaluated = []
    for cand in cands:
        eff_valid = ctx.valid_as_of or cand.get("as_of")
        eff_filed = ctx.filed_as_of or cand.get("filed_as_of") or cand.get("filed_at")
        vf, vt, fa = cand.get("valid_from"), cand.get("valid_to"), cand.get("filed_at")
        if (vf or vt) and not eff_valid:
            active, reason = False, "missing_eval_date"
        elif vf and eff_valid and eff_valid < vf:
            active, reason = False, "before_valid_from"
        elif vt and eff_valid and eff_valid > vt:
            active, reason = False, "after_valid_to"
        elif fa and eff_filed and eff_filed < fa:
            active, reason = False, "not_yet_filed"
        else:
            active, reason = True, "active"
        evaluated.append((cand, active, reason, eff_valid, eff_filed))
    actives = [e for e in evaluated if e[1]]
    if not actives:
        for cand, _act, reason, _ev, _ef in evaluated:
            ctx.superseded.append({"node_id": node_id, "candidate_id": cand.get("candidate_id"),
                                   "reason": reason})
        cand0, _act0, reason0, ev0, ef0 = evaluated[0]
        meta.update({"candidate_id": cand0.get("candidate_id"),
                     "valid_from": cand0.get("valid_from"), "valid_to": cand0.get("valid_to"),
                     "filed_at": cand0.get("filed_at"),
                     "valid_as_of": ev0, "filed_as_of": ef0, "reason": reason0})
        if reason0 == "missing_eval_date":
            return False, "missing_date", meta
        return False, "inactive", meta

    def _key(item: tuple[Any, ...]) -> tuple[str, str, str]:
        c = item[0]
        return (str(c.get("valid_from") or ""), str(c.get("filed_at") or c.get("filed_as_of") or ""),
                str(c.get("as_of") or ""))

    actives.sort(key=_key)
    top = actives[-1]
    tied = [e for e in actives if _key(e) == _key(top)]
    if len(tied) > 1:
        ctx.error("TEMPORAL_CONFLICT",
                  f"node {node_id!r}: tied active windows "
                  f"{[e[0].get('candidate_id') for e in tied]} conflict", node_id)
        meta.update({"reason": "conflicting_windows"})
        return False, "conflict", meta
    lapsed_newer = any((not act) and rsn == "after_valid_to" and _key((c,)) > _key(top)
                       for c, act, rsn, _ev, _ef in evaluated)
    for cand, active, reason, _ev, _ef in evaluated:
        if cand is top[0]:
            continue
        sreason = reason if not active else (
            "snap_back_winner" if lapsed_newer else "superseded_by_window")
        ctx.superseded.append({"node_id": node_id, "candidate_id": cand.get("candidate_id"),
                               "reason": sreason, "winner": top[0].get("candidate_id")})
    meta.update({"candidate_id": top[0].get("candidate_id"),
                 "valid_from": top[0].get("valid_from"), "valid_to": top[0].get("valid_to"),
                 "filed_at": top[0].get("filed_at"),
                 "valid_as_of": top[3], "filed_as_of": top[4],
                 "reason": "snap_back" if lapsed_newer and len(evaluated) > 1 else "active"})
    return True, "active", meta


def _eval_condition(ctx: _Ctx, cond: ConditionSpec) -> tuple[bool | None, dict[str, Any]]:
    """Cached guard evaluation. (value, trace entry); None = uncertified."""
    cid = cond.condition_id
    if cid in ctx._condition_cache:
        return ctx._condition_cache[cid]
    active, state, meta = _window_gate(ctx, cond.temporal_window_id, cid)
    entry: dict[str, Any] = {
        "condition_id": cid, "expr": cond.expr if ctx.summary_only else _jsonable(cond.expr),
        "temporal_window_id": cond.temporal_window_id, "temporal": meta,
        "value": None, "status": "ok",
    }
    if not active:
        if state == "missing_date":
            entry["status"] = "needs_review"
            entry["reason"] = "missing_eval_date"
            result: tuple[bool | None, dict[str, Any]] = (None, entry)
            if cid in ctx.static_condition_refs:
                ctx.error("TEMPORAL_DATE_MISSING",
                          f"condition {cid!r} carries a window but no eval date", cid)
        else:
            entry["status"] = "window_inactive"
            entry["value"] = False
            entry["reason"] = meta.get("reason")
            result = (False, entry)
        ctx._condition_cache[cid] = result
        ctx.condition_entries.append(entry)
        return result
    res, err = ctx.eval_expr(cond.expr)
    if err is not None:
        entry["status"] = "needs_review"
        entry["reason"] = f"guard_error: {err}"
        result = (None, entry)
        if cid in ctx.static_condition_refs:
            ctx.error("UNGROUNDED_GUARD", f"condition {cid!r} failed: {err}", cid)
    elif res.get("kind") != "bool" or not isinstance(res.get("value"), bool):
        entry["status"] = "needs_review"
        entry["reason"] = f"guard resolved kind={res.get('kind')!r} value={res.get('value')!r}"
        result = (None, entry)
        if cid in ctx.static_condition_refs:
            ctx.error("GUARD_NOT_BOOLEAN", f"condition {cid!r}: {entry['reason']}", cid)
    else:
        entry["value"] = bool(res["value"])
        result = (entry["value"], entry)
    ctx._condition_cache[cid] = result
    ctx.condition_entries.append(entry)
    return result


def _record_skipped(ctx: _Ctx, node: ExceptionSpec, parent_id: str | None,
                    depth: int, reason: str) -> None:
    ctx.branches.append({
        "node_id": node.exception_id, "kind": "exception", "parent_id": parent_id,
        "depth": depth, "effect": node.effect, "status": "inactive", "reason": reason,
        "conditions": list(node.condition_ids), "temporal": None,
        "basket_id": node.basket_id, "outcome_effect": None, "outcome_basket_id": None,
    })
    for child in node.exceptions:
        _record_skipped(ctx, child, node.exception_id, depth + 1, reason)


def _eval_exception(ctx: _Ctx, node: ExceptionSpec, parent_id: str | None, depth: int
                    ) -> tuple[str | None, str | None]:
    """Bottom-up structural evaluation. Returns (outcome effect, basket_id)."""
    eid = node.exception_id
    active, state, meta = _window_gate(ctx, node.temporal_window_id, eid)
    if not active:
        status = "needs_review" if state in ("conflict", "missing_date") else "inactive"
        if state == "missing_date":
            ctx.error("TEMPORAL_DATE_MISSING",
                      f"exception {eid!r} carries a window but no eval date", eid)
        ctx.branches.append({
            "node_id": eid, "kind": "exception", "parent_id": parent_id, "depth": depth,
            "effect": node.effect, "status": status, "reason": f"temporal_{state}",
            "conditions": list(node.condition_ids), "temporal": meta,
            "basket_id": node.basket_id, "outcome_effect": None, "outcome_basket_id": None,
        })
        for child in node.exceptions:
            _record_skipped(ctx, child, eid, depth + 1, f"parent_temporal_{state}")
        return None, None
    guard_err: str | None = None
    guard_false: str | None = None
    for cid in node.condition_ids:
        cond = ctx.prog.condition_by_id(cid)
        if cond is None:  # unreachable post-compile; fail closed anyway
            guard_err = f"unknown condition {cid!r}"
            break
        val, centry = _eval_condition(ctx, cond)
        if val is None:
            guard_err = f"condition {cid!r} uncertified"
            break
        if val is False:
            guard_false = cid
            break
    if guard_err is not None:
        ctx.branches.append({
            "node_id": eid, "kind": "exception", "parent_id": parent_id, "depth": depth,
            "effect": node.effect, "status": "needs_review", "reason": guard_err,
            "conditions": list(node.condition_ids), "temporal": meta,
            "basket_id": node.basket_id, "outcome_effect": None, "outcome_basket_id": None,
        })
        for child in node.exceptions:
            _record_skipped(ctx, child, eid, depth + 1, "parent_needs_review")
        return None, None
    if guard_false is not None:
        ctx.branches.append({
            "node_id": eid, "kind": "exception", "parent_id": parent_id, "depth": depth,
            "effect": node.effect, "status": "inactive",
            "reason": f"condition_false:{guard_false}",
            "conditions": list(node.condition_ids), "temporal": meta,
            "basket_id": node.basket_id, "outcome_effect": None, "outcome_basket_id": None,
        })
        for child in node.exceptions:
            _record_skipped(ctx, child, eid, depth + 1, "parent_inactive")
        return None, None
    if node.basket_id is not None:
        basket = ctx.prog.basket_by_id(node.basket_id)
        b_reason: str | None = None
        b_status = "inactive"
        if basket is None:  # unreachable post-compile; fail closed anyway
            b_reason, b_status = f"basket_unknown:{node.basket_id}", "needs_review"
        else:
            b_active, b_state, _b_meta = _window_gate(
                ctx, basket.temporal_window_id, basket.basket_id)
            if not b_active:
                b_reason = f"basket_temporal_{b_state}"
                b_status = "needs_review" if b_state in ("conflict", "missing_date") else "inactive"
                if b_state == "missing_date":
                    ctx.error("TEMPORAL_DATE_MISSING",
                              f"basket {basket.basket_id!r} carries a window but no eval date",
                              basket.basket_id)
            else:
                for cid in basket.condition_ids:
                    cond = ctx.prog.condition_by_id(cid)
                    val, _centry = _eval_condition(ctx, cond) if cond else (None, {})
                    if val is None:
                        b_reason, b_status = f"basket_condition_uncertified:{cid}", "needs_review"
                        break
                    if val is False:
                        b_reason, b_status = f"basket_condition_false:{cid}", "inactive"
                        break
        if b_reason is not None:
            ctx.branches.append({
                "node_id": eid, "kind": "exception", "parent_id": parent_id, "depth": depth,
                "effect": node.effect, "status": b_status, "reason": b_reason,
                "conditions": list(node.condition_ids), "temporal": meta,
                "basket_id": node.basket_id, "outcome_effect": None, "outcome_basket_id": None,
            })
            for child in node.exceptions:
                _record_skipped(ctx, child, eid, depth + 1,
                                "parent_basket_inactive" if b_status == "inactive"
                                else "parent_basket_needs_review")
            return None, None
    outcome_effect: str | None = node.effect
    outcome_basket: str | None = node.basket_id
    winner = eid
    for child in node.exceptions:
        child_effect, child_basket = _eval_exception(ctx, child, eid, depth + 1)
        if child_effect is not None:
            outcome_effect, outcome_basket, winner = child_effect, child_basket, child.exception_id
    ctx.branches.append({
        "node_id": eid, "kind": "exception", "parent_id": parent_id, "depth": depth,
        "effect": node.effect, "status": "active",
        "reason": "overridden_by_nested" if winner != eid else "guards_true",
        "conditions": list(node.condition_ids), "temporal": meta,
        "basket_id": node.basket_id, "outcome_effect": outcome_effect,
        "outcome_basket_id": outcome_basket,
    })
    return outcome_effect, outcome_basket


def _item_id_of(item: Mapping[str, Any], idx: int) -> str:
    for k in ("item_id", "id", "name"):
        if item.get(k) is not None:
            return str(item[k])
    return f"item{idx}"


def _item_fields(item: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(k): _wrap_record(v) for k, v in item.items() if k not in _ITEM_RESERVED}


def _commensurate(amount: Mapping[str, Any], cap: Mapping[str, Any]) -> str | None:
    if amount.get("kind") != cap.get("kind"):
        return f"kind mismatch amount={amount.get('kind')!r} cap={cap.get('kind')!r}"
    if amount.get("kind") == "money":
        ac, cc = amount.get("currency"), cap.get("currency")
        if ac != cc:
            return f"currency mismatch amount={ac!r} cap={cc!r}"
        if ac in (None, "UNKNOWN"):
            return "unknown currency on amount/cap"
    if amount.get("kind") == "number":
        if (amount.get("unit") or "") != (cap.get("unit") or ""):
            return f"unit mismatch amount={amount.get('unit')!r} cap={cap.get('unit')!r}"
    if amount.get("kind") not in ("money", "number", "pct", "dur"):
        return f"amount kind {amount.get('kind')!r} is not measurable"
    return None


def _within(amount_v: float, cap_v: float, kind: Any) -> bool:
    tol = 0.01 if kind == "money" else max(1e-6, 1e-9 * abs(cap_v))
    return amount_v <= cap_v + tol


def _hole_upper(ctx: _Ctx, hole: Mapping[str, Any], cap_res: Mapping[str, Any]) -> float | None:
    # A declared hole currency must match a money cap; a mismatched or
    # untyped bound is unknown (None -> blocking), never absorbed.
    hc = hole.get("currency")
    if hc is not None:
        if cap_res.get("kind") != "money" or \
                str(hc).strip().upper() != str(cap_res.get("currency") or "").strip().upper():
            return None
    for k in ("max_amount", "upper_bound", "amount_upper", "worst_case"):
        v = hole.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            f = float(v)
            return f if f >= 0 else None  # negative bound: invalid, fail closed
    amt = hole.get("amount")
    if isinstance(amt, (int, float)) and not isinstance(amt, bool):
        f = float(amt)
        return f if f >= 0 else None
    expr = hole.get("amount_expr")
    if expr is None and isinstance(amt, (str, Mapping)):
        expr = amt if isinstance(amt, Mapping) else {"const": amt}
    if expr is not None:
        res, err = ctx.eval_expr(expr)
        if err is None and res is not None:
            val = res.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and float(val) >= 0 and _commensurate(res, cap_res) is None:
                return float(val)
    return None


def _cycle_screen(ctx: _Ctx, basket: BasketSpec, cap_expr: Any,
                  item_ref_names: set[str]) -> None:
    """post_cap only: a cap metric derived (transitively) from this
    basket's own items is an unresolved cycle. pre_cap cuts that edge
    by reading base facts. Direct cap refs to item fields also cycle."""
    if basket.cycle_mode != "post_cap":
        return

    def _deps_of(name: str) -> set[str]:
        rec = ctx.fields.get(name) or {}
        deps = {str(d) for d in (rec.get("depends_on") or [])}
        deriv = rec.get("derivation") if isinstance(rec.get("derivation"), Mapping) else {}
        if deriv.get("expr"):
            deps |= {str(x.get("field") or x.get("table"))
                     for x in collect_leaf_refs(deriv["expr"])}
        return deps

    for leaf in collect_leaf_refs(cap_expr):
        lname = str(leaf.get("field") or leaf.get("table") or "")
        if lname in item_ref_names:
            raise ProgramCycleError(
                f"{PROGRAM_CYCLE}: basket {basket.basket_id!r} post_cap cap "
                f"references its own item field {lname!r}; unresolved cycle")
        visited = {lname}
        path: dict[str, list[str]] = {lname: [lname]}
        frontier = [lname]
        while frontier:
            cur = frontier.pop(0)
            for dep in sorted(_deps_of(cur)):
                if dep in item_ref_names:
                    chain = " -> ".join(path[cur] + [dep])
                    raise ProgramCycleError(
                        f"{PROGRAM_CYCLE}: basket {basket.basket_id!r} post_cap metric "
                        f"chain {chain} reaches its own items; unresolved cycle")
                if dep not in visited:
                    visited.add(dep)
                    path[dep] = path[cur] + [dep]
                    frontier.append(dep)


def _eval_cap(ctx: _Ctx, cap_expr: Any, cap_fields: dict[str, dict[str, Any]],
              bid: str, label: str, berr: Any) -> dict[str, Any] | None:
    res, err = ctx.eval_expr(cap_expr, cap_fields)
    if err is not None or res is None:
        berr("CAP_UNRESOLVED", f"basket {bid!r} {label} cap failed: {err}")
        return None
    val = res.get("value")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        berr("CAP_NOT_NUMERIC", f"basket {bid!r} {label} cap resolved to {val!r}")
        return None
    return {"value": round(float(val), 6), "kind": res.get("kind"),
            "unit": res.get("unit"), "currency": res.get("currency"),
            "expr": cap_expr if ctx.summary_only else _jsonable(cap_expr)}


_AMOUNT_LEAF: dict[str, Any] = {"field": "__basket_amount__"}


def _eval_basket(ctx: _Ctx, basket: BasketSpec, items_all: list[dict[str, Any]],
                 item_expr: Any, is_winning: bool) -> dict[str, Any]:
    bid = basket.basket_id
    entry: dict[str, Any] = {
        "basket_id": bid, "label": basket.label, "cycle_mode": basket.cycle_mode,
        "status": "ok", "breached": False, "conditions": list(basket.condition_ids),
        "condition_values": {}, "temporal": None,
        "per_item": None, "aggregate": None, "completeness": "caller_asserted_complete",
        "excluded_items": [],
        "cap": None, "cap_value": None, "total": None, "utilization": None, "headroom": None,
    }
    entry["winning"] = is_winning
    entry["errors"] = []
    entry["sublimit_of"] = getattr(basket, "sublimit_of", None)
    entry["sublimit_ancestors"] = list(ctx.sublimit_ancestors.get(bid, ()))

    def berr(code: str, reason: str) -> None:
        entry["errors"].append({"code": code, "reason": reason, "node_id": bid})
        if is_winning:
            ctx.error(code, reason, bid)

    active, state, meta = _window_gate(ctx, basket.temporal_window_id, bid)
    entry["temporal"] = meta
    if not active:
        entry["status"] = "superseded" if state == "inactive" else "needs_review"
        if state == "missing_date":
            berr("TEMPORAL_DATE_MISSING",
                 f"basket {bid!r} carries a window but no eval date")
        return entry
    for cid in basket.condition_ids:
        cond = ctx.prog.condition_by_id(cid)
        val, _centry = _eval_condition(ctx, cond) if cond else (None, {})
        entry["condition_values"][cid] = val
        if val is None:
            entry["status"] = "needs_review"
            return entry
        if val is False:
            entry["status"] = "condition_false"
            return entry
    # (item, is_direct, routed_from): an item tagged with a descendant
    # sublimit basket counts toward this ancestor's aggregate pool
    # only (never its per-item cap); direct and untagged items count
    # toward both caps exactly as before sublimits existed.
    relevant: list[tuple[dict[str, Any], bool, str | None]] = []
    for idx, item in enumerate(items_all):
        iid = _item_id_of(item, idx)
        item_bid = item.get("basket_id")
        is_direct = True
        routed_from: str | None = None
        if item_bid is not None and str(item_bid) != bid:
            if bid in ctx.sublimit_ancestors.get(str(item_bid), ()):
                is_direct = False
                routed_from = str(item_bid)
            else:
                entry["excluded_items"].append({"item_id": iid, "reason": "basket_mismatch"})
                continue
        if _is_struck_record(item):
            ctx.excluded_struck.append({
                "ref": iid, "source": "item", "basket_id": bid,
                "doc_id": item.get("doc_id"), "page_number": item.get("page_number"),
                "verbatim": (str(item.get("verbatim"))[:300] if item.get("verbatim") else None),
            })
            entry["excluded_items"].append({"item_id": iid, "reason": "struck"})
            continue
        if item.get("active") is False:
            entry["excluded_items"].append({"item_id": iid, "reason": "inactive"})
            continue
        relevant.append((item, is_direct, routed_from))
    item_ref_names = {"items", "amount", "value"}
    for it in items_all:
        item_ref_names |= {str(k) for k in it if str(k) not in _ITEM_META_KEYS}
    if item_expr is not None:
        item_ref_names |= {str(x.get("field") or x.get("table"))
                           for x in collect_leaf_refs(item_expr)}
    for cap_expr in (basket.per_item_cap, basket.aggregate_cap):
        if cap_expr is not None:
            _cycle_screen(ctx, basket, cap_expr, item_ref_names)
    cap_fields = ctx.base_fields if basket.cycle_mode == "pre_cap" else ctx.fields
    need_items = basket.per_item_cap is not None or basket.aggregate_cap is not None
    if need_items and not relevant and item_expr is None and not items_all:
        # Caller supplied no items at all: a winning basket cannot be
        # certified; a non-winning basket is recorded without items.
        entry["status"] = "needs_review" if is_winning else "no_items"
        if is_winning:
            berr("MISSING_ITEMS", f"basket {bid!r}: no items supplied for evaluation")
        entry["completeness"] = "no_items_supplied"
        return entry
    amounts: list[tuple[str, dict[str, Any] | None, float | None, bool, str | None]] = []
    failed = False
    eval_items = relevant if relevant else (
        [({}, True, None)] if item_expr is not None else [])
    for idx, (item, is_direct, routed_from) in enumerate(eval_items):
        iid = _item_id_of(item, idx) if relevant else f"{bid}:single"
        merged = dict(ctx.fields)
        merged.update(_item_fields(item))
        res: dict[str, Any] | None = None
        err: str | None = None
        if item_expr is not None:
            res, err = ctx.eval_expr(item_expr, merged)
        else:
            amt = item.get("amount", item.get("value"))
            if amt is None:
                err = f"item {iid!r} holds no amount/value"
            elif isinstance(amt, Mapping) and "value" not in amt and (
                    {"field", "op", "table", "const"} & set(amt)):
                res, err = ctx.eval_expr(amt, merged)
            else:
                if ctx.summary_only and isinstance(amt, Mapping) \
                        and "value" in amt and "grounded" in amt:
                    merged["__basket_amount__"] = amt  # type: ignore[assignment]
                else:
                    merged["__basket_amount__"] = _wrap_record(amt)
                res, err = ctx.eval_expr(_AMOUNT_LEAF, merged)
        scale_raw = item.get("scale")
        if scale_raw is None and isinstance(item.get("amount"), Mapping):
            scale_raw = item["amount"].get("scale")
        scale_f: float | None = None
        if isinstance(scale_raw, (int, float)) and not isinstance(scale_raw, bool):
            scale_f = float(scale_raw)
        if scale_raw is not None and (scale_f is None or scale_f <= 0
                                      or scale_f != scale_f
                                      or scale_f in (float("inf"), float("-inf"))):
            berr("ITEM_SCALE_INVALID",
                 f"basket {bid!r} item {iid!r}: scale {scale_raw!r} must be finite and > 0")
            failed = True
            amounts.append((iid, None, None, is_direct, routed_from))
            continue
        if err is not None or res is None:
            berr("ITEM_UNRESOLVED", f"basket {bid!r} item {iid!r} failed: {err}")
            failed = True
            amounts.append((iid, None, None, is_direct, routed_from))
            continue
        val = res.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            berr("ITEM_NOT_NUMERIC", f"basket {bid!r} item {iid!r} amount={val!r}")
            failed = True
            amounts.append((iid, None, None, is_direct, routed_from))
            continue
        aval = round(float(val) * (scale_f if scale_f is not None else 1.0), 6)
        amount_d: dict[str, Any] = {"value": aval, "kind": res.get("kind"),
                                    "unit": res.get("unit"), "currency": res.get("currency")}
        if scale_f is not None:
            amount_d["scale"] = scale_f
        amounts.append((iid, amount_d, aval, is_direct, routed_from))
    breached_any = False
    status = "ok"
    if basket.per_item_cap is not None:
        cap = _eval_cap(ctx, basket.per_item_cap, cap_fields, bid, "per_item", berr)
        if cap is None:
            status = "needs_review"
        else:
            # Per-item caps bind direct items only: descendant-sublimit
            # items consume this ancestor's aggregate pool (below),
            # not its per-transaction cap.
            sub_failed = any(ad is None for _i, ad, _a, _direct, _r in amounts if _direct)
            entries = []
            sub_breached = False
            max_amt: float | None = None
            for iid, amount_d, aval, is_direct, _routed in amounts:
                if not is_direct:
                    continue
                if amount_d is None or aval is None:
                    entries.append({"item_id": iid, "amount": amount_d,
                                    "within_cap": None, "headroom": None})
                    continue
                mismatch = _commensurate(amount_d, cap)
                if mismatch:
                    berr("UNIT_OR_CURRENCY_MISMATCH",
                         f"basket {bid!r} item {iid!r}: {mismatch}")
                    sub_failed = True
                    entries.append({"item_id": iid, "amount": amount_d,
                                    "within_cap": None, "headroom": None})
                    continue
                within = _within(aval, cap["value"], cap.get("kind"))
                sub_breached = sub_breached or not within
                max_amt = aval if max_amt is None else max(max_amt, aval)
                entries.append({"item_id": iid, "amount": amount_d, "within_cap": within,
                                "headroom": round(cap["value"] - aval, 6)})
            level = max_amt if max_amt is not None else 0.0
            entry["per_item"] = {
                "cap": cap, "items": entries, "breached": sub_breached,
                "total": round(sum(a for _i, _d, a, _direct, _r in amounts
                                   if a is not None and _direct), 6),
                "level": round(level, 6),
                "utilization": round(level / cap["value"], 6) if cap["value"] else None,
                "headroom": round(cap["value"] - level, 6),
                "status": "needs_review" if sub_failed else ("breached" if sub_breached else "ok"),
            }
            breached_any = breached_any or sub_breached
            if sub_failed:
                status = "needs_review"
    if basket.aggregate_cap is not None:
        cap = _eval_cap(ctx, basket.aggregate_cap, cap_fields, bid, "aggregate", berr)
        if cap is None:
            status = "needs_review"
        else:
            sub_failed = failed
            entries = []
            total = 0.0
            for iid, amount_d, aval, is_direct, routed_from in amounts:
                if amount_d is None or aval is None:
                    entries.append({"item_id": iid, "amount": amount_d})
                    continue
                mismatch = _commensurate(amount_d, cap)
                if mismatch:
                    berr("UNIT_OR_CURRENCY_MISMATCH",
                         f"basket {bid!r} item {iid!r}: {mismatch}")
                    sub_failed = True
                    entries.append({"item_id": iid, "amount": amount_d})
                    continue
                total = round(total + aval, 6)
                agg_item: dict[str, Any] = {"item_id": iid, "amount": amount_d}
                if not is_direct and routed_from is not None:
                    agg_item["routed_from"] = routed_from
                entries.append(agg_item)
            sub_breached = bool(amounts) and not _within(total, cap["value"], cap.get("kind"))
            headroom = round(cap["value"] - total, 6)
            completeness = "caller_asserted_complete"
            descendant_ids = ctx.sublimit_descendants.get(bid, frozenset())
            relevant_holes = [h for h in ctx.holes
                              if h.get("basket_id") is None or str(h.get("basket_id")) == bid
                              or str(h.get("basket_id")) in descendant_ids]
            blocking = [h for h in relevant_holes if h.get("blocking") is not False]
            if blocking:
                uppers = [_hole_upper(ctx, h, cap) for h in blocking]
                if all(u is not None for u in uppers) and \
                        sum(u for u in uppers if u is not None) <= headroom + 1e-9:
                    completeness = "bounded_holes_within_headroom"
                else:
                    completeness = "blocking_holes"
                    berr("AGGREGATE_COMPLETENESS",
                         f"basket {bid!r}: {len(blocking)} blocking hole(s) under an "
                         "aggregate cap; one missed item could breach it")
                    sub_failed = True
            elif relevant_holes:
                completeness = "non_blocking_holes_recorded"
            entry["aggregate"] = {
                "cap": cap, "items": entries, "breached": sub_breached,
                "total": round(total, 6),
                "utilization": round(total / cap["value"], 6) if cap["value"] else None,
                "headroom": headroom, "completeness": completeness,
                "status": "needs_review" if sub_failed else ("breached" if sub_breached else "ok"),
            }
            entry["completeness"] = completeness
            breached_any = breached_any or sub_breached
            if sub_failed:
                status = "needs_review"
    entry["breached"] = breached_any
    if status != "needs_review":
        status = "breached" if breached_any else "ok"
    entry["status"] = status
    flat_sub = entry["aggregate"] or entry["per_item"]
    if flat_sub is not None:
        entry["cap"] = flat_sub["cap"]
        entry["cap_value"] = flat_sub["cap"]["value"]
        entry["total"] = flat_sub.get("total")
        entry["utilization"] = flat_sub.get("utilization")
        entry["headroom"] = flat_sub.get("headroom")
    return entry


def _assigned_breached(by_id: dict[str, Any], items_in: list[Any]) -> bool:
    # Explicit item->basket assignment asserts the operative pool; its
    # breach flips the verdict even if exception routing wins elsewhere.
    ids = {str(it.get("basket_id")) for it in items_in
           if isinstance(it, dict) and it.get("basket_id")}
    return any(bool(by_id.get(x, {}).get("breached")) for x in ids)


def evaluate_program(
    program: Any,
    facts: Any = None,
    *,
    fields: dict[str, Any] | None = None,
    tables_reconciliation: dict[str, Any] | None = None,
    items: Sequence[Any] | None = None,
    item_expr: Any = None,
    derived_specs: Sequence[dict[str, Any]] | None = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    holes: Any = None,
    struck_spans: Sequence[Any] | None = None,
    docs: Any = None,
    temporal_rules: Sequence[Any] | None = None,
    summary_only: bool = False,
) -> "ProgramTrace":
    """Evaluate a RuleProgram at $0 against grounded facts/tables.

    ``program`` is a slice-1 ``RuleProgram``, a raw program dict in the
    compiler's canonical shape, or a compiled ``to_dict()`` payload.
    ``facts`` (alias ``fields``) maps names to grounded field records
    (``{"value": ..., "grounded": true, ...}``) or bare values, wrapped
    as grounded caller-asserted facts; a wrapper mapping with a
    ``fields`` member is also accepted. ``items`` are basket items
    (``{"item_id"/"id", "amount"|"value", "basket_id"?, "scale"?,
    "active"?, "struck"?}``); a facts ``items`` list of item records is
    honoured when no explicit items are given. Reserved facts keys
    ``blocking_holes`` / ``struck_spans`` are consumed as inputs.

    Data problems (ungrounded leaves, unit/currency mismatch, blocking
    holes) fail closed into the trace verdict. Malformed programs raise
    ``LogicError``/``PredicateError``; derived-spec cycles and
    post_cap own-item metric cycles raise ``ProgramCycleError``.

    ``summary_only=True`` (docs must be None, else ignored) skips the
    inputs snapshot (inputs/leaves/program deepcopy+JSON ceremony) —
    verdict/outcome/baskets/branches/errors are identical to a full
    trace, but embedded inputs are empty. For hot sweep loops.
    """
    t0 = time.perf_counter()
    eff_summary = bool(summary_only) and docs is None
    prog = compile_rule_program(program)
    raw_fields: Any = fields if fields is not None else facts
    if isinstance(raw_fields, Mapping) and isinstance(raw_fields.get("fields"), Mapping) \
            and set(raw_fields) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
        if items is None and isinstance(raw_fields.get("items"), list):
            items = raw_fields["items"]
        if item_expr is None and raw_fields.get("item_expr") is not None:
            item_expr = raw_fields["item_expr"]
        raw_fields = raw_fields["fields"]
    if raw_fields is None:
        raw_fields = {}
    if not isinstance(raw_fields, Mapping):
        raise _fail(f"facts/fields must be a mapping, got {type(raw_fields).__name__}")
    fields_in: dict[str, Any] = dict(raw_fields)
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
    items_in: list[dict[str, Any]] | None = None
    if items is not None:
        if eff_summary:
            # docs prescan (the only item mutator) is excluded in summary mode
            items_in = [x if isinstance(x, Mapping) else {"value": x} for x in items]  # type: ignore[assignment]
        else:
            items_in = [dict(x) if isinstance(x, Mapping) else {"value": x} for x in items]
    elif isinstance(fields_in.get("items"), list) and fields_in["items"] and all(
            isinstance(x, Mapping) and ({"amount", "value", "item_id", "id"} & set(x))
            for x in fields_in["items"]):
        items_in = [dict(x) for x in fields_in.pop("items")]
    # Snapshot before _prescan_docs can flag items struck (mirrors fields).
    items_snapshot = None if eff_summary else (
        _jsonable(items_in) if items_in is not None else None)
    holes_norm = _normalize_holes(holes)
    struck_in: list[dict[str, Any]] = []
    for s in struck_spans or []:
        if isinstance(s, Mapping):
            struck_in.append({k: _jsonable(v) for k, v in dict(s).items()})
        else:
            struck_in.append({"ref": str(s)})
    try:
        item_expr_c = compile_expr(item_expr) if item_expr is not None else None
    except AlgebraError as e:
        raise _fail(f"item_expr is not algebra-compatible: {e}") from e

    if eff_summary:
        # Share caller record dicts (evaluation never mutates them;
        # docs prescan excluded above). Only fill a missing grounded
        # flag on a shallow copy.
        def _share(val: Any) -> dict[str, Any]:
            if isinstance(val, Mapping) and "value" in val:
                if "grounded" in val:
                    return val  # type: ignore[return-value]
                rec = dict(val)
                rec["grounded"] = rec.get("value") is not None
                rec.setdefault("source", "fact")
                return rec
            return _wrap_record(val)

        norm_fields = {str(name): _share(val) for name, val in fields_in.items()}
        snapshot_fields = {}
        working = norm_fields
        base_fields = dict(norm_fields)
    else:
        norm_fields = {
            str(name): _wrap_record(val) for name, val in fields_in.items()
        }
        snapshot_fields = _jsonable(norm_fields)
        working = copy.deepcopy(norm_fields)
        base_fields = copy.deepcopy(norm_fields)
    pre_struck: list[dict[str, Any]] = []
    for name in list(working):
        rec = working[name]
        if _is_struck_record(rec):
            pre_struck.append({
                "ref": name, "doc_id": rec.get("doc_id"), "page_number": rec.get("page_number"),
                "unit_id": rec.get("unit_id") or rec.get("unit"),
                "verbatim": (str(rec.get("verbatim"))[:300] if rec.get("verbatim") else None),
                "source": "fact_record",
            })
            del working[name]
            base_fields.pop(name, None)
    caller_struck = struck_in
    if derived_specs:
        try:
            derived = evaluate_derived_fields(
                list(derived_specs), working, tables_reconciliation=tables_reconciliation)
        except AlgebraError as e:
            if "cycle" in str(e).lower():
                raise ProgramCycleError(f"{PROGRAM_CYCLE}: derived specs: {e}") from e
            raise
        working.update(derived)

    eff_valid = _opt_eval_date(valid_as_of or as_of)
    eff_filed = _opt_eval_date(filed_as_of)
    rules_by_node: dict[str, list[dict[str, Any]]] = {}
    rules_snapshot: list[dict[str, Any]] = []
    for r in temporal_rules or []:
        rd = r.to_dict() if hasattr(r, "to_dict") else (dict(r) if isinstance(r, Mapping) else None)
        if rd is None:
            continue
        if not eff_summary:
            rd = _jsonable(rd)
            rules_snapshot.append(rd)
        for key in ("node_id", "exception_id", "basket_id", "window_id", "section_id"):
            if rd.get(key):
                rules_by_node.setdefault(str(rd[key]), []).append(rd)
    static_refs = prog._static_refs
    if static_refs is None:
        computed: set[str] = set()
        for _depth, exc in prog.iter_exceptions():
            computed.update(exc.condition_ids)
        for b in prog.baskets:
            computed.update(b.condition_ids)
        static_refs = frozenset(computed)
        object.__setattr__(prog, "_static_refs", static_refs)
    ctx = _Ctx(prog, working, base_fields=base_fields, tables=tables_reconciliation,
               valid_as_of=eff_valid, filed_as_of=eff_filed, holes=holes_norm,
               docs_by_id=_doc_map(docs) if docs is not None else None,
               temporal_rules=rules_by_node,
               static_condition_refs=frozenset(static_refs), items=items_in,
               summary_only=eff_summary)
    ctx.excluded_struck.extend(pre_struck)
    for s in caller_struck:
        entry = dict(s)
        entry.setdefault("source", "caller")
        if entry not in ctx.excluded_struck:
            ctx.excluded_struck.append(entry)
    if docs is not None:
        _prescan_docs(ctx)
    for cond in prog.conditions:
        _eval_condition(ctx, cond)
    outcome: str | None = prog.base_rule
    winning_basket: str | None = None
    winning_node: str | None = None
    for exc in prog.exceptions:
        eff, bid = _eval_exception(ctx, exc, None, 1)
        if eff is not None:
            outcome, winning_basket, winning_node = eff, bid, exc.exception_id
    ctx.branches.append({
        "node_id": prog.program_id, "kind": "base", "parent_id": None, "depth": 0,
        "effect": prog.base_rule, "status": "active", "reason": "base_rule",
        "conditions": [], "temporal": None, "basket_id": None,
        "outcome_effect": outcome, "outcome_basket_id": winning_basket,
    })
    for basket in prog.baskets:
        ctx.basket_results.append(_eval_basket(
            ctx, basket, items_in or [], item_expr_c,
            is_winning=bool(winning_basket and basket.basket_id == winning_basket)))
    by_id = {b["basket_id"]: b for b in ctx.basket_results}
    # Sublimit lineage: the winning basket's ancestors share its pool,
    # so an ancestor breach (or uncertified ancestor aggregate) is a
    # winning breach, not an unrelated non-winning basket. Ancestors
    # inactive by their own conditions/windows do not poison the win.
    lineage_ids = ([winning_basket]
                   + list(ctx.sublimit_ancestors.get(winning_basket, ()))
                   if winning_basket else [])
    winning_breached = any(bool(by_id.get(x, {}).get("breached")) for x in lineage_ids)
    assigned_breached = _assigned_breached(by_id, items_in or [])
    breached_any = any(b.get("breached") for b in ctx.basket_results)
    winning_status = (by_id.get(winning_basket, {}) or {}).get("status") if winning_basket else None
    winning_bad = bool(winning_basket) and (
        winning_status not in ("ok", "breached")
        or any(str(by_id.get(x, {}).get("status") or "") == "needs_review"
               for x in lineage_ids[1:]))
    if winning_breached or winning_bad or assigned_breached:
        outcome = prog.base_rule
    if winning_bad and not winning_breached and not ctx.errors:
        ctx.error("WINNING_BASKET_NOT_OK",
                  f"winning basket {winning_basket!r} status={winning_status!r}",
                  winning_basket)
    if ctx.errors:
        verdict = "NEEDS_REVIEW"
    elif winning_breached or assigned_breached:
        verdict = "BREACHED"
    elif winning_bad:
        verdict = "NEEDS_REVIEW"
    else:
        verdict = "COMPLIANT_CERTIFIED"
    inputs = {
        "fields": snapshot_fields,
        "items": items_snapshot,
        "item_expr": _jsonable(item_expr_c) if item_expr_c is not None else None,
        "tables_reconciliation": None if eff_summary else (
            _jsonable(tables_reconciliation) if tables_reconciliation else None),
        "derived_specs": None if eff_summary else (
            _jsonable(list(derived_specs)) if derived_specs else None),
        "holes": holes_norm,
        "struck_spans": caller_struck,
        "temporal_rules": (None if eff_summary else
                           rules_snapshot if temporal_rules is not None else None),
        "valid_as_of": eff_valid,
        "filed_as_of": eff_filed,
        "summary_only": eff_summary,
    }
    payload: dict[str, Any] = {
        "trace_version": PROGRAM_TRACE_VERSION,
        "program_version": RULE_PROGRAM_VERSION,
        "program_id": prog.program_id,
        "program": ({"program_id": prog.program_id, "summary_only": True}
                    if eff_summary else prog.to_dict()),
        "valid_as_of": eff_valid,
        "filed_as_of": eff_filed,
        "outcome": outcome,
        "verdict": verdict,
        "winning_node_id": winning_node,
        "winning_basket_id": winning_basket,
        "branches": ctx.branches,
        "conditions": ctx.condition_entries,
        "baskets": ctx.basket_results,
        "leaves": list(ctx.leaves.values()),
        "superseded": ctx.superseded,
        "excluded_struck_spans": ctx.excluded_struck,
        "errors": ctx.errors,
        "holes_blocking": len(holes_norm),
        "breached_any": breached_any,
        "inputs": inputs,
        "cost_usd": 0.0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return ProgramTrace(payload=payload)




def _opt_eval_date(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise _fail(f"eval date must be an ISO date string, got {raw!r}")
    from .temporal import normalize_as_of

    try:
        return normalize_as_of(raw)
    except Exception:
        raise _fail(f"eval date must be a valid date, got {raw!r}") from None


@dataclass(frozen=True)
class ProgramTrace:
    """One deterministic program evaluation (JSON-portable)."""

    payload: dict[str, Any]

    @property
    def verdict(self) -> str:
        return str(self.payload.get("verdict") or "")

    @property
    def outcome(self) -> str | None:
        v = self.payload.get("outcome")
        return str(v) if v is not None else None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(copy.deepcopy(self.payload))

    @classmethod
    def from_dict(cls, raw: Any) -> "ProgramTrace":
        if isinstance(raw, ProgramTrace):
            return raw
        if not isinstance(raw, Mapping):
            raise _fail("trace must be an object")
        return cls(payload=dict(raw))


def _basket_breached(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if entry.get("breached"):
        return True
    for sub in ("per_item", "aggregate"):
        s = entry.get(sub)
        if isinstance(s, Mapping) and s.get("breached"):
            return True
    return False


def validate_program_trace(trace: Any) -> list[str]:
    """Fail-closed trace schema validation; returns error strings ([] == valid)."""
    errs: list[str] = []
    if isinstance(trace, ProgramTrace):
        trace = trace.to_dict()
    if not isinstance(trace, Mapping):
        return ["program_trace must be a JSON object"]
    if trace.get("trace_version") != PROGRAM_TRACE_VERSION:
        errs.append(f"trace_version must be {PROGRAM_TRACE_VERSION!r}")
    program_d = trace.get("program")
    if not isinstance(program_d, Mapping):
        errs.append("program_trace.program must be an object")
    else:
        v = validate_rule_program(dict(program_d))
        if not v.get("ok"):
            errs.append(f"program invalid: {v.get('reason')}")
        elif str(trace.get("program_id") or "") != str(program_d.get("program_id") or ""):
            errs.append("program_id mismatch vs program")
    verdict = str(trace.get("verdict") or "")
    if verdict not in PROGRAM_VERDICTS:
        errs.append(f"verdict {verdict!r} not in {sorted(PROGRAM_VERDICTS)}")
    outcome = trace.get("outcome")
    if outcome is not None and outcome not in BASE_RULES:
        errs.append(f"outcome {outcome!r} not in {sorted(BASE_RULES)}")
    for key in ("branches", "conditions", "baskets", "leaves", "superseded",
                "excluded_struck_spans", "errors"):
        if not isinstance(trace.get(key), list):
            errs.append(f"{key} must be a list")
    branch_ids = [str(b.get("node_id")) for b in (trace.get("branches") or [])
                  if isinstance(b, Mapping)]
    if len(branch_ids) != len(set(branch_ids)):
        errs.append("duplicate branch node_id in trace")
    for b in trace.get("branches") or []:
        if isinstance(b, Mapping) and str(b.get("status") or "") not in _BRANCH_STATUSES:
            errs.append(f"branch {b.get('node_id')!r} has unknown status {b.get('status')!r}")
    breached = any(_basket_breached(b) for b in (trace.get("baskets") or []))
    winning_bid = str(trace.get("winning_basket_id") or "")
    winning_breached = bool(winning_bid) and any(
        isinstance(b, Mapping) and str(b.get("basket_id") or "") == winning_bid
        and _basket_breached(b) for b in (trace.get("baskets") or []))
    if verdict == "COMPLIANT_CERTIFIED":
        if trace.get("errors"):
            errs.append("COMPLIANT_CERTIFIED with recorded errors")
        if winning_breached:
            errs.append("COMPLIANT_CERTIFIED with a breached winning basket")
        if winning_bid:
            prog_baskets = program_d.get("baskets") if isinstance(program_d, Mapping) else None
            parent_of = {str(b.get("basket_id")): b.get("sublimit_of")
                         for b in (prog_baskets or [])
                         if isinstance(b, Mapping) and b.get("basket_id")}
            seen_ids = {winning_bid}
            cur_parent = parent_of.get(winning_bid)
            while cur_parent is not None and str(cur_parent) not in seen_ids:
                seen_ids.add(str(cur_parent))
                anc_entries = [b for b in (trace.get("baskets") or [])
                               if isinstance(b, Mapping)
                               and str(b.get("basket_id") or "") == str(cur_parent)]
                if any(_basket_breached(b) for b in anc_entries):
                    errs.append(
                        f"COMPLIANT_CERTIFIED with breached sublimit ancestor "
                        f"{cur_parent!r} of winning basket {winning_bid!r}")
                cur_parent = parent_of.get(str(cur_parent))
            wb = [b for b in (trace.get("baskets") or []) if isinstance(b, Mapping)
                  and str(b.get("basket_id") or "") == winning_bid]
            if not wb:
                errs.append("COMPLIANT_CERTIFIED with winning basket missing from baskets")
            elif any(str(b.get("status") or "") != "ok" for b in wb):
                errs.append("COMPLIANT_CERTIFIED with winning basket status != 'ok'")
        if any(isinstance(b, Mapping) and b.get("status") == "needs_review"
               for b in (trace.get("branches") or [])):
            errs.append("COMPLIANT_CERTIFIED with a needs_review branch")
    if verdict == "BREACHED" and not breached:
        errs.append("BREACHED verdict with no breached basket")
    return errs


__all__ += [
    "PROGRAM_TRACE_VERSION",
    "PROGRAM_CYCLE",
    "PROGRAM_VERDICTS",
    "ProgramCycleError",
    "ProgramTrace",
    "evaluate_program",
    "validate_program_trace",
]
