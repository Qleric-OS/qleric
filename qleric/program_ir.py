"""Pure-data AST & compiler for compositional rule programs (Leg 39 + Leg 49).

Supports nested exceptions, baskets (fixed, grower ``greater_of``/``lesser_of``/
``pct_of``, nested ``sublimit_of``/``parent_basket_id`` pools, coupled
``pro_forma`` incurrence inequalities, scope/tier transition edges,
``reclassifiable`` flags), conditions, bitemporal windows, and first-class
``assumptions`` branches for ambiguity sensitivity.

Mechanism: stdlib + ``qleric.algebra``; ``bind_state_facts`` additionally
uses ``qleric.identity`` canonical-metric aliasing / verified durations.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Any, Iterator, Mapping, Sequence

from .algebra import AlgebraError, collect_leaf_refs, compile_expr, evaluate_derived_fields
from .identity import METRIC_FIELD_ALIASES, canonical_metric, claim_duration, period_year

RULE_PROGRAM_VERSION = "1.0"
RULE_UNDERSPECIFIED = "RULE_UNDERSPECIFIED"

BASE_RULES = frozenset({"ALLOW", "DENY", "REQUIRE"})
CYCLE_MODES = frozenset({"pre_cap", "post_cap"})
ACTION_KINDS = frozenset({"incur", "transfer", "reclassify", "designate"})

MAX_EXCEPTION_DEPTH = 8
_MAX_EXCEPTIONS = 64
_MAX_BASKETS = 32
_MAX_CONDITIONS = 64
_MAX_WINDOWS = 32
_MAX_ASSUMPTIONS = 32
_MAX_DERIVED_FIELDS = 32
_MAX_CROSS_TRIGGERS = 32
_MAX_GOVERNANCE_RULES = 32
CROSS_EVENT_KINDS = frozenset({"breach", "accelerate"})
_MAX_REFS = 16
_MAX_LABEL_LEN = 200
_MAX_VERBATIM_LEN = 2000

_BOOL_OPS = frozenset({"gt", "ge", "lt", "le", "eq", "ne", "and", "or", "not"})
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")

_PROGRAM_KEYS = frozenset({
    "program_id", "base_rule", "exceptions", "baskets", "conditions",
    "temporal_windows", "assumptions", "derived_fields", "cross_triggers",
    "governance_rules", "instrument_meta", "name", "statement", "as_of_date",
    "threshold_ast", "predicate_id",
})
_PREDICATE_KEYS = (
    "predicate_id", "name", "statement", "polarity_mode", "target_entities",
    "deontic_scope", "as_of_date", "threshold_ast", "exclusion_criteria",
    "human_kappa_floor", "predicate_version",
)

__all__ = [
    "RULE_PROGRAM_VERSION", "RULE_UNDERSPECIFIED", "BASE_RULES", "CYCLE_MODES",
    "ACTION_KINDS", "MAX_EXCEPTION_DEPTH", "LogicError", "RuleProgramError",
    "ConditionSpec", "TemporalWindowSpec", "AssumptionSpec", "BasketSpec",
    "ExceptionSpec", "DerivedFieldSpec", "CrossTriggerSpec", "GovernanceRuleSpec",
    "RuleProgram",
    "compile_rule_program", "validate_rule_program", "resolve_temporal_window",
    "apply_assumptions", "materialize_derived_fields",
    "bind_state_facts", "_sublimit_maps", "_validate_sublimit_links",
    "_expand_cap_sugar",
]


class LogicError(ValueError):
    """Raised when a rule program fails compile-time validation (fail-closed)."""

    def __init__(self, message: str, *, code: str = RULE_UNDERSPECIFIED) -> None:
        super().__init__(message)
        self.code = code


RuleProgramError = LogicError


# ---------------------------------------------------------------------------
# Typed IR nodes (pure data, JSON-portable)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AssumptionSpec:
    """One explicit ambiguity branch parameter inside a compiled program."""

    assumption_id: str
    default: bool = False
    branches: tuple[bool, ...] = (False, True)
    section_id: str = ""
    verbatim: str = ""
    doc_id: str = ""
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "assumption_id": self.assumption_id,
            "default": self.default,
            "branches": list(self.branches),
            "section_id": self.section_id,
            "verbatim": self.verbatim,
            "doc_id": self.doc_id,
            "label": self.label,
        }


@dataclass(frozen=True)
class DerivedFieldSpec:
    """One per-program named metric definition over base/derived fields.

    Evaluated per program (see :func:`materialize_derived_fields`), so two
    programs in one state may bind the same metric name to different
    formulas with zero collision.
    """

    name: str
    expr: dict[str, Any]
    label: str = ""
    type: str = ""
    unit: str = ""
    currency: str = ""
    scale: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "expr": copy.deepcopy(self.expr)}
        if self.label:
            out["label"] = self.label
        if self.type:
            out["type"] = self.type
        if self.unit:
            out["unit"] = self.unit
        if self.currency:
            out["currency"] = self.currency
        if self.scale is not None:
            out["scale"] = self.scale
        return out


@dataclass(frozen=True)
class ConditionSpec:
    """One boolean/comparison guard over an algebra expression."""

    condition_id: str
    expr: dict[str, Any]
    label: str = ""
    temporal_window_id: str | None = None
    when_assumption: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "condition_id": self.condition_id,
            "expr": self.expr,
            "label": self.label,
            "temporal_window_id": self.temporal_window_id,
        }
        if self.when_assumption is not None:
            out["when_assumption"] = self.when_assumption
        return out


@dataclass(frozen=True)
class TemporalWindowSpec:
    """One bitemporal resolution window evaluated directly by :func:`resolve_temporal_window`."""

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
    """Per-item / aggregate / pro-forma cap with optional sublimit, scope & branch metadata."""

    basket_id: str
    cycle_mode: str
    per_item_cap: dict[str, Any] | None = None
    aggregate_cap: dict[str, Any] | None = None
    condition_ids: tuple[str, ...] = ()
    temporal_window_id: str | None = None
    label: str = ""
    sublimit_of: str | None = None
    from_scope: str | None = None
    to_scope: str | None = None
    tier: int | str | None = None
    reclassifiable: bool = False
    pro_forma: dict[str, Any] | list[dict[str, Any]] | None = None
    when_assumption: str | None = None
    action_kind: str | None = None
    requires_scope_capacity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "basket_id": self.basket_id,
            "label": self.label,
            "per_item_cap": self.per_item_cap,
            "aggregate_cap": self.aggregate_cap,
            "cycle_mode": self.cycle_mode,
            "conditions": list(self.condition_ids),
            "temporal_window_id": self.temporal_window_id,
            "sublimit_of": self.sublimit_of,
        }
        if self.from_scope is not None:
            out["from_scope"] = self.from_scope
        if self.to_scope is not None:
            out["to_scope"] = self.to_scope
        if self.tier is not None:
            out["tier"] = self.tier
        if self.reclassifiable:
            out["reclassifiable"] = True
        if self.pro_forma is not None:
            out["pro_forma"] = copy.deepcopy(self.pro_forma)
        if self.when_assumption is not None:
            out["when_assumption"] = self.when_assumption
        if self.action_kind is not None:
            out["action_kind"] = self.action_kind
        if self.requires_scope_capacity is not None:
            out["requires_scope_capacity"] = self.requires_scope_capacity
        return out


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
    when_assumption: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "exception_id": self.exception_id,
            "label": self.label,
            "effect": self.effect,
            "conditions": list(self.condition_ids),
            "basket_id": self.basket_id,
            "temporal_window_id": self.temporal_window_id,
            "exceptions": [e.to_dict() for e in self.exceptions],
        }
        if self.when_assumption is not None:
            out["when_assumption"] = self.when_assumption
        return out


@dataclass(frozen=True)
class CrossTriggerSpec:
    """One cross-program event edge declared on the *affected* program.

    When the ``source_program_id`` program suffers exactly ``on_event``, this
    program suffers ``effect`` (subject to ``threshold_expr`` gating in
    this program's fact view overlaid on the source view when present).
    """

    trigger_id: str
    source_program_id: str
    on_event: str
    effect: str
    threshold_expr: dict[str, Any] | None = None
    cure_days: int | None = None
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "trigger_id": self.trigger_id,
            "source_program_id": self.source_program_id,
            "on_event": self.on_event,
            "effect": self.effect,
        }
        if self.threshold_expr is not None:
            out["threshold_expr"] = copy.deepcopy(self.threshold_expr)
        if self.cure_days is not None:
            out["cure_days"] = self.cure_days
        if self.label:
            out["label"] = self.label
        return out


@dataclass(frozen=True)
class GovernanceRuleSpec:
    """One approval-threshold rule over proposed structural changes.

    A rule with ``is_default`` is the program's fallback majority gate
    (at most one per program; it declares no scope tags or targets).
    A non-default rule matches a proposed change when its scope tags
    intersect the change tags and its target ids (when declared)
    contain the change target. ``bypass_assumption`` names a declared
    assumption whose True branch lowers this gate to the default
    threshold (see solve.consent).
    """

    rule_id: str
    threshold_pct: float
    scope_tags: tuple[str, ...] = ()
    target_ids: tuple[str, ...] = ()
    bypass_assumption: str | None = None
    section_id: str = ""
    verbatim: str = ""
    label: str = ""
    is_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule_id": self.rule_id,
            "threshold_pct": self.threshold_pct,
        }
        if self.scope_tags:
            out["scope_tags"] = list(self.scope_tags)
        if self.target_ids:
            out["target_ids"] = list(self.target_ids)
        if self.bypass_assumption is not None:
            out["bypass_assumption"] = self.bypass_assumption
        if self.section_id:
            out["section_id"] = self.section_id
        if self.verbatim:
            out["verbatim"] = self.verbatim
        if self.label:
            out["label"] = self.label
        if self.is_default:
            out["is_default"] = True
        return out


@dataclass(frozen=True)
class RuleProgram:
    """Compiled compositional rule program with optional metadata & assumption branches."""

    program_id: str
    predicate: dict[str, Any] = field(default_factory=dict)
    base_rule: str = ""
    exceptions: tuple[ExceptionSpec, ...] = ()
    baskets: tuple[BasketSpec, ...] = ()
    conditions: tuple[ConditionSpec, ...] = ()
    temporal_windows: tuple[TemporalWindowSpec, ...] = ()
    assumptions: tuple[AssumptionSpec, ...] = ()
    derived_fields: tuple[DerivedFieldSpec, ...] = ()
    cross_triggers: tuple[CrossTriggerSpec, ...] = ()
    governance_rules: tuple[GovernanceRuleSpec, ...] = ()
    instrument_meta: dict[str, Any] = field(default_factory=dict)
    _expr_cache: dict[int, tuple[Any, dict[str, Any]]] = field(
        default_factory=dict, compare=False, repr=False)
    _static_refs: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicate", _compile_metadata(self.predicate))
        _validate_sublimit_links(self.baskets)
        _check_derived_acyclic(self.derived_fields)
        if sum(1 for r in self.governance_rules if r.is_default) > 1:
            raise _fail("at most one default governance rule per program")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "program_version": RULE_PROGRAM_VERSION,
            "program_id": self.program_id,
            "predicate": copy.deepcopy(self.predicate),
            "base_rule": self.base_rule,
            "exceptions": [e.to_dict() for e in self.exceptions],
            "baskets": [b.to_dict() for b in self.baskets],
            "conditions": [c.to_dict() for c in self.conditions],
            "temporal_windows": [w.to_dict() for w in self.temporal_windows],
        }
        if self.assumptions:
            out["assumptions"] = [a.to_dict() for a in self.assumptions]
        if self.derived_fields:
            out["derived_fields"] = [d.to_dict() for d in self.derived_fields]
        if self.cross_triggers:
            out["cross_triggers"] = [t.to_dict() for t in self.cross_triggers]
        if self.governance_rules:
            out["governance_rules"] = [g.to_dict() for g in self.governance_rules]
        if self.instrument_meta:
            out["instrument_meta"] = dict(self.instrument_meta)
        return out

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

    def assumption_by_id(self, assumption_id: str) -> AssumptionSpec | None:
        for a in self.assumptions:
            if a.assumption_id == assumption_id:
                return a
        return None

    def iter_exceptions(self) -> Iterator[tuple[int, ExceptionSpec]]:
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


def resolve_temporal_window(window: TemporalWindowSpec, corpus: Any = None) -> dict[str, Any]:
    """Evaluate one compiled window directly from its bitemporal bounds."""
    from .temporal import normalize_as_of

    def _n(raw: str | None) -> str | None:
        return normalize_as_of(raw) if raw else None

    as_of = normalize_as_of(window.as_of)
    vf, vt, filed = _n(window.valid_from), _n(window.valid_to), _n(window.filed_as_of)
    active = ((vf is None or vf <= as_of) and (vt is None or as_of <= vt)
              and (filed is None or filed <= as_of))
    return {"window_id": window.window_id, "as_of": as_of, "active": active,
            "valid_from": vf, "valid_to": vt, "filed_as_of": filed,
            "value": None, "doc_id": None, "grounded": False,
            "mechanisms": ["temporal-window-active" if active else "temporal-window-inactive"],
            "chain": [], "cost_usd": 0.0}


# ---------------------------------------------------------------------------
# Compiler helpers (fail-closed)
# ---------------------------------------------------------------------------

def _fail(reason: str) -> LogicError:
    return LogicError(f"{RULE_UNDERSPECIFIED}: {reason}")


def _check_id(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not _ID_RE.match(raw):
        raise _fail(f"{label} must match [A-Za-z0-9._-]{{1,64}}, got {raw!r}")
    return raw


def _check_scope(raw: Any, label: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not _SCOPE_RE.match(raw.strip()):
        raise _fail(f"{label} must match [A-Za-z0-9._-]{{1,64}}, got {raw!r}")
    return raw.strip()


def _check_tier(raw: Any, label: str) -> int | str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise _fail(f"{label} must be int or str, got bool")
    if isinstance(raw, int):
        if raw < 0:
            raise _fail(f"{label} integer tier must be >= 0, got {raw}")
        return raw
    if isinstance(raw, str) and raw.strip():
        return _check_scope(raw.strip(), label)
    raise _fail(f"{label} must be int or non-empty str, got {raw!r}")


def _check_label(raw: Any, label: str, max_len: int = _MAX_LABEL_LEN) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise _fail(f"{label} must be a string, got {type(raw).__name__}")
    out = " ".join(raw.strip().split())
    if len(out) > max_len:
        raise _fail(f"{label} exceeds {max_len} chars")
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


def _check_when_assumption(raw: Any, label: str, *, known: set[str]) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise _fail(f"{label} must be a non-empty assumption id (optionally prefixed with '!'), got {raw!r}")
    s = raw.strip()
    neg = s.startswith("!")
    aid = s[1:] if neg else s
    _check_id(aid, label)
    if aid not in known:
        raise _fail(f"{label} references unknown assumption id {aid!r}")
    return f"!{aid}" if neg else aid


def _compile_metadata(raw: Any) -> dict[str, Any]:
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
    """(ancestors, descendants) per basket from ``sublimit_of`` links."""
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
                raise _fail(f"basket {bid!r} sublimit_of cycle detected at {cur_s!r}")
            parent = by_id.get(cur_s)
            if parent is None:
                raise _fail(f"basket {bid!r} sublimit_of references unknown id {cur_s!r}")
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


def _compile_one_pro_forma(raw: Any, label: str) -> dict[str, Any]:
    """Compile one coupled self-referential incurrence test ``{var, expr, currency?, unit?}``."""
    node = _node_dict(raw, label)
    _unknown_keys(node, frozenset({"var", "expr", "currency", "unit", "max_bound"}), label)
    var = _check_id(node.get("var", "x"), f"{label}.var")
    if "expr" not in node:
        raise _fail(f"{label} requires a boolean/comparison 'expr'")
    expr = _compile_condition_expr(node["expr"], f"{label}.expr")
    out: dict[str, Any] = {"var": var, "expr": expr}
    if node.get("currency") is not None:
        out["currency"] = str(node["currency"]).strip().upper()
    if node.get("unit") is not None:
        out["unit"] = str(node["unit"]).strip()
    if node.get("max_bound") is not None:
        mb = node["max_bound"]
        if isinstance(mb, bool) or not isinstance(mb, (int, float)) or float(mb) <= 0:
            raise _fail(f"{label}.max_bound must be a positive number, got {mb!r}")
        out["max_bound"] = float(mb)
    return out


def _compile_pro_forma(raw: Any, label: str) -> dict[str, Any] | list[dict[str, Any]]:
    """Compile a pro-forma test: one constraint dict or a list of simultaneous
    constraints (all must hold; solver binds at ``min_i(x_i)``)."""
    if isinstance(raw, list):
        if not raw:
            raise _fail(f"{label} must be a non-empty constraint list")
        return [_compile_one_pro_forma(item, f"{label}[{i}]") for i, item in enumerate(raw)]
    return _compile_one_pro_forma(raw, label)


def _compile_assumption(raw: Any, seen: set[str]) -> AssumptionSpec:
    node = _node_dict(raw, "assumptions entry")
    _unknown_keys(node, frozenset({
        "assumption_id", "default", "branches", "section_id", "verbatim", "doc_id", "label",
    }), "assumption")
    aid = _check_id(node.get("assumption_id"), "assumption assumption_id")
    _claim_id(aid, seen, "assumption")
    default = node.get("default", False)
    if not isinstance(default, bool):
        raise _fail(f"assumption {aid!r} default must be a bool, got {default!r}")
    branches_raw = node.get("branches", [False, True])
    if not isinstance(branches_raw, list) or not branches_raw or not all(isinstance(b, bool) for b in branches_raw):
        raise _fail(f"assumption {aid!r} branches must be a non-empty list of bools")
    branches = tuple(dict.fromkeys(branches_raw))
    if default not in branches:
        raise _fail(f"assumption {aid!r} default {default!r} not in branches {list(branches)}")
    return AssumptionSpec(
        assumption_id=aid,
        default=default,
        branches=branches,
        section_id=_check_label(node.get("section_id"), "assumption section_id"),
        verbatim=_check_label(node.get("verbatim"), "assumption verbatim", max_len=_MAX_VERBATIM_LEN),
        doc_id=_check_label(node.get("doc_id"), "assumption doc_id"),
        label=_check_label(node.get("label"), "assumption label"),
    )


def _check_derived_acyclic(specs: tuple[DerivedFieldSpec, ...]) -> None:
    """Fail closed when per-program derived definitions reference cyclically."""
    if not specs:
        return
    names = {d.name for d in specs}
    graph: dict[str, set[str]] = {}
    for d in specs:
        deps = {str(leaf["field"]) for leaf in collect_leaf_refs(d.expr) if leaf.get("field")}
        graph[d.name] = deps & names
    state: dict[str, int] = {}

    def _visit(node: str) -> None:
        mark = state.get(node, 0)
        if mark == 1:
            raise _fail(f"derived field cycle involving {node!r}")
        if mark == 2:
            return
        state[node] = 1
        for nxt in sorted(graph.get(node, ())):
            _visit(nxt)
        state[node] = 2

    for name in sorted(names):
        _visit(name)


def _compile_derived_field(raw: Any, seen: set[str]) -> DerivedFieldSpec:
    node = _node_dict(raw, "derived_fields entry")
    _unknown_keys(node, frozenset({
        "name", "expr", "label", "type", "unit", "currency", "scale",
    }), "derived field")
    name = _check_id(node.get("name"), "derived field name")
    _claim_id(name, seen, "derived field")
    if "expr" not in node:
        raise _fail(f"derived field {name!r} requires an 'expr'")
    expr = _compile_cap_expr(node["expr"], f"derived field {name!r} expr")
    typ = str(node.get("type") or "").strip().lower()
    if typ and typ not in ("money", "number", "pct", "date", "dur"):
        raise _fail(f"derived field {name!r} type must be money|number|pct|date|dur, got {typ!r}")
    scale: float | None = None
    if node.get("scale") is not None:
        raw_scale = node["scale"]
        if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
            raise _fail(f"derived field {name!r} scale must be a number, got {raw_scale!r}")
        scale = float(raw_scale)
        if scale == 0.0:
            raise _fail(f"derived field {name!r} scale must be non-zero")
    return DerivedFieldSpec(
        name=name, expr=expr,
        label=_check_label(node.get("label"), "derived field label"),
        type=typ,
        unit=str(node.get("unit") or "").strip(),
        currency=str(node.get("currency") or "").strip().upper(),
        scale=scale,
    )


def _compile_cross_trigger(raw: Any, seen: set[str]) -> CrossTriggerSpec:
    node = _node_dict(raw, "cross_triggers entry")
    _unknown_keys(node, frozenset({
        "trigger_id", "source_program_id", "on_event", "threshold_expr",
        "effect", "cure_days", "label",
    }), "cross trigger")
    trigger_id = _check_id(node.get("trigger_id"), "cross trigger trigger_id")
    _claim_id(trigger_id, seen, "cross trigger")

    def _event(raw_v: Any, label: str) -> str:
        if not isinstance(raw_v, str) or raw_v.strip().lower() not in CROSS_EVENT_KINDS:
            raise _fail(f"cross trigger {trigger_id!r} {label} must be one of "
                        f"{sorted(CROSS_EVENT_KINDS)}, got {raw_v!r}")
        return raw_v.strip().lower()

    threshold: dict[str, Any] | None = None
    if node.get("threshold_expr") is not None:
        thr_label = f"cross trigger {trigger_id!r} threshold_expr"
        try:
            threshold = _compile_cap_expr(node["threshold_expr"], thr_label)
        except LogicError:
            threshold = _compile_condition_expr(node["threshold_expr"], thr_label)
    cure = node.get("cure_days")
    if cure is not None and (isinstance(cure, bool) or not isinstance(cure, int) or cure < 0):
        raise _fail(f"cross trigger {trigger_id!r} cure_days must be a non-negative int, got {cure!r}")
    return CrossTriggerSpec(
        trigger_id=trigger_id,
        source_program_id=_check_id(
            node.get("source_program_id"), "cross trigger source_program_id"),
        on_event=_event(node.get("on_event"), "on_event"),
        effect=_event(node.get("effect"), "effect"),
        threshold_expr=threshold,
        cure_days=cure,
        label=_check_label(node.get("label"), "cross trigger label"),
    )


def _compile_instrument_meta(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    node = _node_dict(raw, "instrument_meta")
    _unknown_keys(node, frozenset({"priority", "doc_id", "label", "section_id",
                                   "stacking_order"}),
                  "instrument_meta")
    out: dict[str, Any] = {}
    prio = node.get("priority")
    if prio is not None:
        if isinstance(prio, bool) or not isinstance(prio, (int, float)):
            raise _fail(f"instrument_meta priority must be a number, got {prio!r}")
        out["priority"] = float(prio)
    for key in ("doc_id", "label", "section_id"):
        val = _check_label(node.get(key), f"instrument_meta {key}")
        if val:
            out[key] = val
    hint = node.get("stacking_order")
    if hint is not None:
        hint_s = str(hint).strip().lower().replace("-", "_").replace(" ", "_")
        if hint_s not in ("simultaneous", "ratio_first", "fixed_first"):
            raise _fail(f"instrument_meta stacking_order must be simultaneous|"
                        f"ratio_first|fixed_first, got {hint!r}")
        out["stacking_order"] = hint_s
    return out


def _compile_governance_rule(raw: Any, seen: set[str],
                             assumption_ids: set[str]) -> GovernanceRuleSpec:
    node = _node_dict(raw, "governance_rules entry")
    _unknown_keys(node, frozenset({
        "rule_id", "threshold_pct", "scope_tags", "target_ids",
        "bypass_assumption", "section_id", "verbatim", "label", "is_default",
    }), "governance rule")
    rule_id = _check_id(node.get("rule_id"), "governance rule rule_id")
    _claim_id(rule_id, seen, "governance rule")
    pct = node.get("threshold_pct")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise _fail(f"governance rule {rule_id!r} threshold_pct must be a number, got {pct!r}")
    threshold_pct = float(pct)
    if not (0.0 < threshold_pct <= 100.0):
        raise _fail(f"governance rule {rule_id!r} threshold_pct must be in (0, 100], "
                    f"got {pct!r}")
    is_default = node.get("is_default", False)
    if not isinstance(is_default, bool):
        raise _fail(f"governance rule {rule_id!r} is_default must be a bool, got {is_default!r}")

    def _str_list(key: str) -> tuple[str, ...]:
        raw_v = node.get(key)
        if raw_v is None:
            return ()
        if not isinstance(raw_v, (list, tuple)):
            raise _fail(f"governance rule {rule_id!r} {key} must be a list, "
                        f"got {type(raw_v).__name__}")
        return tuple(dict.fromkeys(
            _check_id(v, f"governance rule {key} entry") for v in raw_v))

    scope_tags = _str_list("scope_tags")
    target_ids = _str_list("target_ids")
    if is_default and (scope_tags or target_ids):
        raise _fail(f"governance rule {rule_id!r} is_default must not declare "
                    f"scope_tags or target_ids")
    bypass = node.get("bypass_assumption")
    if bypass is not None:
        bypass = _check_id(bypass, "governance rule bypass_assumption")
        if bypass not in assumption_ids:
            raise _fail(f"governance rule {rule_id!r} bypass_assumption {bypass!r} "
                        f"is not a declared assumption")
    return GovernanceRuleSpec(
        rule_id=rule_id, threshold_pct=threshold_pct,
        scope_tags=scope_tags, target_ids=target_ids,
        bypass_assumption=bypass,
        section_id=_check_label(node.get("section_id"), "governance rule section_id"),
        verbatim=_check_label(node.get("verbatim"), "governance rule verbatim",
                              max_len=_MAX_VERBATIM_LEN),
        label=_check_label(node.get("label"), "governance rule label"),
        is_default=is_default,
    )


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
        field_obj: dict[str, Any] = {"name": field_raw.strip()}
    elif isinstance(field_raw, dict):
        if not isinstance(field_raw.get("name"), str) or not field_raw.get("name", "").strip():
            raise _fail("temporal window field object requires a non-empty 'name'")
        field_obj = dict(field_raw)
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
        window_id=window_id, field=field_obj, as_of=as_of,
        filed_as_of=filed_as_of, valid_from=valid_from, valid_to=valid_to,
        label=_check_label(node.get("label"), "temporal window label"),
    )


def _compile_condition(raw: Any, seen: set[str], window_ids: set[str],
                       assumption_ids: set[str]) -> ConditionSpec:
    node = _node_dict(raw, "conditions entry")
    _unknown_keys(node, frozenset({
        "condition_id", "expr", "label", "temporal_window_id", "when_assumption",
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
        when_assumption=_check_when_assumption(
            node.get("when_assumption"), f"condition {condition_id!r} when_assumption",
            known=assumption_ids),
    )


def _compile_basket(raw: Any, seen: set[str], condition_ids: set[str],
                    window_ids: set[str], assumption_ids: set[str]) -> BasketSpec:
    node = _node_dict(raw, "baskets entry")
    _unknown_keys(node, frozenset({
        "basket_id", "label", "per_item_cap", "aggregate_cap", "cycle_mode",
        "conditions", "temporal_window_id", "sublimit_of", "parent_basket_id",
        "from_scope", "to_scope", "tier", "reclassifiable", "pro_forma",
        "when_assumption", "action_kind", "requires_scope_capacity",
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
    pro_forma_raw = node.get("pro_forma")
    if per_item is None and aggregate is None and pro_forma_raw is None:
        raise _fail(f"basket {basket_id!r} requires at least one of per_item_cap/aggregate_cap/pro_forma")
    if node.get("sublimit_of") is not None and node.get("parent_basket_id") is not None \
            and node["sublimit_of"] != node["parent_basket_id"]:
        raise _fail(f"basket {basket_id!r} conflicting sublimit_of and parent_basket_id")
    sublimit_raw = node.get("sublimit_of") if node.get("sublimit_of") is not None else node.get("parent_basket_id")
    sublimit_of = _check_id(sublimit_raw, f"basket {basket_id!r} sublimit_of") if sublimit_raw is not None else None
    reclass = node.get("reclassifiable", False)
    if not isinstance(reclass, bool):
        raise _fail(f"basket {basket_id!r} reclassifiable must be bool, got {reclass!r}")
    ak_raw = node.get("action_kind")
    action_kind: str | None = None
    if ak_raw is not None:
        if not isinstance(ak_raw, str) or ak_raw.strip().lower() not in ACTION_KINDS:
            raise _fail(f"basket {basket_id!r} action_kind must be one of {sorted(ACTION_KINDS)}, got {ak_raw!r}")
        action_kind = ak_raw.strip().lower()
    return BasketSpec(
        basket_id=basket_id,
        cycle_mode=cycle_raw.strip().lower(),
        per_item_cap=(_compile_cap_expr(per_item, f"basket {basket_id!r} per_item_cap")
                      if per_item is not None else None),
        aggregate_cap=(_compile_cap_expr(aggregate, f"basket {basket_id!r} aggregate_cap")
                       if aggregate is not None else None),
        condition_ids=_check_ref_list(
            node.get("conditions"), f"basket {basket_id!r} conditions", known=condition_ids),
        temporal_window_id=_check_ref(
            node.get("temporal_window_id"), f"basket {basket_id!r} temporal_window_id",
            known=window_ids),
        sublimit_of=sublimit_of,
        label=_check_label(node.get("label"), "basket label"),
        from_scope=_check_scope(node.get("from_scope"), f"basket {basket_id!r} from_scope"),
        to_scope=_check_scope(node.get("to_scope"), f"basket {basket_id!r} to_scope"),
        tier=_check_tier(node.get("tier"), f"basket {basket_id!r} tier"),
        reclassifiable=reclass,
        pro_forma=(_compile_pro_forma(pro_forma_raw, f"basket {basket_id!r} pro_forma")
                   if pro_forma_raw is not None else None),
        when_assumption=_check_when_assumption(
            node.get("when_assumption"), f"basket {basket_id!r} when_assumption",
            known=assumption_ids),
        action_kind=action_kind,
        requires_scope_capacity=_check_scope(
            node.get("requires_scope_capacity"), f"basket {basket_id!r} requires_scope_capacity"),
    )


def _compile_exception(
    raw: Any, *, depth: int, seen: set[str], condition_ids: set[str],
    basket_ids: set[str], window_ids: set[str], assumption_ids: set[str],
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
        "temporal_window_id", "exceptions", "when_assumption",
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
            node.get("conditions"), f"exception {exception_id!r} conditions", known=condition_ids),
        basket_id=_check_ref(
            node.get("basket_id"), f"exception {exception_id!r} basket_id", known=basket_ids),
        temporal_window_id=_check_ref(
            node.get("temporal_window_id"), f"exception {exception_id!r} temporal_window_id",
            known=window_ids),
        exceptions=tuple(
            _compile_exception(
                child, depth=depth + 1, seen=seen, condition_ids=condition_ids,
                basket_ids=basket_ids, window_ids=window_ids,
                assumption_ids=assumption_ids, counter=counter)
            for child in nested_raw),
        label=_check_label(node.get("label"), "exception label"),
        when_assumption=_check_when_assumption(
            node.get("when_assumption"), f"exception {exception_id!r} when_assumption",
            known=assumption_ids),
    )


def _normalize_assumptions_raw(raw: Any) -> list[dict[str, Any]]:
    """Accept either list[dict] or IssuerState-style {assumption_id: {...}} map."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, Mapping):
        out: list[dict[str, Any]] = []
        for aid, val in raw.items():
            row = dict(val) if isinstance(val, Mapping) else {}
            row.setdefault("assumption_id", str(aid))
            out.append(row)
        return out
    raise _fail(f"assumptions must be a list or mapping, got {type(raw).__name__}")


def compile_rule_program(raw: Any) -> RuleProgram:
    """Validate a raw dict into a ``RuleProgram``; fail closed."""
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
            merged.pop("predicate", None)
        work = {**work, **merged}
    if "predicate" in work:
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

    seen_assumptions: set[str] = set()
    assumptions_list = _normalize_assumptions_raw(work.get("assumptions"))
    if len(assumptions_list) > _MAX_ASSUMPTIONS:
        raise _fail(f"assumptions exceeds {_MAX_ASSUMPTIONS} entries")
    assumptions = tuple(_compile_assumption(a, seen_assumptions) for a in assumptions_list)

    seen_derived: set[str] = set()
    derived_fields = tuple(
        _compile_derived_field(d, seen_derived)
        for d in _check_list(work.get("derived_fields"), "derived_fields", _MAX_DERIVED_FIELDS))
    _check_derived_acyclic(derived_fields)
    seen_triggers: set[str] = set()
    cross_triggers = tuple(
        _compile_cross_trigger(t, seen_triggers)
        for t in _check_list(work.get("cross_triggers"), "cross_triggers", _MAX_CROSS_TRIGGERS))
    seen_gov: set[str] = set()
    governance_rules = tuple(
        _compile_governance_rule(g, seen_gov, seen_assumptions)
        for g in _check_list(work.get("governance_rules"), "governance_rules",
                             _MAX_GOVERNANCE_RULES))
    instrument_meta = _compile_instrument_meta(work.get("instrument_meta"))

    seen_windows: set[str] = set()
    windows = tuple(
        _compile_window(w, seen_windows)
        for w in _check_list(work.get("temporal_windows"), "temporal_windows", _MAX_WINDOWS))
    seen_conditions: set[str] = set()
    conditions = tuple(
        _compile_condition(c, seen_conditions, seen_windows, seen_assumptions)
        for c in _check_list(work.get("conditions"), "conditions", _MAX_CONDITIONS))
    seen_baskets: set[str] = set()
    baskets = tuple(
        _compile_basket(b, seen_baskets, seen_conditions, seen_windows, seen_assumptions)
        for b in _check_list(work.get("baskets"), "baskets", _MAX_BASKETS))
    _validate_sublimit_links(baskets)
    seen_exceptions: set[str] = set()
    counter = [0]
    exceptions = tuple(
        _compile_exception(
            e, depth=1, seen=seen_exceptions, condition_ids=seen_conditions,
            basket_ids=seen_baskets, window_ids=seen_windows,
            assumption_ids=seen_assumptions, counter=counter)
        for e in _check_list(work.get("exceptions"), "exceptions", _MAX_EXCEPTIONS))

    return RuleProgram(
        program_id=program_id, predicate=metadata, base_rule=base_rule,
        exceptions=exceptions, baskets=baskets, conditions=conditions,
        temporal_windows=windows, assumptions=assumptions,
        derived_fields=derived_fields, cross_triggers=cross_triggers,
        governance_rules=governance_rules, instrument_meta=instrument_meta,
    )


def validate_rule_program(raw: Any) -> dict[str, Any]:
    """Non-raising validation: ``{ok, code, reason, program?}``."""
    try:
        program = compile_rule_program(raw)
    except LogicError as e:
        return {"ok": False, "code": e.code, "reason": str(e)}
    except ValueError as e:
        return {"ok": False, "code": RULE_UNDERSPECIFIED, "reason": str(e)}
    return {"ok": True, "code": "RULE_OK", "reason": "", "program": program.to_dict()}


# ---------------------------------------------------------------------------
# Leg 49 helpers: assumption materialization & cross-doc IssuerState binding
# ---------------------------------------------------------------------------

def _branch_active(when_assumption: str | None, resolved: Mapping[str, bool]) -> bool:
    if when_assumption is None:
        return True
    if when_assumption.startswith("!"):
        return not bool(resolved.get(when_assumption[1:], False))
    return bool(resolved.get(when_assumption, False))


def apply_assumptions(program: Any,
                      assignment: Mapping[str, bool] | None = None) -> RuleProgram:
    """Materialize a concrete ``RuleProgram`` for one boolean assumption assignment.

    Unassigned assumption ids use their declared ``default``. Nodes whose
    ``when_assumption`` evaluates to False are pruned; sublimit links to
    pruned parents detach cleanly and exceptions pointing to pruned baskets
    are dropped so the resulting program always compiles cleanly.
    """
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    if not prog.assumptions and not assignment:
        return prog
    resolved: dict[str, bool] = {a.assumption_id: a.default for a in prog.assumptions}
    for k, v in (assignment or {}).items():
        if not isinstance(v, bool):
            raise _fail(f"assumption {k!r} assignment must be bool, got {v!r}")
        resolved[str(k)] = v

    kept_conds = tuple(
        ConditionSpec(
            condition_id=c.condition_id, expr=c.expr, label=c.label,
            temporal_window_id=c.temporal_window_id, when_assumption=None)
        for c in prog.conditions if _branch_active(c.when_assumption, resolved)
    )
    cond_ids = {c.condition_id for c in kept_conds}

    active_baskets = [b for b in prog.baskets if _branch_active(b.when_assumption, resolved)]
    active_bids = {b.basket_id for b in active_baskets}
    kept_baskets = tuple(
        BasketSpec(
            basket_id=b.basket_id, cycle_mode=b.cycle_mode,
            per_item_cap=b.per_item_cap, aggregate_cap=b.aggregate_cap,
            condition_ids=tuple(cid for cid in b.condition_ids if cid in cond_ids),
            temporal_window_id=b.temporal_window_id, label=b.label,
            sublimit_of=(b.sublimit_of if b.sublimit_of in active_bids else None),
            from_scope=b.from_scope, to_scope=b.to_scope, tier=b.tier,
            reclassifiable=b.reclassifiable, pro_forma=b.pro_forma,
            when_assumption=None, action_kind=b.action_kind,
            requires_scope_capacity=b.requires_scope_capacity)
        for b in active_baskets
    )

    def _filter_excs(nodes: tuple[ExceptionSpec, ...]) -> tuple[ExceptionSpec, ...]:
        out: list[ExceptionSpec] = []
        for exc in nodes:
            if not _branch_active(exc.when_assumption, resolved):
                continue
            if exc.basket_id is not None and exc.basket_id not in active_bids:
                continue
            out.append(ExceptionSpec(
                exception_id=exc.exception_id, effect=exc.effect,
                condition_ids=tuple(cid for cid in exc.condition_ids if cid in cond_ids),
                basket_id=exc.basket_id, temporal_window_id=exc.temporal_window_id,
                exceptions=_filter_excs(exc.exceptions), label=exc.label,
                when_assumption=None))
        return tuple(out)

    return RuleProgram(
        program_id=prog.program_id, predicate=prog.predicate,
        base_rule=prog.base_rule, exceptions=_filter_excs(prog.exceptions),
        baskets=kept_baskets, conditions=kept_conds,
        temporal_windows=prog.temporal_windows, assumptions=prog.assumptions,
        derived_fields=prog.derived_fields, cross_triggers=prog.cross_triggers,
        governance_rules=prog.governance_rules,
        instrument_meta=dict(prog.instrument_meta),
    )


def materialize_derived_fields(program: Any, fields: Any, *,
                               override_names: Any = None) -> dict[str, Any]:
    """Per-program derived view: base fields -> derived definitions -> caller values.

    Computes the program's ``derived_fields`` over ``fields`` (bare values
    or grounded records) and returns a records dict. A caller-supplied
    value under a derived name is stripped before computation and
    reapplied after, so explicit caller facts always win over computed
    definitions. ``override_names`` scopes which derived names may be
    overridden by caller values; a derived-name entry outside that scope
    (e.g. a bound statement claim) is dropped so it cannot silently
    defeat the program's own definition. ``None`` (default) allows every
    derived name to be overridden by ``fields``. Programs without
    derived fields return ``fields`` copied.
    """
    prog = program if isinstance(program, RuleProgram) else compile_rule_program(program)
    if not prog.derived_fields:
        return dict(fields or {})
    names = {d.name for d in prog.derived_fields}
    save_names = names if override_names is None else (
        {str(n) for n in override_names} & names)
    working: dict[str, Any] = {}
    saved: dict[str, Any] = {}
    for key, val in (fields or {}).items():
        if str(key) in names and str(key) not in save_names:
            continue
        rec = val if (isinstance(val, Mapping) and "value" in val) else {
            "value": val, "grounded": True}
        (saved if str(key) in save_names else working)[str(key)] = rec
    derived = evaluate_derived_fields([d.to_dict() for d in prog.derived_fields], working)
    out = dict(working)
    out.update(derived)
    out.update(saved)
    return out


def _claim_rec(claim: Mapping[str, Any], did: str, fval: float, cur: str,
               is_money: bool, pkey: str, stype: str) -> dict[str, Any]:
    """Bound-fact record for one winning claim (built lazily; most
    scanned claims lose the rank competition and never need one)."""
    display = f"{cur} {fval:.6f}".rstrip("0").rstrip(".") if is_money else fval
    return {
        "value": display, "numeric_value": fval,
        "currency": cur if is_money else None,
        "grounded": bool(claim.get("grounded", True)),
        "verbatim": str(claim.get("verbatim") or ""),
        "doc_id": str(claim.get("doc_id") or did),
        "page_number": claim.get("page_number"),
        "row_key": claim.get("row_key"),
        "period_key": pkey,
        "statement_type": stype,
        "source": "state_statement",
    }


@lru_cache(maxsize=8192)
def _canon_field_key_str(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def _canon_field_key(text: Any) -> str:
    return _canon_field_key_str(str(text or ""))


def _claim_rank(pkey: str, uk: str) -> tuple[int, int, str]:
    """Prefer currency-typed ISO-date claims over non-date/percent headers."""
    is_iso = 1 if (len(pkey) >= 4 and pkey[:4].isdigit()) else 0
    is_cur = 1 if uk in ("currency", "money") else 0
    return (is_cur, is_iso, pkey)


# Face-statement home per canonical concept: canonical competition prefers
# claims from the concept's own statement type, so footnote look-alikes
# ("cash" in a fair-value table) never win over the balance-sheet line.
_CANON_HOME: dict[str, str] = {
    **{c: "balance_sheet" for c in (
        "cash", "total_assets", "total_current_assets", "total_liabilities",
        "total_current_liabilities", "total_equity", "retained_earnings",
        "accounts_receivable", "inventory", "accounts_payable", "total_debt",
        "long_term_debt", "short_term_debt")},
    **{c: "income_statement" for c in (
        "revenue", "cost_of_revenue", "gross_profit", "operating_income",
        "interest_expense", "interest_income", "other_income_expense",
        "income_before_tax", "income_tax_expense", "net_income", "ebit",
        "ebitda", "da", "research_and_development",
        "selling_general_administrative", "eps_diluted", "diluted_shares")},
    **{c: "cash_flow" for c in ("operating_cash_flow", "capex")},
}
_CANON_SKIP_TYPES = frozenset({
    "sbc_footnote", "nongaap_reconciliation", "segment_breakdown",
    "debt_maturity", "debt_schedule",
})


def _magnitudes_consistent(*legs: Mapping[str, Any]) -> bool:
    """Scale sanity across LTM legs (duplicate tables may emit the same
    printed number at different multipliers): all-nonzero legs must lie
    within 1000x of each other, else the triple mixes scales."""
    vals = [abs(float(l["value"])) for l in legs]
    if any(v == 0 for v in vals):
        return True
    return max(vals) / min(vals) <= 1000.0


def _ltm_record(fy: Mapping[str, Any], curr: Mapping[str, Any],
                prev: Mapping[str, Any]) -> dict[str, Any]:
    value = float(fy["value"]) + float(curr["value"]) - float(prev["value"])
    cur = str(fy.get("currency") or "USD")
    display = f"{cur} {value:.6f}".rstrip("0").rstrip(".")
    prov = [{k: (float(leg["value"]) if k == "numeric_value"
                 else leg.get(k)) for k in (
                "doc_id", "verbatim", "period_key", "row_key",
                "duration", "statement_type", "numeric_value")}
            for leg in (fy, curr, prev)]
    return {
        "value": display, "numeric_value": value, "currency": cur,
        "grounded": True, "verbatim": str(curr.get("verbatim") or ""),
        "doc_id": str(curr.get("doc_id") or ""), "page_number": None,
        "row_key": curr.get("row_key"), "period_key": curr.get("period_key"),
        "statement_type": curr.get("statement_type"),
        "source": "ltm_derived",
        "ltm_provenance": prov,
        "ltm_legs": {"fy": prov[0], "ytd_current": prov[1], "ytd_prior": prov[2]},
    }


def _derive_ltm(legs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Fail-closed LTM: ``FY + YTD_curr - YTD_prev`` (all durations verified).

    Legs are pre-filtered to grounded money claims with verified
    durations. A triple is accepted only when, by period date, the
    prior YTD ends before the FY ends and the current YTD ends after
    it exactly 12 months after the prior YTD (same duration, same
    month-day suffix; bare-year periods compare by year), and all
    three legs share one currency. Off-calendar fiscal years align by
    date, not calendar year. Any gap returns ``None``. Latest filing
    wins per leg (sequence order).
    """
    def _best(cands: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        return max(cands, key=lambda c: int(c.get("seq") or 0)) if cands else None

    def _date_key(leg: Mapping[str, Any]) -> tuple[int, int, int]:
        suf = str(leg.get("suffix") or "")
        parts = suf.split("-")
        mo = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 12
        dy = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 31
        return (int(leg.get("year") or 0), mo, dy)

    fys = [l for l in legs if l.get("duration") == "FY" and l.get("year")]
    fys.sort(key=lambda l: (_date_key(l), int(l.get("seq") or 0)), reverse=True)
    for fy in fys:
        fy_date = _date_key(fy)
        fy_bare = not str(fy.get("suffix") or "")
        for dur in ("9M", "6M", "3M"):
            same_fx = [l for l in legs if l.get("duration") == dur
                       and l.get("currency") == fy.get("currency")]

            def _before_fy(leg: Mapping[str, Any]) -> bool:
                if _date_key(leg) < fy_date:
                    return True
                # Bare-year FY/YTD periods ("2024") compare equal by
                # construction; accept same-bare-year as the prior YTD.
                return fy_bare and not str(leg.get("suffix") or "") \
                    and leg.get("year") == fy.get("year")

            prevs = sorted((l for l in same_fx if _before_fy(l)),
                           key=lambda l: (_date_key(l), int(l.get("seq") or 0)),
                           reverse=True)
            for prev in prevs:
                prev_date = _date_key(prev)
                prev_bare = not str(prev.get("suffix") or "")

                def _is_curr(leg: Mapping[str, Any]) -> bool:
                    if fy_date >= _date_key(leg) and not (
                            fy_bare and not str(leg.get("suffix") or "")):
                        return False
                    if prev_bare or not str(leg.get("suffix") or ""):
                        return leg.get("year") == prev_date[0] + 1
                    # Fiscal calendars drift by days (52/53-week years):
                    # same YTD point ~12 months apart, never a different
                    # duration point (3M vs 6M legs are months apart).
                    import datetime as _dt
                    d0 = _dt.date(*prev_date)
                    d1 = _dt.date(*_date_key(leg))
                    return 358 <= (d1 - d0).days <= 372

                currs = sorted((l for l in same_fx if _is_curr(l)),
                               key=lambda l: (_date_key(l), int(l.get("seq") or 0)),
                               reverse=True)
                for curr in currs:
                    if not _magnitudes_consistent(fy, prev, curr):
                        continue
                    return _ltm_record(fy, curr, prev)
    return None


def _referenced_field_names(program: Any) -> set[str]:
    """Field leaves referenced by a program (raw dict or RuleProgram).

    Walks compiled exprs directly instead of ``to_dict()`` (which
    deep-copies predicate/pro-forma payloads on every bind). Equivalent
    coverage: predicate metadata, condition exprs, temporal-window
    fields, and basket caps/pro-forma exprs are the only places
    ``{"field": ...}`` leaves can appear in ``to_dict()`` output.
    Pro-forma loop variables (``var``) are bound dynamically by the
    bisection solver, never from state claims, so they are excluded
    within their own pro-forma expression.
    """
    names: set[str] = set()

    def _walk(node: Any, out: set[str]) -> None:
        if type(node) is dict or isinstance(node, Mapping):
            f = node.get("field")
            if isinstance(f, str) and f:
                out.add(f)
            for k, v in node.items():
                if k == "pro_forma":
                    _walk_pf(v, out)
                else:
                    _walk(v, out)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _walk(v, out)

    def _walk_pf(pf: Any, out: set[str]) -> None:
        if isinstance(pf, (list, tuple)):
            for item in pf:
                _walk_pf(item, out)
        elif type(pf) is dict or isinstance(pf, Mapping):
            var = str(pf.get("var") or "x")
            sub: set[str] = set()
            _walk(pf.get("expr"), sub)
            sub.discard(var)
            out.update(sub)

    if isinstance(program, RuleProgram):
        _walk(program.predicate, names)
        for c in program.conditions:
            _walk(c.expr, names)
        for w in program.temporal_windows:
            _walk(w.field, names)
        for b in program.baskets:
            _walk(b.per_item_cap, names)
            _walk(b.aggregate_cap, names)
            _walk_pf(b.pro_forma, names)
        for d in program.derived_fields:
            _walk(d.expr, names)
        for t in program.cross_triggers:
            _walk(t.threshold_expr, names)
    else:
        _walk(program, names)
    return names


_ALL_CANON_CONCEPTS = frozenset({
    "eps_diluted", "diluted_shares", "cash", "total_assets",
    "total_current_assets", "total_current_liabilities", "total_liabilities",
    "total_equity", "retained_earnings", "total_debt", "short_term_debt",
    "long_term_debt", "operating_cash_flow", "capex", "accounts_receivable",
    "inventory", "accounts_payable", "da", "ebitda", "ebit",
    "interest_expense", "interest_income", "other_income_expense",
    "income_before_tax", "income_tax_expense", "operating_income",
    "gross_profit", "cost_of_revenue", "research_and_development",
    "selling_general_administrative", "net_income", "revenue",
})


def bind_state_facts(program: Any, state: Any,
                     facts: Mapping[str, Any] | None = None,
                     *, period_key: str | None = None,
                     only_fields: set[str] | None = None) -> dict[str, Any]:
    """Cross-doc binding: merge latest grounded ``IssuerState`` claims into solver facts.

    Explicit caller ``facts`` win over ``state.facts``, which win over
    latest statement claims (ordered by filing sequence, then period_key).
    Every bound claim preserves its ``doc_id``, ``verbatim``, ``scaled_value``,
    and ``currency`` provenance.
    """
    if hasattr(state, "statements") and hasattr(state, "facts"):
        filings_raw = getattr(state, "filings", None) or []
        statements = getattr(state, "statements", None) or {}
        state_facts = getattr(state, "facts", None) or {}
    else:
        st = state.to_dict() if hasattr(state, "to_dict") else (dict(state) if (type(state) is dict or isinstance(state, Mapping)) else {})
        filings_raw = st.get("filings") or []
        statements = st.get("statements") or {}
        state_facts = st.get("facts") or {}
    def _has_val(v: Any) -> bool:
        if v is None:
            return False
        if isinstance(v, Mapping):
            return v.get("value") is not None or v.get("numeric_value") is not None or v.get("scaled_value") is not None
        return True

    merged: dict[str, Any] = {}
    needed: set[str] = _referenced_field_names(program) if program is not None else set()
    skip_scan = bool(needed) and not period_key and all(
        (_has_val(state_facts.get(k)) or ((type(facts) is dict or isinstance(facts, Mapping)) and k in facts))
        for k in needed
    )
    want_exact: set[str] | None = None
    want_concepts: set[str] | None = None
    want_ltm_concepts: set[str] | None = None
    if only_fields is not None:
        want_exact = set(only_fields)
        want_concepts = set()
        want_ltm_concepts = set()
        for f in only_fields:
            if f in _ALL_CANON_CONCEPTS:
                want_concepts.add(f)
            c = METRIC_FIELD_ALIASES.get(f)
            if c and c in _ALL_CANON_CONCEPTS:
                want_concepts.add(c)
            if f.startswith("ltm_"):
                base = f[4:]
                c2 = METRIC_FIELD_ALIASES.get(base) or (base if base in _ALL_CANON_CONCEPTS else None)
                if c2 and c2 in _ALL_CANON_CONCEPTS:
                    want_concepts.add(c2)
                    want_ltm_concepts.add(c2)
    filing_order = [str(f.get("doc_id") or "") for f in filings_raw if (type(f) is dict or isinstance(f, Mapping))]
    doc_ids = [] if skip_scan else (filing_order + [d for d in statements if d not in filing_order])
    claim_index: dict[str, dict[str, Any]] = {}
    claim_ranks: dict[str, tuple[int, int, str]] = {}
    exact_cranks: dict[str, Any] = {}
    canon_index: dict[str, dict[str, Any]] = {}
    canon_ranks: dict[str, tuple[int, int, int, str]] = {}
    ltm_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    _seq = 0
    for did in doc_ids:
        tables = statements.get(did) or []
        if type(tables) is dict or isinstance(tables, Mapping):
            tables = tables.get("tables") or []
        for tbl in tables:
            if type(tbl) is not dict and not isinstance(tbl, Mapping):
                continue
            tbl_stype = tbl.get("statement_type")
            for claim in tbl.get("claims") or []:
                if type(claim) is not dict and not isinstance(claim, Mapping):
                    continue
                if period_key and str(claim.get("period_key") or "") != str(period_key):
                    continue
                raw_row = claim.get("row_key") or claim.get("row_label")
                rk = _canon_field_key(raw_row)
                if not rk:
                    continue
                need_exact = want_exact is None or rk in want_exact
                stype = str(claim.get("statement_type") or tbl_stype or "other")
                concept: str | None = None
                if stype not in _CANON_SKIP_TYPES and (want_concepts is None or want_concepts):
                    concept = canonical_metric(raw_row, stype)
                need_canon = bool(concept) and (want_concepts is None or concept in want_concepts)
                if not need_exact and not need_canon:
                    continue
                val = claim.get("normalized_value", claim.get("scaled_value"))
                if val is None or isinstance(val, bool):
                    continue
                cur = str(claim.get("currency") or "USD").strip().upper()
                uk = str(claim.get("unit_kind") or "currency").strip().lower()
                fval = float(val)
                is_money = uk in ("currency", "money") or (uk == "number" and bool(cur) and abs(fval) >= 1e5)
                pkey = str(claim.get("period_key") or "")
                rank = _claim_rank(pkey, uk)
                _seq += 1
                crank = None
                if concept and stype not in _CANON_SKIP_TYPES:
                    home = 1 if _CANON_HOME.get(concept) == stype else 0
                    has_year = 1 if period_year(pkey) else 0
                    # Specificity: concise labels ("net income") beat
                    # qualified look-alikes ("net income attributable
                    # to noncontrolling interests ...").
                    spec = -len(rk.split("_"))
                    crank = (has_year, home) + rank + (spec,)
                rec: dict[str, Any] | None = None
                if need_exact:
                    prev_rank = claim_ranks.get(rk)
                    if prev_rank is None or rank >= prev_rank:
                        rec = _claim_rec(claim, did, fval, cur, is_money, pkey, stype)
                        claim_ranks[rk] = rank
                        claim_index[rk] = rec
                        exact_cranks[rk] = crank
                if need_canon and concept and crank is not None:
                    prev_c = canon_ranks.get(concept)
                    if prev_c is None or crank >= prev_c:
                        if rec is None:
                            rec = _claim_rec(claim, did, fval, cur, is_money, pkey, stype)
                        canon_ranks[concept] = crank
                        canon_index[concept] = rec
                    # H4.2 LTM legs: flow statements only, grounded money
                    # claims with a verified duration (stamp or header).
                    # Balance-sheet-home concepts are stocks (point-in-time):
                    # FY+YTD-YTD is wrong for them even when the row sits
                    # on a cash-flow statement (ending cash, WC lines).
                    if (want_ltm_concepts is None or concept in want_ltm_concepts) \
                            and stype in ("income_statement", "cash_flow", "other") \
                            and _CANON_HOME.get(concept) != "balance_sheet" \
                            and is_money and claim.get("grounded", True) is not False:
                        dur = claim_duration(claim)
                        if dur in ("FY", "3M", "6M", "9M"):
                            if rec is None:
                                rec = _claim_rec(claim, did, fval, cur, is_money, pkey, stype)
                            ltm_groups.setdefault((stype, concept), []).append({
                                "duration": dur, "year": period_year(pkey),
                                "suffix": pkey[4:] if len(pkey) > 4 and pkey[:4].isdigit() else "",
                                "value": fval, "currency": cur, "seq": _seq,
                                "doc_id": rec["doc_id"], "verbatim": rec["verbatim"],
                                "period_key": pkey, "row_key": claim.get("row_key"),
                                "statement_type": stype,
                            })
    # Bind matching claim keys + exact state.facts + explicit overrides.
    # Exact keys first; canonical concepts/aliases second (never override
    # an exact key); state.facts and explicit facts override both.
    for rk, rec in claim_index.items():
        merged[rk] = rec
    for concept, rec in canon_index.items():
        # Exact wins ties; a strictly better-ranked canonical claim
        # (face statement + real period) replaces a junk exact namesake
        # (e.g. footnote "cash" rows over the balance-sheet line).
        if concept not in merged:
            merged[concept] = rec
        elif exact_cranks.get(concept) is None \
                or canon_ranks.get(concept, ()) > exact_cranks[concept]:
            merged[concept] = rec
    for fld, concept in METRIC_FIELD_ALIASES.items():
        rec = canon_index.get(concept) or claim_index.get(concept)
        if rec is not None and fld not in merged:
            merged[fld] = rec
    for (stype, concept), legs in ltm_groups.items():
        ltm_rec = _derive_ltm(legs)
        if ltm_rec is None:
            continue
        key = f"ltm_{concept}"
        if key not in merged:
            merged[key] = ltm_rec
        for fld, c2 in METRIC_FIELD_ALIASES.items():
            if c2 == concept and f"ltm_{fld}" not in merged:
                merged[f"ltm_{fld}"] = ltm_rec
    # Fact records are flat scalars; downstream copies the top level
    # before handing values to evaluators, so a shallow copy suffices
    # (deepcopy per bind dominated profiled stress time). Non-mapping
    # values (e.g. table lists) keep the full deepcopy.
    for k, v in state_facts.items():
        sk = str(k)
        if sk in merged and not _has_val(v):
            continue
        merged[sk] = copy.copy(v) if isinstance(v, Mapping) else copy.deepcopy(v)
    for k, v in (facts or {}).items():
        merged[str(k)] = copy.copy(v) if isinstance(v, Mapping) else copy.deepcopy(v)
    return merged
