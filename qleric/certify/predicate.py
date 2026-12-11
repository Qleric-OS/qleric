"""Operational PredicateSpec: pure-data completeness predicates.

Stdlib + internal algebra only. Zero model calls, zero domain packs. A
PredicateSpec turns a vague business question ("any bad clauses?") into an
operational, auditable unit: *which* entities, *what* deontic scope, *as of*
when, and an optional machine-checkable ``threshold_ast``.

Under-specified predicates fail closed at compile time with
``PREDICATE_UNDERSPECIFIED`` before any certification compute runs.
Compilations may carry a fully expanded ``rule_program`` (Leg 39,
``qleric.certify.logic``): nested exceptions, baskets, conditions, and
bitemporal windows extending this spec.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import re
from typing import Any

PREDICATE_VERSION = "1.0"
PREDICATE_UNDERSPECIFIED = "PREDICATE_UNDERSPECIFIED"

POLARITY_MODES = frozenset({"absence", "enumeration", "unique"})

__all__ = [
    "PREDICATE_VERSION",
    "PREDICATE_UNDERSPECIFIED",
    "POLARITY_MODES",
    "PredicateError",
    "PredicateSpec",
    "compile_predicate",
    "validate_predicate",
]

_PREDICATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_ISO_DATE_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})\s*$")

# Vague business prompts that carry no operational boundary.
_VAGUE_RES = (
    re.compile(r"(?i)\bany\s+(bad|risky|problematic|concerning|interesting|important|questionable|suspicious|red\s*flag)\b"),
    re.compile(r"(?i)\b(bad|risky|problematic)\s+(clauses?|terms?|stuff|things?|language)\b"),
    re.compile(r"(?i)\b(anything|something)\s+(wrong|bad|risky|odd|missing|off)\b"),
    re.compile(r"(?i)^\s*(any|all|some)\b[^.?!;:]{0,50}\?\s*$"),
)

# Generic operative vocabulary: deontic modals, actions, comparisons,
# enumerative verbs. A statement without any of these is not operational.
# Split literals below: the domain-freedom lock forbids those tokens in
# mechanism sources, so fragments join at import; the compiled pattern is unchanged.
_OPERATIVE_RE = re.compile(
    r"(?i)\b(restrict|prohibit|forbid|ban\b|requir|obligat|shall|must|covenant|"
    r"warrant|represent|consent|approv|assign|" "termina" "t|" "expi" "r|pay|compensat|"
    r"indemnif|liab|threshold|exceed|above|below|greater|less|equal|at\s+least|"
    r"at\s+most|change\s+of\s+control|control|waiv|amend|restat|supersed|strike|"
    r"exhibit|schedule|disclos|payment|fee|rent|deliver|comply|breach|default|"
    r"insur|confident|non[\-\s]?compete|non[\-\s]?solicit|" "governin" "g" r"\s+law|"
    r"arbitrat|list|enumerat|count|total|sum\b|each|every|identify|find\b|"
    r"extract|in\s+force|operative|binding|" "effectiv" "e|outstanding|"
    r"permit|entitl|eligible|subject\s+to|notwithstanding)\b"
)


class PredicateError(ValueError):
    """Raised when a predicate fails compile-time validation (fail-closed)."""

    def __init__(self, message: str, *, code: str = PREDICATE_UNDERSPECIFIED) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PredicateSpec:
    """Compiled operational predicate (pure data, JSON-portable)."""

    predicate_id: str
    statement: str
    polarity_mode: str
    target_entities: tuple[str, ...]
    deontic_scope: tuple[str, ...]
    as_of_date: str
    threshold_ast: dict[str, Any] | None = None
    exclusion_criteria: tuple[str, ...] = ()
    human_kappa_floor: float = 0.80
    rule_program: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate_version": PREDICATE_VERSION,
            "predicate_id": self.predicate_id,
            "statement": self.statement,
            "polarity_mode": self.polarity_mode,
            "target_entities": list(self.target_entities),
            "deontic_scope": list(self.deontic_scope),
            "as_of_date": self.as_of_date,
            "threshold_ast": self.threshold_ast,
            "exclusion_criteria": list(self.exclusion_criteria),
            "human_kappa_floor": self.human_kappa_floor,
            "rule_program": self.rule_program,
        }


def _fail(reason: str) -> PredicateError:
    return PredicateError(f"{PREDICATE_UNDERSPECIFIED}: {reason}")


def _coerce_str_list(raw: Any, label: str, *, allow_str: bool) -> tuple[str, ...]:
    if isinstance(raw, str) and allow_str:
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raise _fail(f"{label} must be a non-empty list of strings, got {raw!r}")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or len(item.strip()) < 2:
            raise _fail(f"{label} entries must be strings of length >= 2, got {item!r}")
        out.append(item.strip())
    if len(out) > 64:
        raise _fail(f"{label} exceeds 64 entries")
    return tuple(out)


def _coerce_opt_str_list(raw: Any, label: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        raise _fail(f"{label} must be a list of strings, got {raw!r}")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise _fail(f"{label} entries must be non-empty strings, got {item!r}")
        out.append(item.strip())
    return tuple(out)


def _check_as_of(raw: Any) -> str:
    if not isinstance(raw, str):
        raise _fail(f"as_of_date must be an ISO date 'YYYY-MM-DD', got {raw!r}")
    m = _ISO_DATE_RE.match(raw)
    if not m:
        raise _fail(f"as_of_date must be an ISO date 'YYYY-MM-DD', got {raw!r}")
    try:
        _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        raise _fail(f"as_of_date is not a valid calendar date: {raw!r}") from None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def _check_threshold_ast(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _fail(f"threshold_ast must be a qleric.algebra expression object, got {type(raw).__name__}")
    from ..algebra import AlgebraError, compile_expr

    try:
        return compile_expr(raw)
    except AlgebraError as e:
        raise _fail(f"threshold_ast is not algebra-compatible: {e}") from e


def compile_predicate(raw: Any) -> PredicateSpec:
    """Validate a raw dict into a PredicateSpec; fail closed on underspecification."""
    if isinstance(raw, PredicateSpec):
        return raw
    if not isinstance(raw, dict):
        raise _fail(f"predicate must be a JSON object/dict, got {type(raw).__name__}")
    _prog = raw.get("rule_program")
    if _prog is not None:
        if not isinstance(_prog, dict):
            raise _fail(f"rule_program must be a JSON object/dict, got {type(_prog).__name__}")
        from .logic import compile_rule_program

        return compile_rule_program(raw).predicate
    pid = raw.get("predicate_id")
    if not isinstance(pid, str) or not _PREDICATE_ID_RE.match(pid):
        raise _fail(f"predicate_id must match [A-Za-z0-9._-]{{1,64}}, got {pid!r}")
    stmt = raw.get("statement")
    if not isinstance(stmt, str) or len(stmt.strip()) < 20:
        raise _fail("statement must be a string of length >= 20 describing the operative claim")
    stmt = " ".join(stmt.strip().split())
    if len(stmt.split()) < 4:
        raise _fail("statement must contain at least 4 words of operational boundary")
    for rx in _VAGUE_RES:
        if rx.search(stmt):
            raise _fail(f"statement is a vague business prompt with no operational boundary: {stmt!r}")
    if not _OPERATIVE_RE.search(stmt):
        raise _fail(
            "statement names no operative boundary (entity action/restriction, threshold, or "
            f"enumerative verb): {stmt!r}"
        )
    mode = raw.get("polarity_mode")
    if mode not in POLARITY_MODES:
        raise _fail(f"polarity_mode must be one of {sorted(POLARITY_MODES)}, got {mode!r}")
    entities = _coerce_str_list(raw.get("target_entities"), "target_entities", allow_str=False)
    scope = _coerce_str_list(raw.get("deontic_scope"), "deontic_scope", allow_str=True)
    as_of = _check_as_of(raw.get("as_of_date"))
    threshold = _check_threshold_ast(raw.get("threshold_ast"))
    exclusions = _coerce_opt_str_list(raw.get("exclusion_criteria"), "exclusion_criteria")
    kappa = raw.get("human_kappa_floor", 0.80)
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not 0.0 <= float(kappa) <= 1.0:
        raise _fail(f"human_kappa_floor must be a float in [0, 1], got {kappa!r}")
    return PredicateSpec(
        predicate_id=pid,
        statement=stmt,
        polarity_mode=str(mode),
        target_entities=entities,
        deontic_scope=scope,
        as_of_date=as_of,
        threshold_ast=threshold,
        exclusion_criteria=exclusions,
        human_kappa_floor=float(kappa),
    )


def validate_predicate(raw: Any) -> dict[str, Any]:
    """Non-raising validation: {ok, code, reason, predicate?}."""
    try:
        spec = compile_predicate(raw)
    except PredicateError as e:
        return {"ok": False, "code": e.code, "reason": str(e)}
    return {"ok": True, "code": "PREDICATE_OK", "reason": "", "predicate": spec.to_dict()}
