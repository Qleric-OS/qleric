"""Opt-in cheap neural confirmation gate (Leg 45 slice 45.3).

Deterministic triage first ($0, no model call): cosmetic-rename proof,
immaterial floors, formatting-only atom equality, and period-mismatch
magnitude blocks short-circuit before any network spend. Only the
ambiguous middle escalates to ``lm.chat`` on the cheap tier, and only
when the caller opts in (``enabled=True`` or an injected transport).
Keyless/disabled/error paths return findings unchanged apart from a
``confirmation`` annotation on gated records — fail-closed, never a
silent drop, never a fabricated verdict.

Canonical units/enums (join point; producers map onto these):
- Materiality floors are AND-semantics: material iff abs_usd >=
  ``min_abs_usd`` AND rel_impact >= ``min_rel_impact_pct``.
  Floor value per leg: ``max(producer_stamped, cfg)`` —
  a 0.0 stamp never lowers the gate floor (conjunctive ∧ policy).
- Relative impact is PERCENT-POINTS in ``*_pct`` / ``pct_of_headline*``
  fields (1.0 == 1%). Fraction-shaped fallbacks (``rel_impact``,
  ``rel_delta``) convert x100 exactly once at this boundary.
- Period durations are {3M, 6M, 9M, FY, UNKNOWN} uppercase; anything
  unparseable normalizes to UNKNOWN (magnitude blocked, never assumed).
- Producer names are primary (45.1: ``impact_usd_abs``,
  ``pct_of_headline``, ``thresholds{min_abs_usd,min_rel_impact_pct}``,
  ``prior_period_value(s)``, ``rename_candidates``; 45.2:
  ``impact_usd``, ``rel_delta``, ``shared_bounds``, ``atoms_old/new``,
  ``gate_outcome``). Gate-local names are fallbacks only.

Producer -> gate map: ``suppressed_immaterial`` -> SUPPRESS_IMMATERIAL;
``COSMETIC_RENAME_AMBIGUOUS`` / ``AMBIGUOUS_RENAME`` -> ESCALATE_NEURAL;
producer-deterministic ``COSMETIC_RENAME`` -> SUPPRESS_COSMETIC (adopted);
neural-confirmed cosmetic -> CONFIRMED_COSMETIC_RENAME;
``period_duration_mismatch`` -> BLOCK_PERIOD_MISMATCH_MAGNITUDE
(magnitude claim only, structural finding may still escalate).

Absent fields fail closed: missing comparative/atom/headline evidence
escalates or passes through on merits — it never invents a suppression.
45.2-stream findings carry no headline/period durations; that absence
is pass-through, not a mismatch.
"""
from __future__ import annotations

import inspect
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "ConfirmConfig",
    "PERIOD_DURATIONS",
    "SUPPRESS_COSMETIC", "SUPPRESS_IMMATERIAL", "SUPPRESS_FORMATTING",
    "BLOCK_PERIOD_MISMATCH_MAGNITUDE", "ESCALATE_NEURAL",
    "CONFIRMED_GENUINE_DRIFT", "CONFIRMED_COSMETIC_RENAME", "UNCONFIRMED",
    "VERDICT_GENUINE_DRIFT", "VERDICT_COSMETIC_RENAME", "VERDICT_UNCERTAIN",
    "ambiguous_reasons", "is_ambiguous_finding", "triage_finding",
    "classify_ambiguous_finding", "confirm_ambiguous_findings",
]

VERDICT_GENUINE_DRIFT = "GENUINE_DRIFT"
VERDICT_COSMETIC_RENAME = "COSMETIC_RENAME"
VERDICT_UNCERTAIN = "UNCERTAIN"
_VERDICTS = frozenset({VERDICT_GENUINE_DRIFT, VERDICT_COSMETIC_RENAME, VERDICT_UNCERTAIN})

SUPPRESS_COSMETIC = "SUPPRESS_COSMETIC"
SUPPRESS_IMMATERIAL = "SUPPRESS_IMMATERIAL"
SUPPRESS_FORMATTING = "SUPPRESS_FORMATTING"
BLOCK_PERIOD_MISMATCH_MAGNITUDE = "BLOCK_PERIOD_MISMATCH_MAGNITUDE"
ESCALATE_NEURAL = "ESCALATE_NEURAL"
CONFIRMED_GENUINE_DRIFT = "CONFIRMED_GENUINE_DRIFT"
CONFIRMED_COSMETIC_RENAME = "CONFIRMED_COSMETIC_RENAME"
UNCONFIRMED = "UNCONFIRMED"
_PASS = "PASS_THROUGH"
_SUPPRESSING = frozenset({SUPPRESS_COSMETIC, SUPPRESS_IMMATERIAL, SUPPRESS_FORMATTING})

PERIOD_DURATIONS = ("3M", "6M", "9M", "FY", "UNKNOWN")

_KIND_F = ("kind", "finding_kind", "finding_type", "type", "category", "status", "classification")
_ISSUER_F = ("issuer", "ticker", "company_id", "issuer_id")
_OLD_LABEL_F = ("old_label", "label_old", "before_label", "previous_label", "old_row_label", "from_label", "old_term")
_NEW_LABEL_F = ("new_label", "label_new", "after_label", "current_label", "new_row_label", "to_label", "new_term")
_OLD_VAL_F = ("normalized_old_value", "old_value_signed", "prior_period_value", "old_value", "previous_value", "prior_value", "value_before", "from_value", "baseline_value", "before_value")
_NEW_VAL_F = ("normalized_new_value", "new_value_signed", "new_value", "current_value", "value_after", "to_value", "reported_value", "after_value", "value")
_IMPACT_F = ("impact_usd_abs", "impact_usd", "materiality_usd", "abs_delta_usd", "impact_abs")
_PCT_PP_F = ("pct_of_headline_abs", "pct_of_headline", "rel_impact_pct", "pct_impact")
_PCT_FRAC_F = ("rel_impact", "rel_impact_fraction", "rel_delta", "relative_impact")
_HEADLINE_F = ("headline_value", "headline_usd", "headline_metric_value", "base_metric_value", "headline_value_new")
_TOL_F = ("half_ulp_tol", "tol_usd", "tolerance_usd", "rounding_tol")
_AMBIG_F = ("ambiguous", "is_ambiguous", "needs_confirmation", "cosmetic_rename_ambiguous")
_MAGNITUDE_KINDS = frozenset({"ADJUSTMENT_MAGNITUDE_SURGE", "MAGNITUDE_SURGE"})
_EXPLAINED_PREFIX = "EXPLAINED_"
_NOISE_KINDS = frozenset({"ROUNDING", "UNCHANGED", "NO_DRIFT", "COSMETIC_RENAME"})
_STR_FLAG = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False, "": False}
_NORM_RE = re.compile(r"[^a-z0-9]+")
_PERIOD_TOKEN_RE = re.compile(r"(?i)\b(3|6|9|12)\s*(?:m|mo|month|months)\b|\bq([1-4])\b|\b(fy|fiscal|annual|full[- ]year|year[- ]to[- ]date|ytd)\b")


@dataclass(frozen=True)
class ConfirmConfig:
    """Gate floors/budget — one global config, never per-case tuned."""

    enabled: bool = False
    model: str | None = None
    max_cost_usd: float = 0.005
    max_calls: int | None = None
    min_abs_usd: float = 100_000.0
    min_rel_impact_pct: float = 1.0
    near_floor_factor: float = 0.5
    timeout_s: int = 30
    max_completion_tokens: int = 192
    max_prompt_chars: int = 1800

    def __post_init__(self) -> None:
        for bad, msg in [
                (self.max_cost_usd < 0, "max_cost_usd must be >= 0"),
                (self.max_calls is not None and self.max_calls < 0, "max_calls must be >= 0 or None"),
                (self.min_abs_usd < 0 or self.min_rel_impact_pct < 0, "materiality floors must be >= 0"),
                (not 0.0 <= self.near_floor_factor <= 1.0, "near_floor_factor must be within [0, 1]"),
                (self.timeout_s <= 0 or self.max_completion_tokens <= 0, "timeout/token bounds must be > 0"),
                (self.max_prompt_chars <= 0, "max_prompt_chars must be > 0")]:
            if bad:
                raise ValueError(msg)


def _map(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj
    td = getattr(obj, "to_dict", None)
    if callable(td):
        try:
            out = td()
        except Exception:
            out = None
        if isinstance(out, Mapping):
            return out
    return vars(obj) if hasattr(obj, "__dict__") else {}


def _get(m: Mapping[str, Any], *names: str) -> Any:
    return next((m[n] for n in names if m.get(n) is not None), None)


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fnum(m: Mapping[str, Any], names: Sequence[str]) -> float | None:
    return next((f for n in names if (f := _num(m.get(n))) is not None), None)


def _flag(m: Mapping[str, Any], *names: str) -> bool | None:
    for n in names:
        if n not in m or m[n] is None:
            continue
        v = m[n]
        if isinstance(v, (bool, int, float)):
            return bool(v)
        if isinstance(v, str):
            return _STR_FLAG.get(v.strip().lower(), bool(v))
        return bool(v)
    return None


def _canon(s: Any) -> str:
    return re.sub(r"_+", "_", re.sub(r"[\s\-]+", "_", str(s or "").strip().upper())).strip("_")


def _norm_label(s: Any) -> str:
    return _NORM_RE.sub(" ", str(s or "").lower()).strip()


def _side(m: Mapping[str, Any], which: str) -> Mapping[str, Any]:
    v = m.get(which)
    return v if isinstance(v, Mapping) else {}


def _label(m: Mapping[str, Any], which: str) -> str:
    side = _side(m, "old" if which == "old" else "new")
    flat = _OLD_LABEL_F if which == "old" else _NEW_LABEL_F
    v = _get(m, *flat) or _get(side, "row_label", "label", "row_key", "term")
    if not v and which == "new":
        v = m.get("alias_row_key") or m.get("row_key")
    if not v and which == "old":
        v = _get(_side(m, "old"), "row_key") or m.get("canonical_row_key")
    return str(v or "").strip()


def _value(m: Mapping[str, Any], which: str) -> float | None:
    side = _side(m, which)
    pairs = m.get("prior_period_values")
    if which == "old" and isinstance(pairs, (list, tuple)) and pairs:
        v = _num(pairs[0])
        if v is not None:
            return v
    if which == "new" and isinstance(pairs, (list, tuple)) and len(pairs) > 1:
        v = _num(pairs[1])
        if v is not None:
            return v
    fields = _OLD_VAL_F if which == "old" else _NEW_VAL_F
    v = _fnum(m, fields)
    return v if v is not None else _num(_get(side, "scaled_value", "value", fields[0]))


def _period_str(m: Mapping[str, Any], which: str) -> str:
    side = _side(m, which)
    return str(_get(m, f"period_{which}", f"{which}_period", "period_key", "period")
               or _get(side, "period_key", "period", "col_header") or "").strip()


def normalize_duration(raw: Any) -> str:
    """Canonical {3M,6M,9M,FY,UNKNOWN}; unparseable -> UNKNOWN (fail-closed)."""
    s = str(raw or "").strip().upper()
    if s in PERIOD_DURATIONS:
        return s
    t = _NORM_RE.sub(" ", s.lower())
    if re.search(r"\b12\s*(m|mo|month|months)?\b", t) or "full year" in t or "annual" in t or t.strip() in ("fy", "fiscal year"):
        return "FY"
    if re.search(r"\b9\s*(m|mo|month|months)\b", t) or "nine month" in t:
        return "9M"
    if re.search(r"\b6\s*(m|mo|month|months)\b", t) or "six month" in t or "half year" in t:
        return "6M"
    if re.search(r"\b3\s*(m|mo|month|months)\b", t) or "three month" in t or re.search(r"\bq[1-4]\b", t) or "quarter" in t:
        return "3M"
    if re.search(r"\bfy\b|\bfiscal\b", t):
        return "FY"
    return "UNKNOWN"


def _durations(m: Mapping[str, Any]) -> tuple[str, str, bool]:
    """(old, new, any_present). Absent on both sides -> UNKNOWN/UNKNOWN/False."""
    has = any(k in m for k in ("period_duration_old", "period_duration_new", "duration_old", "duration_new",
                               "period_old", "period_new"))
    do = _get(m, "period_duration_old", "duration_old")
    dn = _get(m, "period_duration_new", "duration_new")
    if do is None:
        do = _period_str(m, "old")
    if dn is None:
        dn = _period_str(m, "new")
    # A bare year/date period_key proves nothing about duration.
    def _d(v: Any) -> str:
        s = str(v or "")
        return normalize_duration(s) if _PERIOD_TOKEN_RE.search(s) or str(s).strip().upper() in PERIOD_DURATIONS else "UNKNOWN"
    return _d(do), _d(dn), has


def _thresholds(m: Mapping[str, Any], cfg: ConfirmConfig) -> tuple[float, float]:
    """Floor values: max(producer_stamped, cfg) per leg (Option A).

    A producer stamp of 0.0 can never lower the gate floor; lowering the
    gate floor is one explicit cfg act (``ConfirmConfig(min_abs_usd=0)``).
    """
    th = m.get("thresholds") if isinstance(m.get("thresholds"), Mapping) else {}
    floors = m.get("materiality_floors") if isinstance(m.get("materiality_floors"), Mapping) else {}
    def pick(names: Sequence[str]) -> float | None:
        for src in (m, th, floors):
            v = _fnum(src, names)  # type: ignore[arg-type]
            if v is not None:
                return v
        return None
    abs_prod = pick(("min_abs_usd",))
    abs_floor = max(abs_prod, cfg.min_abs_usd) if abs_prod is not None else cfg.min_abs_usd
    pct_prod = pick(("min_rel_impact_pct",))
    if pct_prod is None:
        frac = pick(("min_rel_impact_fraction", "min_rel_impact"))
        pct_prod = frac * 100.0 if frac is not None else None
    pct_floor = max(pct_prod, cfg.min_rel_impact_pct) if pct_prod is not None else cfg.min_rel_impact_pct
    return abs_floor, pct_floor


def _impact(m: Mapping[str, Any]) -> float | None:
    v = _fnum(m, _IMPACT_F)
    if v is not None:
        return abs(v)
    old, new = _value(m, "old"), _value(m, "new")
    return abs(new - old) if old is not None and new is not None else None


def _rel_impact_pct(m: Mapping[str, Any], impact: float | None) -> float | None:
    """Percent-points. *_pct/pct_of_headline* are pp already; never rescaled."""
    pp = _fnum(m, _PCT_PP_F)
    if pp is not None:
        return abs(pp)
    headline = _fnum(m, _HEADLINE_F)
    if headline is not None and headline > 0 and impact is not None:
        return impact / headline * 100.0
    frac = _fnum(m, _PCT_FRAC_F)
    return abs(frac) * 100.0 if frac is not None else None


def _bound_key(b: Any) -> tuple[float | None, str, str, str, str, str]:
    """Normalized bound identity: (value, unit, currency, operator, row_key, kind).

    ``raw`` is evidence only and never part of equality, so respelled
    raws ("15%" vs "15.0%") with equal value/unit/currency/operator
    collapse; duplicate list entries dedupe via the consuming frozenset.
    Row_key/kind slots keep 45.1 v2 bounds from colliding across rows.
    """
    if isinstance(b, Mapping):
        num = next((x for x in (_num(b.get(k)) for k in ("value", "cap_usd", "cap", "amount", "threshold", "bound")) if x is not None), None)
        unit = str(b.get("unit") or "").strip().lower()
        cur = str(b.get("currency") or "").strip().lower()
        op = str(b.get("operator") or b.get("sign") or "").strip().lower()
        rk = str(b.get("row_key") or b.get("key") or "").strip().lower()
        bk = str(b.get("kind") or "").strip().lower() if "row_key" in b or "key" in b else ""
        return (num, unit, cur, op, rk, bk)
    n = _num(b)
    return (n, "", "", "", "", "") if n is not None else (None, str(b or "").strip().lower(), "", "", "", "")


def _component_key(c: Any) -> tuple[str, str, float | None]:
    """45.1 v2 component identity: (row_key, sign, signed value)."""
    if isinstance(c, Mapping):
        rk = str(c.get("row_key") or c.get("key") or c.get("label") or "").strip().lower()
        sign = str(c.get("sign") or "").strip().lower()
        v = _num(c.get("value"))
        if v is None:
            v = _num(c.get("signed_value"))
        return (rk, sign, v)
    return (str(c or "").strip().lower(), "", None)


def _atoms(m: Mapping[str, Any]) -> tuple[dict[str, frozenset] | None, dict[str, frozenset] | None]:
    def one(side: str) -> dict[str, frozenset] | None:
        raw = _get(m, f"atoms_{side}", f"{side}_atoms")
        if not isinstance(raw, Mapping):
            nested = m.get("atoms") if isinstance(m.get("atoms"), Mapping) else {}
            raw = nested.get(side) if isinstance(nested, Mapping) else None
        if not isinstance(raw, Mapping):
            return None
        bounds = frozenset(_bound_key(b) for b in (raw.get("bounds") or ()))
        ops = frozenset(str(x).strip().lower() for x in (raw.get("operators") or ()) if str(x).strip())
        refs = frozenset(str(x).strip().lower() for x in (raw.get("crossrefs") or raw.get("cross_refs") or ()) if str(x).strip())
        comps = frozenset(_component_key(c) for c in (raw.get("components") or ()))
        if not bounds and not ops and not refs and not comps:
            return None
        return {"bounds": bounds, "operators": ops, "crossrefs": refs, "components": comps}
    return one("old"), one("new")


def _candidates(m: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = _get(m, "rename_candidates")
    if isinstance(raw, Mapping):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for c in raw:
        if isinstance(c, Mapping):
            out.append(dict(c))
    return out


def _value_identity(a: float | None, b: float | None, tol: float | None) -> bool:
    if a is None or b is None:
        return False
    limit = tol if tol is not None else max(1e-9 * max(abs(a), abs(b)), 1e-9)
    return abs(a - b) <= limit


def _comparative_proof(m: Mapping[str, Any], label_changed: bool) -> tuple[bool, bool]:
    """(proved_single, multi_candidate). Proof = overlapping period + $ identity."""
    if _flag(m, "comparative_overlap_proved", "rename_proved", "overlap_proved", "has_comparative_overlap") is True:
        return True, False
    tol = _fnum(m, _TOL_F)
    cands = _candidates(m)
    ref = _value(m, "old")
    if ref is None:
        ref = _fnum(m, ("prior_period_value",))
    matches = [c for c in cands
               if _value_identity(_num(c.get("value")), ref, tol)]
    if len(matches) > 1:
        return False, True
    if len(matches) == 1:
        return label_changed, False
    pv_old = m.get("period_values_old") if isinstance(m.get("period_values_old"), Mapping) else None
    pv_new = m.get("period_values_new") if isinstance(m.get("period_values_new"), Mapping) else None
    if pv_old and pv_new:
        for p in set(pv_old) & set(pv_new):
            if _value_identity(_num(pv_old[p]), _num(pv_new[p]), tol):
                return label_changed, False
    overlap = _get(m, "overlapping_periods", "shared_periods", "comparative_periods")
    per_old = _get(m, "periods_old", "old_periods")
    per_new = _get(m, "periods_new", "new_periods")
    periods_overlap = bool(overlap) and isinstance(overlap, (list, tuple)) and len(overlap) > 0
    if not periods_overlap and isinstance(per_old, (list, tuple)) and isinstance(per_new, (list, tuple)):
        periods_overlap = bool(set(map(str, per_old)) & set(map(str, per_new)))
    po, pn = _period_str(m, "old"), _period_str(m, "new")
    if not periods_overlap and po and pn:
        periods_overlap = po == pn
    if periods_overlap:
        return _value_identity(_value(m, "old"), _value(m, "new"), tol), False
    # Shared bounds count only on FULL atom identity with no ambiguous
    # candidate: partial overlap (atoms differ / AMBIGUOUS_RENAME) never
    # proves a cosmetic rename — it escalates instead.
    shared = m.get("shared_bounds")
    has_cosmetic_cand = any(_canon(c.get("classification")) == VERDICT_COSMETIC_RENAME for c in cands)
    if (isinstance(shared, (list, tuple)) and shared or has_cosmetic_cand) and not any(
            _canon(c.get("classification")) == "AMBIGUOUS_RENAME" for c in cands):
        ao, an = _atoms(m)
        if ao is not None and ao == an:
            return True, False
    return False, False


def _magnitude_asserted(m: Mapping[str, Any], kind: str) -> bool:
    return kind in _MAGNITUDE_KINDS or _flag(m, "magnitude_asserted", "magnitude_claim") is True


# R3 eligibility (allowlist, EDGE ruling): only formatting-asserting
# defined-term/clause-stream records may suppress as formatting. All
# 45.1-emitted kinds (ADDED_ADJUSTMENT, DROPPED_ADJUSTMENT, SIGN_FLIP,
# CAP_WIDENED, ADJUSTMENT_MAGNITUDE_SURGE, COSMETIC_RENAME,
# COSMETIC_RENAME_AMBIGUOUS) are never eligible; a scope mismatch on the
# record also disqualifies. DIFF mutation kinds qualify only when the
# record itself asserts formatting-only (flag), never on atoms alone.
_R3_KINDS = frozenset({
    "NUMERIC_CHANGED", "NUMERIC_ADDED", "NUMERIC_REMOVED", "OPERATOR_CHANGED",
    "FORMULA_CHANGED", "FORMULA_OPERATOR_FLIPPED", "EXCLUSION_COUNT_CHANGED",
    "ENUMERATED_ITEM_COUNT_CHANGED", "XREF_ADDED", "XREF_REMOVED",
    "DEFINITION_REMOVED", "DEFINITION_ADDED",
})
_R3_PREFIXES = ("DEFINITION_", "DEFINED_TERM", "CLAUSE_")


def _r3_eligible(kind: str, m: Mapping[str, Any]) -> bool:
    if m.get("scope_match") is False:
        return False
    if "FORMATTING" in kind:
        return True
    if _flag(m, "formatting_only", "formatting_churn") is True:
        return kind in _R3_KINDS or kind.startswith(_R3_PREFIXES)
    return False


def _triage(m: Mapping[str, Any], cfg: ConfirmConfig) -> dict[str, Any]:
    kind = _canon(_get(m, *_KIND_F))
    reasons: list[str] = []
    # Producer-certified deterministic outcomes are adopted, never re-escalated.
    prod_gate = _canon(_get(m, "gate_outcome"))
    if prod_gate in _SUPPRESSING:
        return {"outcome": prod_gate, "reasons": ["producer_gate_outcome"], "magnitude_blocked": False}
    if kind == VERDICT_COSMETIC_RENAME and _flag(m, "cosmetic_rename_ambiguous") is not True \
            and _flag(m, "gate_confirmed") is not False \
            and _canon(_get(m, "classification")) != "COSMETIC_RENAME_AMBIGUOUS":
        return {"outcome": SUPPRESS_COSMETIC, "reasons": ["producer_cosmetic_rename"], "magnitude_blocked": False}
    # Producer suggestions (suggested_gate_outcome) are evidence, not verdicts:
    # with gate_confirmed=False the deterministic R1/R3 checks below decide.
    if kind.startswith(_EXPLAINED_PREFIX) or _flag(m, "explained", "is_explained") is True:
        return {"outcome": _PASS, "reasons": ["explained"], "magnitude_blocked": False}
    if _flag(m, "neural_verdict", "gate_outcome") is not None and prod_gate in (
            CONFIRMED_GENUINE_DRIFT, CONFIRMED_COSMETIC_RENAME):
        return {"outcome": _PASS, "reasons": ["already_confirmed"], "magnitude_blocked": False}

    old_lbl, new_lbl = _label(m, "old"), _label(m, "new")
    label_changed = bool(old_lbl and new_lbl and _norm_label(old_lbl) != _norm_label(new_lbl))

    # R3 formatting (allowlist only): formatting-asserting defined-term /
    # clause-diff records with equal normalized atom sets -> churn only.
    # Formula-stream kinds (45.1-emitted) are NEVER eligible, however
    # equal their atoms read — producer atom identity is the second
    # defense, this scope scope the first; either failing blocks R3.
    atoms_old, atoms_new = _atoms(m)
    atom_partial = False
    if atoms_old is not None and atoms_new is not None:
        if atoms_old == atoms_new and _r3_eligible(kind, m):
            return {"outcome": SUPPRESS_FORMATTING, "reasons": ["equal_atom_sets"], "magnitude_blocked": False}
        atom_partial = (
            (bool(atoms_old["bounds"] & atoms_new["bounds"]) and atoms_old["bounds"] != atoms_new["bounds"])
            or (bool(atoms_old["components"] & atoms_new["components"])
                and atoms_old["components"] != atoms_new["components"])
            or (atoms_old["bounds"] == atoms_new["bounds"] and (
                atoms_old["operators"] != atoms_new["operators"]
                or atoms_old["crossrefs"] != atoms_new["crossrefs"]
                or atoms_old["components"] != atoms_new["components"])))
        reasons.append("partial_atom_overlap" if atom_partial else "atoms_differ")

    # R1 cosmetic: label change proven cosmetic by comparative $ identity.
    proved, multi = _comparative_proof(m, label_changed)
    if proved and label_changed:
        return {"outcome": SUPPRESS_COSMETIC, "reasons": ["comparative_identity"], "magnitude_blocked": False}

    # R2 immaterial: material iff BOTH floors met (AND). Near band escalates.
    impact = _impact(m)
    rel_pp = _rel_impact_pct(m, impact)
    abs_floor, pct_floor = _thresholds(m, cfg)
    near = cfg.near_floor_factor
    def _band(v: float | None, floor: float) -> str:
        if v is None or floor <= 0:
            return "unknown"
        if v >= floor:
            return "met"
        return "near" if v > floor * near else "below"
    abs_state, rel_state = _band(impact, abs_floor), _band(rel_pp, pct_floor)
    measurable = [s for s in (abs_state, rel_state) if s != "unknown"]
    if measurable and "below" in measurable and "near" not in measurable:
        return {"outcome": SUPPRESS_IMMATERIAL, "reasons": ["below_floor"], "magnitude_blocked": False,
                "impact_usd": impact, "rel_impact_pct": rel_pp}
    if "near" in measurable:
        reasons.append("near_floor")
    elif _flag(m, "suppressed_immaterial") is True and (
            m.get("floors_failed") or impact is not None):
        if "below" not in (abs_state, rel_state):
            return {"outcome": SUPPRESS_IMMATERIAL, "reasons": ["producer_suppressed_immaterial"],
                    "magnitude_blocked": False, "impact_usd": impact, "rel_impact_pct": rel_pp}

    # R4 period: mismatch/unknown blocks the magnitude claim only. A known
    # mismatch flags every finding; UNKNOWN blocks only magnitude-typed
    # findings (absent durations on other streams are pass-through).
    kind_mag = _magnitude_asserted(m, kind)
    dur_old, dur_new, dur_present = _durations(m)
    known_mismatch = dur_old != dur_new and "UNKNOWN" not in (dur_old, dur_new)
    unknown_block = kind_mag and dur_present and "UNKNOWN" in (dur_old, dur_new)
    magnitude_blocked = known_mismatch or unknown_block or _flag(m, "period_duration_mismatch") is True
    if magnitude_blocked:
        reasons.append("period_duration_mismatch")
        if kind in _MAGNITUDE_KINDS:
            return {"outcome": BLOCK_PERIOD_MISMATCH_MAGNITUDE, "reasons": reasons,
                    "magnitude_blocked": True, "impact_usd": impact, "rel_impact_pct": rel_pp}

    # Ambiguous middle -> escalate. Everything else passes through on merits.
    if _flag(m, *_AMBIG_F) is False:
        reasons.append("producer_optout")
        return {"outcome": _PASS, "reasons": reasons, "magnitude_blocked": magnitude_blocked,
                "label_changed": label_changed, "impact_usd": impact, "rel_impact_pct": rel_pp}
    if _flag(m, *_AMBIG_F) is True:
        reasons.append("producer_ambiguous")
    if kind in ("COSMETIC_RENAME_AMBIGUOUS",) or _canon(_get(m, "classification")) == "COSMETIC_RENAME_AMBIGUOUS" \
            or _canon(_get(m, "classification")) == "AMBIGUOUS_RENAME" \
            or any(_canon(c.get("classification")) == "AMBIGUOUS_RENAME"
                   or _canon(c.get("reason")) == "INSUFFICIENT_ATOMS" for c in _candidates(m)):
        reasons.append("producer_ambiguous_rename")
    if label_changed and not proved:
        reasons.append("label_changed_no_proof")
    if multi:
        reasons.append("multi_candidate_rename")
    if atom_partial:
        reasons.append("partial_atom_overlap")
    escalate = bool(reasons) and (
        "producer_ambiguous" in reasons or "producer_ambiguous_rename" in reasons
        or "label_changed_no_proof" in reasons or "multi_candidate_rename" in reasons
        or "partial_atom_overlap" in reasons or "near_floor" in reasons)
    out: dict[str, Any] = {"outcome": ESCALATE_NEURAL if escalate else _PASS,
                           "reasons": reasons, "magnitude_blocked": magnitude_blocked,
                           "label_changed": label_changed, "impact_usd": impact,
                           "rel_impact_pct": rel_pp}
    return out


def triage_finding(finding: Any, *, config: ConfirmConfig | None = None, **overrides: Any) -> dict[str, Any]:
    """$0 deterministic triage for one finding; never touches the network."""
    cfg = _cfg(config, overrides)
    return _triage(_map(finding), cfg)


def ambiguous_reasons(finding: Any) -> tuple[str, ...]:
    """Why this finding is in the neural middle zone (empty when it is not)."""
    t = _triage(_map(finding), ConfirmConfig(enabled=True))
    return tuple(t["reasons"]) if t["outcome"] == ESCALATE_NEURAL else ()


def is_ambiguous_finding(finding: Any) -> bool:
    """True iff deterministic triage routes this finding to ESCALATE_NEURAL."""
    return _triage(_map(finding), ConfirmConfig(enabled=True))["outcome"] == ESCALATE_NEURAL


def _cfg(config: ConfirmConfig | None, overrides: dict[str, Any]) -> ConfirmConfig:
    if not overrides:
        return config or ConfirmConfig()
    unknown = set(overrides) - set(ConfirmConfig.__dataclass_fields__)
    if unknown:
        raise TypeError(f"unknown confirm config field(s): {sorted(unknown)}")
    return ConfirmConfig(**{**asdict(config or ConfirmConfig()), **overrides})


_SYSTEM = (
    "You classify whether a renamed line item in sequential filings is a genuine "
    "economic drift (a new/injected line, or a real change) or a cosmetic rename "
    "(the same line under a new label). Judge only from the evidence given. "
    "Choose COSMETIC_RENAME only when the labels plausibly name the same line and "
    "the values/periods are consistent with a rename. Choose GENUINE_DRIFT when a "
    "line was injected, dropped-and-replaced, or materially changed. Choose "
    "UNCERTAIN when the evidence cannot settle it. Never invent figures."
)
_SCHEMA = '{"verdict": "GENUINE_DRIFT|COSMETIC_RENAME|UNCERTAIN", "reason": "one short grounded sentence"}'


def _evidence(m: Mapping[str, Any], tri: dict[str, Any], cfg: ConfirmConfig) -> dict[str, Any]:
    old_s, new_s = _side(m, "old"), _side(m, "new")
    ev: dict[str, Any] = {
        "kind": str(_get(m, *_KIND_F) or ""),
        "old_label": _label(m, "old"), "new_label": _label(m, "new"),
        "old_value": _value(m, "old"), "new_value": _value(m, "new"),
        "impact_usd": tri.get("impact_usd") or _impact(m),
        "rel_impact_pct": tri.get("rel_impact_pct"),
        "period_old": _period_str(m, "old"), "period_new": _period_str(m, "new"),
        "magnitude_blocked": bool(tri.get("magnitude_blocked")),
        "old_verbatim": str(_get(old_s, "verbatim") or m.get("old_verbatim") or "")[:240],
        "new_verbatim": str(_get(new_s, "verbatim") or m.get("new_verbatim") or "")[:240],
    }
    cands = _candidates(m)[:4]
    if cands:
        ev["rename_candidates"] = [
            {"label": str(c.get("label") or c.get("old_term") or c.get("new_term") or "")[:120],
             "value": _num(c.get("value")), "period": str(c.get("period") or "")[:40]}
            for c in cands]
    text = json.dumps({k: v for k, v in ev.items() if v not in (None, "")}, sort_keys=True)
    if len(text) > cfg.max_prompt_chars:
        ev["old_verbatim"] = ev["new_verbatim"] = ""
        text = json.dumps({k: v for k, v in ev.items() if v not in (None, "")}, sort_keys=True)
    return ev


def _call(chat_fn: Any, model: str, cfg: ConfirmConfig, system: str, user: str) -> Any:
    if chat_fn is None:
        from . import lm as _lm
        return _lm.chat(system, user, _SCHEMA, model=model, timeout=cfg.timeout_s,
                        max_completion=cfg.max_completion_tokens)
    try:
        params = list(inspect.signature(chat_fn).parameters.values())
    except (TypeError, ValueError):
        params = []
    names = {p.name for p in params}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    positional = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if "model" in names or has_var_kw:
        return chat_fn(system, user, _SCHEMA, model=model)
    if len(positional) >= 3:
        return chat_fn(system, user, _SCHEMA)
    if len(positional) == 2:
        return chat_fn(system, user)
    return chat_fn(system, user, _SCHEMA, model=model)


def _parse_verdict(resp: Any) -> tuple[str | None, str]:
    if not isinstance(resp, Mapping):
        return None, "invalid_response"
    verdict = _canon(resp.get("verdict") or resp.get("classification"))
    if verdict not in _VERDICTS:
        return None, "invalid_response"
    reason = str(resp.get("reason") or resp.get("rationale") or "")[:500]
    return verdict, reason


def _annotate(out: dict[str, Any], *, outcome: str, status: str, verdict: str | None,
              reason: str, source: str, model: str | None, cost: float = 0.0,
              tri: dict[str, Any] | None = None) -> dict[str, Any]:
    conf: dict[str, Any] = {"status": status, "outcome": outcome, "verdict": verdict,
                            "reason": reason, "source": source, "model": model,
                            "estimated_cost_usd": round(cost, 6)}
    if tri is not None:
        conf["triage_reasons"] = list(tri.get("reasons") or [])
        if tri.get("magnitude_blocked"):
            conf["magnitude_blocked"] = True
            out["magnitude_blocked"] = True
    out["confirmation"] = conf
    out["gate_outcome"] = outcome
    if verdict is not None:
        out["neural_verdict"] = verdict
    if outcome in (CONFIRMED_COSMETIC_RENAME, SUPPRESS_COSMETIC):
        out["cosmetic_rename"] = True
    if outcome == CONFIRMED_GENUINE_DRIFT:
        out["confirmed_genuine_drift"] = True
    return out


def _issuer(m: Mapping[str, Any]) -> str:
    return str(_get(m, *_ISSUER_F) or "").strip()


def confirm_ambiguous_findings(findings: Sequence[Any], *, config: ConfirmConfig | None = None,
                               chat_fn: Any = None, **overrides: Any) -> dict[str, Any]:
    """Triage every finding at $0; spend only on the ambiguous middle.

    Returns ``{"findings": [...], "report": {...}}`` with shallow copies
    (inputs never mutated). Budget (``max_cost_usd``, default $0.005) is
    per issuer: findings are grouped by issuer/ticker and each group
    gets a fresh budget. Pre-flight estimates use ``costs.price`` on the
    capped prompt + completion allowance; unpriced models estimate $0
    by the costs-ledger rule (never guessed), so pair a call cap with
    them if a hard ceiling matters. Any model failure leaves the
    finding unconfirmed and visible — never suppressed on a guess.
    """
    from . import costs as _costs
    cfg = _cfg(config, overrides)
    items = list(findings)
    outs: list[dict[str, Any]] = []
    tris: list[dict[str, Any]] = []
    for f in items:
        m = _map(f)
        tri = _triage(m, cfg)
        tris.append(tri)
        outs.append(dict(m))
    model = cfg.model
    if model is None:
        from .lm import DEFAULT_MODEL as _DM
        model = _DM
    counts: dict[str, int] = {"suppressed": 0, "blocked_magnitude": 0, "escalated": 0,
                              "confirmed_genuine": 0, "confirmed_cosmetic": 0,
                              "unconfirmed": 0, "pass_through": 0}
    per_issuer: dict[str, dict[str, Any]] = {}
    spent_by: dict[str, float] = {}
    calls_by: dict[str, int] = {}

    def _bucket(iss: str) -> dict[str, Any]:
        return per_issuer.setdefault(iss, {"calls": 0, "estimated_cost_usd": 0.0, "ambiguous": 0})

    escalate_idx: list[int] = []
    for i, (out, tri) in enumerate(zip(outs, tris)):
        outcome = tri["outcome"]
        if outcome in _SUPPRESSING:
            counts["suppressed"] += 1
            _annotate(out, outcome=outcome, status="SUPPRESSED",
                      verdict=VERDICT_COSMETIC_RENAME if outcome == SUPPRESS_COSMETIC else None,
                      reason=";".join(tri["reasons"]) or outcome, source="deterministic",
                      model=None, tri=tri)
        elif outcome == BLOCK_PERIOD_MISMATCH_MAGNITUDE:
            counts["blocked_magnitude"] += 1
            _annotate(out, outcome=outcome, status="BLOCKED", verdict=None,
                      reason=";".join(tri["reasons"]) or outcome, source="deterministic",
                      model=None, tri=tri)
        elif outcome == ESCALATE_NEURAL:
            counts["escalated"] += 1
            _bucket(_issuer(out))["ambiguous"] += 1
            escalate_idx.append(i)
        else:
            counts["pass_through"] += 1

    enabled = cfg.enabled or chat_fn is not None
    status = "ok"
    if escalate_idx and not enabled:
        status = "disabled"
        for i in escalate_idx:
            counts["unconfirmed"] += 1
            _annotate(outs[i], outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                      reason="neural gate disabled (opt-in required)", source="disabled",
                      model=None, tri=tris[i])
    elif escalate_idx:
        has_transport = chat_fn is not None
        if not has_transport:
            from . import lm as _lm
            has_transport = _lm.has_key()
            if not has_transport:
                status = "no_key"
        if not has_transport:
            for i in escalate_idx:
                counts["unconfirmed"] += 1
                _annotate(outs[i], outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                          reason="no API key (keyless $0 mode)", source="no_key",
                          model=None, tri=tris[i])
        else:
            for i in escalate_idx:
                out, tri = outs[i], tris[i]
                iss = _issuer(out)
                bucket = _bucket(iss)
                if cfg.max_calls is not None and calls_by.get(iss, 0) >= cfg.max_calls:
                    counts["unconfirmed"] += 1
                    _annotate(out, outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                              reason="call cap reached", source="budget", model=model, tri=tri)
                    continue
                ev = _evidence(out, tri, cfg)
                user = "Evidence:\n" + json.dumps(ev, sort_keys=True)
                prompt_chars = len(_SYSTEM) + len(user) + len(_SCHEMA)
                pt_est = _costs.estimate_tokens("x" * prompt_chars)
                pre_est = _costs.price(model, pt_est, cfg.max_completion_tokens)
                spent = spent_by.get(iss, 0.0)
                if pre_est > 0 and spent + pre_est > cfg.max_cost_usd:
                    counts["unconfirmed"] += 1
                    _annotate(out, outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                              reason="per-issuer cost budget would be exceeded", source="budget",
                              model=model, tri=tri)
                    continue
                calls_by[iss] = calls_by.get(iss, 0) + 1
                bucket["calls"] += 1
                try:
                    resp = _call(chat_fn, model, cfg, _SYSTEM, user)
                except Exception as e:
                    counts["unconfirmed"] += 1
                    _annotate(out, outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                              reason=f"model call failed: {type(e).__name__}", source="lm_error",
                              model=model, tri=tri)
                    continue
                resp_chars = len(json.dumps(resp, sort_keys=True, default=str)) if isinstance(resp, Mapping) else 32
                est = _costs.price(model, pt_est, max(0, _costs.estimate_tokens("x" * resp_chars)))
                spent_by[iss] = spent + est
                bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + est, 6)
                verdict, reason = _parse_verdict(resp)
                if verdict is None:
                    counts["unconfirmed"] += 1
                    _annotate(out, outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                              reason=reason, source="invalid_response", model=model,
                              cost=est, tri=tri)
                elif verdict == VERDICT_UNCERTAIN:
                    counts["unconfirmed"] += 1
                    _annotate(out, outcome=UNCONFIRMED, status="UNCONFIRMED", verdict=None,
                              reason=reason or "model uncertain", source="lm",
                              model=model, cost=est, tri=tri)
                elif verdict == VERDICT_COSMETIC_RENAME:
                    counts["confirmed_cosmetic"] += 1
                    _annotate(out, outcome=CONFIRMED_COSMETIC_RENAME, status="CONFIRMED",
                              verdict=verdict, reason=reason, source="lm",
                              model=model, cost=est, tri=tri)
                else:
                    counts["confirmed_genuine"] += 1
                    _annotate(out, outcome=CONFIRMED_GENUINE_DRIFT, status="CONFIRMED",
                              verdict=verdict, reason=reason, source="lm",
                              model=model, cost=est, tri=tri)

    total_cost = round(sum(b["estimated_cost_usd"] for b in per_issuer.values()), 6)
    report = {
        "status": status, "model": model if escalate_idx else None,
        "enabled": bool(enabled), "findings_total": len(outs),
        "calls": sum(calls_by.values()), "estimated_cost_usd": total_cost,
        "budget_usd_per_issuer": cfg.max_cost_usd, "per_issuer": per_issuer,
        "counts": counts, "config": asdict(cfg),
    }
    return {"findings": outs, "report": report}


def classify_ambiguous_finding(finding: Any, *, config: ConfirmConfig | None = None,
                               chat_fn: Any = None, **overrides: Any) -> dict[str, Any]:
    """Gate one finding; returns an annotated shallow copy (input untouched)."""
    return confirm_ambiguous_findings([finding], config=config, chat_fn=chat_fn, **overrides)["findings"][0]
