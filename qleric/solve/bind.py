"""Safe auto-bind boundary (v2 Slice 2) + capital-structure facts.

Auto-binding from ``IssuerState.statements`` claims is restricted to
unambiguous accounting primitives. Bespoke program-defined metrics
(``CSND``, ``CNTA``, any ``EBITDA``-family metric, ...) are never taken
from a statement row: the program definition differs from the
printed line by construction, so a solver that needs one must get it
from an explicit caller fact, a pinned ``state.facts`` entry, or the
program's own ``derived_fields`` — otherwise it fails closed with
``SOLVE_UNDERSPECIFIED``.

``state.facts`` entries are *pinned* bindings (written by synth/compile
or the caller), not auto-bindings, so they pass through untouched;
only statement-claim scanning and ``capital_structure`` derivation are
gated here. ``bind_state_facts`` itself keeps its legacy behavior for
diff/propagation callers.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from ..identity import METRIC_FIELD_ALIASES
from ..program import RuleProgram, bind_state_facts
from ..program_ir import _referenced_field_names
from .common import SOLVE_UNDERSPECIFIED, _fail

__all__ = [
    "SAFE_AUTO_BIND_FIELDS",
    "BESPOKE_LOCKED_FIELDS",
    "is_safe_auto_bind_field",
    "is_bespoke_field",
    "capital_structure_summary",
    "capital_structure_facts",
    "bind_solver_facts",
]

# Canonical concepts that may be auto-bound from statement claims.
_SAFE_CONCEPTS = frozenset({
    "cash", "total_assets", "total_current_liabilities", "goodwill",
    "intangible_assets", "long_term_debt", "total_debt",
})

#: Field names (spec spellings + canonical aliases) safe to auto-bind.
SAFE_AUTO_BIND_FIELDS = frozenset({
    "cash_and_cash_equivalents", "cash_and_equivalents", "cash",
    "total_assets", "total_current_liabilities",
    "goodwill", "intangible_assets", "intangible_assets_net",
    "long_term_debt", "total_debt",
} | {f for f, c in METRIC_FIELD_ALIASES.items() if c in _SAFE_CONCEPTS}
    | _SAFE_CONCEPTS)

#: Bespoke program-defined metrics never auto-bound from statement rows.
BESPOKE_LOCKED_FIELDS = frozenset({
    "csnd", "cnta", "ebitda", "consolidated_ebitda", "ebitda_consolidated",
    "adjusted_ebitda", "consolidated_net_tangible_assets",
    "consolidated_net_tangible_assets_cnta", "fixed_charges",
    "consolidated_secured_net_debt", "consolidated_net_debt",
})

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm_field(name: Any) -> str:
    s = _NON_ALNUM.sub("_", str(name or "").strip().lower()).strip("_")
    return s[4:] if s.startswith("ltm_") else s


def is_safe_auto_bind_field(name: Any) -> bool:
    n = _norm_field(name)
    if n in SAFE_AUTO_BIND_FIELDS:
        return True
    return METRIC_FIELD_ALIASES.get(n) in _SAFE_CONCEPTS


def is_bespoke_field(name: Any) -> bool:
    n = _norm_field(name)
    return n in BESPOKE_LOCKED_FIELDS or "ebitda" in n


def _has_value(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, Mapping):
        return (v.get("value") is not None
                or v.get("numeric_value") is not None
                or v.get("scaled_value") is not None)
    return True


def _state_map(state: Any, key: str) -> dict[str, Any]:
    if hasattr(state, key):
        raw = getattr(state, key)
    elif isinstance(state, Mapping):
        raw = state.get(key)
    elif hasattr(state, "to_dict"):
        raw = (state.to_dict() or {}).get(key)
    else:
        raw = None
    return dict(raw) if isinstance(raw, Mapping) else {}


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if f == f and abs(f) != float("inf") else None


# ---------------------------------------------------------------------------
# Capital structure: summary + solver facts (no invented classification)
# ---------------------------------------------------------------------------

def _latest_schedule(state: Any) -> tuple[str, dict[str, Any]] | None:
    cs = _state_map(state, "capital_structure")
    if not cs:
        return None
    # Filing order wins when present; dict insertion order otherwise.
    order: list[str] = []
    raw_filings = (getattr(state, "filings", None)
                   if hasattr(state, "filings")
                   else state.get("filings") if isinstance(state, Mapping) else None)
    for f in raw_filings or []:
        if isinstance(f, Mapping) and str(f.get("doc_id") or "") in cs:
            order.append(str(f["doc_id"]))
    doc_id = order[-1] if order else next(reversed(cs))
    sched = cs.get(doc_id)
    return (doc_id, sched) if isinstance(sched, Mapping) else None


def capital_structure_summary(state: Any) -> dict[str, Any] | None:
    """Deterministic aggregate over the latest capital-structure schedule.

    Secured/unsecured buckets use the schedule's literal ``secured_hint``
    only; ``"unspecified"`` tranches are reported, never classified.
    ``None`` when the state carries no schedule.
    """
    picked = _latest_schedule(state)
    if picked is None:
        return None
    doc_id, sched = picked
    rows = [r for r in (sched.get("rows") or []) if isinstance(r, Mapping)]
    tranches = [r for r in rows if str(r.get("kind") or "tranche") == "tranche"]
    periods = sorted({str(r.get("period") or "") for r in tranches if r.get("period")})
    period = periods[-1] if periods else ""
    if period:
        tranches = [r for r in tranches if str(r.get("period") or "") == period]

    def _usd_amt(r: Mapping[str, Any]) -> float | None:
        cu = _num(r.get("carrying_usd"))
        if cu is not None:
            return cu
        cur_r = str(r.get("currency") or "").strip().upper()
        if not cur_r or cur_r == "USD":
            return _num(r.get("amount"))
        return None

    by_hint: dict[str, float] = {}
    by_entity: dict[str, float] = {}
    by_due: dict[int, float] = {}
    by_currency_gross: dict[str, float] = {}
    unconverted: set[str] = set()
    undated = 0.0
    total = 0.0
    missing_amt = 0
    unspecified_count = 0
    for r in tranches:
        hint = str(r.get("secured_hint") or "unspecified")
        if hint == "unspecified":
            unspecified_count += 1
        cur_r = str(r.get("currency") or "").strip().upper() or "USD"
        raw_amt = _num(r.get("amount"))
        if raw_amt is not None:
            by_currency_gross[cur_r] = by_currency_gross.get(cur_r, 0.0) + raw_amt
        amt = _usd_amt(r)
        if amt is None:
            if cur_r != "USD" and raw_amt is not None:
                unconverted.add(cur_r)
            else:
                missing_amt += 1
            continue
        total += amt
        by_hint[hint] = by_hint.get(hint, 0.0) + amt
        group = str(r.get("entity_group") or "")
        if group:
            by_entity[group] = by_entity.get(group, 0.0) + amt
        due = r.get("due_year")
        if isinstance(due, int) and not isinstance(due, bool):
            by_due[due] = by_due.get(due, 0.0) + amt
        else:
            undated += amt

    # Parent vs subsidiary split: largest root group is the parent; both nested
    # ("Root > Sub") and sibling ("Mission" alongside "Nexstar") groups count
    # under non-parent/restricted-subsidiary debt so nothing vanishes.
    root_totals: dict[str, float] = {}
    for group, amt in by_entity.items():
        root = group.split(" > ")[0].strip()
        root_totals[root] = root_totals.get(root, 0.0) + amt
    parent_root = max(sorted(root_totals), key=lambda k: root_totals[k]) if root_totals else ""
    parent_amt = sum(v for g, v in by_entity.items() if g == parent_root)
    sub_amt = sum(v for g, v in by_entity.items() if g != parent_root)

    printed_total: float | None = None
    printed_label = ""
    for t in sched.get("printed_totals") or []:
        if not isinstance(t, Mapping):
            continue
        label = str(t.get("label") or "")
        low = label.lower()
        t_cur = str(t.get("currency") or "").strip().upper()
        if "total" in low and ("debt" in low or "borrow" in low) \
                and (not period or str(t.get("period") or "") == period):
            v = _num(t.get("carrying_usd"))
            if v is None and (not t_cur or t_cur == "USD"):
                v = _num(t.get("amount"))
            if v is not None:
                printed_total, printed_label = v, label

    recon_status = ""
    recon_period = ""
    for rec in sched.get("reconciliations") or []:
        if isinstance(rec, Mapping) and (not period or str(rec.get("period") or "") == period):
            recon_status = str(rec.get("status") or "")
            recon_period = str(rec.get("period") or "")
            break

    missing_fx = bool(unconverted)
    currencies = sorted(by_currency_gross)
    mixed_currency = len(currencies) > 1
    currency = "MIXED" if mixed_currency else (currencies[0] if currencies else "")

    wall_year: int | None = None
    wall_amt: float | None = None
    if by_due and not missing_fx:
        wall_year = min(by_due, key=lambda y: (-by_due[y], y))
        wall_amt = by_due[wall_year]

    return {
        "doc_id": doc_id,
        "period": recon_period or period,
        "currency": currency,
        "currencies": currencies,
        "mixed_currency": mixed_currency,
        "unconverted_currencies": sorted(unconverted),
        "by_currency_gross": {k: round(v, 6) for k, v in sorted(by_currency_gross.items())},
        "tranche_count": len(tranches),
        "missing_amount_count": missing_amt,
        "has_unspecified_tranches": unspecified_count > 0,
        "unspecified_count": unspecified_count,
        "total_gross_usd": (None if missing_fx else round(total, 6)),
        "printed_total_usd": (None if printed_total is None else round(printed_total, 6)),
        "printed_total_label": printed_label,
        "reconciliation_status": recon_status,
        "by_secured_hint_usd": (None if missing_fx else {k: round(v, 6) for k, v in sorted(by_hint.items())}),
        "secured_usd": (None if missing_fx else round(by_hint.get("explicit_secured", 0.0), 6)),
        "unsecured_usd": (None if missing_fx else round(by_hint.get("explicit_unsecured", 0.0), 6)),
        "unspecified_usd": (None if missing_fx else round(by_hint.get("unspecified", 0.0), 6)),
        "by_entity_group_usd": (None if missing_fx else {k: round(v, 6) for k, v in sorted(by_entity.items())}),
        "parent_entity_group": parent_root,
        "parent_debt_usd": (None if missing_fx else round(parent_amt, 6)),
        "restricted_subsidiary_debt_usd": (None if missing_fx else round(sub_amt, 6)),
        "maturity_by_year_usd": (None if missing_fx else {str(y): round(by_due[y], 6) for y in sorted(by_due)}),
        "maturity_wall_year": wall_year,
        "maturity_wall_usd": (None if wall_amt is None else round(wall_amt, 6)),
        "undated_usd": (None if missing_fx else round(undated, 6)),
        "rows": tranches,
    }


def _money_rec(amount: float, currency: str, *, label: str, doc_id: str) -> dict[str, Any]:
    cur = currency or "USD"
    return {
        "value": f"{cur} {amount:.6f}".rstrip("0").rstrip("."),
        "numeric_value": float(amount),
        "currency": cur,
        "grounded": True,
        "verbatim": label,
        "doc_id": doc_id,
        "source": "capital_structure",
    }


def capital_structure_facts(state: Any) -> dict[str, Any]:
    """Solver facts derived from the latest schedule (lowest precedence).

    ``total_debt`` is supplied only from a printed total or a tranche
    sum whose reconciliation status is exact (``EXACT_*``) / absent —
    an ``UNRECONCILED_DELTA`` schedule never invents a total.
    """
    summary = capital_structure_summary(state)
    if summary is None:
        return {}
    cur = str(summary.get("currency") or "")
    doc_id = str(summary.get("doc_id") or "")
    facts: dict[str, Any] = {}
    for field, key, lbl in (
        ("capital_structure_total_debt", "total_gross_usd", "capital structure tranche sum"),
        ("capital_structure_secured_debt", "secured_usd", "explicit_secured tranches"),
        ("capital_structure_unsecured_debt", "unsecured_usd", "explicit_unsecured tranches"),
        ("capital_structure_unspecified_debt", "unspecified_usd", "unspecified tranches"),
        ("capital_structure_parent_debt", "parent_debt_usd", "parent entity group tranches"),
        ("capital_structure_restricted_subsidiary_debt", "restricted_subsidiary_debt_usd",
         "restricted subsidiary tranches"),
    ):
        val = summary.get(key)
        if val is not None:
            facts[field] = _money_rec(float(val), cur, label=lbl, doc_id=doc_id)
    if summary.get("maturity_wall_year") is not None and summary.get("maturity_wall_usd") is not None:
        facts["capital_structure_maturity_wall_year"] = {
            "value": float(summary["maturity_wall_year"]), "grounded": True,
            "verbatim": "largest due_year bucket", "doc_id": doc_id,
            "source": "capital_structure"}
        facts["capital_structure_maturity_wall_amount"] = _money_rec(
            float(summary["maturity_wall_usd"]), cur, label="maturity wall bucket", doc_id=doc_id)
    printed = summary.get("printed_total_usd")
    status = str(summary.get("reconciliation_status") or "")
    if printed is not None:
        facts["total_debt"] = _money_rec(
            float(printed), "USD",
            label=str(summary.get("printed_total_label") or "printed total debt"),
            doc_id=doc_id)
    elif (not status or status.startswith("EXACT")) and "capital_structure_total_debt" in facts:
        facts["total_debt"] = facts["capital_structure_total_debt"]
    return facts


def capital_structure_safe_facts(state: Any) -> dict[str, Any]:
    """``capital_structure_facts`` restricted to SAFE_AUTO_BIND_FIELDS keys."""
    return {k: v for k, v in capital_structure_facts(state).items()
            if is_safe_auto_bind_field(k)}


# ---------------------------------------------------------------------------
# The boundary itself
# ---------------------------------------------------------------------------

def bind_solver_facts(prog: Any, state: Any,
                      facts: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Bind solver facts for ``prog`` under the safe auto-bind boundary.

    Precedence (low → high): capital-structure derivation, safe-only
    statement claims, pinned ``state.facts``, explicit caller ``facts``.
    Raises ``SOLVE_UNDERSPECIFIED`` when a bespoke field the program
    references is not supplied by any of those sources (derived-field
    names are exempt: they are computed, never bound).
    """
    if isinstance(prog, RuleProgram):
        needed = _referenced_field_names(prog)
        derived = {d.name for d in prog.derived_fields}
    else:
        needed = _referenced_field_names(prog)
        derived = set()
    safe_needed = {f for f in needed if is_safe_auto_bind_field(f)}
    merged: dict[str, Any] = dict(capital_structure_facts(state))
    if state is not None:
        # only_fields restricts the claim scan to safe primitives;
        # pinned state.facts entries (not auto-bindings) pass through.
        bound = bind_state_facts(prog, state, only_fields=safe_needed)
        pinned = (dict(getattr(state, "facts", None) or {}) if hasattr(state, "facts")
                  else dict(state.get("facts") or {}) if isinstance(state, Mapping) else {})
        for k in safe_needed:
            if k in bound and not _has_value(pinned.get(k)):
                merged[k] = bound[k]
        for k, v in pinned.items():
            if not _has_value(v) and str(k) in merged:
                continue
            merged[str(k)] = v
    for k, v in (facts or {}).items():
        merged[str(k)] = v
    for f in sorted(needed):
        if f in derived:
            continue
        if is_bespoke_field(f) and not _has_value(merged.get(f)):
            raise _fail(
                f"{SOLVE_UNDERSPECIFIED}: bespoke field {f!r} is not auto-bound from "
                f"statements/capital_structure (safe primitives only: "
                f"{sorted(SAFE_AUTO_BIND_FIELDS)}); supply it explicitly or define "
                f"it via derived_fields")
    return merged
