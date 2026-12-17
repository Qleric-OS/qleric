"""Consent-threshold solver (v8 Slice 2).

Maps proposed structural changes to the exact approval threshold each
affected program requires: among matching governance rules the highest
post-bypass threshold wins, the program's default rule is
the fallback, and a rule whose bypass assumption branch is on drops to
the default threshold. Every matched elevated gate (nominal threshold
>= 66.7) is reported structurally even when bypassed, with its
grounding section and verbatim text.

Domain-free mechanism: zero domain words, stdlib + internal program/solve
only.
"""
from __future__ import annotations

import time
from typing import Any, Mapping

from ..program import GovernanceRuleSpec, RuleProgram, compile_rule_program
from .common import SOLVE_UNDERSPECIFIED, SOLVE_VERSION, _fail, _round6
from .spread import _collect_assumptions
from .stack import _as_program_map

__all__ = ["solve_consent_requirements"]

_ELEVATED_PCT = 66.7
_EPS = 1e-9


def _parse_change(change: Any, idx: int) -> tuple[str, str | None, str | None, list[str], set[str]]:
    if not isinstance(change, Mapping):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] must be an object, "
                    f"got {type(change).__name__}")
    pid = change.get("program_id")
    if not isinstance(pid, str) or not pid:
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] requires a "
                    f"non-empty string program_id")
    kind = change.get("kind")
    if kind is not None and not isinstance(kind, str):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] kind must be a string")
    target_id = change.get("target_id")
    if target_id is not None and not isinstance(target_id, str):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] target_id must be a string")
    raw_tags = change.get("tags") or []
    if not isinstance(raw_tags, (list, tuple)) or not all(isinstance(t, str) for t in raw_tags):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] tags must be a list of strings")
    eff_tags = set(raw_tags)
    if kind:
        eff_tags.add(kind)
    return pid, kind, target_id, list(raw_tags), eff_tags


def _matches(rule: GovernanceRuleSpec, eff_tags: set[str], target_id: str | None) -> bool:
    if rule.scope_tags and not (eff_tags & set(rule.scope_tags)):
        return False
    if rule.target_ids and target_id not in rule.target_ids:
        return False
    return True


def _default_rule(prog: RuleProgram) -> GovernanceRuleSpec | None:
    return next((r for r in prog.governance_rules if r.is_default), None)


def _eff_threshold(rule: GovernanceRuleSpec, default: GovernanceRuleSpec | None,
                   resolved: Mapping[str, bool]) -> float:
    """Threshold after bypass lowering: an active bypass branch drops the
    gate to the program default threshold (when one is declared)."""
    if (rule.bypass_assumption is not None and default is not None
            and resolved.get(rule.bypass_assumption)):
        return default.threshold_pct
    return rule.threshold_pct


def solve_consent_requirements(
    programs: Any,
    proposed_changes: Any,
    *,
    state: Any = None,
    assumptions: Mapping[str, bool] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Required approval threshold per instrument for each proposed change.

    Each change is ``{"program_id", "kind"?, "target_id"?, "tags"?}``; the
    change kind counts as an implicit tag. With ``strict`` (default) a
    change matching no rule on a program without a default rule fails
    closed; otherwise it is reported under ``unresolved_changes``.
    """
    t0 = time.perf_counter()
    pmap = _as_program_map(programs)
    compiled = {pid: compile_rule_program(raw) for pid, raw in pmap.items()}
    if proposed_changes is None or not isinstance(proposed_changes, (list, tuple)):
        raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes must be a list, "
                    f"got {type(proposed_changes).__name__}")
    user: dict[str, bool] = {}
    for key, val in (assumptions or {}).items():
        if not isinstance(val, bool):
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: assumption {key!r} assignment must be bool")
        user[str(key)] = val

    resolved_cache: dict[str, dict[str, bool]] = {}

    def _resolved(pid: str) -> dict[str, bool]:
        if pid not in resolved_cache:
            out = {s.assumption_id: s.default
                   for s in _collect_assumptions(compiled[pid], state)}
            out.update(user)
            resolved_cache[pid] = out
        return resolved_cache[pid]

    per_instrument: dict[str, Any] = {}
    elevated: list[dict[str, Any]] = []
    sensitivity: list[dict[str, Any]] = []
    sens_seen: set[tuple[str, str]] = set()
    unresolved: list[int] = []
    max_eff: float | None = None

    for idx, change in enumerate(proposed_changes):
        pid, kind, target_id, tags, eff_tags = _parse_change(change, idx)
        if pid not in compiled:
            raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] names unknown "
                        f"program_id {pid!r}")
        prog = compiled[pid]
        default = _default_rule(prog)
        resolved = _resolved(pid)
        specific = [r for r in prog.governance_rules
                    if not r.is_default and _matches(r, eff_tags, target_id)]
        scored = [(_round6(_eff_threshold(r, default, resolved)), r) for r in specific]
        scored.sort(key=lambda kv: (-kv[0], -kv[1].threshold_pct, kv[1].rule_id))
        chosen = scored[0][1] if scored else default
        slot = per_instrument.setdefault(pid, {
            "required_threshold_pct": None,
            "default_threshold_pct": (_round6(default.threshold_pct) if default else None),
            "default_rule_id": (default.rule_id if default else None),
            "changes": [],
        })
        if chosen is None:
            if strict:
                raise _fail(f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] on {pid!r} "
                            f"matches no governance rule and the program declares no "
                            f"default rule")
            unresolved.append(idx)
            slot["changes"].append({
                "change_index": idx, "program_id": pid, "kind": kind,
                "target_id": target_id, "tags": sorted(tags),
                "rule_id": None, "required_threshold_pct": None,
                "nominal_threshold_pct": None, "matched_specific": False,
                "is_default_fallback": False,
                "section_id": "", "verbatim": "", "label": "",
            })
            continue
        eff_pct = scored[0][0] if scored else _round6(chosen.threshold_pct)
        slot["changes"].append({
            "change_index": idx, "program_id": pid, "kind": kind,
            "target_id": target_id, "tags": sorted(tags),
            "rule_id": chosen.rule_id,
            "required_threshold_pct": eff_pct,
            "nominal_threshold_pct": _round6(chosen.threshold_pct),
            "matched_specific": chosen is not default,
            "is_default_fallback": bool(chosen.is_default),
            "section_id": chosen.section_id,
            "verbatim": chosen.verbatim,
            "label": chosen.label,
        })
        if slot["required_threshold_pct"] is None or eff_pct > slot["required_threshold_pct"]:
            slot["required_threshold_pct"] = eff_pct
        if max_eff is None or eff_pct > max_eff:
            max_eff = eff_pct
        for rule_eff, rule in scored:
            if rule.threshold_pct >= _ELEVATED_PCT - _EPS:
                elevated.append({
                    "program_id": pid, "rule_id": rule.rule_id,
                    "threshold_pct": _round6(rule.threshold_pct),
                    "eff_threshold_pct": rule_eff,
                    "section_id": rule.section_id, "verbatim": rule.verbatim,
                    "label": rule.label, "change_index": idx,
                    "bypass_assumption": rule.bypass_assumption,
                    "bypass_active": rule_eff < rule.threshold_pct - _EPS,
                })
            if rule.bypass_assumption and (pid, rule.rule_id) not in sens_seen:
                sens_seen.add((pid, rule.rule_id))
                current = bool(resolved.get(rule.bypass_assumption, False))
                toggled = dict(resolved)
                toggled[rule.bypass_assumption] = not current
                tog_pct = _round6(_eff_threshold(rule, default, toggled))
                sensitivity.append({
                    "program_id": pid, "rule_id": rule.rule_id,
                    "bypass_assumption": rule.bypass_assumption,
                    "current_value": current,
                    "threshold_now": rule_eff,
                    "threshold_if_toggled": tog_pct,
                    "drops_gate": tog_pct < rule_eff - _EPS,
                })

    return {
        "ok": True,
        "solve_version": SOLVE_VERSION,
        "per_instrument": per_instrument,
        "max_threshold_pct": max_eff,
        "elevated_gates": elevated,
        "bypass_sensitivity": sensitivity,
        "unresolved_changes": unresolved,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
