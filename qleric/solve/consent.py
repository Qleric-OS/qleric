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

import itertools
import time
from typing import Any, Mapping

from ..program import GovernanceRuleSpec, RuleProgram, compile_rule_program
from .common import SOLVE_UNDERSPECIFIED, SOLVE_VERSION, _fail, _round6
from .spread import _collect_assumptions
from .stack import _as_program_map

__all__ = ["solve_consent_requirements", "solve_lme_path"]

_ELEVATED_PCT = 66.7
_EPS = 1e-9
_SACRED_PCT = 100.0
_TWO_THIRDS_PCT = 200.0 / 3.0
_MAX_LME_COMBOS = 4096


def _is_reserved_rule(rule: GovernanceRuleSpec) -> bool:
    """True when the cited clause text is a ``[Reserved]`` placeholder."""
    text = " ".join([rule.verbatim or "", rule.label or ""]).strip().lower()
    return "[reserved]" in text or text == "reserved"


def _classify_threshold(pct: float | None) -> str:
    if pct is None:
        return "unknown"
    if pct >= _SACRED_PCT - _EPS:
        return "sacred"
    if pct >= _TWO_THIRDS_PCT - 1e-6:
        return "supermajority"
    return "majority"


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
        # Fail closed on [Reserved]/placeholder clauses: a reserved
        # covenant grants no consent path and must never surface as a
        # usable threshold (nor silently fall back to a default).
        for rule in specific or ([default] if default else []):
            if _is_reserved_rule(rule):
                raise _fail(
                    f"{SOLVE_UNDERSPECIFIED}: proposed_changes[{idx}] on {pid!r} matches "
                    f"reserved/missing covenant rule {rule.rule_id!r} "
                    f"({(rule.verbatim or rule.label or rule.section_id)!r}); "
                    f"no consent path can be derived from a [Reserved] clause")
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


def solve_lme_path(
    programs: Any,
    proposed_changes: Any,
    *,
    state: Any = None,
    assumptions: Mapping[str, bool] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Minimum voting-threshold path across instruments for an LME.

    Searches bypass-assumption assignments (caller-pinned assumptions
    stay fixed) minimizing first the maximum required threshold across
    instruments, then the sum of per-instrument thresholds. Every
    citation carries the verbatim clause text and section; nominal
    ``100%`` rules are classified as sacred rights. Fails closed
    (``SOLVE_UNDERSPECIFIED``) on ``[Reserved]`` clauses and on changes
    matching no rule where the program declares no default — both via
    the strict consent solver, never downgraded to a guess.
    """
    t0 = time.perf_counter()
    pmap = _as_program_map(programs)
    compiled = {pid: compile_rule_program(raw) for pid, raw in pmap.items()}
    # Validation pass: unknown pids always raise; with ``strict`` (the
    # LME default) reserved clauses and missing covenants (no matched
    # rule + no default) raise too. Non-strict callers (amend) report
    # such changes as unresolved citations instead.
    solve_consent_requirements(pmap, proposed_changes, state=state,
                               assumptions=assumptions, strict=strict)
    user: dict[str, bool] = {str(k): bool(v) for k, v in (assumptions or {}).items()}

    resolved_base: dict[str, dict[str, bool]] = {}
    branches_by_aid: dict[str, tuple[bool, ...]] = {}
    for pid, prog in compiled.items():
        resolved = {s.assumption_id: s.default for s in _collect_assumptions(prog, state)}
        resolved.update(user)
        resolved_base[pid] = resolved
        for spec in _collect_assumptions(prog, state):
            branches_by_aid.setdefault(spec.assumption_id,
                                       tuple(bool(b) for b in spec.branches) or (False, True))

    parsed = [_parse_change(c, i) for i, c in enumerate(proposed_changes)]
    defaults = {pid: _default_rule(prog) for pid, prog in compiled.items()}
    matched: list[tuple[int, str, GovernanceRuleSpec | None, list[GovernanceRuleSpec]]] = []
    search_aids: list[str] = []
    for idx, (pid, _kind, target_id, _tags, eff_tags) in enumerate(parsed):
        prog = compiled[pid]
        default = defaults[pid]
        specific = [r for r in prog.governance_rules
                    if not r.is_default and _matches(r, eff_tags, target_id)]
        matched.append((idx, pid, default, specific))
        if default is not None:
            for r in specific:
                aid = r.bypass_assumption
                if aid and aid not in user and aid not in search_aids:
                    search_aids.append(aid)

    def _evaluate(assign: Mapping[str, bool]):
        per_pid: dict[str, float] = {}
        citations: list[dict[str, Any]] = []
        for idx, pid, default, specific in matched:
            resolved = dict(resolved_base[pid])
            resolved.update(assign)
            scored = [(_round6(_eff_threshold(r, default, resolved)), r) for r in specific]
            scored.sort(key=lambda kv: (-kv[0], -kv[1].threshold_pct, kv[1].rule_id))
            if scored:
                eff_pct, chosen = scored[0]
            else:
                chosen = default
                eff_pct = _round6(chosen.threshold_pct) if chosen else None
            if eff_pct is not None and (pid not in per_pid or eff_pct > per_pid[pid]):
                per_pid[pid] = eff_pct
            citations.append({
                "change_index": idx, "program_id": pid,
                "rule_id": chosen.rule_id if chosen else None,
                "section_id": chosen.section_id if chosen else "",
                "verbatim": chosen.verbatim if chosen else "",
                "label": chosen.label if chosen else "",
                "threshold_pct": eff_pct,
                "nominal_threshold_pct": (_round6(chosen.threshold_pct) if chosen else None),
                "classification": _classify_threshold(eff_pct),
                "nominal_classification": _classify_threshold(
                    _round6(chosen.threshold_pct) if chosen else None),
                "bypass_assumption": chosen.bypass_assumption if chosen else None,
                "bypass_active": bool(
                    chosen is not None and eff_pct is not None
                    and eff_pct < chosen.threshold_pct - _EPS),
            })
        max_pct = max(per_pid.values()) if per_pid else None
        total = _round6(sum(per_pid.values()))
        key = (0.0 if max_pct is None else max_pct, total,
               tuple(bool(assign.get(a, resolved_base.get(parsed[0][0], {}).get(a, False)))
                     for a in search_aids))
        tie = tuple(bool(assign.get(a, False)) for a in search_aids)
        return (key[0], key[1], tie), max_pct, per_pid, citations

    branch_lists = [branches_by_aid.get(a, (False, True)) for a in search_aids]
    space = 1
    for bl in branch_lists:
        space *= max(1, len(bl))
    exhaustive = space <= _MAX_LME_COMBOS
    if exhaustive:
        best_assign: dict[str, bool] = {}
        best = None
        for combo in itertools.product(*branch_lists) if branch_lists else [()]:
            assign = dict(zip(search_aids, combo))
            res = _evaluate(assign)
            if best is None or res[0] < best[0]:
                best, best_assign = res, assign
    else:
        # Start from the first declaring program's default per aid,
        # then greedily flip while the objective improves.
        best_assign = {a: False for a in search_aids}
        for pid in compiled:
            for a in search_aids:
                if a in resolved_base[pid]:
                    best_assign[a] = bool(resolved_base[pid][a])
        best = _evaluate(best_assign)
        improved = True
        rounds = 0
        while improved and rounds <= len(search_aids):
            improved = False
            rounds += 1
            for a, branches in zip(search_aids, branch_lists):
                for val in branches:
                    if bool(best_assign.get(a)) == bool(val):
                        continue
                    trial = dict(best_assign)
                    trial[a] = bool(val)
                    res = _evaluate(trial)
                    if res[0] < best[0]:
                        best, best_assign, improved = res, trial, True
                        break
    assert best is not None
    _key, max_pct, per_pid, citations = best
    sacred = [c for c in citations if c["nominal_classification"] == "sacred"]
    blocking = [c for c in citations if c["classification"] == "sacred"]
    optimum = solve_consent_requirements(
        pmap, proposed_changes, state=state,
        assumptions={**user, **best_assign}, strict=strict)
    return {
        "ok": True,
        "solve_version": SOLVE_VERSION,
        "op": "lme",
        "minimum_path": {
            "assignments": dict(best_assign),
            "per_program_assignments": {
                pid: {a: bool(best_assign.get(a, resolved_base[pid].get(a, False)))
                      for a in search_aids if a in resolved_base[pid] or a in best_assign}
                for pid in compiled},
            "max_threshold_pct": max_pct,
            "per_instrument_thresholds": per_pid,
            "citations": citations,
            "sacred_rights": sacred,
            "blocking_sacred_rights": blocking,
            "exhaustive": exhaustive,
            "search_space_size": space,
            "search_variables": list(search_aids),
        },
        "consent": optimum,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
