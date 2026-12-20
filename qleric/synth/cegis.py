"""Seam 2 — L5 CEGIS solver-in-the-loop counterexample checks (Leg 49.3).

Runs deterministic $0 solvers inside the synthesis verification pass so
candidate ASTs are checked mathematically — not just syntactically — and
exact solver counterexamples are fed back into the next repair round:

1. ``UNGROUNDED_ASSUMPTION``: every declared ``AssumptionSpec`` must locate
   exact and clean (non-struck) in the source documents.
2. ``SUBLIMIT_DOUBLE_COUNT``: detects child caps exceeding parent caps OR
   prose-stated sublimits missing ``sublimit_of`` whose solver witness
   exceeds the parent commitment.
3. ``UNBOUNDED_LEAKAGE_COUNTEREXAMPLE``: catches basketless ``ALLOW`` nodes
   whose clause verbatim states an explicit numeric cap.
4. ``PRO_FORMA_CONTRADICTORY``: verifies coupled ``pro_forma`` baskets solve
   cleanly without type/bound contradictions.
5. ``PATH_WITNESS_VIOLATION``: verifies multi-step/scoped witnesses via
   :func:`solve_optimal_path`.

Domain-free mechanism: zero domain words, stdlib + internal modules only.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable, Mapping, Sequence

from ..algebra import evaluate_compiled
from ..solve.paths import solve_optimal_path, solve_pro_forma_capacity
from ..solve.stacking import solve_max_capacity

__all__ = ["run_cegis_checks", "merge_shard_results", "basket_summaries",
           "deterministic_link_proposals", "apply_link_proposals",
           "run_global_verification"]

_SUBLIMIT_CUE_RE = re.compile(
    r"(?i)\b(?:sub-?limit\s+(?:of|within|under)|included\s+within|carved\s+out\s+of"
    r"|part\s+of\s+(?:the\s+)?(?:aggregate|total|revolving|parent|overall))\b"
)
_EXPLICIT_CAP_RE = re.compile(
    r"(?i)(?:not\s+(?:to\s+)?exceed|up\s+to|capped\s+at|maximum\s+(?:aggregate\s+)?(?:amount|principal)\s+of)"
    r"[^.;\n]{0,40}(?:\$|€|£|\d+(?:\.\d+)?\s*%)"
)
_UNCAPPED_CUE_RE = re.compile(
    r"(?i)\b(?:unlimited|without\s+(?:any\s+)?limit|no\s+cap|uncapped|any\s+amount)\b"
)


def _diag(code: str, path: str, layer: str, msg: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "path": path, "layer": layer, "message": msg}
    out.update(extra)
    return out


def _norm_env(facts: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in (facts or {}).items():
        if isinstance(v, Mapping) and "value" in v:
            rec = dict(v)
            rec.setdefault("grounded", rec.get("value") is not None)
            out[str(k)] = rec
        else:
            out[str(k)] = {"value": v, "grounded": v is not None}
    return out


def _cap_num(expr: dict[str, Any] | None, env: Mapping[str, dict[str, Any]]) -> tuple[float | None, str | None]:
    if not isinstance(expr, dict):
        return None, None
    try:
        res = evaluate_compiled(expr, env)
        val = res.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None, None
        cur = str(res["currency"]).upper() if res.get("currency") else None
        return float(val), cur
    except Exception:
        return None, None


def _check_assumptions(compiled: Any, entries: Sequence[Any],
                       locate_fn: Callable[..., tuple[str, Any, int | None]]) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    for a in getattr(compiled, "assumptions", ()) or ():
        verb = str(getattr(a, "verbatim", "") or "").strip()
        aid = str(getattr(a, "assumption_id", "") or "")
        if len(verb) < 6:
            diags.append(_diag(
                "UNGROUNDED_ASSUMPTION", f"assumptions.{aid}", "L1",
                f"assumption {aid!r} must cite a grounded verbatim span (got {verb!r})",
                hint={"assumption_id": aid}))
            continue
        status, _doc_id, _page = locate_fn(verb, getattr(a, "doc_id", None) or None, entries)
        if status != "clean":
            diags.append(_diag(
                "UNGROUNDED_ASSUMPTION", f"assumptions.{aid}", "L1",
                f"assumption {aid!r} verbatim failed grounding ({status}): {verb[:100]!r}",
                hint={"assumption_id": aid, "status": status}))
    return diags


def _basket_text(b: Any, named: Mapping[str, Any]) -> str:
    parts = [str(getattr(b, "label", "") or "")]
    for expr in (getattr(b, "aggregate_cap", None), getattr(b, "per_item_cap", None)):
        if isinstance(expr, Mapping) and "field" in expr:
            fn = str(expr["field"])
            rec = named.get(fn)
            if isinstance(rec, Mapping) and rec.get("verbatim"):
                parts.append(str(rec["verbatim"]))
    return " ".join(p for p in parts if p)


def _check_sublimits(compiled: Any, facts: Mapping[str, Any],
                     named: Mapping[str, Any]) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    baskets = list(getattr(compiled, "baskets", ()) or ())
    if len(baskets) < 2:
        return diags
    env = _norm_env(facts)
    by_id = {b.basket_id: b for b in baskets}
    caps: dict[str, tuple[float | None, str | None]] = {
        b.basket_id: _cap_num(b.aggregate_cap or b.per_item_cap, env) for b in baskets
    }
    # (a) Linked child cap exceeds parent cap.
    for b in baskets:
        if not b.sublimit_of or b.sublimit_of not in by_id:
            continue
        c_val, c_cur = caps.get(b.basket_id, (None, None))
        p_val, p_cur = caps.get(b.sublimit_of, (None, None))
        if c_val is not None and p_val is not None \
                and (c_cur == p_cur or not c_cur or not p_cur) \
                and c_val > p_val + 1e-6:
            diags.append(_diag(
                "SUBLIMIT_DOUBLE_COUNT", f"baskets.{b.basket_id}", "cegis",
                f"sublimit {b.basket_id!r} cap ({c_val}) exceeds parent {b.sublimit_of!r} cap ({p_val})",
                hint={"basket_id": b.basket_id, "sublimit_of": b.sublimit_of,
                      "child_cap": c_val, "parent_cap": p_val}))

    # (b) Unlinked sublimit stated in label/verbatim + solver witness exceeds parent cap.
    unlinked_subs = [b for b in baskets
                     if b.sublimit_of is None and _SUBLIMIT_CUE_RE.search(_basket_text(b, named))]
    if not unlinked_subs:
        return diags
    try:
        sol = solve_max_capacity(compiled, facts)
    except Exception:
        return diags
    max_cap = sol.get("max_capacity")
    if not isinstance(max_cap, (int, float)):
        return diags
    for b in unlinked_subs:
        c_val, c_cur = caps.get(b.basket_id, (None, None))
        if c_val is None:
            continue
        parents = [(p.basket_id, pv) for p in baskets
                   if p.basket_id != b.basket_id and p.sublimit_of is None
                   for pv, pc in [caps.get(p.basket_id, (None, None))]
                   if pv is not None and pv > c_val + 1e-6
                   and (pc == c_cur or not pc or not c_cur)]
        if not parents:
            continue
        parent_id, parent_cap = max(parents, key=lambda kv: kv[1])
        # Counterexample: witness stacks child + parent above parent_cap.
        other_sum = sum(
            v for bid2, (v, cur2) in caps.items()
            if bid2 != b.basket_id and v is not None and (cur2 == c_cur or not cur2 or not c_cur)
        )
        if float(max_cap) > other_sum + 1e-6:
            diags.append(_diag(
                "SUBLIMIT_DOUBLE_COUNT", f"baskets.{b.basket_id}", "cegis",
                f"solver witness stacks sublimit {b.basket_id!r} ({c_val}) on top of parent "
                f"{parent_id!r} ({parent_cap}) to {max_cap}; set sublimit_of={parent_id!r}",
                hint={"basket_id": b.basket_id, "suggested_sublimit_of": parent_id,
                      "witness_capacity": float(max_cap), "parent_cap": parent_cap}))
    return diags


def _check_unbounded_leakage(compiled: Any, facts: Mapping[str, Any],
                             clause_spans: Mapping[tuple[str, str], Sequence[str]]) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    # Only flag basketless ALLOW exceptions whose own label/clause explicitly cites a cap.
    offenders: list[tuple[str, str]] = []
    for _depth, exc in compiled.iter_exceptions():
        if exc.effect != "ALLOW" or exc.basket_id is not None:
            continue
        texts = [str(exc.label or "")]
        texts.extend(clause_spans.get(("exception", exc.exception_id)) or ())
        joined = " ".join(t for t in texts if t)
        if joined and _EXPLICIT_CAP_RE.search(joined) and not _UNCAPPED_CUE_RE.search(joined):
            offenders.append((exc.exception_id, joined[:140]))
    if not offenders:
        return diags
    try:
        sol = solve_max_capacity(compiled, facts)
    except Exception:
        sol = {"unbounded": True}
    if sol.get("unbounded"):
        for eid, snippet in offenders:
            diags.append(_diag(
                "UNBOUNDED_LEAKAGE_COUNTEREXAMPLE", f"exceptions.{eid}", "cegis",
                f"exception {eid!r} solves to UNBOUNDED capacity even though its clause states an explicit cap: {snippet!r}",
                hint={"exception_id": eid, "solver_capacity": "UNBOUNDED"}))
    return diags


def _probe_symbolic_facts(facts: Mapping[str, Any] | None, *,
                          probe_value: Any = 100_000_000.0) -> dict[str, Any]:
    """Substitute deterministic positive probe amounts for grounded null
    symbolic inputs during CEGIS witness verification (never returned)."""
    return {
        k: ({"value": probe_value, "grounded": True,
             "verbatim": str(v.get("verbatim") or "")}
            if isinstance(v, Mapping) and v.get("value") is None and v.get("grounded")
            else v)
        for k, v in (facts or {}).items()
    }


def _check_pro_forma_and_paths(compiled: Any, facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    baskets = list(getattr(compiled, "baskets", ()) or ())
    probe = _probe_symbolic_facts(facts)
    has_interactive = False
    for b in baskets:
        if b.pro_forma is not None:
            has_interactive = True
            try:
                res = solve_pro_forma_capacity(compiled, probe, b.basket_id)
                if not res.get("verified"):
                    diags.append(_diag(
                        "PRO_FORMA_CONTRADICTORY", f"baskets.{b.basket_id}.pro_forma", "cegis",
                        f"pro_forma bound on {b.basket_id!r} failed boundary verification"))
                sc = res.get("static_cap")
                if isinstance(sc, (int, float)) and sc < 0.0:
                    diags.append(_diag(
                        "PRO_FORMA_CONTRADICTORY", f"baskets.{b.basket_id}", "cegis",
                        f"basket {b.basket_id!r} resolved to negative static cap {sc}"))
            except Exception as exc:
                diags.append(_diag(
                    "PRO_FORMA_CONTRADICTORY", f"baskets.{b.basket_id}.pro_forma", "cegis",
                    f"pro_forma constraint on {b.basket_id!r} failed to solve: {exc}",
                    hint={"basket_id": b.basket_id}))
        if (b.from_scope or b.to_scope or b.reclassifiable
                or b.requires_scope_capacity or b.sublimit_of):
            has_interactive = True

    if has_interactive and not diags:
        try:
            pres = solve_optimal_path(compiled, probe)
            if not pres.get("witness_verified"):
                diags.append(_diag(
                    "PATH_WITNESS_VIOLATION", "program", "cegis",
                    "optimal legal path witness failed evaluate_program verification",
                    hint={"steps": pres.get("steps") or []}))
        except Exception as exc:
            diags.append(_diag(
                "PATH_WITNESS_VIOLATION", "program", "cegis",
                f"multi-step path solver failed: {exc}"))
    return diags


# --- H3 Stage-2: deterministic shard merge / link wiring / global verify ---
# Merge is pure dict surgery on compiled shard programs: every basket /
# exception / condition / window / assumption id is renamed with a
# per-shard prefix (zero collisions by construction), leaf bindings are
# deduped on (verbatim, value) and renamed only on true conflicts, and
# expression ``field`` refs are rewritten through the leaf map.
# ``pro_forma`` (dict or list, per H2 freeze) passes through verbatim.

_ID_OK_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_SCOPE_OK_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_RECLASS_CUE_RE = re.compile(r"(?i)\breclassif\w*|\breclassification\b")
_TRANSFER_CUE_RE = re.compile(r"(?i)\btransfer(?:red|s)?\b|\bmove[sd]?\b.*\bfrom\b.*\bto\b")
_CLAUSE_REF_RE = re.compile(r"\(([a-z]{1,3})\)\s+of\s+(?:Section|SECTION)\s+(\d+\.\d{1,3})"
                            r"|\bSection\s+(\d+\.\d{1,3})\(([a-z]{1,3})\)")


def _ren_id(prefix: str, old: str) -> str:
    out = f"{prefix}_{old}"
    return out[:64].rstrip("._-") or prefix


def _ren_assump_ref(prefix_map: Mapping[str, str], raw: Any) -> Any:
    if not isinstance(raw, str) or not raw:
        return raw
    neg = raw.startswith("!")
    aid = raw[1:] if neg else raw
    new = prefix_map.get(aid, aid)
    return f"!{new}" if neg else new


def _rewrite_fields(node: Any, leaf_map: Mapping[str, str]) -> Any:
    if isinstance(node, dict):
        if set(node) == {"field"} and leaf_map.get(str(node.get("field"))):
            return {"field": leaf_map[str(node.get("field"))]}
        return {k: _rewrite_fields(v, leaf_map) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_fields(v, leaf_map) for v in node]
    return node


def _binding_value(rec: Mapping[str, Any]) -> Any:
    val = rec.get("value")
    if isinstance(val, Mapping):
        if "amount" in val:
            return val.get("amount")
        if "value" in val:
            return val.get("value")
    return val


def _merge_shard_derived(pdict: Mapping[str, Any], leaf_map: Mapping[str, str],
                         prefix: str, derived_fields: list[dict[str, Any]],
                         derived_final: dict[str, str]) -> dict[str, str]:
    """Union one shard's derived_fields into the merged list (in place).

    Bound leaves are rewritten first; identical formulas dedupe to the
    kept name, same-name conflicts rename with the shard prefix so the
    shard's baskets keep resolving. Returns old-name -> final-name map.
    """
    derived_map: dict[str, str] = {}
    shard_rows: list[dict[str, Any]] = []
    derived_names_here = {str(d.get("name")) for d in (pdict.get("derived_fields") or ())
                          if isinstance(d, Mapping) and d.get("name")}
    safe_leaf_map = {k: v for k, v in leaf_map.items() if v not in derived_names_here}
    for drow in pdict.get("derived_fields") or ():
        if not isinstance(drow, Mapping) or not drow.get("name"):
            continue
        old_name = str(drow["name"])
        new_d = _rewrite_fields(copy.deepcopy(dict(drow)), safe_leaf_map)
        canon = json.dumps(new_d.get("expr"), sort_keys=True, default=str)
        existing_final = next(
            (fn for fn, fc in derived_final.items() if fc == canon), None)
        if existing_final is not None:
            derived_map[old_name] = existing_final
            continue
        final_name = old_name
        if final_name in derived_final:
            final_name = _ren_id(prefix, old_name)
            suffix_n = 2
            while final_name in derived_final:
                final_name = f"{_ren_id(prefix, old_name)}_{suffix_n}"
                suffix_n += 1
        new_d["name"] = final_name
        derived_map[old_name] = final_name
        derived_final[final_name] = canon
        shard_rows.append(new_d)
        derived_fields.append(new_d)
    for new_d in shard_rows:
        new_d["expr"] = _rewrite_fields(new_d.get("expr"), derived_map)
    return derived_map


def _merge_shard_governance(pdict: Mapping[str, Any], shard_id: str, prefix: str,
                            basket_map: Mapping[str, str],
                            cond_map: Mapping[str, str],
                            win_map: Mapping[str, str],
                            assump_map: Mapping[str, str],
                            governance: list[dict[str, Any]],
                            gov_ids: set[str],
                            diags: list[dict[str, Any]]) -> None:
    """Union one shard's governance_rules into the merged list (in place).

    Bypass assumption and target ids are remapped through the shard id
    maps; rule-id collisions rename with the shard prefix, and a second
    default rule is dropped with a diagnostic (merged programs allow
    at most one default).
    """
    for grow in pdict.get("governance_rules") or ():
        if not isinstance(grow, Mapping) or not grow.get("rule_id"):
            continue
        new_g = copy.deepcopy(dict(grow))
        if new_g.get("is_default") and any(g.get("is_default") for g in governance):
            diags.append(_diag(
                "GOVERNANCE_DEFAULT_DEDUPED",
                f"governance_rules.{new_g.get('rule_id')}", "merge",
                f"shard {shard_id!r} default governance rule dropped; "
                f"merged program already has a default rule",
                hint={"shard_id": shard_id,
                      "rule_id": str(new_g.get("rule_id") or "")}))
            continue
        if new_g.get("bypass_assumption"):
            new_g["bypass_assumption"] = _ren_assump_ref(
                assump_map, new_g["bypass_assumption"])
        if new_g.get("target_ids"):
            _idmap = {**basket_map, **cond_map, **win_map}
            new_g["target_ids"] = [_idmap.get(str(t), str(t))
                                   for t in new_g["target_ids"]]
        old_rid = str(new_g["rule_id"])
        if old_rid in gov_ids:
            new_rid = _ren_id(prefix, old_rid)
            suffix_n = 2
            while new_rid in gov_ids:
                new_rid = f"{_ren_id(prefix, old_rid)}_{suffix_n}"
                suffix_n += 1
            new_g["rule_id"] = new_rid
        gov_ids.add(str(new_g["rule_id"]))
        governance.append(new_g)


def merge_shard_results(shard_results: Sequence[Any], *,
                        program_id: str = "merged_shards") -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically merge compiled shard results into one candidate.

    ``shard_results``: sequence of mappings ``{shard_id, section_id?,
    result}`` where ``result`` is a ``SynthesizedProgram`` (``program`` /
    ``facts`` / ``items`` / ``derived_specs``). Returns
    ``(candidate, diagnostics, rename_map)``; candidate is a bare
    ``{rule_program, bindings, items, derived_specs}`` dict ready for a
    global ``_syn_verify_round``. Failed / non-DENY-base shards are skipped
    with a diagnostic, never silently dropped.
    """
    diags: list[dict[str, Any]] = []
    merged_bindings: dict[str, Any] = {}
    kept_leaf_by_key: dict[tuple[str, str], str] = {}
    baskets: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    assumptions: list[dict[str, Any]] = []
    items: list[Any] = []
    derived: list[Any] = []
    derived_fields: list[dict[str, Any]] = []
    derived_final: dict[str, str] = {}
    governance: list[dict[str, Any]] = []
    gov_ids: set[str] = set()
    rename_map: dict[str, Any] = {}
    merged_predicate: dict[str, Any] = {}
    kept_assump_by_key: dict[tuple[str, str], str] = {}
    kept_window_by_key: dict[str, str] = {}

    for idx, entry in enumerate(shard_results or ()):
        entry = dict(entry) if isinstance(entry, Mapping) else {}
        shard_id = str(entry.get("shard_id") or f"shard{idx}")
        result = entry.get("result")
        section = str(entry.get("section_id") or entry.get("base_section_id") or "")
        prog = getattr(result, "program", None)
        if prog is None or str(getattr(result, "status", "") or "") != "COMPILED":
            diags.append(_diag("SHARD_SKIPPED", f"shards.{shard_id}", "merge",
                               f"shard {shard_id!r} ({section}) has no compiled program; skipped in merge",
                               hint={"shard_id": shard_id, "section_id": section}))
            continue
        try:
            pdict = prog.to_dict() if hasattr(prog, "to_dict") else copy.deepcopy(dict(prog))
        except Exception as exc:
            diags.append(_diag("SHARD_SKIPPED", f"shards.{shard_id}", "merge",
                               f"shard {shard_id!r} program not serializable: {exc}",
                               hint={"shard_id": shard_id}))
            continue
        if str(pdict.get("base_rule") or "") != "DENY":
            diags.append(_diag("SHARD_BASE_RULE_MISMATCH", f"shards.{shard_id}", "merge",
                               f"shard {shard_id!r} base_rule {pdict.get('base_rule')!r} is not DENY; "
                               "its exceptions cannot merge under a DENY program",
                               hint={"shard_id": shard_id, "base_rule": pdict.get("base_rule")}))
            continue
        base_slug = re.sub(r"[^A-Za-z0-9]+", "_", section).strip("_") or f"s{idx}"
        prefix = f"s{idx}_{base_slug}"
        facts = getattr(result, "facts", {}) or {}
        # -- leaf bindings: dedupe on (verbatim, value), rename conflicts --
        # Symbolic placeholders (val is None) key by leaf name too so distinct
        # inputs quoted from the same definition never collapse or cycle.
        leaf_map: dict[str, str] = {}
        _shard_derived_names = {str(d.get("name")) for d in (pdict.get("derived_fields") or ())
                                if isinstance(d, Mapping) and d.get("name")}
        for leaf, rec in (facts.items() if isinstance(facts, Mapping) else ()):
            if leaf == "__clause_fallback__" or not isinstance(rec, Mapping):
                continue
            verb = str(rec.get("verbatim") or "")
            val = _binding_value(rec)
            if val is None and str(leaf) in _shard_derived_names:
                continue
            key = (("__sym__", str(leaf), " ".join(verb.split()).lower()) if val is None
                   else (" ".join(verb.split()).lower(), json.dumps(val, sort_keys=True, default=str)))
            if key in kept_leaf_by_key:
                leaf_map[str(leaf)] = kept_leaf_by_key[key]
                continue
            kept = str(leaf) if str(leaf) not in merged_bindings else _ren_id(prefix, str(leaf))
            if kept in merged_bindings and kept != str(leaf):
                kept = f"{kept}_{idx}"
            binding: dict[str, Any] = {"value": val, "verbatim": verb}
            for k in ("doc_id", "page_number", "row_key", "period_key", "basis",
                      "scale_multiplier", "scale"):
                if rec.get(k) is not None:
                    binding[k] = rec.get(k)
            merged_bindings[kept] = binding
            kept_leaf_by_key[key] = kept
            leaf_map[str(leaf)] = kept
        # -- id maps for this shard --
        def _map_ids(rows: Any, key_field: str, dedupe_key=None, kept_store=None) -> dict[str, str]:
            out_map: dict[str, str] = {}
            for row in rows or ():
                if not isinstance(row, Mapping) or not row.get(key_field):
                    continue
                old = str(row[key_field])
                if dedupe_key is not None and kept_store is not None:
                    dk = dedupe_key(row)
                    if dk in kept_store:
                        out_map[old] = kept_store[dk]
                        continue
                    new = _ren_id(prefix, old)
                    kept_store[dk] = new
                else:
                    new = _ren_id(prefix, old)
                out_map[old] = new
            return out_map

        basket_map = _map_ids(pdict.get("baskets"), "basket_id")
        cond_map = _map_ids(pdict.get("conditions"), "condition_id")
        win_map = _map_ids(
            pdict.get("temporal_windows"), "window_id",
            dedupe_key=lambda r: json.dumps(
                {k: r.get(k) for k in ("field", "as_of", "filed_as_of", "valid_from", "valid_to")},
                sort_keys=True, default=str),
            kept_store=kept_window_by_key)
        assump_map = _map_ids(
            pdict.get("assumptions"), "assumption_id",
            dedupe_key=lambda r: (" ".join(str(r.get("verbatim") or "").split()).lower(),
                                  str(r.get("default"))),
            kept_store=kept_assump_by_key)
        derived_map = _merge_shard_derived(pdict, leaf_map, prefix,
                                           derived_fields, derived_final)
        field_map = {**leaf_map, **derived_map}
        # Windows/assumptions deduped across shards by content: rows whose
        # renamed id already exists merged are not appended twice.
        existing_win = {str(w.get("window_id")) for w in windows}
        for w in pdict.get("temporal_windows") or ():
            new_w = copy.deepcopy(dict(w))
            new_w["window_id"] = win_map.get(str(w.get("window_id") or ""), str(w.get("window_id") or ""))
            new_w = _rewrite_fields(new_w, field_map)
            if new_w["window_id"] not in existing_win:
                windows.append(new_w)
                existing_win.add(new_w["window_id"])
        existing_assump = {str(a.get("assumption_id")) for a in assumptions}
        for a in pdict.get("assumptions") or ():
            new_a = copy.deepcopy(dict(a))
            new_a["assumption_id"] = assump_map.get(
                str(a.get("assumption_id") or ""), str(a.get("assumption_id") or ""))
            if new_a["assumption_id"] not in existing_assump:
                assumptions.append(new_a)
                existing_assump.add(new_a["assumption_id"])
        for c in pdict.get("conditions") or ():
            new_c = copy.deepcopy(dict(c))
            new_c["condition_id"] = cond_map.get(str(c.get("condition_id") or ""),
                                                 str(c.get("condition_id") or ""))
            if new_c.get("when_assumption"):
                new_c["when_assumption"] = _ren_assump_ref(assump_map, new_c["when_assumption"])
            conditions.append(_rewrite_fields(new_c, field_map))
        for b in pdict.get("baskets") or ():
            new_b = copy.deepcopy(dict(b))
            old_bid = str(b.get("basket_id") or "")
            new_b["basket_id"] = basket_map.get(old_bid, old_bid)
            parent = b.get("sublimit_of")
            if parent:
                if str(parent) in basket_map:
                    new_b["sublimit_of"] = basket_map[str(parent)]
                else:
                    new_b["sublimit_of"] = None
                    diags.append(_diag(
                        "LINK_REJECTED", f"baskets.{new_b['basket_id']}.sublimit_of", "merge",
                        f"shard {shard_id!r} basket {old_bid!r} sublimit parent {parent!r} "
                        "is not in the same shard; link dropped for Stage-2 rewiring",
                        hint={"basket_id": new_b["basket_id"], "missing_parent": str(parent)}))
            if b.get("conditions"):
                new_b["conditions"] = [cond_map.get(str(c), str(c)) for c in b["conditions"]]
            if b.get("temporal_window_id"):
                new_b["temporal_window_id"] = win_map.get(str(b["temporal_window_id"]),
                                                          str(b["temporal_window_id"]))
            if b.get("when_assumption"):
                new_b["when_assumption"] = _ren_assump_ref(assump_map, b["when_assumption"])
            baskets.append(_rewrite_fields(new_b, field_map))

        def _ren_exc(e: Mapping[str, Any]) -> dict[str, Any]:
            out = copy.deepcopy(dict(e))
            out["exception_id"] = _ren_id(prefix, str(e.get("exception_id") or "E"))
            if e.get("basket_id"):
                out["basket_id"] = basket_map.get(str(e["basket_id"]), str(e["basket_id"]))
            if e.get("conditions"):
                out["conditions"] = [cond_map.get(str(c), str(c)) for c in e["conditions"]]
            if e.get("temporal_window_id"):
                out["temporal_window_id"] = win_map.get(str(e["temporal_window_id"]),
                                                        str(e["temporal_window_id"]))
            if e.get("when_assumption"):
                out["when_assumption"] = _ren_assump_ref(assump_map, e["when_assumption"])
            if e.get("exceptions"):
                out["exceptions"] = [_ren_exc(x) for x in e["exceptions"] if isinstance(x, Mapping)]
            return out

        exceptions.extend(_ren_exc(e) for e in (pdict.get("exceptions") or ())
                          if isinstance(e, Mapping))
        _merge_shard_governance(pdict, shard_id, prefix, basket_map, cond_map,
                                win_map, assump_map, governance, gov_ids, diags)
        if not merged_predicate and isinstance(pdict.get("predicate"), Mapping):
            merged_predicate = _rewrite_fields(copy.deepcopy(dict(pdict["predicate"])), field_map)
        for it in getattr(result, "items", []) or ():
            row = copy.deepcopy(dict(it)) if isinstance(it, Mapping) else {"value": it}
            iid = str(row.get("item_id") or row.get("id") or "")
            if iid and any(str(x.get("item_id") or x.get("id") or "") == iid
                           for x in items if isinstance(x, Mapping)):
                row["item_id"] = _ren_id(prefix, iid)
            items.append(row)
        for ds in getattr(result, "derived_specs", None) or ():
            derived.append(copy.deepcopy(ds))
        rename_map[shard_id] = {"prefix": prefix, "section_id": section,
                                "baskets": basket_map, "conditions": cond_map,
                                "windows": win_map, "assumptions": assump_map,
                                "leaves": leaf_map}
    if merged_predicate and not merged_predicate.get("predicate_id"):
        merged_predicate["predicate_id"] = "merged"
    program: dict[str, Any] = {
        "program_id": program_id,
        "predicate": merged_predicate,
        "base_rule": "DENY",
        "exceptions": exceptions,
        "baskets": baskets,
        "conditions": conditions,
        "temporal_windows": windows,
    }
    if assumptions:
        program["assumptions"] = assumptions
    if derived_fields:
        program["derived_fields"] = derived_fields
    if governance:
        program["governance_rules"] = governance
    candidate = {"rule_program": program, "bindings": merged_bindings,
                 "items": items, "derived_specs": derived or None}
    return candidate, diags, rename_map


def basket_summaries(program: Any, facts: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Compact per-basket summaries for the Stage-2 link prompt (H3)."""
    pdict = program.to_dict() if hasattr(program, "to_dict") else program
    if isinstance(pdict, Mapping) and isinstance(pdict.get("rule_program"), Mapping):
        pdict = pdict["rule_program"]
    rows = (pdict or {}).get("baskets") or () if isinstance(pdict, Mapping) else ()
    env = _norm_env(facts or {})
    out: list[dict[str, Any]] = []
    for b in rows:
        if not isinstance(b, Mapping):
            continue
        cap_expr = b.get("aggregate_cap") or b.get("per_item_cap")
        cap_val, cap_cur = _cap_num(cap_expr if isinstance(cap_expr, dict) else None, env)
        out.append({
            "basket_id": str(b.get("basket_id") or ""),
            "label": str(b.get("label") or "")[:160],
            "cap_value": cap_val, "cap_currency": cap_cur,
            "cap_expr": json.dumps(cap_expr, default=str)[:220] if cap_expr is not None else None,
            "sublimit_of": b.get("sublimit_of"),
            "from_scope": b.get("from_scope"), "to_scope": b.get("to_scope"),
            "tier": b.get("tier"), "reclassifiable": bool(b.get("reclassifiable")),
            "action_kind": b.get("action_kind"),
            "pro_forma": ("present" if b.get("pro_forma") is not None else None),
            "when_assumption": b.get("when_assumption"),
        })
    return out


def _best_basket(rows: Sequence[Mapping[str, Any]], verbatim: str) -> Mapping[str, Any] | None:
    if not rows:
        return None
    clauses = {m.group(1) or m.group(4) for m in _CLAUSE_REF_RE.finditer(verbatim or "")}
    clauses.discard(None)

    def _score(r: Mapping[str, Any]) -> int:
        label = str(r.get("label") or "")
        s = sum(3 for c in clauses if f"({c})" in label)
        words = {w for w in re.findall(r"[a-z]{5,}", label.lower())}
        vwords = {w for w in re.findall(r"[a-z]{5,}", (verbatim or "").lower())}
        return s + len(words & vwords)

    return max(rows, key=_score)


def deterministic_link_proposals(candidate: Mapping[str, Any], edges: Sequence[Mapping[str, Any]],
                                 basket_origin: Mapping[str, str],
                                 summaries: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Cue-based Stage-2 link proposals from cross-section edges (H3).

    Sublimit cues wire ``sublimit_of`` to the smallest sufficient target
    basket; reclassification cues set ``reclassifiable``; transfer cues set
    ``from_scope``/``to_scope`` section scopes. Proposals are validated by
    :func:`apply_link_proposals` before anything is applied.
    """
    pdict = candidate.get("rule_program") if isinstance(candidate, Mapping) else None
    baskets = [b for b in (pdict or {}).get("baskets") or () if isinstance(b, Mapping)]
    facts_summaries = list(summaries or basket_summaries(pdict or {}))
    by_id = {str(r.get("basket_id") or ""): r for r in facts_summaries}
    proposals: list[dict[str, Any]] = []
    for e in edges or ():
        src_shard = str(e.get("source_shard_id") or "")
        tgt_shard = str(e.get("target_shard_id") or "")
        verb = str(e.get("verbatim") or "")
        src_rows = [b for b in baskets if str(basket_origin.get(str(b.get("basket_id") or "")) or "") == src_shard]
        tgt_rows = [b for b in baskets if str(basket_origin.get(str(b.get("basket_id") or "")) or "") == tgt_shard]
        if not src_rows or not tgt_rows:
            continue
        src_b = _best_basket(src_rows, verb)
        if src_b is None:
            continue
        prop: dict[str, Any] = {"basket_id": str(src_b.get("basket_id") or ""),
                                "source": "deterministic",
                                "evidence": verb[:240],
                                "target_section": str(e.get("target_section") or "")}
        changed = False
        if _SUBLIMIT_CUE_RE.search(verb) or re.search(
                r"(?i)subject\s+to\s+(?:section|clause)|permitted\s+(?:by|under)\s+(?:section|clause)", verb):
            src_cap = by_id.get(prop["basket_id"], {}).get("cap_value")
            cands = [r for r in tgt_rows
                     if isinstance(r.get("cap_value"), (int, float))
                     and (not isinstance(src_cap, (int, float)) or float(r["cap_value"]) >= float(src_cap) - 1e-6)]
            pool = cands or list(tgt_rows)
            tgt_b = (min(pool, key=lambda r: float(r["cap_value"]))  # type: ignore[arg-type]
                     if pool and isinstance(pool[0].get("cap_value"), (int, float)) else pool[0])
            prop["sublimit_of"] = str(tgt_b.get("basket_id") or "")
            changed = True
        if _RECLASS_CUE_RE.search(verb):
            prop["reclassifiable"] = True
            changed = True
        if _TRANSFER_CUE_RE.search(verb):
            prop["from_scope"] = re.sub(r"[^A-Za-z0-9]+", "_",
                                        str(e.get("source_section") or "src")).strip("_")
            prop["to_scope"] = re.sub(r"[^A-Za-z0-9]+", "_",
                                      str(e.get("target_section") or "dst")).strip("_")
            changed = True
        if changed:
            proposals.append(prop)
    return proposals


def apply_link_proposals(candidate: Mapping[str, Any], proposals: Sequence[Mapping[str, Any]],
                         *, facts: Mapping[str, Any] | None = None,
                         entries: Sequence[Any] = (),
                         locate_fn: Callable[..., tuple[str, Any, int | None]] | None = None
                         ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate and apply Stage-2 link proposals; reject anything ungrounded.

    A proposal is rejected (never partially applied) when its basket or
    sublimit target is unknown, the child cap exceeds the parent cap, the
    sublimit graph would cycle, a scope/tier value is malformed, or an
    attached assumption fails exact grounding. Returns
    ``(candidate_copy, applied, diagnostics)``.
    """
    out = copy.deepcopy(dict(candidate or {}))
    program = out.get("rule_program") or {}
    baskets: list[dict[str, Any]] = program.get("baskets") or []
    by_id = {str(b.get("basket_id") or ""): b for b in baskets if isinstance(b, Mapping)}
    env = _norm_env(facts or {})
    applied: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []

    def _reject(prop: Mapping[str, Any], msg: str, **hint: Any) -> None:
        diags.append(_diag("LINK_REJECTED", f"links.{prop.get('basket_id') or '?'}", "link",
                           f"link proposal rejected: {msg}", hint=hint))

    def _cap_of(b: Mapping[str, Any]) -> tuple[float | None, str | None]:
        expr = b.get("aggregate_cap") or b.get("per_item_cap")
        return _cap_num(expr if isinstance(expr, dict) else None, env)

    def _would_cycle(bid: str, parent: str) -> bool:
        seen: set[str] = set()
        cur: str | None = parent
        while cur:
            if cur == bid or cur in seen:
                return True
            seen.add(cur)
            row = by_id.get(cur) or {}
            cur = str(row["sublimit_of"]) if row.get("sublimit_of") else None
        return False

    for prop in proposals or ():
        if not isinstance(prop, Mapping):
            continue
        bid = str(prop.get("basket_id") or "")
        target_row = by_id.get(bid)
        if target_row is None:
            _reject(prop, f"unknown basket {bid!r}", basket_id=bid, reason="unknown_basket")
            continue
        updates: dict[str, Any] = {}
        reject_reason: str | None = None
        reject_hint: dict[str, Any] = {"basket_id": bid}
        parent = prop.get("sublimit_of")
        if parent:
            parent = str(parent)
            prow = by_id.get(parent)
            if prow is None:
                reject_reason, reject_hint = f"unknown sublimit parent {parent!r}", {**reject_hint, "reason": "unknown_parent", "sublimit_of": parent}
            elif parent == bid or _would_cycle(bid, parent):
                reject_reason, reject_hint = "sublimit_of would create a cycle", {**reject_hint, "reason": "sublimit_cycle", "sublimit_of": parent}
            else:
                c_val, c_cur = _cap_of(target_row)
                p_val, p_cur = _cap_of(prow)
                if c_val is not None and p_val is not None and (c_cur == p_cur or not c_cur or not p_cur) \
                        and c_val > p_val + 1e-6:
                    reject_reason = (f"child cap {c_val} exceeds parent {parent!r} cap {p_val}")
                    reject_hint = {**reject_hint, "reason": "sublimit_exceeds_parent",
                                   "sublimit_of": parent, "child_cap": c_val, "parent_cap": p_val}
                else:
                    updates["sublimit_of"] = parent
        if reject_reason:
            _reject(prop, reject_reason, **reject_hint)
            continue
        for field in ("from_scope", "to_scope", "requires_scope_capacity"):
            if prop.get(field):
                val = str(prop[field])
                if not _SCOPE_OK_RE.match(val):
                    reject_reason = f"{field} {val!r} is not a valid scope id"
                    reject_hint = {**reject_hint, "reason": f"bad_{field}", "value": val}
                    break
                updates[field] = val
        if reject_reason:
            _reject(prop, reject_reason, **reject_hint)
            continue
        if prop.get("tier") is not None:
            t = prop["tier"]
            if isinstance(t, bool) or not ((isinstance(t, int) and t >= 0)
                                           or (isinstance(t, str) and _SCOPE_OK_RE.match(t.strip()))):
                _reject(prop, f"tier {t!r} is invalid", **{**reject_hint, "reason": "bad_tier"})
                continue
            updates["tier"] = t
        if isinstance(prop.get("reclassifiable"), bool):
            updates["reclassifiable"] = prop["reclassifiable"]
        if isinstance(prop.get("action_kind"), str) and prop["action_kind"] in ("incur", "transfer", "reclassify", "designate"):
            updates["action_kind"] = prop["action_kind"]
        # Grounded assumption attach (validated before any mutation).
        extra_applied: dict[str, Any] = {}
        assump = prop.get("assumption")
        if isinstance(assump, Mapping):
            aid = str(assump.get("assumption_id") or "")
            verb = str(assump.get("verbatim") or "").strip()
            existing = {str(a.get("assumption_id") or "") for a in program.get("assumptions") or ()}
            if not _ID_OK_RE.match(aid) or aid in existing:
                _reject(prop, f"assumption id {aid!r} invalid or duplicate",
                        **{**reject_hint, "reason": "bad_assumption_id"})
                continue
            if len(verb) < 6 or locate_fn is None:
                _reject(prop, "assumption carries no grounded verbatim",
                        **{**reject_hint, "reason": "ungrounded_assumption"})
                continue
            status, _doc, _page = locate_fn(verb, assump.get("doc_id") or None, entries)
            if status != "clean":
                _reject(prop, f"assumption verbatim failed grounding ({status})",
                        **{**reject_hint, "reason": "ungrounded_assumption", "status": status})
                continue
            program.setdefault("assumptions", []).append({
                "assumption_id": aid,
                "default": bool(assump.get("default", False)),
                "branches": [False, True],
                "section_id": str(assump.get("section_id") or ""),
                "verbatim": verb,
                "doc_id": str(assump.get("doc_id") or ""),
                "label": str(assump.get("label") or "")[:200],
            })
            extra_applied["assumption_id"] = aid
        if prop.get("when_assumption"):
            wa = str(prop["when_assumption"])
            known = {str(a.get("assumption_id") or "") for a in program.get("assumptions") or ()}
            bare = wa[1:] if wa.startswith("!") else wa
            if bare not in known:
                _reject(prop, f"when_assumption {wa!r} references unknown assumption",
                        **{**reject_hint, "reason": "unknown_when_assumption"})
                continue
            updates["when_assumption"] = wa
        target_row.update(updates)
        applied.append({"basket_id": bid, "updates": {**updates, **extra_applied},
                        "source": str(prop.get("source") or "proposer"),
                        "target_section": prop.get("target_section")})
    return out, applied, diags


def run_global_verification(compiled: Any, facts: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Final global solver verification for a merged program (H3 Stage-2).

    Supplements the verify-round CEGIS checks with an unconditional
    ``solve_optimal_path`` witness gate (when baskets exist) and a full
    ``solve_interpretation_spread`` over declared assumptions. Solver
    raises (incl. H2 fail-closed ``SOLVE_UNDERSPECIFIED``) become
    diagnostics, never crashes. Returns ``(diags, summary)``.
    """
    diags: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"path_witness_verified": None, "path_steps": None,
                               "spread": None}
    if compiled is None:
        return diags, summary
    probe = _probe_symbolic_facts(facts)
    has_sym_null = any(isinstance(v, Mapping) and v.get("value") is None and v.get("grounded")
                       for v in (facts or {}).values())
    if getattr(compiled, "baskets", ()):
        try:
            from ..solve.paths import solve_optimal_path as _sop

            try:
                pres = _sop(compiled, probe)
            except Exception:
                if not has_sym_null:
                    raise
                probe = _probe_symbolic_facts(facts, probe_value="$100,000,000")
                pres = _sop(compiled, probe)
            summary["path_witness_verified"] = bool(pres.get("witness_verified"))
            summary["path_steps"] = len(pres.get("steps") or [])
            summary["path_max_capacity"] = pres.get("max_capacity")
            summary["path_unbounded"] = bool(pres.get("unbounded"))
            if not pres.get("witness_verified"):
                diags.append(_diag(
                    "PATH_WITNESS_VIOLATION", "program", "cegis",
                    "global optimal-path witness failed evaluate_program verification",
                    hint={"steps": pres.get("steps") or []}))
        except Exception as exc:
            diags.append(_diag("PATH_WITNESS_VIOLATION", "program", "cegis",
                               f"global optimal-path solver failed closed: {exc}"))
    if getattr(compiled, "assumptions", ()):
        try:
            from ..solve.spread import solve_interpretation_spread as _sis

            sp = _sis(compiled, probe)
            summary["spread"] = {
                "ok": bool(sp.get("ok")), "default_value": sp.get("default_value"),
                "min_value": sp.get("min_value"), "max_value": sp.get("max_value"),
                "total_spread": sp.get("total_spread"),
                "unbounded_any": bool(sp.get("unbounded_any")),
                "corners_evaluated": sp.get("corners_evaluated"),
                "per_assumption_impact": [
                    {"assumption_id": r.get("assumption_id"),
                     "marginal_spread": r.get("marginal_spread"),
                     "unbounded_flip": r.get("unbounded_flip")}
                    for r in sp.get("per_assumption_impact") or ()],
            }
            if not sp.get("ok"):
                diags.append(_diag("GLOBAL_SPREAD_FAILED", "program", "cegis",
                                   "interpretation spread solver returned not-ok"))
        except Exception as exc:
            diags.append(_diag("GLOBAL_SPREAD_FAILED", "program", "cegis",
                               f"interpretation spread solver failed closed: {exc}"))
    return diags, summary


_PLAIN_NUM_RE = re.compile(
    r"^\$?\s*[\d][\d,]*(?:\.\d+)?\s*(?:%|mm|bn|million|billion|thousand|m|b)?$", re.I)


def _check_numeric_caps(compiled: Any, facts: Mapping[str, Any],
                        named: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Bare-field caps bound to phrase text (``15% of X``) fail solver eval.

    The leaf check's claim parser extracts the first number from a phrase,
    so a phrase-valued cap can pass grounding yet raise in
    ``solve_optimal_path``; flag it here so the repair round rebinds a
    plain numeric amount. Only bare ``{field: ...}`` caps whose proposer
    binding is a non-plain string are flagged (table-resolved numbers and
    expression caps are untouched).
    """
    diags: list[dict[str, Any]] = []
    env = _norm_env(facts)
    for b in getattr(compiled, "baskets", ()) or ():
        for expr in (getattr(b, "aggregate_cap", None), getattr(b, "per_item_cap", None)):
            if not (isinstance(expr, dict) and set(expr) == {"field"}):
                continue
            name = str(expr.get("field") or "")
            rec = facts.get(name) if isinstance(facts, Mapping) else None
            if not isinstance(rec, Mapping):
                rec = named.get(name) if isinstance(named, Mapping) else None
            raw = rec.get("value") if isinstance(rec, Mapping) else None
            if not isinstance(raw, str) or _PLAIN_NUM_RE.match(raw.strip()):
                continue
            val, _cur = _cap_num(expr, env)
            if val is None:
                diags.append(_diag(
                    "NON_NUMERIC_CAP", f"baskets.{b.basket_id}", "cegis",
                    f"basket {b.basket_id!r} cap field {name!r} is bound to non-numeric "
                    f"text {raw[:80]!r}; bind the plain numeric amount instead",
                    hint={"basket_id": b.basket_id, "field": name, "value": raw[:120]}))
    return diags


def _expr_field_leaves(node: Any, out: set[str]) -> None:
    if isinstance(node, Mapping):
        f = node.get("field")
        if isinstance(f, str) and f:
            out.add(f)
        for v in node.values():
            _expr_field_leaves(v, out)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _expr_field_leaves(v, out)


def _bound_names(facts: Mapping[str, Any], named: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for src in (facts or {}, named or {}):
        if isinstance(src, Mapping):
            names.update(str(k) for k in src.keys())
    return names


def _check_derived_grounding(compiled: Any, facts: Mapping[str, Any],
                             named: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every leaf a derived_field composes over must be a bound fact
    (explicit binding / catalog value), never an invented name."""
    diags: list[dict[str, Any]] = []
    derived_names = {str(d.name) for d in (getattr(compiled, "derived_fields", ()) or ())}
    bound = _bound_names(facts, named)
    for spec in getattr(compiled, "derived_fields", ()) or ():
        leaves: set[str] = set()
        _expr_field_leaves(spec.expr, leaves)
        for leaf in sorted(leaves - derived_names):
            if leaf not in bound:
                diags.append(_diag(
                    "UNGROUNDED_DERIVED_LEAF", f"derived_fields.{spec.name}", "cegis",
                    f"derived field {spec.name!r} composes over unbound leaf {leaf!r}; "
                    f"bind it from the passages or a statement primitive first",
                    hint={"derived_field": spec.name, "leaf": leaf}))
    return diags


def _check_governance_cegis(compiled: Any, entries: Sequence[Any],
                            locate_fn: Callable[..., tuple[str, Any, int | None]]
                            ) -> list[dict[str, Any]]:
    """Governance verbatims must locate clean; [Reserved] clauses are
    reported for repair (downstream consent refuses them fail-closed)."""
    diags: list[dict[str, Any]] = []
    for rule in getattr(compiled, "governance_rules", ()) or ():
        verb = str(getattr(rule, "verbatim", "") or "").strip()
        rid = str(getattr(rule, "rule_id", "") or "")
        if "[reserved]" in verb.lower():
            diags.append(_diag(
                "RESERVED_CLAUSE", f"governance_rules.{rid}", "cegis",
                f"governance rule {rid!r} cites a [Reserved] clause; no threshold "
                f"may be derived from it",
                hint={"rule_id": rid}))
            continue
        if len(verb) < 6:
            diags.append(_diag(
                "UNGROUNDED_GOVERNANCE_VERBATIM", f"governance_rules.{rid}", "cegis",
                f"governance rule {rid!r} must cite a grounded verbatim span",
                hint={"rule_id": rid}))
            continue
        try:
            status, _doc_id, _page = locate_fn(verb, None, entries)
        except Exception:
            status = "missing"
        if status != "clean":
            diags.append(_diag(
                "UNGROUNDED_GOVERNANCE_VERBATIM", f"governance_rules.{rid}", "cegis",
                f"governance rule {rid!r} verbatim failed grounding ({status})",
                hint={"rule_id": rid, "status": status}))
    return diags


def _check_cross_triggers_cegis(compiled: Any, facts: Mapping[str, Any],
                                named: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Trigger threshold leaves must be bound/derived or capital_structure_*;
    a fully-bound threshold_expr must evaluate without error."""
    diags: list[dict[str, Any]] = []
    triggers = getattr(compiled, "cross_triggers", ()) or ()
    if not triggers:
        return diags
    derived_names = {str(d.name) for d in (getattr(compiled, "derived_fields", ()) or ())}
    bound = _bound_names(facts, named)
    eff_facts = facts
    if derived_names:
        try:
            from ..program import materialize_derived_fields

            eff_facts = materialize_derived_fields(compiled, dict(facts or {}))
        except Exception:
            eff_facts = facts
    env = _norm_env(eff_facts)
    for trig in triggers:
        expr = getattr(trig, "threshold_expr", None)
        if expr is None:
            continue
        leaves: set[str] = set()
        _expr_field_leaves(expr, leaves)
        for leaf in sorted(leaves):
            if leaf in bound or leaf in derived_names or leaf.startswith("capital_structure_"):
                continue
            diags.append(_diag(
                "UNGROUNDED_TRIGGER_LEAF", f"cross_triggers.{trig.trigger_id}", "cegis",
                f"cross trigger {trig.trigger_id!r} threshold references unbound "
                f"leaf {leaf!r}",
                hint={"trigger_id": trig.trigger_id, "leaf": leaf}))
        if leaves and leaves <= (bound | derived_names):
            try:
                evaluate_compiled(expr, env)
            except Exception as exc:
                diags.append(_diag(
                    "TRIGGER_EVAL_FAILED", f"cross_triggers.{trig.trigger_id}", "cegis",
                    f"cross trigger {trig.trigger_id!r} threshold_expr failed to "
                    f"evaluate over bound facts: {exc}",
                    hint={"trigger_id": trig.trigger_id}))
    return diags


_STACKING_CUES = {
    "simultaneous": re.compile(
        r"(?i)(without\s+giving\s+effect\s+to|disregard\w*|independent\s+of|regardless\s+of)"
        r"[^.;\n]{0,80}\b(fixed|basket|cap)\b|\b(fixed|hard[- ]capped)[^.;\n]{0,80}"
        r"(without\s+giving\s+effect|disregard\w*|independent\s+of)"),
    "ratio_first": re.compile(
        r"(?i)(ratio|incurrence)[^.;\n]{0,80}\b(first|before|prior\s+to)\b"),
    "fixed_first": re.compile(
        r"(?i)\b(fixed|hard[- ]capped)[^.;\n]{0,80}\b(first|before|prior\s+to)\b"),
}
_STACKING_CUE_RE = _STACKING_CUES["simultaneous"]


def _syn_stacking_grounded(hint: Any, texts: Sequence[str]) -> str | None:
    """Normalize a proposer stacking hint iff its wording is grounded verbatim."""
    if not hint:
        return None
    mode = str(hint).strip().lower().replace("-", "_").replace(" ", "_")
    cue = _STACKING_CUES.get(mode)
    if cue is None:
        return None
    joined = "\n".join(str(t or "") for t in texts)
    return mode if cue.search(joined) else None


def _syn_stamp_stacking_hint(candidate: Mapping[str, Any], raw_program: Any,
                             named: Mapping[str, Any], entries: Any,
                             spans_fn: Callable[[Any], Sequence[Any]]) -> Any:
    """Stamp a grounded top-level stacking hint into instrument_meta."""
    hint_raw = candidate.get("stacking_order") if isinstance(candidate, Mapping) else None
    if not hint_raw or not isinstance(raw_program, dict):
        return raw_program
    texts: list[str] = []
    for binding in (named or {}).values():
        if isinstance(binding, Mapping):
            texts.extend(str(s) for s in spans_fn(binding.get("verbatim")))
    total = 0
    for _did, doc, _role in entries or ():
        for pg in getattr(doc, "pages", ()) or ():
            text = str(getattr(pg, "text", "") or "")
            texts.append(text)
            total += len(text)
            if total >= 200_000:
                break
        if total >= 200_000:
            break
    hint = _syn_stacking_grounded(hint_raw, texts)
    if not hint:
        return raw_program
    import copy as _copy

    stamped = _copy.deepcopy(raw_program)
    meta = dict(stamped.get("instrument_meta") or {})
    meta.setdefault("stacking_order", hint)
    stamped["instrument_meta"] = meta
    return stamped


def _check_stacking_hint(compiled: Any, entries: Sequence[Any]) -> list[dict[str, Any]]:
    meta = getattr(compiled, "instrument_meta", None) or {}
    hint = meta.get("stacking_order") if isinstance(meta, Mapping) else None
    if hint != "simultaneous":
        return []
    total = 0
    for entry in entries or ():
        doc = entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 else None
        for pg in getattr(doc, "pages", ()) or ():
            text = str(getattr(pg, "text", "") or "")
            total += len(text)
            if _STACKING_CUE_RE.search(text):
                return []
            if total >= 200_000:
                break
        if total >= 200_000:
            break
    return [_diag(
        "UNGROUNDED_STACKING_HINT", "instrument_meta.stacking_order", "cegis",
        "stacking_order 'simultaneous' requires explicit disregard-fixed-basket "
        "wording in the passages",
        hint={"stacking_order": hint})]


def run_cegis_checks(compiled: Any, facts: Mapping[str, Any], named: Mapping[str, Any],
                     clause_spans: Mapping[tuple[str, str], Sequence[str]],
                     entries: Sequence[Any],
                     locate_fn: Callable[..., tuple[str, Any, int | None]]) -> list[dict[str, Any]]:
    """Run all L5 CEGIS solver counterexample checks on one compiled round."""
    if compiled is None:
        return []
    out: list[dict[str, Any]] = []
    out.extend(_check_assumptions(compiled, entries, locate_fn))
    out.extend(_check_numeric_caps(compiled, facts, named))
    out.extend(_check_derived_grounding(compiled, facts, named))
    out.extend(_check_governance_cegis(compiled, entries, locate_fn))
    out.extend(_check_cross_triggers_cegis(compiled, facts, named))
    out.extend(_check_stacking_hint(compiled, entries))
    out.extend(_check_sublimits(compiled, facts, named))
    out.extend(_check_unbounded_leakage(compiled, facts, clause_spans))
    out.extend(_check_pro_forma_and_paths(compiled, facts))
    return out
