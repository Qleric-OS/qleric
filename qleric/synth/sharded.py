"""Section-sharded cold-start compilation (H3 Stage 1+2 orchestration).

Moved verbatim from compile.py to keep that module under the 2200-LOC
ceiling; ``compile_sharded_from_docs`` remains importable from
``qleric.synth.compile`` via its module ``__getattr__``.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from .compile import (SHARDED_MAX_COST_USD, SHARDED_MAX_ROUNDS_PER_SHARD,
                      SynthesizedProgram, _SynRegistry, _coerce_and_compile,
                      _syn_call_proposer, _syn_diag, _syn_entries, _syn_locate_span,
                      _syn_verify_round)

__all__ = ["compile_sharded_from_docs"]

_LINK_SYSTEM = (
    "You wire cross-section links between already-compiled covenant baskets. Return JSON only: "
    '{"links": [{"basket_id": "...", "sublimit_of": "...", "from_scope": "...", "to_scope": "...", "tier": 1, '
    '"reclassifiable": true, "assumption": {"assumption_id": "...", "verbatim": "<exact evidence>", '
    '"section_id": "...", "label": "..."}}]}. Use ONLY listed basket_ids. Set sublimit_of only when '
    "evidence says included within / carved out of / subject to the target basket; scopes only for "
    "named transfer/reclassification paths; assumptions only for genuinely ambiguous evidence, "
    "verbatim copied exactly. Omit ungroundable links.")
_LINK_HINT = '{"links": [{"basket_id": "B1", "sublimit_of": "B2", "reclassifiable": true}]}'


def _link_prompt_user(summaries: list[dict[str, Any]], edges: list[dict[str, Any]],
                      shard_rows: list[dict[str, Any]]) -> str:
    _keys = ("basket_id", "label", "cap_value", "cap_currency", "sublimit_of",
             "from_scope", "to_scope", "tier", "reclassifiable")
    slim_summaries = [{k: r.get(k) for k in _keys} for r in summaries[:40]]
    slim_edges = [{"source_section": e.get("source_section"), "target_section": e.get("target_section"),
                   "ref": e.get("ref"), "verbatim": str(e.get("verbatim") or "")[:260]} for e in edges[:30]]
    import json as _json
    return ("Shard baskets ready for cross-section linking.\n"
            f"SHARDS: {_json.dumps(shard_rows, default=str)[:1500]}\n" f"BASKET SUMMARIES: {_json.dumps(slim_summaries, default=str)[:6000]}\n"
            f"CROSS-SECTION EVIDENCE EDGES: {_json.dumps(slim_edges, default=str)[:6000]}\n"
            "Return {\"links\": [...]} wiring sublimit_of / from_scope / to_scope / tier / reclassifiable (and only grounded assumptions) justified by the edges above.")

def _parse_links(raw: Any) -> tuple[list[dict[str, Any]], float]:
    cost = 0.0
    obj = raw
    if isinstance(obj, str):
        text = obj.strip().strip("`").strip()
        text = re.sub(r"(?i)^json\b", "", text).strip() if text.lower().startswith("json") else text
        import json as _json

        try:
            obj = _json.loads(text)
        except Exception:
            return [], 0.0
    if not isinstance(obj, dict):
        return [], 0.0
    if isinstance(obj.get("candidate"), dict):
        obj = obj["candidate"]
    _ec = obj.get("cost_usd")
    cost = float(_ec) if isinstance(_ec, (int, float)) and not isinstance(_ec, bool) else 0.0
    links = obj.get("links")
    links = links.get("links") if isinstance(links, dict) else links
    if not isinstance(links, list):
        return [], cost
    return [dict(x) for x in links if isinstance(x, dict)], cost

def _tok_snap(costs_mod: Any) -> tuple[int, int, int, int, int]:
    """(prompt, completion, cached, calls, reasoning) ledger totals snapshot."""
    if costs_mod is None:
        return (0, 0, 0, 0, 0)
    try:
        t = costs_mod.total()
        return (int(t.get("prompt_tokens") or 0), int(t.get("completion_tokens") or 0),
                int(t.get("cached_tokens") or 0), int(t.get("calls") or 0),
                int(t.get("reasoning_tokens") or 0))
    except Exception:
        return (0, 0, 0, 0, 0)


def _verify_one_candidate(
    cand: dict[str, Any],
    ctx: dict[str, Any],
    entries: Any,
    as_of: str | None,
    filed_as_of: Any,
) -> tuple[bool, list[dict[str, Any]], Any, dict[str, Any], list[Any], Any, Any, Any, dict[str, Any]]:
    from .cegis import run_global_verification

    registry = _SynRegistry([])
    m_diags, compiled, facts, items, trace, tables_rec, derived_norm = _syn_verify_round(
        cand, ctx, entries, registry, as_of, filed_as_of)
    g_diags, g_summary = run_global_verification(compiled, facts) if compiled is not None else ([], {})
    seen_g = {(str(d.get("code")), str(d.get("path"))) for d in m_diags}
    merged = list(m_diags) + [d for d in g_diags if (str(d.get("code")), str(d.get("path"))) not in seen_g]
    merged = [{**d, "reason": d.get("reason") or d.get("message") or ""} for d in merged]
    return (compiled is not None and not merged), merged, compiled, facts, items, trace, tables_rec, derived_norm, g_summary


def _implicated_shards(diags: list[dict[str, Any]], basket_origin: dict[str, str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for d in diags:
        hay = f"{d.get('path', '')} {d.get('reason', '')} {d.get('hint', '')}"
        for bid, sid in basket_origin.items():
            if bid and bid in hay and sid not in seen:
                seen.add(sid)
                found.append(sid)
    return found


def _quarantine_merge(
    shard_results: list[dict[str, Any]],
    base_candidate: dict[str, Any],
    applied_links: list[dict[str, Any]],
    basket_origin: dict[str, str],
    init_diags: list[dict[str, Any]],
    ctx: dict[str, Any],
    entries: Any,
    as_of: str | None,
    filed_as_of: Any,
) -> tuple[bool, dict[str, Any], tuple[Any, ...]]:
    """Fail-closed quarantine: isolate bad links or 1-2 bad shards when >=2 compiled."""
    from .cegis import merge_shard_results

    qmeta: dict[str, Any] = {"quarantine_applied": False, "links_quarantined": False, "quarantined_shards": []}
    if applied_links:
        res0 = _verify_one_candidate(base_candidate, ctx, entries, as_of, filed_as_of)
        if res0[0]:
            qmeta["quarantine_applied"] = True
            qmeta["links_quarantined"] = True
            return True, qmeta, res0
    ok_rows = [r for r in shard_results if getattr(r.get("result"), "ok", False)]
    if len(ok_rows) < 2:
        return False, qmeta, ()
    reasons = [str(d.get("code") or d.get("reason") or "") for d in init_diags[:6]]

    def _try_drop(drop_ids: set[str]) -> tuple[bool, tuple[Any, ...]]:
        kept = [r for r in ok_rows if str(r.get("shard_id")) not in drop_ids]
        if not kept:
            return False, ()
        cand, _md, _rm = merge_shard_results(kept)
        v = _verify_one_candidate(cand, ctx, entries, as_of, filed_as_of)
        return v[0], v

    # 1. Try dropping directly implicated shards first
    imp = _implicated_shards(init_diags, basket_origin)
    if imp and len(imp) < len(ok_rows):
        qok, v = _try_drop(set(imp))
        if qok:
            qmeta["quarantine_applied"] = True
            qmeta["quarantined_shards"] = [
                {"shard_id": str(r["shard_id"]), "section_id": str(r.get("section_id") or ""), "reasons": reasons}
                for r in ok_rows if str(r["shard_id"]) in imp
            ]
            return True, qmeta, v

    # 2. Deterministic leave-one-out (up to 2 shards dropped when <= 8 compiled shards)
    if len(ok_rows) <= 8:
        best_single: tuple[int, str] | None = None
        for r in ok_rows:
            sid = str(r["shard_id"])
            qok, v = _try_drop({sid})
            if qok:
                qmeta["quarantine_applied"] = True
                qmeta["quarantined_shards"] = [
                    {"shard_id": sid, "section_id": str(r.get("section_id") or ""), "reasons": reasons}
                ]
                return True, qmeta, v
            n_d = len(v[1]) if v else 999
            if best_single is None or n_d < best_single[0]:
                best_single = (n_d, sid)
        if best_single is not None and len(ok_rows) >= 3:
            first_sid = best_single[1]
            for r in ok_rows:
                sid2 = str(r["shard_id"])
                if sid2 == first_sid:
                    continue
                qok, v = _try_drop({first_sid, sid2})
                if qok:
                    qmeta["quarantine_applied"] = True
                    qmeta["quarantined_shards"] = [
                        {"shard_id": str(x["shard_id"]), "section_id": str(x.get("section_id") or ""), "reasons": reasons}
                        for x in ok_rows if str(x["shard_id"]) in {first_sid, sid2}
                    ]
                    return True, qmeta, v
    return False, qmeta, ()


def compile_sharded_from_docs(
    docs: Any,
    query: str = "",
    *,
    shards: Any = None,
    proposer_fn: Any = None,
    link_proposer_fn: Any = None,
    max_rounds_per_shard: int = SHARDED_MAX_ROUNDS_PER_SHARD,
    max_cost_usd: float | None = SHARDED_MAX_COST_USD,
    model: str | None = None,
    escalate_model: str | None = None,
    as_of: str | None = None,
    filed_as_of: Any = None,
    run_link: bool = True,
) -> SynthesizedProgram:
    """Two-stage Map-Reduce cold-start compilation for full agreements (H3).

    Stage 1 (Map): covenant shards via ``DocumentGraph``, each compiled in <=
    ``max_rounds_per_shard`` (default 3) rounds on a bounded shard dossier (one
    retry per failed shard when budget remains: full rounds only on a real
    escalation to a different ``escalate_model``; a blind same-model resample
    is capped to 1 round and skipped entirely after a deterministic
    fingerprint-repeat/plateau/cost-cap abort). Stage 2 (Link): merge
    (renamed ids, deduped bindings), wire cross-section links from graph
    edges (deterministic cues + one bounded
    proposer call), validate, then global ``solve_optimal_path`` +
    ``solve_interpretation_spread``. Spend capped at ``max_cost_usd`` (default $0.05)
    overall; ``meta`` carries per-shard rounds/cost, edges, links, and the global
    summary. Falls back to one <=3-round compile when no shards exist.
    """
    from .cegis import (apply_link_proposals, basket_summaries,
                        deterministic_link_proposals, merge_shard_results,
                        run_global_verification)
    from .dossier import build_shard_dossier, discover_covenant_shards, shard_cross_edges

    question = str(query or "")
    meta: dict[str, Any] = {"sharded": True, "abort_reason": None,
                            "max_rounds_per_shard": int(max_rounds_per_shard or 0),
                            "cost_cap_usd": max_cost_usd}
    try:
        entries = _syn_entries(docs)
    except Exception as exc:
        diag = _syn_diag("SCHEMA_ERROR", "docs", "compile", str(exc)[:300])
        return SynthesizedProgram(program=None, facts={}, items=[], trace=None, rounds=0,
                                  diagnostics_history=[[diag]], cost_usd=0.0,
                                  status="COMPILE_FAILED",
                                  meta={**meta, "abort_reason": "invalid_docs", "shards": []})
    shard_list: list[dict[str, Any]] = [dict(s) for s in shards] if shards else discover_covenant_shards(docs)
    meta["shard_count"] = len(shard_list)
    if not shard_list:
        base = _coerce_and_compile(docs, question, as_of=as_of, filed_as_of=filed_as_of,
                                   proposer_fn=proposer_fn,
                                   max_rounds=min(int(max_rounds_per_shard or 3), 3),
                                   max_cost_usd=max_cost_usd, model=model)
        base.meta = {**base.meta, **meta, "sharded": False, "shards": [],
                     "fallback_single_compile": True}
        return base
    try:
        cost_cap = float(max_cost_usd) if max_cost_usd is not None else None
    except Exception:
        cost_cap = SHARDED_MAX_COST_USD
    rounds_cap = max(0, int(max_rounds_per_shard or 0))
    try:
        from .. import costs as _costs_mod
    except Exception:
        _costs_mod = None
    history: list[list[dict[str, Any]]] = []
    shard_results: list[dict[str, Any]] = []
    shard_metas: list[dict[str, Any]] = []
    cost_total = 0.0
    total_rounds = 0
    link_calls = 0
    for shard in shard_list:
        sid = str(shard.get("shard_id") or shard.get("section_id") or "?")
        row: dict[str, Any] = {"shard_id": sid, "section_id": str(shard.get("section_id") or ""),
                               "title": str(shard.get("title") or ""), "category": str(shard.get("category") or ""),
                               "status": "SKIPPED", "rounds": 0, "rounds_ok": False,
                               "cost_usd": 0.0, "program_id": None,
                               "prompt_tokens": 0, "completion_tokens": 0,
                               "cached_tokens": 0, "calls": 0, "reasoning_tokens": 0,
                               "repair_calls": 0, "repair_cached_tokens": 0}
        if cost_cap is not None and cost_total >= cost_cap:
            sdiag = [_syn_diag("COST_CAP_EXCEEDED", f"shards.{sid}", "compile",
                               f"cost_usd {cost_total} reached cap {cost_cap} before shard {sid!r}")]
            history.append(sdiag)
            row["status"] = "SKIPPED_COST_CAP"
            shard_metas.append(row)
            continue
        try:
            sdossier = build_shard_dossier(docs, shard)
        except Exception:
            sdossier = None
        remaining = (cost_cap - cost_total) if cost_cap is not None else None
        _tok0 = _tok_snap(_costs_mod)
        res = _coerce_and_compile(
            docs, str(shard.get("query") or question), dossier=sdossier, as_of=as_of,
            filed_as_of=filed_as_of, proposer_fn=proposer_fn, max_rounds=rounds_cap,
            max_cost_usd=remaining, model=model)
        first_cost = float(res.cost_usd or 0.0)
        cost_total = round(cost_total + first_cost, 6)
        total_rounds += int(res.rounds or 0)
        history.extend(res.diagnostics_history or [])
        row_cost, did_escalate = first_cost, False
        _first_meta = getattr(res, "meta", None)
        first_abort = str(_first_meta.get("abort_reason") or "") if isinstance(_first_meta, dict) else ""
        # Blind retry (no distinct escalation model): same model + dossier, so
        # cap attempt 2 to 1 round -- and skip it entirely when attempt 1 hit
        # a deterministic abort (fingerprint repeat / plateau / cost cap),
        # which an identical resample cannot escape. Full rounds are reserved
        # for a real escalation to a different model.
        _blind_retry = not escalate_model or escalate_model == model
        _deterministic_abort = first_abort in ("fingerprint_repeat", "plateau", "cost_cap")
        retry_skipped = bool(_blind_retry and _deterministic_abort and not res.ok)
        retry_rounds = rounds_cap
        if _blind_retry:
            retry_rounds = 0 if retry_skipped else min(rounds_cap, 1)
        if not res.ok and retry_rounds > 0 and (cost_cap is None or cost_total < cost_cap):
            retry = _coerce_and_compile(
                docs, str(shard.get("query") or question), dossier=sdossier, as_of=as_of,
                filed_as_of=filed_as_of, proposer_fn=proposer_fn, max_rounds=retry_rounds,
                max_cost_usd=(cost_cap - cost_total) if cost_cap is not None else None,
                model=model, escalate_model=escalate_model)
            did_escalate = True
            row_cost = round(first_cost + float(retry.cost_usd or 0.0), 6)
            cost_total = round(cost_total + float(retry.cost_usd or 0.0), 6)
            total_rounds += int(retry.rounds or 0)
            history.extend(retry.diagnostics_history or [])
            if retry.ok:
                res = retry
        _tok1 = _tok_snap(_costs_mod)
        row.update({"status": res.status, "rounds": int(res.rounds or 0), "escalated": did_escalate,
                    "first_abort_reason": first_abort or None, "retry_skipped": retry_skipped,
                    "retry_rounds_cap": retry_rounds if did_escalate else 0,
                    "rounds_ok": bool(res.ok and int(res.rounds or 0) <= rounds_cap), "cost_usd": row_cost,
                    "program_id": str(getattr(res.program, "program_id", "") or "") or None,
                    "prompt_tokens": _tok1[0] - _tok0[0],
                    "completion_tokens": _tok1[1] - _tok0[1],
                    "cached_tokens": _tok1[2] - _tok0[2],
                    "calls": _tok1[3] - _tok0[3],
                    "reasoning_tokens": _tok1[4] - _tok0[4],
                    })
        # Repair-call cache audit (C5b): ledger entries after this shard's
        # first call are its CEGIS repair rounds (+ any blind retry) — their
        # cached_tokens prove the static prefix hits on repairs, not just R1.
        try:
            _entries = _costs_mod.entries_since(_tok0[3]) if _costs_mod is not None else []
        except Exception:
            _entries = []
        _repairs = _entries[1:]
        row["repair_calls"] = len(_repairs)
        row["repair_cached_tokens"] = sum(int(e.get("cached_tokens") or 0) for e in _repairs)
        shard_metas.append(row)
        shard_results.append({"shard_id": sid, "section_id": str(shard.get("section_id") or ""),
                              "base_section_id": str(shard.get("base_section_id") or ""),
                              "result": res})
    ok_shards = sum(1 for r in shard_metas if r["rounds_ok"])
    meta["shards"], meta["shard_converged"] = shard_metas, ok_shards
    meta["shard_convergence"] = (ok_shards / len(shard_list)) if shard_list else 0.0
    meta["max_shard_rounds"] = max((int(r["rounds"]) for r in shard_metas), default=0)
    candidate, merge_diags, rename_map = merge_shard_results(shard_results)
    if merge_diags:
        history.append(merge_diags)
    basket_origin: dict[str, str] = {}
    for sid, mp in rename_map.items():
        for new_id in (mp.get("baskets") or {}).values():
            basket_origin[str(new_id)] = str(sid)
    meta["basket_origin"] = basket_origin
    meta["merged_basket_count"] = len((candidate.get("rule_program") or {}).get("baskets") or [])
    edges = shard_cross_edges(docs, shard_list)
    meta["edges"] = edges
    meta["edge_count"] = len(edges)
    link_diags: list[dict[str, Any]] = []
    applied_links: list[dict[str, Any]] = []
    base_candidate = copy.deepcopy(candidate)
    if run_link and meta["merged_basket_count"]:
        summaries = basket_summaries(candidate["rule_program"], candidate.get("bindings") or {})
        meta["basket_summaries"] = summaries
        proposals = deterministic_link_proposals(candidate, edges, basket_origin, summaries)
        link_fn = link_proposer_fn if link_proposer_fn is not None else proposer_fn
        has_key = False
        if link_fn is None:
            try:
                from ..lm import has_key as _has_key

                has_key = bool(_has_key())
            except Exception:
                has_key = False
        if edges and (link_fn is not None or has_key) \
                and (cost_cap is None or cost_total < cost_cap):
            shard_rows = [{"shard_id": s.get("shard_id"), "section_id": s.get("section_id"),
                           "title": s.get("title"), "category": s.get("category")}
                          for s in shard_list]
            user = _link_prompt_user(summaries, edges, shard_rows)
            prompt = {"system": _LINK_SYSTEM, "user": user, "schema_hint": _LINK_HINT,
                      "summaries": summaries, "edges": edges, "round": "link", "model": model}
            _ltok0 = _tok_snap(_costs_mod)
            raw_out, delta, call_error = _syn_call_proposer(
                link_fn, _LINK_SYSTEM, user, _LINK_HINT, prompt, model)
            _ltok1 = _tok_snap(_costs_mod)
            meta["link_prompt_tokens"] = _ltok1[0] - _ltok0[0]
            meta["link_completion_tokens"] = _ltok1[1] - _ltok0[1]
            meta["link_cached_tokens"] = _ltok1[2] - _ltok0[2]
            meta["link_ledger_calls"] = _ltok1[3] - _ltok0[3]
            meta["link_reasoning_tokens"] = _ltok1[4] - _ltok0[4]
            link_calls += 1
            total_rounds += 1
            llm_links, env_cost = _parse_links(raw_out) if call_error is None else ([], 0.0)
            cost_total = round(cost_total + float(delta or 0.0) + (float(env_cost) if not delta else 0.0), 6)
            if call_error is not None:
                link_diags.append(_syn_diag("LINK_PROPOSER_ERROR", "links", "link", call_error))
            else:
                proposals.extend({**lnk, "source": "link_proposer"} for lnk in llm_links)
        candidate, applied_links, link_diags2 = apply_link_proposals(
            candidate, proposals, facts=candidate.get("bindings") or {},
            entries=entries, locate_fn=_syn_locate_span)
        link_diags.extend(link_diags2)
    if link_diags:
        history.append(link_diags)
    meta["links_applied"], meta["links_rejected"] = applied_links, link_diags
    meta["link_calls"] = link_calls
    ctx = {"catalog": [], "overrides": [], "text": "", "snippets": {}, "query": question,
           "sections": [str(s.get("section_id") or "") for s in shard_list],
           "dossier_as_of": as_of, "missing": [], "raw": None}
    ok, merged_diags, compiled, facts, items, trace, tables_rec, derived_norm, g_summary = _verify_one_candidate(
        candidate, ctx, entries, as_of, filed_as_of)
    if not ok:
        q_ok, q_meta, q_res = _quarantine_merge(
            shard_results, base_candidate, applied_links, basket_origin,
            merged_diags, ctx, entries, as_of, filed_as_of)
        meta.update(q_meta)
        if q_ok:
            ok, merged_diags, compiled, facts, items, trace, tables_rec, derived_norm, g_summary = q_res
            if q_meta.get("links_quarantined"):
                meta["links_applied"] = []
    history.append(merged_diags)
    meta["global_verification"], meta["merged_diagnostics"], meta["cost_usd_total"] = g_summary, merged_diags, round(cost_total, 6)
    if not ok:
        meta["abort_reason"] = "merged_verification_failed" if compiled is not None else "merged_compile_failed"
    return SynthesizedProgram(
        program=compiled if ok else None, facts=facts, items=items,
        trace=trace if ok else None, rounds=total_rounds,
        diagnostics_history=history, cost_usd=cost_total,
        status="COMPILED" if ok else "COMPILE_FAILED", meta=meta,
        tables_reconciliation=tables_rec, derived_specs=derived_norm)
