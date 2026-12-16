"""Unified covenant-capacity diff orchestration (Leg 50.1)."""
from __future__ import annotations

import copy as _copy
import re
from typing import Any, Mapping

from .. import grounding
from ..ingest.types import Document
from ..temporal.validity import _jaccard, _norm_text, _section_map, _tok_set
from .clauses import _dc_strip_struck, _dc_struck_texts, locate_covenant_deltas
from .det import (
    _DC_DEFAULT_QUERY, _DC_DET_AMOUNT_RE, _DC_SIGN, DIFF_COVENANT_VERSION,
    _dc_added_renames, _dc_align_doc_ids, _dc_attribution, _dc_basket_amount,
    _dc_changed_ids, _dc_component_evidence, _dc_delta_sentences,
    _dc_deltas_represented, _dc_det_proposer, _dc_doc_map, _dc_drop_baskets,
    _dc_fact_num, _dc_fail, _dc_fallback_records, _dc_field_refs,
    _dc_has_table_cap, _dc_is_program_like, _dc_locator_records, _dc_mini_doc,
    _dc_pair_baskets, _dc_program_amounts, _dc_relocate_verbatim,
    _dc_rename_fields, _dc_rename_ids, _dc_resolve_text, _dc_scaffold_program,
    _dc_section_text, _dc_splice, _dc_unstuck_window,
    _dc_unwrap_program, _dc_verbatim_of, build_delta_mini_doc,
)

from .pipeline_splice import (
    _dc_synthesize_stage, _dc_pair_a_stage, _dc_pair_b1_stage,
    _dc_pair_b2a_stage, _dc_pair_b2b_stage, _dc_splice_stage,
    _dc_guard_join_stage, _dc_final_stage,
)

__all__ = ["diff_covenant_capacity"]


def _dc_det_primary_stage(ctx):
    after_program, as_of, before_program, deleted_component_ids, deltas = (ctx.get(k) for k in ('after_program', 'as_of', 'before_program', 'deleted_component_ids', 'deltas'))
    deterministic, dossier_before, extra, facts, facts_after = (ctx.get(k) for k in ('deterministic', 'dossier_before', 'extra', 'facts', 'facts_after'))
    facts_before, filed_as_of, flagged, include_temporal_cliffs, include_tipping = (ctx.get(k) for k in ('facts_before', 'filed_as_of', 'flagged', 'include_temporal_cliffs', 'include_tipping'))
    kw, locator, max_cost_usd, max_rounds, new_docs = (ctx.get(k) for k in ('kw', 'locator', 'max_cost_usd', 'max_rounds', 'new_docs'))
    old_docs, proposer_fn, query, res, target_field = (ctx.get(k) for k in ('old_docs', 'proposer_fn', 'query', 'res', 'target_field'))
    valid_as_of = ctx.get('valid_as_of')
    from ..solve import diff_program_capacity as _diff_program  # noqa: F401  (packed into ctx for later stages)

    # Proposer selection: explicit proposer_fn wins; else the offline
    # deterministic extractor when requested or when no provider key
    # is configured; else the compile loop's default LLM tier.
    _det = False
    if proposer_fn is None:
        if deterministic:
            _det = True
        else:
            try:
                from ..lm import has_key as _lm_has_key
                _det = not _lm_has_key()
            except Exception:
                _det = True
    # Deterministic-primary route (implicit proposer only): doc A is
    # often Amendment #N itself, so asking an LLM to compile it as a
    # standalone agreement misreads predecessor amounts as operative
    # caps and varies run to run. The delta-first deterministic
    # extractor (endpoint/dedup/redline synthesis) verifies reliably
    # at $0; accept it when VERIFIED and every locator money delta is
    # represented, else fall through to the LLM pipeline below.
    if proposer_fn is None and not deterministic \
            and before_program is None and after_program is None \
            and old_docs is not None and new_docs is not None \
            and not _dc_is_program_like(old_docs) \
            and not _dc_is_program_like(new_docs):
        _has_key = False
        try:
            from ..lm import has_key as _lm_has_key2
            _has_key = bool(_lm_has_key2())
        except Exception:
            _has_key = False
        if _has_key:
            _explicit_pre = deltas if deltas is not None else (
                flagged if flagged is not None else locator)
            _det_res = diff_covenant_capacity(
                old_docs, new_docs, before_program=None, after_program=None,
                deltas=deltas, flagged=flagged, locator=locator,
                deleted_component_ids=deleted_component_ids,
                facts=facts, facts_before=facts_before,
                facts_after=facts_after, target_field=target_field,
                query=query, proposer_fn=None, model=None,
                escalate_model=None, max_cost_usd=max_cost_usd,
                max_rounds=max_rounds, dossier_before=dossier_before,
                as_of=as_of, valid_as_of=valid_as_of,
                filed_as_of=filed_as_of, include_tipping=include_tipping,
                include_temporal_cliffs=include_temporal_cliffs,
                deterministic=True, **kw)
            if _det_res.get("status") == "VERIFIED" and \
                    _dc_deltas_represented(_det_res, _explicit_pre,
                                           old_docs, new_docs):
                _det_res["proposer_route"] = "deterministic-primary"
                _det_res["sign_convention"] = _DC_SIGN
                return _det_res
    eff_valid = valid_as_of or as_of
    shared_kw: dict[str, Any] = {
        "facts": facts, "facts_before": facts_before,
        "facts_after": facts_after, "target_field": target_field,
        "valid_as_of": eff_valid, "filed_as_of": filed_as_of,
        "include_tipping": include_tipping,
        "include_temporal_cliffs": include_temporal_cliffs,
    }
    for key in ("dates", "date_range", "temporal_rules", "max_paths",
                "items_before", "items_after", "docs",
                "tables_reconciliation", "item_expr", "derived_specs",
                "holes", "struck_spans"):
        if key in kw:
            shared_kw[key] = kw.pop(key)
    explicit_locator = deltas if deltas is not None else (
        flagged if flagged is not None else locator)

    def _enrich(res: dict[str, Any], **extra: Any) -> dict[str, Any]:
        for k, v in extra.items():
            res.setdefault(k, v)
        res["sign_convention"] = _DC_SIGN
        return res
    for _pn in ("_det", "_diff_program", "_enrich", "eff_valid", "explicit_locator", "k",         "shared_kw", "v", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_program_pair_stage(ctx):
    _diff_program, _enrich, after_program, before_program, deleted_component_ids = (ctx.get(k) for k in ('_diff_program', '_enrich', 'after_program', 'before_program', 'deleted_component_ids'))
    explicit_locator, kw, new_docs, old_docs, shared_kw = (ctx.get(k) for k in ('explicit_locator', 'kw', 'new_docs', 'old_docs', 'shared_kw'))
    prog_pair = (before_program is not None and after_program is not None) or \
        (_dc_is_program_like(old_docs) and _dc_is_program_like(new_docs)
         and before_program is None and after_program is None)
    if prog_pair:
        b_prog = before_program if before_program is not None else old_docs
        a_prog = after_program if after_program is not None else new_docs
        res = _diff_program(
            b_prog, a_prog, locator=explicit_locator,
            section_components=kw.pop("section_components", None),
            deleted_component_ids=deleted_component_ids,
            docs_before=old_docs if before_program is not None else None,
            docs_after=new_docs if after_program is not None else None,
            proposer_inputs=kw.pop("proposer_inputs", None),
            mutated_texts=kw.pop("mutated_texts", None),
            **{**shared_kw, **kw})
        recs = _dc_locator_records(explicit_locator)[0] \
            if explicit_locator is not None else []
        env_cost = 0.0
        env_rounds = 0
        for side in (b_prog, a_prog):
            c = getattr(side, "cost_usd", None)
            r = getattr(side, "rounds", None)
            if isinstance(c, (int, float)):
                env_cost += float(c)
            if isinstance(r, int):
                env_rounds += r
        return _enrich(
            res, source="programs",
            program_before=b_prog, program_after=a_prog,
            before_program=b_prog, after_program=a_prog,
            mutated_clauses=len(recs),
            mutated_clause_ids=[
                f"{r.get('doc_id') or ''}#{r.get('section_id') or ''}".strip("#")
                for r in recs if isinstance(r, Mapping)],
            llm_calls=env_rounds,
            proposer_calls_before=env_rounds,
            proposer_calls_after=0,
            pre_compilations=0, post_compilations=0,
            cost_usd=round(env_cost, 6) if env_cost else res.get("cost_usd", 0.0))

    if old_docs is None or new_docs is None:
        raise ValueError("diff_covenant_capacity requires old_docs and new_docs, "
                         "or before_program and after_program")
    if _dc_is_program_like(old_docs) or _dc_is_program_like(new_docs):
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": "program supplied on only one side; compile the pre program once and supply both sides or a doc pair"}],
            source="programs")
    for _pn in ("c", "r", "res", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_docs_entry_stage(ctx):
    _det, as_of, budget_left, docs_arg, dossier_before = (ctx.get(k) for k in ('_det', 'as_of', 'budget_left', 'docs_arg', 'dossier_before'))
    escalate_model, explicit_locator, force_det, max_cost_usd, max_rounds = (ctx.get(k) for k in ('escalate_model', 'explicit_locator', 'force_det', 'max_cost_usd', 'max_rounds'))
    model, new_docs, old_docs, proposer_fn, q = (ctx.get(k) for k in ('model', 'new_docs', 'old_docs', 'proposer_fn', 'q'))
    query, spent, valid_as_of = (ctx.get(k) for k in ('query', 'spent', 'valid_as_of'))
    old_map = _dc_doc_map(old_docs, "v1")
    new_map = _dc_doc_map(new_docs, "v2")
    records: list[dict[str, Any]] | None = None
    dropped = 0
    _raw: dict[str, Any] = {}
    locator_source = "explicit"
    if explicit_locator is not None:
        records, dropped, _raw = _dc_locator_records(explicit_locator)
    elif "locate_covenant_deltas" in globals():
        combined: dict[str, Document] = {}
        for did, doc in old_map.items():
            combined[did if did not in new_map else f"{did}__pre"] = doc
        for did, doc in new_map.items():
            combined[did] = doc
        try:
            loc_res = locate_covenant_deltas(combined)
            records, dropped, _raw = _dc_locator_records(loc_res)
            locator_source = "locate_covenant_deltas"
        except Exception:
            records = None
    if records is None:
        records, dropped = _dc_fallback_records(old_docs, new_docs)
        locator_source = "fallback_records"

    if dropped:
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": f"locator dropped {dropped} ungrounded section(s); delta not certified"}],
            source="docs", locator_source=locator_source,
            locator_dropped_ungrounded=dropped,
            mutated_clauses=len(records))

    bad: list[dict[str, Any]] = []
    for rec in records:
        kind = str(rec.get("kind") or "").lower()
        if kind not in ("modified", "added", "deleted") \
                or not (rec.get("section_id") or rec.get("new_section_id")
                        or rec.get("old_section_id") or rec.get("text")
                        or rec.get("new_text") or rec.get("old_text")):
            bad.append(rec)
    if bad:
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": f"{len(bad)} locator record(s) lack kind/section/text join keys; refusing to default any clause to unchanged"}],
            source="docs", locator_source=locator_source)

    clause_ids = []
    for rec in records:
        doc = rec.get("doc_id") or rec.get("new_doc_id") or rec.get("old_doc_id") or ""
        sec = rec.get("section_id") or rec.get("new_section_id") \
            or rec.get("old_section_id") or ""
        pid = rec.get("partition_id")
        clause_ids.append(str(pid) if pid else (f"{doc}#{sec}" if doc else str(sec)))

    q_pre = query or _DC_DEFAULT_QUERY
    eff_as_of = as_of or valid_as_of

    def _compile(docs_arg: Any, q: str, budget_left: float | None,
                 force_det: bool = False) -> Any:
        from ..synth import _coerce_and_compile
        # Offline deterministic path at $0 when selected (see _det);
        # candidates still face full synth grounding/trace verification.
        # force_det retries a failed/table-capped LLM compile with the
        # deterministic proposer (recorded in det_fallbacks).
        ckw: dict[str, Any] = {"proposer_fn": proposer_fn
                               or (_dc_det_proposer(
                                   docs_arg,
                                   presence_exceptions=docs_arg is old_docs)
                                   if (_det or force_det) else None)}
        if dossier_before is not None and docs_arg is old_docs:
            ckw["dossier"] = dossier_before
        if eff_as_of is not None:
            ckw["as_of"] = eff_as_of
        if model is not None:
            ckw["model"] = model
        if escalate_model is not None:
            ckw["escalate_model"] = escalate_model
        if budget_left is not None:
            ckw["max_cost_usd"] = budget_left
        elif max_cost_usd is not None:
            ckw["max_cost_usd"] = max_cost_usd
        if max_rounds is not None:
            ckw["max_rounds"] = max_rounds
        return _coerce_and_compile(docs_arg, q, **ckw)

    def _budget(spent: float) -> float | None:
        if max_cost_usd is None:
            return None
        return round(max(0.0, float(max_cost_usd) - spent), 6)
    for _pn in ("_budget", "_compile", "_raw", "clause_ids", "kind", "locator_source", "new_map",         "old_map", "q_pre", "rec", "records", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_cosmetic_stage(ctx):
    if ctx.get("records"): return None
    _compile, _diff_program, _enrich, before_program, eff_valid = (ctx.get(k) for k in ('_compile', '_diff_program', '_enrich', 'before_program', 'eff_valid'))
    facts, facts_after, facts_before, filed_as_of, include_temporal_cliffs = (ctx.get(k) for k in ('facts', 'facts_after', 'facts_before', 'filed_as_of', 'include_temporal_cliffs'))
    include_tipping, kw, locator_source, max_cost_usd, old_docs = (ctx.get(k) for k in ('include_tipping', 'kw', 'locator_source', 'max_cost_usd', 'old_docs'))
    proposer_fn, q_pre, records, target_field = (ctx.get(k) for k in ('proposer_fn', 'q_pre', 'records', 'target_field'))
    # ---- cosmetic short-circuit: zero post compilations ----
    if not records:
        if before_program is not None:
            res = _diff_program(
                before_program, before_program, locator=[],
                section_components=kw.get("section_components"),
                valid_as_of=eff_valid, filed_as_of=filed_as_of,
                facts=facts, facts_before=facts_before,
                facts_after=facts_after, target_field=target_field,
                include_tipping=include_tipping,
                include_temporal_cliffs=include_temporal_cliffs)
            if res.get("status") == "VERIFIED":
                if res.get("delta_usd") is None:
                    res["delta_usd"] = 0.0
                    res["delta_pct"] = 0.0
                    res["capacity_delta"] = 0.0
                    res["delta"] = 0.0
                res["direction"] = "UNCHANGED"
            return _enrich(res, source="docs-cosmetic",
                           program_before=before_program,
                           program_after=before_program,
                           before_program=before_program,
                           after_program=before_program,
                           mutated_clauses=0, mutated_clause_ids=[],
                           llm_calls=0, proposer_calls_before=0,
                           proposer_calls_after=0, pre_compilations=0,
                           post_compilations=0, locator_source=locator_source,
                           cost_usd=0.0)
        if proposer_fn is None:
            return {
                "ok": True, "verified": False, "status": "VERIFIED",
                "decision": "VERIFIED", "code": "OK", "reasons": [],
                "capacity_before": None, "capacity_after": None,
                "max_capacity_before": None, "max_capacity_after": None,
                "delta_usd": 0.0, "delta_pct": 0.0, "capacity_delta": 0.0,
                "delta": 0.0, "direction": "UNCHANGED",
                "tipping_point_before": None, "tipping_point_after": None,
                "tipping_delta": None, "tipping_delta_pct": None,
                "new_unbounded_loopholes": [], "closed_unbounded_loopholes": [],
                "new_temporal_arbitrage": [], "closed_temporal_arbitrage": [],
                "per_basket": [], "basket_diffs": [],
                "economic_impact_card": {
                    "capacity_before": None, "capacity_after": None,
                    "delta_usd": 0.0, "delta_pct": 0.0,
                    "tipping_point_before": None, "tipping_point_after": None,
                    "new_unbounded_loopholes": [], "new_temporal_arbitrage": [],
                    "direction": "UNCHANGED", "status": "VERIFIED"},
                "mutated_clauses": 0, "mutated_clause_ids": [],
                "llm_calls": 0, "proposer_calls_before": 0,
                "proposer_calls_after": 0, "pre_compilations": 0,
                "post_compilations": 0, "capacities_compiled": False,
                "source": "docs-cosmetic", "locator_source": locator_source,
                "sign_convention": _DC_SIGN, "cost_usd": 0.0,
                "diff_covenant_version": DIFF_COVENANT_VERSION,
                "notes": ["locator-clean: no mutated clauses; zero compilations, capacities not compiled"],
            }
        _pre_budget = round(float(max_cost_usd) * 0.5, 6) \
            if max_cost_usd is not None else None
        pre_env = _compile(old_docs, q_pre, _pre_budget)
        rounds_pre = int(getattr(pre_env, "rounds", 0) or 0)
        cost_pre = float(getattr(pre_env, "cost_usd", 0.0) or 0.0)
        if getattr(pre_env, "status", None) != "COMPILED" \
                or getattr(pre_env, "program", None) is None:
            return _dc_fail(
                "COMPILE_NOT_CLEAN",
                [{"code": "COMPILE_NOT_CLEAN", "side": "before",
                  "detail": "pre-amendment compilation failed"}],
                source="docs", locator_source=locator_source,
                llm_calls=rounds_pre, proposer_calls_before=rounds_pre,
                pre_compilations=1, cost_usd=round(cost_pre, 6))
        res = _diff_program(
            pre_env, pre_env, locator=[],
            valid_as_of=eff_valid, filed_as_of=filed_as_of,
            facts=facts, facts_before=facts_before, facts_after=facts_after,
            target_field=target_field, include_tipping=include_tipping,
            include_temporal_cliffs=include_temporal_cliffs)
        if res.get("status") == "VERIFIED":
            if res.get("delta_usd") is None:
                res["delta_usd"] = 0.0
                res["delta_pct"] = 0.0
                res["capacity_delta"] = 0.0
                res["delta"] = 0.0
            res["direction"] = "UNCHANGED"
        return _enrich(res, source="docs-cosmetic",
                       program_before=pre_env.program,
                       program_after=pre_env.program,
                       before_program=pre_env, after_program=pre_env,
                       mutated_clauses=0, mutated_clause_ids=[],
                       llm_calls=rounds_pre, proposer_calls_before=rounds_pre,
                       proposer_calls_after=0, pre_compilations=1,
                       post_compilations=0, locator_source=locator_source,
                       cost_usd=round(cost_pre, 6))
    for _pn in ("_pre_budget", "pre_env", "res", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_compile_pre_stage(ctx):
    _compile, _det, before_program, clause_ids, facts_before = (ctx.get(k) for k in ('_compile', '_det', 'before_program', 'clause_ids', 'facts_before'))
    locator_source, max_cost_usd, old_docs, old_map, proposer_fn = (ctx.get(k) for k in ('locator_source', 'max_cost_usd', 'old_docs', 'old_map', 'proposer_fn'))
    q_pre, records = (ctx.get(k) for k in ('q_pre', 'records'))
    pre_env: Any = None
    pre_prog: Any = None
    pre_facts_env: dict[str, Any] = {}
    rounds_before = 0
    cost_spent = 0.0
    pre_compilations = 0
    _det_fallbacks: list[str] = []
    _pre_failed = False
    if before_program is not None:
        if getattr(before_program, "status", None) not in (None, "COMPILED"):
            return _dc_fail(
                "COMPILE_NOT_CLEAN",
                [{"code": "COMPILE_NOT_CLEAN", "side": "before",
                  "detail": "supplied pre program envelope is not COMPILED"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids)
        pre_prog, pre_facts_env = _dc_unwrap_program(before_program)
        if not pre_facts_env and isinstance(facts_before, Mapping):
            pre_facts_env = dict(facts_before)
        pre_facts_env = _dc_align_doc_ids(pre_facts_env, old_map)
        from ..program import RuleProgram as _RP
        if not isinstance(pre_prog, _RP):
            from ..program import compile_rule_program as _crp
            pre_prog = _crp(pre_prog)
    else:
        _pre_budget = round(float(max_cost_usd) * 0.5, 6) \
            if max_cost_usd is not None else None
        # Endpoint-aware pre query (LLM path): doc A is often itself
        # Amendment #N whose operative cap is the "to" endpoint of its
        # internal from->to restatements, not the first amount named.
        _q_pre_eff = q_pre
        if proposer_fn is None and not _det:
            _q_pre_eff = q_pre + (
                " Operative amounts: when a facility is stated as "
                "decreased or increased from $X to $Y, the operative "
                "cap is $Y; predecessor or redlined amounts are not "
                "operative caps.")
        pre_env = _compile(old_docs, _q_pre_eff, _pre_budget)
        pre_compilations = 1
        rounds_before = int(getattr(pre_env, "rounds", 0) or 0)
        cost_spent = float(getattr(pre_env, "cost_usd", 0.0) or 0.0)
        _pre_prog0 = getattr(pre_env, "program", None)
        _pre_ok = getattr(pre_env, "status", None) == "COMPILED" \
            and _pre_prog0 is not None and not _dc_has_table_cap(_pre_prog0)
        if not _pre_ok and proposer_fn is None and not _det:
            _det_fallbacks.append("pre")
            _det_pre_env = _compile(old_docs, q_pre, _pre_budget,
                                    force_det=True)
            rounds_before += int(getattr(_det_pre_env, "rounds", 0) or 0)
            cost_spent += float(getattr(_det_pre_env, "cost_usd", 0.0) or 0.0)
            if getattr(_det_pre_env, "status", None) == "COMPILED" \
                    and getattr(_det_pre_env, "program", None) is not None \
                    and not _dc_has_table_cap(_det_pre_env.program):
                pre_env = _det_pre_env
                _pre_prog0 = pre_env.program
                _pre_ok = True
        if not _pre_ok:
            if _pre_prog0 is not None \
                    and getattr(pre_env, "status", None) == "COMPILED":
                pass  # table-capped program kept as last resort
            else:
                # Nothing compiled: proceed on an empty scaffold; the
                # delta-first augmentation below may still synthesize
                # the before-state from locator deltas. With none
                # synthesized this fails COMPILE_NOT_CLEAN as before.
                _pre_failed = True
                pre_prog = _dc_scaffold_program()
                pre_facts_env = {}
                pre_env = None
        if not _pre_failed:
            pre_prog = pre_env.program
            pf = getattr(pre_env, "facts", None) or {}
            pre_facts_env = _dc_align_doc_ids(
                dict(pf) if isinstance(pf, Mapping) else {}, old_map)
    for _pn in ("_det_fallbacks", "_pre_failed", "cost_spent", "pre_compilations", "pre_env",         "pre_facts_env", "pre_prog", "rounds_before", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_collect_stage(ctx):
    clause_ids, cost_spent, kw, locator_source, nd = (ctx.get(k) for k in ('clause_ids', 'cost_spent', 'kw', 'locator_source', 'nd'))
    new_map, old_map, pre_compilations, records, rounds_before = (ctx.get(k) for k in ('new_map', 'old_map', 'pre_compilations', 'records', 'rounds_before'))
    partials: list[Any] = []
    partial_facts: dict[str, Any] = {}
    section_components: dict[str, list[str]] = dict(
        kw.pop("section_components", None) or {})
    mutated_texts: list[str] = []
    rounds_after = 0
    post_compilations = 0
    deleted_records: list[dict[str, Any]] = []
    deleted_old_texts: list[str] = []
    deleted_clause_ids: list[str] = []
    skipped_clauses: list[str] = []
    attribution: dict[str, str] = {}
    attribution_provenance: dict[str, str] = {}
    paired_baskets: dict[str, str] = {}
    _field_rename_map: dict[str, str] = {}
    unpaired_extracted_baskets: list[str] = []
    compile_recs: list[tuple[dict[str, Any], str, str, str, bool]] = []
    for rec, clause_id in zip(records, clause_ids):
        kind = str(rec.get("kind") or "").lower()
        if kind == "deleted":
            deleted_records.append(rec)
            deleted_clause_ids.append(clause_id)
            deleted_old_texts.append(
                _dc_resolve_text(rec, old_map, new_side=False) or "")
            continue
        text_new = _dc_resolve_text(rec, new_map, new_side=True)
        _has_money_delta = any(
            isinstance(nd, Mapping) and nd.get("unit") == "money"
            for nd in (rec.get("numeric_deltas") or []))
        if not text_new:
            return _dc_fail(
                "PARTITION_MISMATCH",
                [{"code": "PARTITION_MISMATCH", "side": "after",
                  "detail": f"mutated clause {clause_id!r} text unresolvable on the new side"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                llm_calls=rounds_before + rounds_after,
                proposer_calls_before=rounds_before,
                proposer_calls_after=rounds_after,
                pre_compilations=pre_compilations,
                post_compilations=post_compilations,
                cost_usd=round(cost_spent, 6))
        if not _DC_DET_AMOUNT_RE.search(text_new) and not _has_money_delta:
            # No money amount and no locator numeric delta: nothing can
            # be extracted or changed; carry pre over (recorded).
            skipped_clauses.append(clause_id)
            continue
        compile_recs.append((rec, clause_id, kind, text_new, _has_money_delta))
    for _pn in ("_field_rename_map", "attribution", "attribution_provenance", "clause_id",         "compile_recs", "deleted_clause_ids", "deleted_old_texts", "deleted_records",         "mutated_texts", "paired_baskets", "partial_facts", "partials", "post_compilations", "rec",         "rounds_after", "section_components", "skipped_clauses", "unpaired_extracted_baskets", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_compile_batch_stage(ctx):
    if not ctx.get("compile_recs"): return None
    _budget, _compile, _det, _det_fallbacks, b = (ctx.get(k) for k in ('_budget', '_compile', '_det', '_det_fallbacks', 'b'))
    clause_ids, compile_recs, cost_spent, locator_source, new_map = (ctx.get(k) for k in ('clause_ids', 'compile_recs', 'cost_spent', 'locator_source', 'new_map'))
    post_compilations, pre_compilations, pre_prog, proposer_fn, q_pre = (ctx.get(k) for k in ('post_compilations', 'pre_compilations', 'pre_prog', 'proposer_fn', 'q_pre'))
    records, rounds_after, rounds_before, section_components, skipped_clauses = (ctx.get(k) for k in ('records', 'rounds_after', 'rounds_before', 'section_components', 'skipped_clauses'))
    txt = ctx.get('txt')
    left = _budget(cost_spent)
    if left is not None and left <= 0:
        return _dc_fail(
            "COST_LEAK",
            [{"code": "COST_LEAK", "side": "cost",
              "detail": "synthesis budget exhausted before mutated clause compile"}],
            source="docs", locator_source=locator_source,
            mutated_clauses=len(records), mutated_clause_ids=clause_ids,
            llm_calls=rounds_before + rounds_after,
            proposer_calls_before=rounds_before,
            proposer_calls_after=rounds_after,
            pre_compilations=pre_compilations,
            post_compilations=post_compilations,
            cost_usd=round(cost_spent, 6))
    clause_text_map = {}
    for _r, cid, _k, _txt, _h in compile_recs:
        _clean = _txt
        for _ndoc in new_map.values():
            _clean = _dc_strip_struck(_clean, _ndoc)
        clause_text_map[cid] = _clean
    batch_text = "\n\n".join(
        f"Clause {cid}:\n{txt}" for cid, txt in clause_text_map.items())
    mini_doc = build_delta_mini_doc(batch_text)
    _struck_meta = []
    for _d in new_map.values():
        for _t in _dc_struck_texts(_d):
            _struck_meta.append({"text": _t, "page_number": 1,
                                 "bbox": None, "coverage": 1.0})
    if _struck_meta:
        mini_doc.meta["struck_spans"] = _struck_meta
    _pre_bids = ", ".join(
        str(getattr(b, "basket_id", "")) for b in pre_prog.baskets or ()) or "(none)"
    q_batch = (f"{q_pre}. Compile only these amended clauses "
               f"({', '.join(clause_text_map)}): maximum permitted debt "
               "capacity under these clauses. "
               f"Pre-amendment basket ids: {_pre_bids}. Reuse these basket "
               "ids for the same facilities when a clause restates them; "
               "mint new ids only for genuinely new baskets.")
    part_env = _compile(mini_doc, q_batch, left)
    post_compilations = 1
    rounds_after += int(getattr(part_env, "rounds", 0) or 0)
    cost_spent += float(getattr(part_env, "cost_usd", 0.0) or 0.0)
    if proposer_fn is None and not _det:
        # Deterministic completion at $0: when the LLM batch
        # compile fails/table-caps or misses amounts the mutated
        # texts state (pkg03 Euro tranche in the 8-K summary),
        # prefer the deterministic extraction of the same batch.
        _llm_ok = getattr(part_env, "status", None) == "COMPILED" \
            and getattr(part_env, "program", None) is not None \
            and not _dc_has_table_cap(part_env.program)
        _det_part_env = None
        try:
            _det_part_env = _compile(mini_doc, q_batch, left,
                                     force_det=True)
        except Exception:
            _det_part_env = None
        if _det_part_env is not None:
            rounds_after += int(getattr(_det_part_env, "rounds", 0) or 0)
            cost_spent += float(getattr(_det_part_env, "cost_usd", 0.0) or 0.0)
            _det_ok = getattr(_det_part_env, "status", None) == "COMPILED" \
                and getattr(_det_part_env, "program", None) is not None \
                and not _dc_has_table_cap(_det_part_env.program)
            if _det_ok:
                _det_amounts = _dc_program_amounts(
                    _det_part_env.program,
                    getattr(_det_part_env, "facts", None) or {})
                _llm_amounts = _dc_program_amounts(
                    part_env.program,
                    getattr(part_env, "facts", None) or {}) if _llm_ok else set()
                if not _llm_ok or not _det_amounts <= _llm_amounts:
                    _det_fallbacks.append("post")
                    part_env = _det_part_env
    if getattr(part_env, "status", None) != "COMPILED" \
            or getattr(part_env, "program", None) is None:
        _unskippable = [
            cid for _r, cid, _k, _txt, hm in compile_recs if hm]
        if not _unskippable:
            # Ungated skip (live and deterministic alike): a clause
            # extracting to no bindings changes no component. A
            # clause with extractable bindings still fails loud.
            for _r, cid, _k, txt, _h in compile_recs:
                if _dc_det_proposer(build_delta_mini_doc(txt))().get("bindings"):
                    _unskippable.append(cid)
                    break
        if _unskippable:
            return _dc_fail(
                "COMPILE_NOT_CLEAN",
                [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                  "detail": f"mutated clause {_unskippable[0]!r} compilation failed"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                llm_calls=rounds_before + rounds_after,
                proposer_calls_before=rounds_before,
                proposer_calls_after=rounds_after,
                pre_compilations=pre_compilations,
                post_compilations=post_compilations,
                cost_usd=round(cost_spent, 6),
                section_components=section_components)
        skipped_clauses.extend(cid for _r, cid, _k, _t, _h in compile_recs)
    for _pn in ("_k", "_r", "_t", "b", "cid", "clause_text_map", "cost_spent", "part_env",         "post_compilations", "rounds_after", "txt", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    ctx["batch_ok"] = getattr(part_env, "status", None) == "COMPILED" and getattr(part_env, "program", None) is not None
    return None


def diff_covenant_capacity(
    old_docs: Any = None,
    new_docs: Any = None,
    *,
    before_program: Any = None,
    after_program: Any = None,
    deltas: Any = None,
    flagged: Any = None,
    locator: Any = None,
    deleted_component_ids: Any = None,
    facts: Any = None,
    facts_before: Any = None,
    facts_after: Any = None,
    target_field: str | None = None,
    query: str | None = None,
    proposer_fn: Any = None,
    model: str | None = None,
    escalate_model: str | None = None,
    max_cost_usd: float | None = None,
    max_rounds: int | None = None,
    dossier_before: Any = None,
    as_of: str | None = None,
    valid_as_of: str | None = None,
    filed_as_of: str | None = None,
    include_tipping: bool = True,
    include_temporal_cliffs: bool = True,
    deterministic: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    """Economic Impact Card for an amended clause set, at $0 solving.

    Entry shapes: (a) locator-flagged ``deltas=`` (records or a locator
    envelope) over a doc pair or program pair, or (b) a raw doc pair
    (``old_docs``, ``new_docs``) with the locator run internally.
    Program pairs without a locator verdict fail closed
    (LOCATOR_REQUIRED); inferred partitions are never built. The
    pre-amendment program compiles ONCE (or is supplied); the post
    program is that RuleProgram with only mutated-clause components
    replaced -- unchanged components are shared by identity and never
    re-proposed. Mutated-clause compilation receives mutated clause
    texts only. ``section_components`` (kwarg, or built here from
    per-clause partial compiles) joins locator section keys to
    component ids for the guard. Sign convention: post minus pre.
    Result fields include ``capacity_before``/``capacity_after``,
    ``delta_usd``/``delta_pct``, ``tipping_point_before`` /
    ``tipping_point_after``, ``new_unbounded_loopholes``,
    ``new_temporal_arbitrage``, ``mutated_clause_ids``,
    ``llm_calls`` / ``proposer_calls_before`` / ``proposer_calls_after``,
    ``pre_compilations`` / ``post_compilations`` and ``cost_usd``
    (synthesis spend; solving itself is $0). On UNRESOLVED_CLAUSE_DIFF
    all delta/capacity/alert fields are None/empty.

    Unified pair coercion (H2.2): besides ``(old_docs, new_docs)``
    positional, a ``docs=(doc_a, doc_b)`` pair kwarg or a single
    bare-Document pair ``(doc_a, doc_b)`` (when ``new_docs`` is omitted)
    is accepted, matching locate_covenant_deltas / diff_defined_terms.
    """
    def _is_pair_side(x: Any) -> bool:
        return isinstance(x, Document) or (
            isinstance(x, (list, tuple)) and len(x) >= 2
            and isinstance(x[1], Document))
    if old_docs is None and new_docs is None \
            and isinstance(kw.get("docs"), (list, tuple)) \
            and len(kw["docs"]) == 2 \
            and all(_is_pair_side(x) for x in kw["docs"]):
        old_docs, new_docs = kw.pop("docs")
    elif new_docs is None and isinstance(old_docs, (list, tuple)) \
            and len(old_docs) == 2 \
            and all(isinstance(x, Document) for x in old_docs):
        old_docs, new_docs = old_docs[0], old_docs[1]
    ctx: dict[str, Any] = {
        "old_docs": old_docs,
        "new_docs": new_docs,
        "before_program": before_program,
        "after_program": after_program,
        "deltas": deltas,
        "flagged": flagged,
        "locator": locator,
        "deleted_component_ids": deleted_component_ids,
        "facts": facts,
        "facts_before": facts_before,
        "facts_after": facts_after,
        "target_field": target_field,
        "query": query,
        "proposer_fn": proposer_fn,
        "model": model,
        "escalate_model": escalate_model,
        "max_cost_usd": max_cost_usd,
        "max_rounds": max_rounds,
        "dossier_before": dossier_before,
        "as_of": as_of,
        "valid_as_of": valid_as_of,
        "filed_as_of": filed_as_of,
        "include_tipping": include_tipping,
        "include_temporal_cliffs": include_temporal_cliffs,
        "deterministic": deterministic,
        "kw": kw,
    }
    for _stage in (
        _dc_det_primary_stage,
        _dc_program_pair_stage,
        _dc_docs_entry_stage,
        _dc_cosmetic_stage,
        _dc_compile_pre_stage,
        _dc_collect_stage,
        _dc_compile_batch_stage,
        _dc_synthesize_stage,
        _dc_pair_a_stage,
        _dc_pair_b1_stage,
        _dc_pair_b2a_stage,
        _dc_pair_b2b_stage,
        _dc_splice_stage,
        _dc_guard_join_stage,
    ):
        _out = _stage(ctx)
        if _out is not None:
            return _out
    return _dc_final_stage(ctx)
