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
    _dc_unwrap_program, _dc_verbatim_of, pair_covenant_deltas,
    synthesize_delta_pair,
)

_MISSING = object()


def _dc_stage_fail(ctx, detail, side="after", *, det_fallbacks=_MISSING):
    """Shared COMPILE_NOT_CLEAN stage exit (identical tail kwargs)."""
    extra: dict[str, Any] = {
        "source": "docs", "locator_source": ctx.get("locator_source"),
        "mutated_clauses": len(ctx.get("records") or []),
        "mutated_clause_ids": ctx.get("clause_ids"),
        "llm_calls": (ctx.get("rounds_before") or 0) + (ctx.get("rounds_after") or 0),
        "proposer_calls_before": ctx.get("rounds_before"),
        "proposer_calls_after": ctx.get("rounds_after"),
        "pre_compilations": ctx.get("pre_compilations"),
        "post_compilations": ctx.get("post_compilations"),
        "cost_usd": round(ctx.get("cost_spent") or 0.0, 6),
        "section_components": ctx.get("section_components"),
    }
    if det_fallbacks is not _MISSING:
        extra["det_fallbacks"] = det_fallbacks
    return _dc_fail(
        "COMPILE_NOT_CLEAN",
        [{"code": "COMPILE_NOT_CLEAN", "side": side, "detail": detail}],
        **extra)


def _dc_synthesize_stage(ctx):
    if not ctx.get("batch_ok"): return None
    b, before_program, c, clause_ids, e = (ctx.get(k) for k in ('b', 'before_program', 'c', 'clause_ids', 'e'))
    new_docs, new_map, old_map, part_env, pre_prog = (ctx.get(k) for k in ('new_docs', 'new_map', 'old_map', 'part_env', 'pre_prog'))
    records = ctx.get('records')
    pf2_raw = getattr(part_env, "facts", None) or {}
    _raw_verbatims: dict[str, str] = {}
    pf2 = {}
    _eff_new_map: dict[str, Any] = dict(new_map)
    if not _eff_new_map:
        try:
            from ..program import _doc_map as _prog_doc_map
            _eff_new_map = _prog_doc_map(new_docs) or {}
        except Exception:
            _eff_new_map = {}
    if isinstance(pf2_raw, Mapping):
        for _fn, _rec in pf2_raw.items():
            if isinstance(_rec, Mapping) and isinstance(_rec.get("verbatim"), str):
                _raw_verbatims[str(_fn)] = str(_rec["verbatim"])
                _rec = dict(_rec)
                _rec["verbatim"] = _dc_relocate_verbatim(
                    str(_rec["verbatim"]), new_map)
                for _did, _ddoc in _eff_new_map.items():
                    if grounding.locate(str(_rec["verbatim"]), _ddoc.pages, exact=True):
                        _rec["doc_id"] = _did
                        break
            pf2[_fn] = _rec
    part_prog = part_env.program
    # Delta-first post completion: synthesize after-state baskets
    # for locator deltas (old amount only in doc B redline) that
    # no compiled post basket represents -- batch clause texts
    # may not even contain the covenant section (pkg02 (h)/(i)).
    _delta_sents: list[dict[str, Any]] = []
    _synth_post_ids: dict[str, str] = {}
    # Supplied pre programs + explicit deltas keep the A2
    # redline-injection rule; synthesis is for compiled
    # doc-pair flows where doc A lacks the delta entirely.
    if before_program is None:
        try:
            _delta_sents = _dc_delta_sentences(
                records, clause_ids, old_map, new_map)
        except Exception:
            _delta_sents = []
    if _delta_sents:
        _post_info: list[tuple[Any, str, set[str]]] = []
        for _pb0 in part_prog.baskets or ():
            _amt0, _cur0 = _dc_basket_amount(_pb0, pf2)
            _tk0: set[str] = set()
            for _t0 in _dc_component_evidence("basket", _pb0, pf2):
                _tk0 |= _tok_set(_t0)
            # Pre-relocate verbatims carry the full sentence
            # tokens (relocated windows are amount-only).
            for _exr in (getattr(_pb0, "aggregate_cap", None),
                         getattr(_pb0, "per_item_cap", None)):
                for _fnr2 in _dc_field_refs(_exr):
                    _tk0 |= _tok_set(_raw_verbatims.get(str(_fnr2), ""))
            _post_info.append((_amt0, _cur0, _tk0))
        _taken_pb = {str(getattr(b, "basket_id", "") or "")
                     for b in (part_prog.baskets or ())} | {
            str(getattr(b, "basket_id", "") or "")
            for b in (pre_prog.baskets or ())}
        _taken_pe2 = {str(getattr(e, "exception_id", "") or "")
                      for e in (part_prog.exceptions or ())} | {
            str(getattr(e, "exception_id", "") or "")
            for e in (pre_prog.exceptions or ())}
        _cond0p = "C1"
        for _csrc in (part_prog.conditions or (), pre_prog.conditions or ()):
            if _csrc:
                _cond0p = str(getattr(_csrc[0], "condition_id", "") or "C1")
                break
        _add_pb2: list[dict[str, Any]] = []
        _add_pe2: list[dict[str, Any]] = []
        _add_pf2: dict[str, Any] = {}
        _pn2 = 0
        for _ds2 in _delta_sents:
            _stoks2 = _tok_set(str(_ds2["sentence"]))
            _repr2 = False
            for _amt0, _cur0, _tk0 in _post_info:
                if _amt0 is None \
                        or abs(float(_amt0) - float(_ds2["new"])) > 1e-9 \
                        or (_cur0 and _ds2["currency"]
                            and _cur0 != _ds2["currency"]):
                    continue
                if _jaccard(_stoks2, _tk0) >= 0.45:
                    _repr2 = True
                    break
            if _repr2:
                continue
            _pn2 += 1
            _bid2 = f"BP{_pn2}"
            while _bid2 in _taken_pb:
                _pn2 += 1
                _bid2 = f"BP{_pn2}"
            _taken_pb.add(_bid2)
            _eid2 = f"EP{_pn2}"
            while _eid2 in _taken_pe2:
                _eid2 += "_"
            _taken_pe2.add(_eid2)
            _fn2 = f"cap_post_delta{_pn2}"
            _sym2 = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3"}.get(
                str(_ds2["currency"]), "$")
            _new_comma = f"{float(_ds2['new']):,.0f}"
            _win2 = _dc_unstuck_window(
                str(_ds2["sentence"]), _new_comma,
                re.sub(r"[$\s,]", "", _new_comma))
            _sent200b = str(_ds2["sentence"])[:200]
            _add_pb2.append({"basket_id": _bid2,
                             "cycle_mode": "pre_cap",
                             "aggregate_cap": {"field": _fn2},
                             "label": _sent200b})
            _add_pe2.append({"exception_id": _eid2, "effect": "ALLOW",
                             "conditions": [_cond0p],
                             "basket_id": _bid2, "label": _sent200b})
            _add_pf2[_fn2] = {
                "value": f"{_sym2}{float(_ds2['new']):,.0f}",
                "verbatim": _win2 or str(_ds2["sentence"]),
                "doc_id": str(_ds2["doc_id"])}
            _synth_post_ids[_bid2] = str(_ds2["clause_id"])
        if _add_pb2:
            try:
                _raw_part = _copy.deepcopy(part_prog.to_dict())
                _raw_part["baskets"] = list(_raw_part.get("baskets") or []) + _add_pb2
                _raw_part["exceptions"] = list(_raw_part.get("exceptions") or []) + _add_pe2
                _cond_ids_p = {str(c.get("condition_id") or "")
                               for c in (_raw_part.get("conditions") or [])}
                if _cond0p not in _cond_ids_p:
                    _raw_part["conditions"] = list(_raw_part.get("conditions") or []) + [
                        {"condition_id": _cond0p, "expr": {"const": True}}]
                from ..program import compile_rule_program as _crp4
                part_prog = _crp4(_raw_part)
                pf2.update(_add_pf2)
            except Exception:
                _synth_post_ids = {}
    for _pn in ("_ddoc", "_delta_sents", "_exr", "_fn", "_fnr2", "_raw_part", "_raw_verbatims",         "_rec", "_synth_post_ids", "b", "c", "e", "part_prog", "pf2", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_pair_a_stage(ctx):
    if not ctx.get("batch_ok"): return None
    _delta_sents, _raw_verbatims, _synth_post_ids, a, b = (ctx.get(k) for k in ('_delta_sents', '_raw_verbatims', '_synth_post_ids', 'a', 'b'))
    bid, c, cid, clause_text_map, compile_recs = (ctx.get(k) for k in ('bid', 'c', 'cid', 'clause_text_map', 'compile_recs'))
    e, part_prog, pf2, pre_facts_env, pre_prog = (ctx.get(k) for k in ('e', 'part_prog', 'pf2', 'pre_facts_env', 'pre_prog'))
    attribution, attribution_provenance = _dc_attribution(
        part_prog, pf2, clause_text_map)
    for _sbid, _scl in _synth_post_ids.items():
        if _sbid in {str(getattr(b, "basket_id", "") or "")
                     for b in part_prog.baskets or ()}:
            attribution[_sbid] = _scl
            attribution_provenance[_sbid] = "delta_synthesis"
    _added_cids = {cid for _r, cid, k, _t, _h in compile_recs if k == "added"}
    _mod_bids = [bid for bid, cl in attribution.items()
                 if cl not in _added_cids]
    # Delta-first augmentation: synthesize before-state baskets
    # for deltas whose old amount exists only in the new side
    # (redline struck amounts; doc A may itself be Amendment
    # #N with no such definitions, pkg02). A delta sentence
    # synthesizes a pre basket only when a post basket's
    # evidence matches it (Jaccard>=0.45) and no pre basket
    # already carries the old amount.
    if _delta_sents:
        _pre_amounts = _dc_program_amounts(pre_prog, pre_facts_env)
        _post_ev: dict[str, set[str]] = {}
        _post_basket_amt: dict[str, tuple[float | None, str]] = {}
        for _pb in part_prog.baskets or ():
            _bid0 = str(getattr(_pb, "basket_id", "") or "")
            _toks = set()
            for _t in _dc_component_evidence("basket", _pb, pf2):
                _toks |= _tok_set(_t)
            for _exr in (getattr(_pb, "aggregate_cap", None),
                         getattr(_pb, "per_item_cap", None)):
                for _fnr2 in _dc_field_refs(_exr):
                    _toks |= _tok_set(_raw_verbatims.get(str(_fnr2), ""))
            _post_ev[_bid0] = _toks
            _post_basket_amt[_bid0] = _dc_basket_amount(_pb, pf2)
        _taken_b = {str(getattr(b, "basket_id", "") or "")
                    for b in pre_prog.baskets or ()} | set(_post_ev)
        _taken_e = {str(getattr(e, "exception_id", "") or "")
                    for e in (pre_prog.exceptions or ())} | {
            str(getattr(e, "exception_id", "") or "")
            for e in (part_prog.exceptions or ())}
        _cond0 = "C1"
        for _c0 in pre_prog.conditions or ():
            _cond0 = str(getattr(_c0, "condition_id", "") or "C1")
            break
        _add_b: list[dict[str, Any]] = []
        _add_e: list[dict[str, Any]] = []
        _add_f: dict[str, Any] = {}
        _dn = 0
        for _ds in _delta_sents:
            if any(abs(a - float(_ds["old"])) <= 1e-9
                   and (c in (_ds["currency"], ""))
                   for a, c in _pre_amounts):
                continue
            _stoks = _tok_set(str(_ds["sentence"]))
            _aug_ok = False
            for _pbid, _t in _post_ev.items():
                _pamt, _pcur = _post_basket_amt.get(_pbid) or (None, "")
                if _pamt is None \
                        or abs(float(_pamt) - float(_ds["new"])) > 1e-9 \
                        or (_pcur and _ds["currency"] and _pcur != _ds["currency"]):
                    continue
                # Containment, not Jaccard: evidence labels are
                # 200-char prefixes of the delta sentence.
                if _t and _stoks and len(_stoks & _t) / min(len(_stoks), len(_t)) >= 0.5:
                    _aug_ok = True
                    break
            if not _aug_ok:
                continue
            _dn += 1
            _bid = f"BD{_dn}"
            while _bid in _taken_b:
                _dn += 1
                _bid = f"BD{_dn}"
            _taken_b.add(_bid)
            _eid = f"ED{_dn}"
            while _eid in _taken_e:
                _eid += "_"
            _taken_e.add(_eid)
            _fn = f"cap_delta{_dn}"
            _sym = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3"}.get(
                str(_ds["currency"]), "$")
            _sent200 = str(_ds["sentence"])[:200]
            _add_b.append({"basket_id": _bid, "cycle_mode": "pre_cap",
                           "aggregate_cap": {"field": _fn},
                           "label": _sent200})
            _add_e.append({"exception_id": _eid, "effect": "ALLOW",
                           "conditions": [_cond0], "basket_id": _bid,
                           "label": _sent200})
            _add_f[_fn] = {
                "value": f"{_sym}{float(_ds['old']):,.0f}",
                "verbatim": str(_ds["sentence"]),
                "doc_id": str(_ds["doc_id"])}
        if _add_b:
            try:
                _raw_pre = _copy.deepcopy(pre_prog.to_dict())
                _raw_pre["baskets"] = list(_raw_pre.get("baskets") or []) + _add_b
                _raw_pre["exceptions"] = list(_raw_pre.get("exceptions") or []) + _add_e
                if not (_raw_pre.get("conditions") or []):
                    _raw_pre["conditions"] = [
                        {"condition_id": _cond0,
                         "expr": {"const": True}}]
                from ..program import compile_rule_program as _crp3
                pre_prog = _crp3(_raw_pre)
                pre_facts_env.update(_add_f)
            except Exception:
                pass
    for _pn in ("_added_cids", "_bid", "_fn", "_mod_bids", "_r", "_t", "attribution",         "attribution_provenance", "b", "c", "cid", "cl", "k", "pre_prog", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_pair_b1_stage(ctx):
    if not ctx.get("batch_ok"): return None
    _added_cids, _det_fallbacks, _exc, _mod_bids, _pre_failed = (ctx.get(k) for k in ('_added_cids', '_det_fallbacks', '_exc', '_mod_bids', '_pre_failed'))
    attribution, attribution_provenance, b, c2, clause_ids = (ctx.get(k) for k in ('attribution', 'attribution_provenance', 'b', 'c2', 'clause_ids'))
    cost_spent, k, locator_source, part_prog, pf2 = (ctx.get(k) for k in ('cost_spent', 'k', 'locator_source', 'part_prog', 'pf2'))
    post_compilations, pre_compilations, pre_facts_env, pre_prog, records = (ctx.get(k) for k in ('post_compilations', 'pre_compilations', 'pre_facts_env', 'pre_prog', 'records'))
    rounds_after, rounds_before, section_components, v = (ctx.get(k) for k in ('rounds_after', 'rounds_before', 'section_components', 'v'))
    if _pre_failed and not (getattr(pre_prog, "baskets", ()) or ()):
        return _dc_stage_fail(ctx, "pre-amendment compilation failed",
                              side="before", det_fallbacks=_det_fallbacks)
    try:
        part_prog, _pair_info = pair_covenant_deltas(
            part_prog, pre_prog, pf2, pre_facts_env, only_ids=_mod_bids)
    except Exception as _exc:
        return _dc_stage_fail(
            ctx, f"basket pairing failed: {type(_exc).__name__}: {_exc}")
    paired_baskets = _pair_info.get("paired") or {}
    if paired_baskets:
        attribution = {paired_baskets.get(k, k): v
                       for k, v in attribution.items()}
        attribution_provenance = {paired_baskets.get(k, k): v
                                  for k, v in attribution_provenance.items()}
    _blocked_map = _pair_info.get("blocked") or {}
    if _blocked_map:
        attribution = {_blocked_map.get(k, k): v
                       for k, v in attribution.items()}
        attribution_provenance = {_blocked_map.get(k, k): v
                                  for k, v in attribution_provenance.items()}
    _exc_rename_map = _pair_info.get("exc_renames") or {}
    if _exc_rename_map:
        attribution = {_exc_rename_map.get(k, k): v
                       for k, v in attribution.items()}
        attribution_provenance = {_exc_rename_map.get(k, k): v
                                  for k, v in attribution_provenance.items()}
    _pre_bid_set = {str(getattr(b, "basket_id", "") or "")
                    for b in pre_prog.baskets or ()}
    # Paired comps are replacements (rename-to-pre-id already
    # applied): they must not __added-rename even when the
    # attribution clause kind is added (segmentation artifacts);
    # unpaired added collisions (tiered E1 shape) still rename.
    _paired_pre_ids = set(paired_baskets.values())
    _added_comp_ids = [c2 for c2, cl in attribution.items()
                       if cl in _added_cids
                       and c2 not in _paired_pre_ids]
    try:
        _renames = _dc_added_renames(
            part_prog, pre_prog, pf2, pre_facts_env, _added_comp_ids)
        if _renames:
            part_prog = _dc_rename_ids(part_prog, _renames)
    except Exception as _exc:
        return _dc_stage_fail(
            ctx, f"added-component remap failed: {type(_exc).__name__}: {_exc}")
    if _renames:
        attribution = {_renames.get(k, k): v
                       for k, v in attribution.items()}
        attribution_provenance = {_renames.get(k, k): v
                                  for k, v in attribution_provenance.items()}
    for _pn in ("_pre_bid_set", "_renames", "attribution", "attribution_provenance", "b", "cl",         "k", "paired_baskets", "part_prog", "v", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_pair_b2a_stage(ctx):
    if not ctx.get("batch_ok"): return None
    _added_cids, _exc, _field_rename_map, _pre_bid_set, _renames = (ctx.get(k) for k in ('_added_cids', '_exc', '_field_rename_map', '_pre_bid_set', '_renames'))
    attribution, attribution_provenance, c, clause_ids, cost_spent = (ctx.get(k) for k in ('attribution', 'attribution_provenance', 'c', 'clause_ids', 'cost_spent'))
    k, locator_source, part_prog, pf2, post_compilations = (ctx.get(k) for k in ('k', 'locator_source', 'part_prog', 'pf2', 'post_compilations'))
    pre_compilations, pre_facts_env, pre_prog, records, rounds_after = (ctx.get(k) for k in ('pre_compilations', 'pre_facts_env', 'pre_prog', 'records', 'rounds_after'))
    rounds_before, section_components, v = (ctx.get(k) for k in ('rounds_before', 'section_components', 'v'))
    _drop = []
    for b in part_prog.baskets or ():
        _bid = str(getattr(b, "basket_id", "") or "")
        if _bid in _pre_bid_set:
            continue
        _cl = attribution.get(_bid)
        if _cl is not None and _cl in _added_cids:
            continue
        _drop.append(_bid)
    if _drop:
        unpaired_extracted_baskets = sorted(set(_drop))
        try:
            part_prog = _dc_drop_baskets(part_prog, _drop)
        except Exception as _exc:
            return _dc_stage_fail(
                ctx, f"unpaired-basket drop failed: {type(_exc).__name__}: {_exc}")
        for _bid in _drop:
            attribution.pop(_bid, None)
            attribution_provenance.pop(_bid, None)
        _keep_refs: set[str] = set()
        for _b in part_prog.baskets or ():
            _keep_refs |= _dc_field_refs(getattr(_b, "aggregate_cap", None))
            _keep_refs |= _dc_field_refs(getattr(_b, "per_item_cap", None))
        for _c in part_prog.conditions or ():
            _keep_refs |= _dc_field_refs(getattr(_c, "expr", None))
        pf2 = {k: v for k, v in pf2.items() if k in _keep_refs}
    _changed = _dc_changed_ids(
        part_prog, pre_prog,
        pf2 if isinstance(pf2, Mapping) else {}, pre_facts_env)
    if _renames:
        _field_map: dict[str, str] = {}
        _b_by_new = {str(getattr(b, "basket_id", "") or ""): b
                     for b in part_prog.baskets or ()}
        _c_by_new = {str(getattr(c, "condition_id", "") or ""): c
                     for c in part_prog.conditions or ()}
        for _old_id, _new_id in _renames.items():
            _bspec = _b_by_new.get(_new_id)
            if _bspec is not None:
                for _expr in (getattr(_bspec, "aggregate_cap", None),
                              getattr(_bspec, "per_item_cap", None)):
                    for _fn in _dc_field_refs(_expr):
                        _field_map[_fn] = f"{_fn}__{_new_id}"
            _cspec = _c_by_new.get(_new_id)
            if _cspec is not None:
                for _fn in _dc_field_refs(getattr(_cspec, "expr", None)):
                    _field_map.setdefault(_fn, f"{_fn}__{_new_id}")
        if _field_map:
            try:
                part_prog = _dc_rename_fields(part_prog, _field_map)
            except Exception as _exc:
                return _dc_stage_fail(
                    ctx, f"added-field remap failed: {type(_exc).__name__}: {_exc}")
            _field_rename_map.update(_field_map)
            pf2 = {_field_map.get(k, k): v for k, v in pf2.items()}
    for _pn in ("_b", "_bspec", "_c", "_changed", "_cl", "_fn", "b", "k", "part_prog", "pf2",         "unpaired_extracted_baskets", "v", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_pair_b2b_stage(ctx):
    if not ctx.get("batch_ok"): return None
    _changed, attribution, b, cid, compile_recs = (ctx.get(k) for k in ('_changed', 'attribution', 'b', 'cid', 'compile_recs'))
    part_prog, partial_facts, partials, pf2, pre_prog = (ctx.get(k) for k in ('part_prog', 'partial_facts', 'partials', 'pf2', 'pre_prog'))
    section_components, txt = (ctx.get(k) for k in ('section_components', 'txt'))
    # Field alignment: a paired basket's partial fact also lands
    # under the pre basket's field name, so reused pre conditions
    # referencing that field evaluate the new grounded fact
    # instead of the stale doc-A binding (pkg02 thresholds).
    try:
        _pre_by_id2 = {str(getattr(b, "basket_id", "") or ""): b
                       for b in pre_prog.baskets or ()}
        for _b2 in part_prog.baskets or ():
            _pb2 = _pre_by_id2.get(str(getattr(_b2, "basket_id", "") or ""))
            if _pb2 is None:
                continue
            _prefs2: set[str] = set()
            _qrefs2: set[str] = set()
            for _ex2 in (getattr(_pb2, "aggregate_cap", None),
                         getattr(_pb2, "per_item_cap", None)):
                _prefs2 |= _dc_field_refs(_ex2)
            for _ex2 in (getattr(_b2, "aggregate_cap", None),
                         getattr(_b2, "per_item_cap", None)):
                _qrefs2 |= _dc_field_refs(_ex2)
            if len(_prefs2) == 1 and len(_qrefs2) == 1:
                _fp2 = next(iter(_prefs2))
                _fq2 = next(iter(_qrefs2))
                if _fp2 != _fq2 and _fq2 in pf2 and _fp2 not in pf2:
                    pf2[_fp2] = pf2[_fq2]
    except Exception:
        pass
    partials.append(part_prog)
    if isinstance(pf2, Mapping):
        partial_facts.update(pf2)
    mutated_texts = [txt for _r, _cid, _k, txt, _h in compile_recs]
    _rec_by_cid = {cid: _r for _r, cid, _k, _t, _h in compile_recs}
    for _comp in _changed:
        _cl = attribution.get(_comp)
        if _cl is None or _cl not in _rec_by_cid:
            continue
        _rec = _rec_by_cid[_cl]
        _doc_k = _rec.get("doc_id") or _rec.get("new_doc_id") or ""
        _sec_k = _rec.get("section_id") or _rec.get("new_section_id") or ""
        _keys = {_cl, _cl.split("#", 1)[-1],
                 f"{_doc_k}#{_sec_k}" if _doc_k and _sec_k else "",
                 str(_sec_k)}
        for skey in _keys:
            if not skey:
                continue
            slot = section_components.setdefault(skey, [])
            if _comp not in slot:
                slot.append(_comp)
    for _pn in ("_cid", "_cl", "_comp", "_k", "_r", "_rec", "_t", "b", "cid", "mutated_texts",         "slot", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_splice_stage(ctx):
    _field_rename_map, attribution, clause_ids, deleted_clause_ids, deleted_old_texts = (ctx.get(k) for k in ('_field_rename_map', 'attribution', 'clause_ids', 'deleted_clause_ids', 'deleted_old_texts'))
    deleted_records, facts_after, k, new_map, old_map = (ctx.get(k) for k in ('deleted_records', 'facts_after', 'k', 'new_map', 'old_map'))
    partial_facts, partials, pre_facts_env, pre_prog, records = (ctx.get(k) for k in ('partial_facts', 'partials', 'pre_facts_env', 'pre_prog', 'records'))
    section_components, skipped_clauses, v = (ctx.get(k) for k in ('section_components', 'skipped_clauses', 'v'))
    post_prog, splice_info = synthesize_delta_pair(pre_prog, partials, deleted_records,
                                        deleted_old_texts,
                                        pre_facts=pre_facts_env)
    for _drec, clause_id in zip(deleted_records, deleted_clause_ids):
        _dkeys = {clause_id, clause_id.split("#", 1)[-1],
                  str(_drec.get("section_id") or _drec.get("old_section_id") or "")}
        _ddoc = _drec.get("doc_id") or _drec.get("old_doc_id") or ""
        _dsec = _drec.get("section_id") or _drec.get("old_section_id") or ""
        if _ddoc and _dsec:
            _dkeys.add(f"{_ddoc}#{_dsec}")
        for _dkey in _dkeys:
            if not _dkey:
                continue
            slot = section_components.setdefault(_dkey, [])
            for _rk in ("removed_baskets", "removed_exceptions",
                        "removed_conditions", "removed_windows"):
                for x in splice_info.get(_rk) or []:
                    if x not in slot:
                        slot.append(x)

    # Post facts inherit the pre envelope (unchanged-clause bindings such
    # as a sibling basket cap stay resolvable), then partial-override.
    facts_after_merged: dict[str, Any] = dict(pre_facts_env)
    facts_after_merged.update(partial_facts)
    if isinstance(facts_after, Mapping):
        facts_after_merged.update(
            {_field_rename_map.get(k, k): v
             for k, v in facts_after.items()})
    # Guard join keys: fill missing old/new verbatims from resolved
    # clause texts (locator records normally carry them already).
    for rec in records:
        kind_r = str(rec.get("kind") or "").lower()
        if kind_r == "modified":
            if not rec.get("old_verbatim"):
                rec["old_verbatim"] = _dc_verbatim_of(
                    _dc_resolve_text(rec, old_map, new_side=False) or "", old_map)
            if not rec.get("new_verbatim"):
                rec["new_verbatim"] = _dc_verbatim_of(
                    _dc_resolve_text(rec, new_map, new_side=True) or "", new_map)
        elif kind_r == "added" and not rec.get("new_verbatim"):
            rec["new_verbatim"] = _dc_verbatim_of(
                _dc_resolve_text(rec, new_map, new_side=True) or "", new_map)
        elif kind_r == "deleted" and not rec.get("old_verbatim"):
            rec["old_verbatim"] = _dc_verbatim_of(
                _dc_resolve_text(rec, old_map, new_side=False) or "", old_map)
    # Guard locator view: clauses that produced no components (amount-less
    # skips, deletions matching nothing) carry pre components over by
    # splice construction, so they cannot appear in the component
    # partition; they stay reported via skipped/deleted fields above.
    _removed_any = bool(splice_info.get("removed_baskets")
                        or splice_info.get("removed_exceptions")
                        or splice_info.get("removed_conditions")
                        or splice_info.get("removed_windows"))
    # Clauses that produced no components carry pre components over by
    # splice construction and cannot appear in the component partition:
    # a restated-definitions clause whose amounts all deduped into a
    # sibling clause's basket (pkg01 Section 1.1) must not fail the
    # guard join. Coverage = partial attribution or a non-empty
    # section_components slot under this clause id (bare or doc#sec).
    _covered_clause_ids = set(attribution.values())
    _covered_keys = {k for k, v in section_components.items() if v}
    guard_records = []
    for rec, cid in zip(records, clause_ids):
        if cid in skipped_clauses:
            continue
        if str(rec.get("kind") or "").lower() == "deleted" and not _removed_any:
            continue
        _bare_cid = cid.split("#")[-1]
        if cid not in _covered_clause_ids \
                and _bare_cid not in _covered_clause_ids \
                and cid not in _covered_keys \
                and _bare_cid not in _covered_keys:
            continue
        guard_records.append(rec)
    # F2b attestation: inherited facts (pre envelope, not overridden by
    # partials or caller facts_after) whose every referencing AFTER
    # component is splice-reused (locator-unchanged). The guard accepts
    # old-doc union grounding only for these names.
    _attested: list[str] = []
    try:
        _reused_comps = set()
        for _rk in ("reused_baskets", "reused_conditions"):
            _reused_comps |= {str(x) for x in splice_info.get(_rk) or []}
        _refs: dict[str, set[str]] = {}
        for _b in post_prog.baskets or ():
            for _fn in (_dc_field_refs(getattr(_b, "aggregate_cap", None))
                        | _dc_field_refs(getattr(_b, "per_item_cap", None))):
                _refs.setdefault(_fn, set()).add(str(getattr(_b, "basket_id", "")))
        for _c in post_prog.conditions or ():
            for _fn in _dc_field_refs(getattr(_c, "expr", None)):
                _refs.setdefault(_fn, set()).add(str(getattr(_c, "condition_id", "")))
        _caller_override = facts_after if isinstance(facts_after, Mapping) else {}
        for _fn in list(pre_facts_env):
            if _fn in partial_facts or _fn in _caller_override:
                continue
            if _fn not in _refs:
                # Inherited fact whose referencing components all left
                # with the splice (e.g. deleted basket cap): not part of
                # the after program, never attested, must not ground-fail.
                facts_after_merged.pop(_fn, None)
        for _fn in pre_facts_env:
            if _fn in partial_facts or _fn in _caller_override:
                continue
            _r = _refs.get(_fn) or set()
            if _r and _r <= _reused_comps:
                _attested.append(str(_fn))
    except Exception:
        _attested = []
    for _pn in ("_attested", "_fn", "_r", "_rk", "cid", "facts_after_merged", "guard_records", "post_prog",         "splice_info", "x", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_guard_join_stage(ctx):
    facts_after_merged, _od, _r, _raw, attribution = (ctx.get(k) for k in ('facts_after_merged', '_od', '_r', '_raw', 'attribution'))
    b, before_program, cid, clause_ids, facts_before = (ctx.get(k) for k in ('b', 'before_program', 'cid', 'clause_ids', 'facts_before'))
    kw, old_map, pre_env, pre_facts_env, pre_prog = (ctx.get(k) for k in ('kw', 'old_map', 'pre_env', 'pre_facts_env', 'pre_prog'))
    r, records, section_components, shared_kw, splice_info = (ctx.get(k) for k in ('r', 'records', 'section_components', 'shared_kw', 'splice_info'))
    x = ctx.get('x')
    try:
        _clause_old_texts: dict[str, str] = {}
        for _rec, _cid in zip(records, clause_ids):
            if str(_rec.get("kind") or "").lower() == "added":
                continue
            _t = _dc_resolve_text(_rec, old_map, new_side=False)
            if _t:
                _clause_old_texts[_cid] = _t
        _covered_secs = {
            str(_r.get("section_id") or _r.get("old_section_id") or "")
            for _r in records}
        for _did2, _ddoc2 in old_map.items():
            for _cn2, _entry2 in _section_map(_ddoc2).items():
                _lab2 = str(_entry2.get("section_id") or "")
                _uid2 = f"{_did2}#{_lab2}"
                if _lab2 in _covered_secs or _uid2 in _clause_old_texts:
                    continue
                _t2 = _entry2.get("text") or ""
                if _t2:
                    _clause_old_texts[_uid2] = _t2
        _unchanged_ids: list[str] = []
        if isinstance(_raw, Mapping):
            for _x in _raw.get("unchanged_section_ids") or ():
                if isinstance(_x, str) and _x not in _unchanged_ids:
                    _unchanged_ids.append(_x)
            _part = _raw.get("partition") if isinstance(_raw.get("partition"), Mapping) else {}
            for _x in _part.get("unchanged") or ():
                if isinstance(_x, str) and _x not in _unchanged_ids:
                    _unchanged_ids.append(_x)
        for _uid in _unchanged_ids:
            if _uid in _clause_old_texts:
                continue
            _udoc, _sep, _usec = str(_uid).partition("#")
            _t = _dc_section_text(old_map, _udoc or None, _usec or str(_uid))
            if _t:
                _clause_old_texts[str(_uid)] = _t
        if _clause_old_texts:
            _pre_attr, _pre_prov = _dc_attribution(
                pre_prog, pre_facts_env, _clause_old_texts)
            _rec_by_cid_all = {cid: r for r, cid in zip(records, clause_ids)}
            _deleted_cids = {
                cid for r, cid in zip(records, clause_ids)
                if str(r.get("kind") or "").lower() == "deleted"}
            _removed_all = set()
            for _rk in ("removed_baskets", "removed_exceptions",
                        "removed_conditions", "removed_windows"):
                _removed_all |= {str(x) for x in splice_info.get(_rk) or []}
            for _comp, _cl in _pre_attr.items():
                if _cl in _deleted_cids and _comp not in _removed_all:
                    continue
                _keys2 = {_cl, _cl.split("#", 1)[-1]}
                _r2 = _rec_by_cid_all.get(_cl)
                if _r2 is not None:
                    _dk = _r2.get("doc_id") or _r2.get("old_doc_id") or ""
                    _sk = _r2.get("section_id") or _r2.get("old_section_id") or ""
                    if _dk and _sk:
                        _keys2.add(f"{_dk}#{_sk}")
                    if _sk:
                        _keys2.add(str(_sk))
                for _k2 in _keys2:
                    if not _k2:
                        continue
                    _slot = section_components.setdefault(_k2, [])
                    if _comp not in _slot:
                        _slot.append(_comp)
    except Exception:
        pass
    # A2 redline pre-facts injection: for each locator redline pair, make
    # sure facts_before carries the struck-old binding (value + struck
    # verbatim, after-doc id) under the mutated basket's cap field name
    # so the guard redline path can ground it via the after-doc spans.
    try:
        _fb_injected = dict(pre_facts_env)
        if isinstance(facts_before, Mapping):
            _fb_injected.update(facts_before)
        _pre_baskets_by_id = {
            str(getattr(b, "basket_id", "")): b for b in pre_prog.baskets or ()}
        for _rec, _cid in zip(records, clause_ids):
            for _nd in _rec.get("numeric_deltas") or ():
                if not isinstance(_nd, Mapping) or _nd.get("provenance") != "redline":
                    continue
                _struck_verb = str(_nd.get("struck_old_verbatim")
                                  or _nd.get("old_verbatim") or "")
                _old_val = _nd.get("old_value")
                if not _struck_verb or not isinstance(_old_val, (int, float)):
                    continue
                _fnames: set[str] = set()
                for _comp, _cl in attribution.items():
                    if _cl != _cid:
                        continue
                    _bspec = _pre_baskets_by_id.get(str(_comp))
                    if _bspec is not None:
                        _fnames |= _dc_field_refs(getattr(_bspec, "aggregate_cap", None))
                        _fnames |= _dc_field_refs(getattr(_bspec, "per_item_cap", None))
                _rec_old_text = _dc_resolve_text(
                    _rec, old_map, new_side=False) or ""
                for _fn in sorted(_fnames):
                    _existing = _fb_injected.get(_fn)
                    _ev = str(_existing.get("verbatim") or "") \
                        if isinstance(_existing, Mapping) else ""
                    if _ev and _struck_verb in _ev:
                        continue
                    _ev_val = _dc_fact_num(_existing)
                    if _ev and _rec_old_text \
                            and _norm_text(_ev) in _norm_text(_rec_old_text) \
                            and (_ev_val is None or _ev_val < float(_old_val)):
                        # The existing binding is this clause's own fact
                        # (its sentence lives in the clause's old text at a
                        # lower predecessor amount): inject the struck-old
                        # value over it -- that is the redline's
                        # before-state. Higher-valued bindings from other
                        # baskets swept into a giant container clause
                        # (misattribution) are preserved untouched.
                        pass
                    elif _ev and any(
                            grounding.locate(_ev, _od.pages, exact=True)
                            for _od in old_map.values()):
                        continue
                    _fb_injected[_fn] = {
                        "value": f"${float(_old_val):,.0f}",
                        "verbatim": _struck_verb,
                        "doc_id": _nd.get("old_doc_id") or _rec.get("new_doc_id") or "",
                    }
        if _fb_injected:
            call_kw_facts_before = _fb_injected
        else:
            call_kw_facts_before = None
    except Exception:
        call_kw_facts_before = None
    before_arg = pre_env if (pre_env is not None
                             and getattr(pre_env, "program", None) is not None) \
        else (before_program if before_program is not None else pre_prog)
    call_kw = {**shared_kw, **kw}
    _fb_final = dict(pre_facts_env)
    if isinstance(facts_before, Mapping):
        _fb_final.update(facts_before)
    if call_kw_facts_before:
        _fb_final.update(call_kw_facts_before)
    if _fb_final:
        call_kw["facts_before"] = _dc_align_doc_ids(_fb_final, old_map)
    call_kw["facts_after"] = facts_after_merged or call_kw.get("facts_after")
    for _pn in ("_did2", "_part", "_rec", "_uid", "_x", "before_arg", "call_kw", "cid", "x", ):
        if _pn in locals():
            ctx[_pn] = locals()[_pn]
    return None


def _dc_final_stage(ctx):
    _attested, _det_fallbacks, _diff_program, _enrich, _raw = (ctx.get(k) for k in ('_attested', '_det_fallbacks', '_diff_program', '_enrich', '_raw'))
    attribution, attribution_provenance, before_arg, before_program, call_kw = (ctx.get(k) for k in ('attribution', 'attribution_provenance', 'before_arg', 'before_program', 'call_kw'))
    cid, cl, clause_ids, cost_spent, deleted_component_ids = (ctx.get(k) for k in ('cid', 'cl', 'clause_ids', 'cost_spent', 'deleted_component_ids'))
    explicit_locator, guard_records, locator_source, mutated_texts, new_map = (ctx.get(k) for k in ('explicit_locator', 'guard_records', 'locator_source', 'mutated_texts', 'new_map'))
    old_map, paired_baskets, post_compilations, post_prog, pre_compilations = (ctx.get(k) for k in ('old_map', 'paired_baskets', 'post_compilations', 'post_prog', 'pre_compilations'))
    pre_env, pre_prog, records, rounds_after, rounds_before = (ctx.get(k) for k in ('pre_env', 'pre_prog', 'records', 'rounds_after', 'rounds_before'))
    section_components, skipped_clauses, splice_info, unpaired_extracted_baskets, x = (ctx.get(k) for k in ('section_components', 'skipped_clauses', 'splice_info', 'unpaired_extracted_baskets', 'x'))
    if isinstance(explicit_locator, Mapping) \
            and "checked_section_ids" in explicit_locator \
            and isinstance(explicit_locator.get("partition"), Mapping):
        _locator_env: Any = {**explicit_locator, "deltas": guard_records}
    else:
        _part: dict[str, list[str]] = {
            "modified": [], "added": [], "deleted": [], "unchanged": []}
        _checked_env: list[str] = []
        _dropped_ids_env: list[str] = []
        if isinstance(_raw, Mapping):
            _dropped_ids_env = [
                str(x) for x in (_raw.get("dropped_section_ids") or ())
                if isinstance(x, str)]
        for _rec in guard_records:
            _k = str(_rec.get("kind") or "").lower()
            _lid = str(_rec.get("partition_id") or "").strip()
            if not _lid:
                _ldoc = _rec.get("doc_id") or _rec.get("new_doc_id") \
                    or _rec.get("old_doc_id") or ""
                _lsec = _rec.get("section_id") or _rec.get("new_section_id") \
                    or _rec.get("old_section_id") or ""
                _lid = f"{_ldoc}#{_lsec}".strip("#")
            if _k in _part and _lid and _lid not in _part[_k]:
                _part[_k].append(_lid)
            if _lid and _lid not in _checked_env:
                _checked_env.append(_lid)
        _unchanged_env: list[str] = []
        if isinstance(_raw, Mapping):
            _unchanged_env = [
                str(x) for x in (_raw.get("unchanged_section_ids") or ())
                if isinstance(x, str)]
            _raw_part = _raw.get("partition") \
                if isinstance(_raw.get("partition"), Mapping) else {}
            for _x in _raw_part.get("unchanged") or ():
                if isinstance(_x, str) and _x not in _unchanged_env:
                    _unchanged_env.append(_x)
        for _uid in _unchanged_env:
            if _uid in section_components \
                    or _uid.split("#")[-1] in section_components:
                if _uid not in _part["unchanged"]:
                    _part["unchanged"].append(_uid)
                if _uid not in _checked_env:
                    _checked_env.append(_uid)
        for _did2 in _dropped_ids_env:
            if _did2 not in _checked_env:
                _checked_env.append(_did2)
        _locator_env = {
            "deltas": guard_records,
            "partition": _part,
            "checked_section_ids": _checked_env,
            "dropped_section_ids": _dropped_ids_env,
            "dropped_ungrounded": len(_dropped_ids_env),
            "ungrounded_dropped": len(_dropped_ids_env),
        }
    call_kw["attested_inherited_facts"] = _attested
    for _ak in ("derived_specs", "tables_reconciliation"):
        if call_kw.get(_ak) is None:
            _src = pre_env if pre_env is not None else before_program
            _av = getattr(_src, _ak, None) if _src is not None else None
            if _av is not None:
                call_kw[_ak] = _av
    res = _diff_program(
        before_arg, post_prog, locator=_locator_env,
        section_components=section_components,
        deleted_component_ids=(list(deleted_component_ids or [])
                               + list(splice_info.get("removed_baskets") or [])
                               + list(splice_info.get("removed_exceptions") or [])
                               + list(splice_info.get("removed_conditions") or [])
                               + list(splice_info.get("removed_windows") or [])),
        docs_before=dict(old_map), docs_after=dict(new_map),
        proposer_inputs=list(mutated_texts),
        mutated_texts=list(mutated_texts),
        unchanged_texts=[],
        **call_kw)
    return _enrich(
        res, source="docs", locator_source=locator_source,
        program_before=pre_prog, program_after=post_prog,
        before_program=before_arg, after_program=post_prog,
        facts_before=call_kw.get("facts_before"),
        facts_after=call_kw.get("facts_after"),
        mutated_clauses=len(records), mutated_clause_ids=clause_ids,
        llm_calls=rounds_before + rounds_after,
        proposer_calls_before=rounds_before,
        proposer_calls_after=rounds_after,
        pre_compilations=pre_compilations,
        post_compilations=post_compilations,
        cost_usd=round(cost_spent, 6),
        solver_cost_usd=0.0,
        section_components=section_components,
        splice=splice_info,
        reused_baskets=splice_info.get("reused_baskets"),
        replaced_baskets=splice_info.get("replaced_baskets"),
        added_baskets=splice_info.get("added_baskets"),
        removed_baskets=splice_info.get("removed_baskets"),
        attested_inherited_facts=_attested,
        attribution={
            cid: {"clause_id": cl,
                  "provenance": attribution_provenance.get(cid, "")}
            for cid, cl in attribution.items()},
        paired_baskets=paired_baskets,
        unpaired_extracted_baskets=unpaired_extracted_baskets,
        skipped_no_amount_clauses=skipped_clauses,
        det_fallbacks=list(_det_fallbacks))
