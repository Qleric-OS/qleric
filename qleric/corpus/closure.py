from __future__ import annotations
"""Corpus closure: key variants, page picking, and cross-document expansion."""

import os
import re
from typing import Any, Callable, Sequence

from .. import grounding
from ..ingest.types import Document, Page
from ..layout.graph import (
    _ATTACHABLE_KINDS,
    _ATTACHED_HEAD_RE,
    _ATTACHED_PROSE_VERBS_RE,
    _STEM5_RE,
    _TOC_LINE_RE,
    _TOC_PAGE_RE,
    _TOKEN_EXTRACT_RE,
    DocumentGraph,
    ExternalGap,
    _canon_bare,
    _canon_nid,
    _extract_typed_refs,
    _norm_ws,
    build_graph,
    expand_dependency_closure,
)
from ..layout.tree import SectionNode, iter_nodes
from .patches import _canon_sec_id, _extract_section_patches
from .types import (
    VALID_ROLES,
    _QUALIFIER_RE,
    _ORDINAL_PREFIX_RE,
    _CORPUS_ATTACH_HEAD_RE,
    _AMENDED_HEAD_RE,
    _PROSE_LEAD_RE,
    _FILENAME_ATTACH_RE,
    _FILENAME_STOP_TOKS,
    _ROLE_AMD_RE,
    _ROLE_SUPP_RE,
    _SUPERSESSION_RE,
    _PATCH_TRIGGER_RE,
    _ORDINAL_WORDS,
    _REV_NUM_RE,
    _FILE_REV_RE,
    _MONTHS,
    _ISO_DATE_RE,
    _MDY_TEXT_DATE_RE,
    _DMY_TEXT_DATE_RE,
    _SUBTITLE_STOP,
    _WORD4_RE,
    AttachmentIdentity,
    ResolvedGapEdge,
    CorpusExternalGap,
    CrossDocOverrideEdge,
    CorpusDoc,
    CorpusGraph,
    _canon_ref_pair,
    _verify_line_in_doc,
    _first_grounded_line,
    _extract_date_iso,
    _extract_revision_number,
    _extract_filename_identity,
)


def _node_key_variants(nid: str) -> set[str]:
    cn = _canon_nid(nid)
    if not cn:
        return set()
    out = {cn}
    bare = _canon_bare(cn)
    if bare:
        out.add(bare)
        if "." in bare:
            out.add(bare.rsplit(".", 1)[0])
    return out


def _pick_attachment_pages(doc: Document, start_page: int, query_terms: Sequence[str]) -> list[Page]:
    if not doc.pages:
        return []
    q_words = {
        w for qt in query_terms for w in _WORD4_RE.findall(str(qt).lower())
        if w not in _SUBTITLE_STOP
    }
    by_num = {p.number: p for p in doc.pages}
    ranked: list[tuple[int, int, Page]] = []
    for idx, pg in enumerate(doc.pages):
        txt_low = (pg.text or "").lower()
        hits = sum(1 for w in q_words if w in txt_low) if q_words else 0
        is_start = 1 if pg.number == start_page else 0
        ranked.append((hits, is_start, pg))
    ranked.sort(key=lambda t: (t[0], t[1], -t[2].number), reverse=True)
    if start_page in by_num and ranked and ranked[0][2].number != start_page:
        # Include start page right after highest-scoring hit page if budget allows
        return [ranked[0][2], by_num[start_page], *[r[2] for r in ranked[1:] if r[2].number != start_page]]
    return [r[2] for r in ranked]


def _closure_pull_edge(edge: ResolvedGapEdge, depth: int, ctx: dict[str, Any]) -> None:
    corpus = ctx["corpus"]; clean = ctx["clean"]; max_chars = ctx["max_chars"]
    max_depth = ctx["max_depth"]; query_terms = ctx["query_terms"]
    _used = ctx["used_fn"]; _emit = ctx["emit_fn"]
    pulled_resolved = ctx["pulled_resolved"]
    if (max_chars - _used()) < 60:
        return
    # Check whether target attachment itself was superseded by a newer Amended attachment
    tgt_cdoc = corpus.docs.get(edge.target_doc_id)
    if tgt_cdoc is None:
        return
    superseded_by = [
        ov for ov in corpus.overrides_targeting_doc.get(edge.target_doc_id, ())
        if ov.kind == "attachment_override" and ov.source_doc_id in corpus.docs
    ]
    eff_edge = edge
    if superseded_by and depth < max_depth:
        ov = superseded_by[-1]
        sup_doc = corpus.docs[ov.source_doc_id]
        sup_att = next(
            (a for a in sup_doc.attachments if a.kind == edge.ref_kind and a.token == edge.ref_token),
            None,
        )
        if sup_att is not None:
            eff_edge = ResolvedGapEdge(
                citing_doc_id=edge.citing_doc_id,
                source_node_id=edge.source_node_id,
                citing_page=edge.citing_page,
                citing_verbatim=edge.citing_verbatim,
                ref=sup_att.ref,
                ref_kind=sup_att.kind,
                ref_token=sup_att.token,
                target_doc_id=sup_att.doc_id,
                target_node_id=sup_att.node_id,
                target_page=sup_att.page_number,
                target_verbatim=sup_att.verbatim,
                match_source=sup_att.match_source,
                confidence="high" if sup_att.match_source != "filename" else "medium",
            )
            tgt_cdoc = sup_doc
    t_doc = tgt_cdoc.doc
    t_node = tgt_cdoc.graph.nodes_by_canon.get(_canon_nid(eff_edge.target_node_id))
    emitted = False
    if t_node is not None and not eff_edge.target_node_id.startswith("Page "):
        body = t_node.full_body() or eff_edge.target_verbatim
        title = _norm_ws(clean(t_node.title or ""))
        full = f"{title}: {body}" if title and title.lower() not in body.lower() else body
        if _emit(
            eff_edge.target_doc_id,
            eff_edge.target_page,
            "CrossRef",
            eff_edge.ref,
            full,
            eff_edge.target_verbatim,
        ):
            emitted = True
    else:
        for pg in _pick_attachment_pages(t_doc, eff_edge.target_page, query_terms):
            if (max_chars - _used()) < 60:
                break
            v_line = None
            for raw_ln in (pg.text or "").splitlines():
                cand_v = _verify_line_in_doc(raw_ln.strip(), [pg], t_doc.pages)
                if cand_v:
                    v_line = cand_v
                    break
            if not v_line:
                continue
            if _emit(
                eff_edge.target_doc_id,
                pg.number,
                "CrossRef",
                eff_edge.ref,
                pg.text or "",
                v_line,
            ):
                emitted = True
            break  # one top-ranked page per attachment unless needed
    if emitted:
        pulled_resolved.append(eff_edge)
        # Hop 2: follow further resolved gaps inside the target attachment if budget remains
        if depth + 1 <= max_depth:
            for sub_edge in corpus.resolved_by_doc.get(eff_edge.target_doc_id, ()):
                if (max_chars - _used()) < 60:
                    break
                _closure_pull_edge(sub_edge, depth + 1, ctx)


def expand_corpus_closure(
    corpus: CorpusGraph,
    doc_id: str,
    seed_node_ids: Sequence[str],
    *,
    seed_texts: Sequence[str] = (),
    seen_node_ids: set[str] | None = None,
    clean: Callable[[str], str] = lambda s: s,
    max_chars: int = 4500,
    max_def_chars: int | None = None,
    already_norm_ctx: str = "",
    query_terms: Sequence[str] = (),
    max_depth: int = 2,
    def_depth: int = 5,
) -> dict[str, Any]:
    """Expand cycle-safe cross-document dependency closure over overrides and resolved attachments."""
    if doc_id not in corpus.docs:
        raise KeyError(f"doc_id {doc_id!r} not in CorpusGraph")
    cdoc = corpus.docs[doc_id]
    doc_resolved = corpus.resolved_by_doc.get(doc_id, [])
    doc_unresolved = corpus.unresolved_by_doc.get(doc_id, [])
    doc_cross_ov = corpus.overrides_targeting_doc.get(doc_id, [])

    has_cross_signals = bool(doc_resolved or doc_cross_ov)
    intra_budget = max(200, max_chars // 2) if has_cross_signals else max_chars
    intra = expand_dependency_closure(
        cdoc.graph,
        seed_node_ids,
        seed_texts=seed_texts,
        seen_node_ids=seen_node_ids,
        clean=clean,
        max_chars=intra_budget,
        max_def_chars=max_def_chars,
        already_norm_ctx=already_norm_ctx,
        query_terms=query_terms,
        max_depth=max_depth,
        def_depth=def_depth,
    )

    intra_entries = list(intra["entries"])
    used_chars = sum(len(e[2]) for e in intra_entries)
    cross_doc_entries: list[dict[str, Any]] = []
    pulled_resolved: list[ResolvedGapEdge] = []
    seen_cross_keys: set[tuple[str, str, int, str]] = set()
    low_ctx = (already_norm_ctx or "").lower()

    active_variants: set[str] = set()
    for sid in list(seed_node_ids) + list(intra["hops"]):
        active_variants |= _node_key_variants(sid)

    search_blobs = [*seed_texts, *(e[2] for e in intra_entries)]
    cited_pairs: set[tuple[str, str]] = set()
    for blob in search_blobs:
        for rk, rtok in _extract_typed_refs(blob):
            if rk in _ATTACHABLE_KINDS and rtok:
                cited_pairs.add((rk, rtok))

    q_stems = {
        w[:5] for w in _STEM5_RE.findall(" ".join(str(t) for t in query_terms).lower())
        if w not in _SUBTITLE_STOP
    }

    def _emit_cross(
        tgt_doc_id: str,
        page_num: int,
        tag: str,
        label: str,
        body_text: str,
        verbatim_line: str,
    ) -> bool:
        nonlocal used_chars, low_ctx
        rem = max_chars - used_chars
        if rem < 60:
            return False
        ckey = (tgt_doc_id, label, page_num, tag)
        if ckey in seen_cross_keys:
            return False
        cleaned = _norm_ws(clean(body_text or ""))
        if not cleaned or len(cleaned) < 8:
            return False
        entry = f"[Doc {tgt_doc_id} Page {page_num} {tag} {label}] {cleaned}"
        if len(entry) > rem:
            entry = entry[:rem].rsplit(" ", 1)[0].strip()
        if len(entry) < 30:
            return False
        seen_cross_keys.add(ckey)
        used_chars += len(entry)
        low_ctx += "\n" + cleaned.lower()
        cross_doc_entries.append({
            "kind": tag.lower(),
            "doc_id": tgt_doc_id,
            "page_number": page_num,
            "label": label,
            "text": entry,
            "verbatim": verbatim_line,
        })
        return True

    # 1. Cross-doc section patches & doc supersession overrides targeting doc_id
    for ov in doc_cross_ov:
        if (max_chars - used_chars) < 60:
            break
        src_cdoc = corpus.docs.get(ov.source_doc_id)
        if src_cdoc is None:
            continue
        matched = False
        if ov.kind == "section_patch" and ov.target_section_id:
            if not active_variants or (_node_key_variants(ov.target_section_id) & active_variants):
                matched = True
        elif ov.kind == "doc_supersession":
            if q_stems:
                scan_blob = " ".join((p.text or "")[:1500] for p in src_cdoc.doc.pages[:2])
                ov_stems = {w[:5] for w in _STEM5_RE.findall(scan_blob.lower())}
                if q_stems & ov_stems:
                    matched = True
            else:
                matched = True
        if not matched:
            continue
        p_obj = next((p for p in src_cdoc.doc.pages if p.number == ov.source_page), None)
        body = (p_obj.text or "") if p_obj else ov.source_verbatim
        _emit_cross(
            ov.source_doc_id,
            ov.source_page,
            "CrossOverride",
            ov.target_section_id or ov.source_doc_id,
            body,
            ov.source_verbatim,
        )

    # 2. Resolved attachments cited by seed nodes, intra-doc hops, or cited texts (with depth=2 supersession follow-through)
    def _pull_edge(edge: ResolvedGapEdge, depth: int) -> None:
        _closure_pull_edge(edge, depth, {
            "corpus": corpus, "clean": clean, "max_chars": max_chars,
            "max_depth": max_depth, "query_terms": query_terms,
            "used_fn": lambda: used_chars, "emit_fn": _emit_cross,
            "pulled_resolved": pulled_resolved,
        })

    for edge in doc_resolved:
        if (max_chars - used_chars) < 60:
            break
        src_variants = _node_key_variants(edge.source_node_id)
        hit_by_node = bool(active_variants and (src_variants & active_variants))
        hit_by_ref = (edge.ref_kind, edge.ref_token) in cited_pairs
        # Include Page-N cited refs directly if seed nodes didn't filter or matched citing page
        if not active_variants and not cited_pairs:
            hit_by_node = True
        if hit_by_node or hit_by_ref:
            _pull_edge(edge, 1)

    # 3. Cross-instrument recursive defined-term unrolling (depth-bounded, cycle-safe).
    # Merges defined terms across every room instrument so chains spanning peer
    # attachments (A -> B -> Schedule C -> D) unroll up to def_depth hops.
    cross_defs: list[str] = []
    if def_depth > 0 and (max_chars - used_chars) >= 60:
        merged_defs: dict[str, tuple[str, Any]] = {}
        for cand_id in corpus.ordered_doc_ids:
            cand_graph = corpus.docs[cand_id].graph
            for tnorm, dt in (cand_graph.definitions or {}).items():
                if tnorm not in merged_defs:
                    merged_defs[tnorm] = (cand_id, dt)
        # Prefer the target instrument's own wording when a term repeats.
        for tnorm, dt in (cdoc.graph.definitions or {}).items():
            merged_defs[tnorm] = (doc_id, dt)
        visited_defs = {str(t).lower() for t in intra["definitions"]}
        frontier_texts = [
            *seed_texts,
            *(e[2] for e in intra_entries),
            *(item["text"] for item in cross_doc_entries),
        ]
        for _level in range(max(1, int(def_depth))):
            if (max_chars - used_chars) < 60 or not frontier_texts:
                break
            blob = "\n".join(frontier_texts)
            if len(blob) > 12000:
                blob = blob[:12000]
            pending = [
                (tnorm, src_id, dt)
                for tnorm, (src_id, dt) in merged_defs.items()
                if tnorm not in visited_defs
            ]
            if not pending:
                break
            # Single combined scan keeps wide rooms under budget.
            alt = "|".join(
                re.escape(dt.term) for _, _, dt in sorted(pending, key=lambda p: len(p[2].term), reverse=True)
            )
            if not alt:
                break
            try:
                pat = re.compile(r"\b(?:" + alt + r")\b")
            except re.error:
                break
            by_term = {dt.term: (tnorm, src_id, dt) for tnorm, src_id, dt in pending}
            hits = [by_term[m.group(0)] for m in pat.finditer(blob) if m.group(0) in by_term]
            if not hits:
                break
            frontier_texts = []
            for tnorm, src_id, dt in hits:
                if tnorm in visited_defs:
                    continue
                visited_defs.add(tnorm)
                d_txt = _norm_ws(clean(dt.verbatim or ""))
                if not d_txt or d_txt[:70].lower() in low_ctx:
                    continue
                before = len(cross_doc_entries)
                if _emit_cross(src_id, dt.page_number, "Def", f'"{dt.term}"', d_txt, dt.verbatim or ""):
                    cross_doc_entries[before]["kind"] = "definition"
                    cross_defs.append(dt.term)
                    frontier_texts.append(d_txt)
            if not frontier_texts:
                break

    merged_entries = [*intra_entries, *(
        (item["kind"], f"{item['doc_id']}#{item['label']}", item["text"])
        for item in cross_doc_entries
    )]

    return {
        "entries": merged_entries,
        "hops": intra["hops"],
        "overrides": intra["overrides"],
        "definitions": [*intra["definitions"], *cross_defs],
        "external_gaps": [
            ExternalGap(
                ref=g.ref,
                ref_kind=g.ref_kind,
                source_id=g.source_node_id,
                citing_page=g.citing_page,
                citing_verbatim=g.citing_verbatim,
            )
            for g in doc_unresolved
        ],
        "cross_doc_entries": cross_doc_entries,
        "resolved_gaps": pulled_resolved,
        "unresolved_corpus_gaps": list(doc_unresolved),
    }
