from __future__ import annotations
"""Corpus index: attachment scan, role inference, overrides, and graph build."""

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


def _collect_doc_attachments(
    doc_id: str,
    doc: Document,
    graph: DocumentGraph,
    role_hint: str | None,
) -> tuple[list[AttachmentIdentity], str | None]:
    """Identify standalone or peer-embedded attachment declarations with verified spans."""
    found: list[AttachmentIdentity] = []
    seen_keys: set[tuple[str, str, str]] = set()
    pages_by_num = {p.number: p for p in doc.pages}

    def _record(
        kind: str,
        tok: str,
        raw_title: str,
        node_id: str,
        page_num: int,
        verb: str,
        match_source: str,
        is_amended: bool,
    ) -> None:
        key = (kind, tok, node_id)
        if key in seen_keys:
            return
        seen_keys.add(key)
        ref_disp = f"{kind.title()} {tok.upper() if len(tok) <= 4 else tok}"
        found.append(
            AttachmentIdentity(
                kind=kind,
                token=tok,
                ref=ref_disp,
                title=_norm_ws(raw_title),
                doc_id=doc_id,
                node_id=node_id,
                page_number=page_num,
                verbatim=verb,
                match_source=match_source,
                is_amended=is_amended,
            )
        )

    # 1. Non-TOC tree headings
    for node in iter_nodes(graph.tree):
        if node.level == 0:
            continue
        p_obj = pages_by_num.get(node.page_start)
        p_txt = (p_obj.text or "") if p_obj else ""
        if (
            node.page_start == node.page_end
            and _TOC_PAGE_RE.search(p_txt[:500])
            and len(_norm_ws(node.body or "")) < 40
            and not node.children
        ):
            continue
        for probe in (node.id, node.title):
            s = _norm_ws(probe)
            if not s or _TOC_LINE_RE.search(s) or _PROSE_LEAD_RE.match(s):
                continue
            m = _CORPUS_ATTACH_HEAD_RE.match(s)
            if not m:
                continue
            tail = (m.group(3) or "").strip()
            if _ATTACHED_PROSE_VERBS_RE.search(tail):
                continue
            has_body = bool(_norm_ws(node.body or "") or node.children)
            if not has_body and len(doc.pages) > 1 and _TOC_PAGE_RE.search(p_txt[:500]):
                continue
            kind, tok = m.group(1).lower(), m.group(2).lower().rstrip(".")
            tail = (m.group(3) or "").strip()
            pg_list = [p_obj] if p_obj else doc.pages
            verb = _verify_line_in_doc(node.title or s, pg_list, doc.pages) or _verify_line_in_doc(s, pg_list, doc.pages)
            if not verb:
                continue
            disp_title = node.title or s
            if not tail and node.body:
                b_lines = [bl.strip() for bl in node.body.splitlines() if bl.strip()]
                if b_lines and len(b_lines[0]) <= 90 and not _CORPUS_ATTACH_HEAD_RE.match(b_lines[0]):
                    disp_title = f"{disp_title} {b_lines[0]}"
            _record(
                kind, tok, disp_title, node.id, node.page_start,
                verb, "heading", bool(_AMENDED_HEAD_RE.search(disp_title)),
            )

    # 2. First ~35 lines of each page (captures unheaded standalone attachments & multi-page attached sections)
    page1_head_lines: list[str] = []
    for p in doc.pages:
        txt = p.text or ""
        is_toc_pg = bool(_TOC_PAGE_RE.search(txt[:500]))
        non_empty = [ln.strip() for ln in txt.splitlines() if ln.strip()][:35]
        if p.number == 1:
            page1_head_lines = non_empty
        # Check non-first pages mainly on top 6 lines to spot appended exhibits on new pages cleanly
        scan_lines = non_empty if p.number == 1 else non_empty[:8]
        for idx_ln, ln in enumerate(scan_lines):
            if len(ln) > 110 or _TOC_LINE_RE.search(ln) or _PROSE_LEAD_RE.match(ln):
                continue
            m = _CORPUS_ATTACH_HEAD_RE.match(ln)
            if not m:
                continue
            tail = (m.group(3) or "").strip()
            if is_toc_pg and not tail:
                continue
            if _ATTACHED_PROSE_VERBS_RE.search(tail):
                continue
            kind, tok = m.group(1).lower(), m.group(2).lower().rstrip(".")
            # Skip if already matched on the same page by tree node
            if any(a.kind == kind and a.token == tok and a.page_number == p.number for a in found):
                continue
            verb = _verify_line_in_doc(ln, [p], doc.pages)
            if not verb:
                continue
            disp_title = ln
            if not tail and idx_ln + 1 < len(scan_lines):
                nxt = scan_lines[idx_ln + 1]
                if len(nxt) <= 90 and not _CORPUS_ATTACH_HEAD_RE.match(nxt):
                    disp_title = f"{ln} {nxt}"
            _record(
                kind, tok, disp_title, f"Page {p.number}", p.number,
                verb, "heading", bool(_AMENDED_HEAD_RE.search(disp_title)),
            )

    # 3. Safe filename fallback (only if doc does not declare a conflicting page-1 attachment identity)
    fn_pair = _extract_filename_identity(doc_id)
    if fn_pair is not None:
        fn_kind, fn_tok = fn_pair
        p1_declared = {(a.kind, a.token) for a in found if a.page_number == 1}
        if (fn_kind, fn_tok) in p1_declared:
            return found, fn_kind
        # If page 1 explicitly heads ANOTHER attachment (e.g. "Schedule C" inside "Schedule_B.pdf"), refuse filename match
        if p1_declared:
            return found, "conflict"
        # Refuse if doc has a TOC banner or an explicit amendment title on page 1
        p1_raw = (doc.pages[0].text or "") if doc.pages else ""
        p1_head_blob = "\n".join(page1_head_lines[:6])
        if _TOC_PAGE_RE.search(p1_raw[:500]):
            return found, None
        if role_hint in ("base", "amendment", "supplement") or (
            _ROLE_AMD_RE.search(p1_head_blob) and not _AMENDED_HEAD_RE.search(p1_head_blob)
        ):
            return found, None
        pg_num, verb = _first_grounded_line(doc)
        if verb:
            is_amd = bool(_AMENDED_HEAD_RE.search(p1_head_blob) or _AMENDED_HEAD_RE.search(doc_id))
            _record(
                fn_kind, fn_tok, f"{fn_kind.title()} {fn_tok.upper()}", f"Page {pg_num}", pg_num,
                verb, "filename", is_amd,
            )
    return found, None


def _infer_role(
    doc_id: str,
    doc: Document,
    attachments: Sequence[AttachmentIdentity],
    role_hint: str | None,
) -> str:
    if role_hint in VALID_ROLES:
        return role_hint
    head_lines = [ln.strip() for ln in ((doc.pages[0].text or "") if doc.pages else "").splitlines() if ln.strip()][:8]
    head = "\n".join(head_lines)
    stem = os.path.splitext(os.path.basename(doc_id))[0]
    has_p1_attach = any(a.page_number == 1 for a in attachments)
    if has_p1_attach:
        return "attachment"
    if _ROLE_AMD_RE.search(head) or _ROLE_AMD_RE.search(stem):
        return "amendment"
    if _ROLE_SUPP_RE.search(head) or _ROLE_SUPP_RE.search(stem):
        return "supplement"
    return "base"


def _normalize_inputs(
    docs: dict[str, Document] | Sequence[tuple[Any, ...]],
) -> list[tuple[str, Document, str | None, int]]:
    items: list[tuple[str, Document, str | None, int]] = []
    if isinstance(docs, dict):
        for idx, (doc_id, doc) in enumerate(docs.items()):
            items.append((str(doc_id), doc, None, idx))
        return items
    for idx, entry in enumerate(docs):
        if len(entry) == 2:
            did, doc = entry
            items.append((str(did), doc, None, idx))
        elif len(entry) == 3:
            did, doc, hint = entry
            items.append((str(did), doc, hint, idx))
        else:
            raise ValueError(f"expected (doc_id, Document[, role_hint]) tuple, got len={len(entry)}")
    return items


def _disambiguate_candidates(
    gap: ExternalGap,
    cands: list[AttachmentIdentity],
    docs: dict[str, CorpusDoc],
    overrides_targeting_doc: dict[str, list[CrossDocOverrideEdge]],
) -> AttachmentIdentity | None:
    """Resolve multiple candidates only on explicit supersession or unique title token overlap."""
    # Check explicit attachment_override edges pointing between candidate docs
    superseded_docs: set[str] = set()
    for cand in cands:
        for ov in overrides_targeting_doc.get(cand.doc_id, ()):
            if ov.kind == "attachment_override":
                superseded_docs.add(cand.doc_id)
    active = [c for c in cands if c.doc_id not in superseded_docs]
    if len(active) == 1:
        return active[0]

    # Single explicit amended version over a non-amended version
    amended = [c for c in active if c.is_amended]
    non_amended = [c for c in active if not c.is_amended]
    if len(amended) == 1 and non_amended:
        return amended[0]

    # Unique 4+ char descriptive word overlap with citing context (e.g. "Schedule B (Pricing)" vs "(Security)")
    cite_words = {
        w for w in _WORD4_RE.findall((gap.citing_verbatim or "").lower())
        if w not in _SUBTITLE_STOP
    }
    if cite_words:
        scored: list[tuple[int, AttachmentIdentity]] = []
        for cand in active:
            tw = {
                w for w in _WORD4_RE.findall((cand.title or "").lower())
                if w not in _SUBTITLE_STOP
            }
            ov = len(cite_words & tw)
            if ov > 0:
                scored.append((ov, cand))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            if len(scored) == 1 or scored[0][0] > scored[1][0]:
                return scored[0][1]

    # Ambiguous duplicates fail closed
    return None


def _collect_cross_doc_overrides(
    ordered_ids: tuple[str, ...],
    docs: dict[str, CorpusDoc],
) -> tuple[list[CrossDocOverrideEdge], dict[str, list[CrossDocOverrideEdge]]]:
    edges: list[CrossDocOverrideEdge] = []
    targeting: dict[str, list[CrossDocOverrideEdge]] = {}
    seen_edges: set[tuple[str, str, str, str]] = set()

    def _add(edge: CrossDocOverrideEdge) -> None:
        ek = (edge.source_doc_id, edge.target_doc_id, edge.kind, edge.target_section_id)
        if ek in seen_edges:
            return
        seen_edges.add(ek)
        edges.append(edge)
        targeting.setdefault(edge.target_doc_id, []).append(edge)

    base_ids = [did for did in ordered_ids if docs[did].role == "base"]

    for pos, src_id in enumerate(ordered_ids):
        src = docs[src_id]
        prior_docs = [docs[pid] for pid in ordered_ids[:pos]]
        if not prior_docs:
            continue

        # A. Attachment supersession (e.g. "Amended and Restated Schedule B" replaces earlier "Schedule B")
        if src.role == "attachment":
            for att in src.attachments:
                if not att.is_amended:
                    continue
                for pdoc in prior_docs:
                    for patt in pdoc.attachments:
                        if patt.kind == att.kind and patt.token == att.token and pdoc.doc_id != src.doc_id:
                            _add(CrossDocOverrideEdge(
                                source_doc_id=src.doc_id,
                                target_doc_id=pdoc.doc_id,
                                kind="attachment_override",
                                op="supersedes",
                                target_section_id=att.ref,
                                source_page=att.page_number,
                                source_verbatim=att.verbatim,
                                target_page=patt.page_number,
                                target_node_id=patt.node_id,
                            ))
            continue

        if src.role not in ("amendment", "supplement"):
            continue

        # B. Document-level supersession banner on Page 1
        p1_lines = [ln.strip() for ln in ((src.doc.pages[0].text or "") if src.doc.pages else "").splitlines() if ln.strip()][:20]
        p1_blob = "\n".join(p1_lines)
        if _SUPERSESSION_RE.search(p1_blob):
            sup_line = next((ln for ln in p1_lines if _SUPERSESSION_RE.search(ln)), p1_lines[0] if p1_lines else "")
            v_sup = _verify_line_in_doc(sup_line, src.doc.pages[:1], src.doc.pages) if sup_line else None
            if v_sup:
                target_id = base_ids[0] if base_ids and base_ids[0] != src_id else prior_docs[0].doc_id
                if target_id != src_id:
                    _add(CrossDocOverrideEdge(
                        source_doc_id=src_id,
                        target_doc_id=target_id,
                        kind="doc_supersession",
                        op="supersedes",
                        target_section_id="",
                        source_page=1,
                        source_verbatim=v_sup,
                        target_page=1,
                        target_node_id="",
                    ))

        # C. Section-targeted replace/delete patches -> earlier documents
        for pg in src.doc.pages:
            txt = pg.text or ""
            if not txt or not _PATCH_TRIGGER_RE.search(txt):
                continue
            for patch in _extract_section_patches(txt):
                canon_sec = patch["canon_id"]
                if not canon_sec:
                    continue
                first_line = (patch.get("verbatim") or "").splitlines()[0].strip()
                s_verb = (
                    _verify_line_in_doc(patch["verbatim"], [pg], src.doc.pages)
                    or _verify_line_in_doc(first_line, [pg], src.doc.pages)
                )
                if not s_verb:
                    continue
                patch_targets = [d for d in prior_docs if d.role == "base"] + [
                    d for d in reversed(prior_docs) if d.role not in ("base", "attachment")
                ]
                for pdoc in patch_targets:
                    tnode = pdoc.graph.nodes_by_canon.get(canon_sec)
                    if tnode is None:
                        tnodes = pdoc.graph.bare_idx.get(_canon_bare(canon_sec), [])
                        tnode = tnodes[0] if tnodes else None
                    if tnode is not None:
                        _add(CrossDocOverrideEdge(
                            source_doc_id=src_id,
                            target_doc_id=pdoc.doc_id,
                            kind="section_patch",
                            op=str(patch.get("op") or "replace"),
                            target_section_id=tnode.id,
                            source_page=pg.number,
                            source_verbatim=s_verb,
                            target_page=tnode.page_start,
                            target_node_id=tnode.id,
                        ))
                        break

    return edges, targeting


def build_corpus_graph(
    docs: dict[str, Document] | Sequence[tuple[Any, ...]],
    *,
    use_cache: bool = True,
) -> CorpusGraph:
    """Build a deterministic, domain-free cross-document dependency & attachment graph at $0."""
    raw_items = _normalize_inputs(docs)
    if not raw_items:
        return CorpusGraph(
            docs={},
            ordered_doc_ids=(),
            attachments_index={},
            resolved_gaps=[],
            unresolved_gaps=[],
            cross_doc_overrides=[],
        )

    pre_docs: dict[str, dict[str, Any]] = {}
    role_rank = {"base": 0, "amendment": 1, "supplement": 1, "attachment": 2}

    for doc_id, doc, role_hint, caller_idx in raw_items:
        if doc_id in pre_docs:
            raise ValueError(f"duplicate doc_id in corpus: {doc_id!r}")
        g = build_graph(doc, use_cache=use_cache)
        atts, _ = _collect_doc_attachments(doc_id, doc, g, role_hint)
        role = _infer_role(doc_id, doc, atts, role_hint)
        date_iso = _extract_date_iso(doc, doc_id)
        rev_num = _extract_revision_number(doc, doc_id)
        pre_docs[doc_id] = {
            "doc": doc,
            "graph": g,
            "atts": tuple(atts),
            "role": role,
            "date_iso": date_iso,
            "rev_num": rev_num,
            "caller_idx": caller_idx,
        }

    def _sort_key(did: str) -> tuple[Any, ...]:
        info = pre_docs[did]
        rk = role_rank.get(info["role"], 3)
        is_amd = 1 if any(a.is_amended for a in info["atts"]) else 0
        rev = info["rev_num"] if info["rev_num"] is not None else 10**6
        dt = info["date_iso"] or "9999-99-99"
        return (rk, is_amd, rev, dt, info["caller_idx"])

    ordered_ids = tuple(sorted(pre_docs.keys(), key=_sort_key))

    corpus_docs: dict[str, CorpusDoc] = {}
    attachments_index: dict[tuple[str, str], list[AttachmentIdentity]] = {}
    for ord_idx, did in enumerate(ordered_ids):
        info = pre_docs[did]
        corpus_docs[did] = CorpusDoc(
            doc_id=did,
            doc=info["doc"],
            role=info["role"],
            order_index=ord_idx,
            date_iso=info["date_iso"],
            revision_number=info["rev_num"],
            attachments=info["atts"],
            graph=info["graph"],
        )
        for att in info["atts"]:
            attachments_index.setdefault((att.kind, att.token), []).append(att)

    cross_overrides, overrides_targeting = _collect_cross_doc_overrides(ordered_ids, corpus_docs)

    resolved_gaps: list[ResolvedGapEdge] = []
    unresolved_gaps: list[CorpusExternalGap] = []
    resolved_by_doc: dict[str, list[ResolvedGapEdge]] = {did: [] for did in ordered_ids}
    unresolved_by_doc: dict[str, list[CorpusExternalGap]] = {did: [] for did in ordered_ids}

    for did in ordered_ids:
        cdoc = corpus_docs[did]
        for gap in cdoc.graph.external_gaps:
            kind, tok = _canon_ref_pair(gap.ref_kind, gap.ref)
            if not kind or not tok:
                continue
            cands = [
                c for c in attachments_index.get((kind, tok), [])
                if c.doc_id != did
            ]
            # Fallback within same doc only if it was an internal ref somehow flagged — excluded cleanly here
            chosen: AttachmentIdentity | None = None
            reason = "no matching attachment in corpus"
            if len(cands) == 1:
                chosen = cands[0]
            elif len(cands) > 1:
                chosen = _disambiguate_candidates(gap, cands, corpus_docs, overrides_targeting)
                if chosen is None:
                    reason = "ambiguous attachment match"

            if chosen is not None:
                edge = ResolvedGapEdge(
                    citing_doc_id=did,
                    source_node_id=gap.source_id,
                    citing_page=gap.citing_page,
                    citing_verbatim=gap.citing_verbatim,
                    ref=gap.ref,
                    ref_kind=kind,
                    ref_token=tok,
                    target_doc_id=chosen.doc_id,
                    target_node_id=chosen.node_id,
                    target_page=chosen.page_number,
                    target_verbatim=chosen.verbatim,
                    match_source=chosen.match_source,
                    confidence="medium" if chosen.match_source == "filename" else "high",
                )
                resolved_gaps.append(edge)
                resolved_by_doc[did].append(edge)
            else:
                ugap = CorpusExternalGap(
                    citing_doc_id=did,
                    source_node_id=gap.source_id,
                    citing_page=gap.citing_page,
                    citing_verbatim=gap.citing_verbatim,
                    ref=gap.ref,
                    ref_kind=kind,
                    ref_token=tok,
                    reason=reason,
                )
                unresolved_gaps.append(ugap)
                unresolved_by_doc[did].append(ugap)

    return CorpusGraph(
        docs=corpus_docs,
        ordered_doc_ids=ordered_ids,
        attachments_index=attachments_index,
        resolved_gaps=resolved_gaps,
        unresolved_gaps=unresolved_gaps,
        cross_doc_overrides=cross_overrides,
        resolved_by_doc=resolved_by_doc,
        unresolved_by_doc=unresolved_by_doc,
        overrides_targeting_doc=overrides_targeting,
    )

