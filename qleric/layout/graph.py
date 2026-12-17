"""Structural DocumentGraph DAG: cross-refs, incoming overrides, defined terms, external gaps.

Stdlib + internal ingest/layout modules only. Zero LLM calls, zero ML deps,
zero domain vocabularies. Every recorded edge, definition, and gap span is
verified against doc.pages.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Literal, Sequence

from .. import grounding
from ..ingest.types import Document, Page, doc_cache_key
from .tree import SectionNode, build_tree, iter_nodes

EdgeKind = Literal["xref", "override", "definition"]

_LEADING_TYPE_RE = re.compile(
    r"^(?:part|chapter|article|art\.?|section|sec\.?|clause|item|appendix|"
    r"schedule|exhibit|annex|addendum|attachment|paragraph|para\.?|rule|table|§+)\s*(?:no\.?\s*)?", re.I)
_REF_KINDS = (
    r"(?:sections?|sec\.?|articles?|art\.?|clauses?|items?|parts?|chapters?|paragraphs?|"
    r"para\.?|tables?|exhibits?|schedules?|appendi(?:x|ces)|annex(?:es)?|addend(?:a|ums?)|attachments?)")
_ID_TOK_PAT = r"(?:[IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*)"
_XREF_RE = re.compile(
    rf"(?i)\b({_REF_KINDS})\s+(?:No\.?\s*)?"
    rf"({_ID_TOK_PAT}(?!\w)(?:\s*(?:,|and|or|&)\s*(?:{_REF_KINDS}\s+(?:No\.?\s*)?)?{_ID_TOK_PAT}(?!\w))*)"
)
_SECT_SYM_RE = re.compile(r"§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:\([a-z0-9]{1,3}\))*)")
_TOKEN_EXTRACT_RE = re.compile(r"[IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*")
_PAREN_TAIL_RE = re.compile(r"(?:\([a-z0-9]{1,3}\))+$", re.I)

_TYPE_ALIASES = {
    "sections": "section", "sec": "section", "sec.": "section", "articles": "article",
    "art": "article", "art.": "article", "clauses": "clause", "items": "item",
    "parts": "part", "chapters": "chapter", "paragraphs": "paragraph", "para": "paragraph",
    "para.": "paragraph", "tables": "table", "exhibits": "exhibit", "schedules": "schedule",
    "appendices": "appendix", "appendix": "appendix", "annexes": "annex", "annex": "annex",
    "addenda": "addendum", "addendums": "addendum", "addendum": "addendum",
    "attachments": "attachment", "attachment": "attachment",
}
_ATTACHABLE_KINDS = frozenset({"schedule", "exhibit", "appendix", "annex", "addendum", "attachment"})
_GENERIC_BARE_KINDS = frozenset({"section", "article", "clause", "item", "part", "chapter", "paragraph", "§"})

_OVERRIDE_ACTIVE_RE = re.compile(
    r"(?i)\b(?:notwithstanding|supersedes?|overrid(?:es?|ing)|modif(?:y|ies|ied)|amends?|amended|"
    r"in\s+lieu\s+of|controls?\s+over|prevails?\s+over|carves?\s+out)\b")
_OVERRIDE_DEFER_RE = re.compile(
    r"(?i)\b(?:subject\s+to|except\s+as\s+(?:otherwise\s+)?(?:provided|set\s+forth|expressly\s+stated|"
    r"specified)\s+in|save\s+as\s+(?:provided|set\s+forth)\s+in)\b")
_LOCAL_FOREGOING_RE = re.compile(r"(?i)\bnotwithstanding\s+(?:the\s+)?(?:foregoing|above|preceding)\b")
_GLOBAL_OVERRIDE_RE = re.compile(
    r"(?i)\bnotwithstanding\s+anything(?:\s+else)?\s+to\s+the\s+contrary\s+(?:contained\s+)?"
    r"(?:herein|in\s+this\s+(?:document|instrument|writing|text))\b")

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")
_DEF_QUOTE_RE = re.compile(
    r'["“]([A-Z][A-Za-z0-9/\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9/\-]*|of|for|the|and|to|in)){0,5})["”]\s+'
    r'(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to|is\s+defined\s+as)\b')
_DEF_PAREN_RE = re.compile(r'\(\s*(?:the\s+)?["“]([A-Z][A-Za-z0-9/\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9/\-]*|of|for|the|and|to|in)){0,5})["”]\s*\)')

_DEF_STOPLIST = frozenset({
    "party", "parties", "company", "entity", "person", "persons", "document", "instrument",
    "text", "writing", "section", "article", "clause", "schedule", "exhibit", "appendix",
    "annex", "table", "state", "date", "day", "days", "month", "months", "year", "years",
    "time", "term", "terms", "period", "amount", "amounts", "fee", "fees", "cost", "costs",
    "notice", "notices", "law", "laws", "court", "courts", "information", "services",
    "product", "products", "rights", "obligations", "purpose", "affiliate", "affiliates",
    "parent", "subsidiary", "subsidiaries", "business", "order", "group",
})
_ROMAN_ONLY_RE = re.compile(r"^[IVXLC]+$")

_ATTACHED_HEAD_RE = re.compile(
    r"^\s*(Schedule|Exhibit|Appendix|Annex|Addendum|Attachment)\s+(?:No\.?\s*)?"
    r"([IVXLC]+|\d+(?:\.\d+)*|[A-Z](?:-\d+|\.\d+)*)\b(.*)$", re.I)
_TOC_LINE_RE = re.compile(r"(?:\.{3,}\s*\d+\s*$|\s{3,}\d{1,4}\s*$)")
_TOC_PAGE_RE = re.compile(r"(?i)table\s+of\s+contents")
_ATTACHED_PROSE_VERBS_RE = re.compile(
    r"(?i)\b(?:is|are|was|were|be|shall|will|may|must|has|have|had|hereto|thereof|below|above|pursuant|means|incorporated)\b")
_STATUTE_CTX_RE = re.compile(
    r"(?i)\b(?:u\.?\s*s\.?\s*c\.?|c\.?\s*f\.?\s*r\.?|pub\.?\s*l\.?|stat\.?|code|statute|regulation|"
    r"rule\s+\d|form\s+[a-z0-9]{1,3}|iso\s*\d|gaap|ifrs|irs|sec)\b|\b(?:act)\s+of\s+\d{4}\b")
_PUBLIC_SCHED_TOK_RE = re.compile(r"^(?:13[dg]|14[ac]|to|k-1)$", re.I)
_STEM5_RE = re.compile(r"[a-z]{5,}")


@dataclass(frozen=True)
class GraphEdge:
    source_id: str
    target_id: str
    kind: EdgeKind
    page_number: int
    verbatim: str
    term: str = ""


@dataclass
class DefinedTerm:
    term: str
    term_norm: str
    node_id: str
    page_number: int
    verbatim: str
    doc_freq: int = 0


@dataclass(frozen=True)
class ExternalGap:
    ref: str
    ref_kind: str
    source_id: str
    citing_page: int
    citing_verbatim: str

    def to_dict(self) -> dict[str, Any]:
        return {"ref": self.ref, "ref_kind": self.ref_kind, "source_id": self.source_id,
            "citing_page": self.citing_page, "citing_verbatim": self.citing_verbatim}


@dataclass
class DocumentGraph:
    tree: SectionNode
    typed_idx: dict[str, list[SectionNode]] = field(default_factory=dict)
    bare_idx: dict[str, list[SectionNode]] = field(default_factory=dict)
    nodes_by_canon: dict[str, SectionNode] = field(default_factory=dict)
    outgoing: dict[str, list[GraphEdge]] = field(default_factory=dict)
    incoming_overrides: dict[str, list[GraphEdge]] = field(default_factory=dict)
    global_overrides: list[tuple[str, int, str]] = field(default_factory=list)
    definitions: dict[str, DefinedTerm] = field(default_factory=dict)
    external_gaps: list[ExternalGap] = field(default_factory=list)
    total_sections: int = 0


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _canon_nid(raw_id: str) -> str:
    return _norm_ws(raw_id).lower().rstrip(".")


def _canon_bare(raw_id: str) -> str:
    s = _LEADING_TYPE_RE.sub("", _canon_nid(raw_id)).strip()
    return s.rstrip(".")


_REF_KIND_PREFIX_RE = re.compile(rf"(?i)\b({_REF_KINDS})\s*(?:No\.?\s*)?")
_ID_BOUNDED_RE = re.compile(
    r"(?<![A-Za-z0-9])([IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*)(?![A-Za-z0-9])")


def _iter_xref_pairs(text: str) -> list[tuple[str, str]]:
    """Extract (canon_kind, canon_token) pairs without chopping words or merging distinct kinds."""
    hits: list[tuple[str, str]] = []
    pos, n, cur_kind = 0, len(text), ""
    while pos < n:
        if (km := _REF_KIND_PREFIX_RE.match(text, pos)):
            cur_kind = _TYPE_ALIASES.get(rk := km.group(1).lower(), rk.rstrip("."))
            pos = km.end()
        elif cur_kind and (tm := _ID_BOUNDED_RE.match(text, pos)):
            hits.append((cur_kind, tm.group(1).lower().rstrip(".")))
            pos = tm.end()
        else:
            pos += 1
    return hits


def _extract_typed_refs(text: str) -> list[tuple[str, str]]:
    hits = [p for m in _XREF_RE.finditer(text or "") for p in _iter_xref_pairs(m.group(0))]
    hits.extend(("§", m.group(1).lower().rstrip(".")) for m in _SECT_SYM_RE.finditer(text or ""))
    return hits


def _resolve_nodes(
    kind: str, tok: str, typed_idx: dict[str, list[SectionNode]], bare_idx: dict[str, list[SectionNode]],
) -> list[SectionNode]:
    cands_in = [tok]
    if (stripped := _PAREN_TAIL_RE.sub("", tok).strip().rstrip(".")) and stripped != tok:
        cands_in.append(stripped)
    for t in cands_in:
        tkey = f"§ {t}" if kind == "§" else f"{kind} {t}"
        if (cands := typed_idx.get(tkey)) or (kind in _GENERIC_BARE_KINDS and (cands := bare_idx.get(t))):
            return cands
    return []


def _verify_verbatim_with_page(
    span: str, node_pages: list[Page], all_pages: list[Page],
) -> tuple[str, int] | None:
    if len(s := (span or "").strip()) < 6:
        return None
    target_pages = node_pages if node_pages else all_pages
    if (loc := grounding.locate(s, target_pages, exact=True)):
        return s, int(loc["page_number"])
    # Fallback to longest exact line in span if soft line-wrapping joined across lines
    lines = [ln.strip() for ln in s.splitlines() if len(ln.strip()) >= 10]
    for ln in sorted(lines, key=len, reverse=True):
        loc = grounding.locate(ln, target_pages, exact=True)
        if loc:
            return ln, int(loc["page_number"])
    if node_pages and target_pages is node_pages and len(all_pages) <= 20:
        loc = grounding.locate(s, all_pages, exact=True)
        if loc:
            return s, int(loc["page_number"])
    return None


def _verify_verbatim(span: str, node_pages: list[Page], all_pages: list[Page]) -> str | None:
    res = _verify_verbatim_with_page(span, node_pages, all_pages)
    return res[0] if res else None


def _collect_attached_sets(tree: SectionNode, pages: Sequence[Page]) -> tuple[set[tuple[str, str]], set[str]]:
    """Collect normalized (kind, tok) and raw tok for all genuinely attached appendices/schedules."""
    attached_pairs: set[tuple[str, str]] = set()
    attached_toks: set[str] = set()

    def _add(kind: str, tok: str) -> None:
        if (t := tok.lower().rstrip(".")):
            attached_pairs.add((_TYPE_ALIASES.get(k := kind.lower(), k.rstrip(".")), t))
            attached_toks.add(t)

    pages_by_num = {p.number: p for p in pages}
    for node in iter_nodes(tree):
        if node.level == 0:
            continue
        title_s = node.title or ""
        id_s = node.id or ""
        if _TOC_LINE_RE.search(title_s) or _TOC_LINE_RE.search(id_s):
            continue
        p_txt = (pages_by_num[node.page_start].text or "") if node.page_start in pages_by_num else ""
        if (node.page_start == node.page_end and _TOC_PAGE_RE.search(p_txt[:500])
                and len(_norm_ws(node.body or "")) < 40 and not node.children):
            continue
        for probe in (id_s, title_s):
            m = _ATTACHED_HEAD_RE.match(_norm_ws(probe))
            if m and (_norm_ws(node.body or "") or node.children or not _TOC_LINE_RE.search(probe)):
                _add(m.group(1), m.group(2))

    for p in pages:
        txt = p.text or ""
        is_toc_page = bool(_TOC_PAGE_RE.search(txt[:500]))
        for raw_ln in txt.splitlines():
            ln = raw_ln.strip()
            if not ln or len(ln) > 95 or _TOC_LINE_RE.search(ln):
                continue
            if not (m := _ATTACHED_HEAD_RE.match(ln)):
                continue
            tail = (m.group(3) or "").strip()
            if (is_toc_page and not tail) or _ATTACHED_PROSE_VERBS_RE.search(tail):
                continue
            _add(m.group(1), m.group(2))
    return attached_pairs, attached_toks


def _is_statutory_ref(text: str, start: int, end: int, kind: str, tok: str) -> bool:
    if kind == "schedule" and _PUBLIC_SCHED_TOK_RE.match(tok):
        return True
    return bool(_STATUTE_CTX_RE.search(text[max(0, start - 65):min(len(text), end + 65)]))


def build_graph(doc: Document, *, tree: SectionNode | None = None, use_cache: bool = True) -> DocumentGraph:
    """Build or return cached domain-free DocumentGraph over DocumentIR."""
    is_lazy = bool(doc.__dict__.get("_lazy_pdf_bytes"))
    key = doc_cache_key(doc) if use_cache and tree is None and not is_lazy else None
    if key is not None and (hit := doc.__dict__.get("_doc_graph_cache")) is not None and hit[0] == key:
        return hit[1]
    stree = tree if tree is not None else build_tree(doc, use_cache=use_cache)

    typed_idx: dict[str, list[SectionNode]] = {}
    bare_idx: dict[str, list[SectionNode]] = {}
    nodes_by_canon: dict[str, SectionNode] = {}
    all_nodes: list[SectionNode] = []

    for node in iter_nodes(stree):
        if node.level != 0 and (nid := _canon_nid(node.id)):
            all_nodes.append(node)
            typed_idx.setdefault(nid, []).append(node)
            nodes_by_canon.setdefault(nid, node)
            if (bare := _canon_bare(nid)):
                bare_idx.setdefault(bare, []).append(node)
                nodes_by_canon.setdefault(bare, node)

    pages_by_num = {p.number: p for p in doc.pages}
    attached_pairs, _ = _collect_attached_sets(stree, doc.pages)

    outgoing: dict[str, list[GraphEdge]] = {}
    incoming_overrides: dict[str, list[GraphEdge]] = {}
    global_overrides: list[tuple[str, int, str]] = []
    definitions: dict[str, DefinedTerm] = {}
    external_gaps: list[ExternalGap] = []
    seen_gap_keys: set[tuple[str, str]] = set()
    seen_edge_keys: set[tuple[str, str, str]] = set()
    seen_global_keys: set[tuple[str, str]] = set()

    def _node_pages(n: SectionNode) -> list[Page]:
        return [pages_by_num[pn] for pn in range(n.page_start, n.page_end + 1) if pn in pages_by_num]

    for node in all_nodes:
        src_canon = _canon_nid(node.id)
        if not src_canon:
            continue
        npages = _node_pages(node)
        if not (raw_text := "\n".join(x for x in (node.title, node.body) if x and x.strip()).strip()):
            continue

        # Preserve line/sentence structure for exact grounding verification
        chunks = [s for para in re.split(r"\n+", raw_text) if (ps := para.strip())
            for s in ([x.strip() for x in _SENT_SPLIT_RE.split(ps) if x.strip()] or [ps])]

        for sent in chunks:
            is_active_ov = bool(_OVERRIDE_ACTIVE_RE.search(sent))
            is_defer_ov = bool(_OVERRIDE_DEFER_RE.search(sent))
            refs = _extract_typed_refs(sent)

            if is_active_ov and not refs and _LOCAL_FOREGOING_RE.search(sent):
                if node.parent_id and _canon_nid(node.parent_id) in nodes_by_canon:
                    par = nodes_by_canon[_canon_nid(node.parent_id)]
                    if (par_canon := _canon_nid(par.id)) != src_canon and (vp := _verify_verbatim_with_page(sent, npages, doc.pages)):
                        verb, v_page = vp
                        ekey = (src_canon, par_canon, "override")
                        if ekey not in seen_edge_keys:
                            seen_edge_keys.add(ekey)
                            edge = GraphEdge(node.id, par.id, "override", v_page, verb)
                            incoming_overrides.setdefault(par_canon, []).append(edge)
                            outgoing.setdefault(src_canon, []).append(edge)

            if (is_active_ov and not refs and _GLOBAL_OVERRIDE_RE.search(sent)
                    and (vp := _verify_verbatim_with_page(sent, npages, doc.pages))):
                verb, v_page = vp
                if (gk := (src_canon, verb)) not in seen_global_keys:
                    seen_global_keys.add(gk)
                    global_overrides.append((node.id, v_page, verb))

            # Explicit outgoing / incoming override references
            if refs:
                edge_vp: tuple[str, int] | None = None
                edge_checked = False
                for kind, tok in refs:
                    targets = _resolve_nodes(kind, tok, typed_idx, bare_idx)
                    if not targets:
                        continue
                    for tnode in targets:
                        t_canon = _canon_nid(tnode.id)
                        if not t_canon or t_canon == src_canon:
                            continue
                        ekind: EdgeKind = "override" if is_active_ov or is_defer_ov else "xref"
                        ekey = (src_canon, t_canon, ekind)
                        if ekey in seen_edge_keys:
                            continue
                        if not edge_checked:
                            edge_vp = _verify_verbatim_with_page(sent, npages, doc.pages)
                            edge_checked = True
                        if not edge_vp:
                            break
                        edge_verb, edge_page = edge_vp
                        seen_edge_keys.add(ekey)
                        edge = GraphEdge(node.id, tnode.id, ekind, edge_page, edge_verb)
                        outgoing.setdefault(src_canon, []).append(edge)
                        if is_active_ov:
                            incoming_overrides.setdefault(t_canon, []).append(edge)

            # Defined terms in this sentence
            for pat in (_DEF_QUOTE_RE, _DEF_PAREN_RE):
                for dm in pat.finditer(sent):
                    term = _norm_ws(dm.group(1)).strip(" ,;:")
                    tnorm = term.lower()
                    if (len(term) < 4 or len(term) > 60 or _ROMAN_ONLY_RE.match(term)
                            or tnorm in _DEF_STOPLIST or tnorm in definitions or not any(ch.isupper() for ch in term)):
                        continue
                    if (d_vp := _verify_verbatim_with_page(sent, npages, doc.pages)):
                        d_verb, d_page = d_vp
                        definitions[tnorm] = DefinedTerm(term=term, term_norm=tnorm, node_id=node.id,
                            page_number=d_page, verbatim=d_verb)

            # External attachment gaps (unattached Schedules / Exhibits / Appendices / Annexes)
            if not _TOC_LINE_RE.search(sent):
                for m in _XREF_RE.finditer(sent):
                    for kind, tok in _iter_xref_pairs(m.group(0)):
                        if (kind not in _ATTACHABLE_KINDS or not tok or (kind, tok) in attached_pairs
                                or _is_statutory_ref(sent, m.start(), m.end(), kind, tok)
                                or (kind, tok) in seen_gap_keys):
                            continue
                        if _ATTACHED_HEAD_RE.match(sent) and len(sent) <= 95 and not _ATTACHED_PROSE_VERBS_RE.search(sent):
                            continue
                        if not (g_vp := _verify_verbatim_with_page(sent, npages, doc.pages)):
                            continue
                        g_verb, g_page = g_vp
                        seen_gap_keys.add((kind, tok))
                        external_gaps.append(ExternalGap(ref=f"{kind.title()} {tok.upper() if len(tok) <= 4 else tok}",
                            ref_kind=kind, source_id=node.id, citing_page=g_page, citing_verbatim=g_verb))

    # Also check unheaded / TOC-missed non-TOC pages for external gaps if any page has < 1 section ref
    if not external_gaps or len(all_nodes) <= 2:
        for p in doc.pages:
            txt = p.text or ""
            is_toc_pg = bool(_TOC_PAGE_RE.search(txt[:500]))
            if is_toc_pg:
                continue
            for raw_ln in txt.splitlines():
                ln = raw_ln.strip()
                if not ln or _TOC_LINE_RE.search(ln):
                    continue
                for m in _XREF_RE.finditer(ln):
                    for kind, tok in _iter_xref_pairs(m.group(0)):
                        if (kind not in _ATTACHABLE_KINDS or not tok or (kind, tok) in attached_pairs
                                or (kind, tok) in seen_gap_keys or _is_statutory_ref(ln, m.start(), m.end(), kind, tok)):
                            continue
                        if _ATTACHED_HEAD_RE.match(ln) and len(ln) <= 95 and not _ATTACHED_PROSE_VERBS_RE.search(ln):
                            continue
                        if not (g_verb := _verify_verbatim(ln, [p], doc.pages)):
                            continue
                        seen_gap_keys.add((kind, tok))
                        external_gaps.append(ExternalGap(ref=f"{kind.title()} {tok.upper() if len(tok) <= 4 else tok}",
                            ref_kind=kind, source_id=f"Page {p.number}", citing_page=p.number, citing_verbatim=g_verb))

    # Compute doc frequency of each defined term across sections so boilerplate stays bounded
    if definitions and all_nodes:
        term_pats = [(dt.term, tnorm, re.compile(r"\b" + re.escape(dt.term) + r"\b"))
            for tnorm, dt in definitions.items()]
        for node in all_nodes:
            if not (body_s := node.body or ""):
                continue
            for term, tnorm, pat in term_pats:
                if term in body_s and pat.search(body_s):
                    definitions[tnorm].doc_freq += 1

    graph = DocumentGraph(tree=stree, typed_idx=typed_idx, bare_idx=bare_idx,
        nodes_by_canon=nodes_by_canon, outgoing=outgoing, incoming_overrides=incoming_overrides,
        global_overrides=global_overrides, definitions=definitions, external_gaps=external_gaps,
        total_sections=len(all_nodes))
    if key is not None:
        doc.__dict__["_doc_graph_cache"] = (key, graph)
    return graph


def _format_node_entry(
    node: SectionNode,
    tag: str,
    clean: Callable[[str], str],
    max_entry_chars: int,
) -> tuple[str, str] | None:
    body_txt = (clean(node.full_body() or "")).strip()
    title_txt = _norm_ws(clean(node.title or ""))
    # Space-join (never synthetic ": ") so quoted closure text stays
    # character-exact groundable against the source document pages.
    if title_txt and body_txt:
        content = _norm_ws(body_txt if body_txt.startswith(title_txt) else f"{title_txt} {body_txt}")
    else:
        content = _norm_ws(body_txt or title_txt)
    if not content or len(content) < 12:
        return None
    entry = f"[Page {node.page_start} {tag} {node.id}] {content}"
    if len(entry) > max_entry_chars:
        entry = entry[:max_entry_chars].rsplit(" ", 1)[0].strip()
    if len(entry) < 40:
        return None
    return entry, content


def expand_dependency_closure(
    graph: DocumentGraph,
    seed_node_ids: Sequence[str],
    *,
    seed_texts: Sequence[str] = (),
    seen_node_ids: set[str] | None = None,
    clean: Callable[[str], str] = lambda s: s,
    max_chars: int = 3000,
    max_def_chars: int | None = None,
    already_norm_ctx: str = "",
    query_terms: Sequence[str] = (),
    max_depth: int = 2,
    corpus_graph: Any = None,
    doc_id: str | None = None,
    def_depth: int = 1,
) -> dict[str, Any]:
    """Expand cycle-safe depth-2 closure over incoming overrides, xrefs, and rare defined terms."""
    if corpus_graph is not None:
        from ..corpus import expand_corpus_closure
        target_doc_id = doc_id
        if target_doc_id is None:
            for cid, cdoc in corpus_graph.docs.items():
                if cdoc.graph is graph:
                    target_doc_id = cid
                    break
        if target_doc_id is None:
            raise ValueError("doc_id is required when corpus_graph does not contain graph by identity")
        return expand_corpus_closure(
            corpus_graph,
            target_doc_id,
            seed_node_ids,
            seed_texts=seed_texts,
            seen_node_ids=seen_node_ids,
            clean=clean,
            max_chars=max_chars,
            max_def_chars=max_def_chars,
            already_norm_ctx=already_norm_ctx,
            query_terms=query_terms,
            max_depth=max_depth,
            def_depth=def_depth,
        )
    if max_chars <= 80:
        return {"entries": [], "hops": [], "overrides": [], "definitions": [], "external_gaps": list(graph.external_gaps)}

    seen_ids = {_canon_nid(s) for s in (seen_node_ids or ()) if _canon_nid(s)}
    seed_canons = [_canon_nid(s) for s in seed_node_ids if _canon_nid(s)]
    # Fallback: match section IDs mentioned inside plain seed headers if node_id mapping missed
    if not seed_canons and seed_texts:
        for stxt in seed_texts:
            for kind, tok in _extract_typed_refs(stxt[:220]):
                for cand in _resolve_nodes(kind, tok, graph.typed_idx, graph.bare_idx):
                    cn = _canon_nid(cand.id)
                    if cn and cn not in seed_canons:
                        seed_canons.append(cn)

    # Include direct parent/child prefix aliases so subsection seeds see parent overrides & vice versa
    def _lookup_canons(c_nid: str) -> list[str]:
        keys = [c_nid]
        bare = _canon_bare(c_nid)
        if bare and bare != c_nid:
            keys.append(bare)
        if "." in bare:
            parent_b = bare.rsplit(".", 1)[0]
            keys.append(parent_b)
            if c_nid.startswith("section "):
                keys.append(f"section {parent_b}")
        return keys

    entries: list[tuple[str, str, str]] = []
    hops: list[str] = []
    overrides: list[str] = []
    defs_used: list[str] = []
    used_chars = 0
    low_ctx = already_norm_ctx.lower()
    pulled_texts: list[str] = list(seed_texts)

    def _try_add_node(node: SectionNode, tag: str, rec_kind: str) -> bool:
        nonlocal used_chars, low_ctx
        t_canon = _canon_nid(node.id)
        if not t_canon or t_canon in seen_ids:
            return False
        remaining = max_chars - used_chars
        if remaining < 70:
            return False
        formatted = _format_node_entry(node, tag, clean, remaining)
        if not formatted:
            seen_ids.add(t_canon)
            return False
        entry, plain = formatted
        if plain[:80].lower() in low_ctx:
            seen_ids.add(t_canon)
            return False
        entries.append((rec_kind, node.id, entry))
        hops.append(node.id)
        if rec_kind == "override":
            overrides.append(node.id)
        seen_ids.add(t_canon)
        low_ctx += "\n" + plain.lower()
        pulled_texts.append(plain)
        used_chars += len(entry)
        return True

    # Priority 1: Depth-bounded BFS over incoming_overrides & deferral override outgoing edges
    q_ov: deque[tuple[str, int]] = deque((sc, 0) for sc in seed_canons)
    visited_ov: set[str] = set()
    while q_ov and (max_chars - used_chars) >= 70:
        cur, depth = q_ov.popleft()
        if cur in visited_ov or depth >= max_depth:
            continue
        visited_ov.add(cur)
        for lk in _lookup_canons(cur):
            for edge in graph.incoming_overrides.get(lk, ()):
                src_c = _canon_nid(edge.source_id)
                src_node = graph.nodes_by_canon.get(src_c)
                if src_node is not None:
                    _try_add_node(src_node, "Override", "override")
                    if depth + 1 < max_depth and src_c not in visited_ov:
                        q_ov.append((src_c, depth + 1))
            for edge in graph.outgoing.get(lk, ()):
                if edge.kind != "override":
                    continue
                tgt_c = _canon_nid(edge.target_id)
                tgt_node = graph.nodes_by_canon.get(tgt_c)
                if tgt_node is not None:
                    _try_add_node(tgt_node, "Override", "override")
                    if depth + 1 < max_depth and tgt_c not in visited_ov:
                        q_ov.append((tgt_c, depth + 1))

    # Priority 2: Depth-bounded BFS over unambiguous outgoing xrefs
    q_xr: deque[tuple[str, int]] = deque((sc, 0) for sc in seed_canons)
    visited_xr: set[str] = set()
    while q_xr and (max_chars - used_chars) >= 70:
        cur, depth = q_xr.popleft()
        if cur in visited_xr or depth >= max_depth:
            continue
        visited_xr.add(cur)
        for lk in _lookup_canons(cur):
            for edge in graph.outgoing.get(lk, ()):
                if edge.kind != "xref":
                    continue
                tgt_c = _canon_nid(edge.target_id)
                # Preserve ambiguity skip if duplicate identically-keyed nodes exist
                if len(graph.typed_idx.get(tgt_c, [])) > 1:
                    continue
                tgt_node = graph.nodes_by_canon.get(tgt_c)
                if tgt_node is not None:
                    _try_add_node(tgt_node, "Ref", "xref")
                    if depth + 1 < max_depth and tgt_c not in visited_xr:
                        q_xr.append((tgt_c, depth + 1))

    # Priority 3: Global overrides sharing a meaningful 5+ char stem with query/seeds
    if graph.global_overrides and (max_chars - used_chars) >= 70:
        q_blob = " ".join(str(t) for t in query_terms) + " " + " ".join(pulled_texts[:2])
        q_stems = {w[:5] for w in _STEM5_RE.findall(q_blob.lower())} - {"agree", "secti", "under", "other", "shall"}
        for src_id, pno, gverb in graph.global_overrides:
            src_c = _canon_nid(src_id)
            if src_c in seen_ids:
                continue
            g_stems = {w[:5] for w in _STEM5_RE.findall(gverb.lower())}
            if not (q_stems & g_stems):
                continue
            node = graph.nodes_by_canon.get(src_c)
            if node is not None:
                _try_add_node(node, "Override", "override")

    # Priority 4: Rare Defined Terms cited in seed + override texts (capped at max_def_chars).
    # def_depth=1 keeps the legacy single-level pull; deeper levels recursively
    # unroll terms cited inside pulled definitions (cycle-safe via visited set).
    def_cap = max_def_chars if max_def_chars is not None else max(200, max_chars // 3)
    def_cap = min(def_cap, max(0, max_chars - used_chars))
    if graph.definitions and def_cap >= 60 and pulled_texts:
        rare_terms = [
            (tnorm, dt)
            for tnorm, dt in graph.definitions.items()
            if not (graph.total_sections >= 8 and dt.doc_freq / max(graph.total_sections, 1) > 0.25)
        ]
        visited_terms: set[str] = set()
        frontier_blob = "\n".join(pulled_texts)
        used_def_chars = 0
        for _level in range(max(1, int(def_depth))):
            next_texts: list[str] = []
            for tnorm, dt in rare_terms:
                if tnorm in visited_terms:
                    continue
                if not re.search(r"\b" + re.escape(dt.term) + r"\b", frontier_blob):
                    continue
                visited_terms.add(tnorm)
                d_txt = _norm_ws(clean(dt.verbatim))
                if not d_txt or d_txt[:70].lower() in low_ctx:
                    continue
                entry = f'[Page {dt.page_number} Def "{dt.term}"] {d_txt}'
                rem = min(def_cap - used_def_chars, max_chars - used_chars)
                if rem < 60:
                    break
                if len(entry) > rem:
                    entry = entry[:rem].rsplit(" ", 1)[0].strip()
                if len(entry) < 40:
                    continue
                entries.append(("definition", dt.term, entry))
                defs_used.append(dt.term)
                low_ctx += "\n" + d_txt.lower()
                used_def_chars += len(entry)
                used_chars += len(entry)
                next_texts.append(d_txt)
            if not next_texts or (max_chars - used_chars) < 60:
                break
            frontier_blob = "\n".join(next_texts)

    return {
        "entries": entries,
        "hops": hops,
        "overrides": overrides,
        "definitions": defs_used,
        "external_gaps": list(graph.external_gaps),
    }
