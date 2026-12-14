"""Compiler-guided synthesis: deterministic pre-compilation dossier (Slice 41.1).

$0 pre-compilation for document-to-program synthesis: a ``CorpusGraph`` /
``DocumentGraph`` override, amendment, and definition closure plus a
reconciled table catalog, compacted into a bounded dossier (default
``<= 24_000`` chars of rendered prose in ``text``).

Render allocation: header + full overrides list first, then closure
and passage prose behind a guaranteed floor, then query-ranked
catalog lines into leftover budget. The machine-readable
``table_catalog`` field always stays complete; only its rendered
subset is ranked (restated/contradiction rows first).

Pure stdlib + internal deterministic-stack modules only. Zero model
calls here; the synthesis loop that consumes this dossier lives in
the slice appended below (see the 41.2 marker at the end of the
41.1 section). This module is domain-free mechanism code.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from .corpus import build_corpus_graph, expand_corpus_closure
from .corpus.types import CorpusGraph
from .ingest.types import Document
from .layout.graph import _canon_nid, _extract_typed_refs, _norm_ws, _resolve_nodes
from .layout.tree import iter_nodes
from .struck import (
    _entry_in_span,
    _get_struck_index,
    _get_text_index,
    _norm_ws_lower,
    _span_is_struck,
    _table_item_struck,
    _tok_set,
)
from .tables.reconcile import reconcile_tables

__all__ = [
    "MAX_DOSSIER_CHARS",
    "DOSSIER_MAX_CHARS",
    "DEFAULT_MAX_CHARS",
    "SynthesisDossier",
    "Dossier",
    "PreCompilationDossier",
    "build_dossier",
    "build_synthesis_dossier",
    "build_precompilation_dossier",
    "precompile_dossier",
    "make_dossier",
    "snippet_for",
    "get_override",
]

MAX_DOSSIER_CHARS = 24000
DOSSIER_MAX_CHARS = MAX_DOSSIER_CHARS
DEFAULT_MAX_CHARS = MAX_DOSSIER_CHARS

_DOSS_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "when",
    "which", "does", "shall", "will", "under", "over", "per", "are", "was",
    "were", "has", "have", "had", "how", "much", "many", "who", "whom",
    "into", "onto", "upon", "than", "then", "them", "they", "its", "it",
    "is", "as", "at", "by", "of", "on", "in", "to", "a", "an", "or", "be",
    "do", "if", "so", "such", "any", "all", "each", "other", "about",
})
_DOSS_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_DOSS_NUM_RE = re.compile(r"\$?\s*[\d][\d,]*(?:\.\d+)?\s*(?:%|million|billion|thousand)?", re.I)
_DOSS_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DOSS_TOC_LINE_RE = re.compile(r"(?:\.{3,}\s*\d+\s*$|\s{3,}\d{1,4}\s*$)")
_DOSS_HEAD_RE = re.compile(r"^\[Page\s+(\d+)[^\]]*\]\s*")
_DOSS_BRACKET_RE = re.compile(r"^\[[^\]]*\]\s*")
_DOSS_SENT_RE = re.compile(r"[^.!?;\n]+(?:[.!?;]+|$)")


# ---------------------------------------------------------------------------
# Dossier container: a JSON-clean dict with alias-tolerant access.
# ---------------------------------------------------------------------------

_DOSS_ALIASES = {
    "prompt": "text",
    "prompt_text": "text",
    "rendered": "text",
    "rendered_text": "text",
    "content": "text",
    "dossier_text": "text",
    "context": "text",
    "tables": "table_catalog",
    "catalog": "table_catalog",
    "items": "table_catalog",
    "table_rows": "table_catalog",
    "amendments": "overrides",
    "cross_doc_overrides": "overrides",
    "cross_overrides": "overrides",
    "closure": "closure_entries",
    "entries": "closure_entries",
    "evidence": "closure_entries",
    "defined_terms_list": "defined_terms",
    "excluded_struck": "struck_dropped_spans",
    "excluded_struck_spans": "struck_dropped_spans",
    "struck": "struck_dropped_spans",
    "corpus": "corpus_graph",
    "corpus_summary": "corpus_graph",
    "doc_inventory": "docs",
    "documents": "docs",
    "cited_sections": "sections",
    "metrics": "stats",
    "snippets": "windows",
}


class SynthesisDossier(dict):
    """JSON-clean dossier mapping returned by :func:`build_dossier`.

    Stored keys are canonical (see module docstring of ``build_dossier``);
    common aliases resolve on access without duplicating stored data, so
    ``json.dumps`` stays compact. Attribute access mirrors item access.
    """

    def _alias_value(self, key: str) -> Any:
        if key in ("by_key", "tables_by_key", "table_by_key"):
            out: dict[str, Any] = {}
            for item in dict.get(self, "table_catalog") or []:
                out[f"{item.get('row_key')}|{item.get('period_key')}"] = item
            return out
        target = _DOSS_ALIASES.get(key)
        if target is not None and dict.__contains__(self, target):
            return dict.__getitem__(self, target)
        raise KeyError(key)

    def __getitem__(self, key: str) -> Any:
        try:
            return dict.__getitem__(self, key)
        except KeyError:
            return self._alias_value(key)

    def __contains__(self, key: object) -> bool:
        if dict.__contains__(self, key):
            return True
        return isinstance(key, str) and (
            key in _DOSS_ALIASES or key in ("by_key", "tables_by_key", "table_by_key")
        )

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __str__(self) -> str:
        text = dict.get(self, "text")
        return text if isinstance(text, str) else dict.__str__(self)

    def __len__(self) -> int:
        text = dict.get(self, "text")
        return len(text) if isinstance(text, str) else dict.__len__(self)

    def __bool__(self) -> bool:
        return dict.__len__(self) > 0

    def render(self) -> str:
        text = dict.get(self, "text")
        return text if isinstance(text, str) else ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


Dossier = SynthesisDossier
PreCompilationDossier = SynthesisDossier


def snippet_for(dossier: Any, override_id: str) -> str:
    """Verbatim for one ``override_id`` in a dossier (``""`` when absent)."""
    if dossier is None or not override_id:
        return ""
    try:
        snippets = dossier.get("override_snippets") if hasattr(dossier, "get") else None
    except Exception:
        snippets = None
    if isinstance(snippets, Mapping):
        hit = snippets.get(override_id)
        if isinstance(hit, str) and hit:
            return hit
    try:
        overrides = dossier.get("overrides") or []
    except Exception:
        overrides = []
    for ov in overrides:
        if isinstance(ov, Mapping) and ov.get("override_id") == override_id:
            return str(ov.get("verbatim") or ov.get("source_verbatim") or "")
    return ""


def get_override(dossier: Any, override_id: str) -> dict[str, Any] | None:
    """Full override entry for ``override_id`` (``None`` when absent)."""
    if dossier is None or not override_id:
        return None
    try:
        overrides = dossier.get("overrides") or []
    except Exception:
        overrides = []
    for ov in overrides:
        if isinstance(ov, Mapping) and ov.get("override_id") == override_id:
            return dict(ov)
    return None


# ---------------------------------------------------------------------------
# Input normalization (single Document, mapping, sequence, or CorpusGraph)
# ---------------------------------------------------------------------------

def _doss_is_document(obj: Any) -> bool:
    if isinstance(obj, Document):
        return True
    pages = getattr(obj, "pages", None)
    return isinstance(pages, (list, tuple)) and hasattr(obj, "format")


def _doss_doc_ref(obj: Any) -> str:
    meta = getattr(obj, "meta", None)
    if isinstance(meta, dict):
        for k in ("doc_id", "id", "name", "title"):
            if meta.get(k):
                return str(meta[k])
    return ""


def _doss_normalize_docs(
    docs: Any,
    doc_ids: Sequence[str] | None,
    roles: Any,
) -> tuple[list[tuple[str, Any, str | None]], CorpusGraph | None]:
    """Return ``[(doc_id, Document, role_hint)]`` in caller order + graph if given."""
    entries: list[tuple[str, Any, str | None]] = []
    given_corpus: CorpusGraph | None = None

    if isinstance(docs, CorpusGraph) or (
        hasattr(docs, "docs") and hasattr(docs, "ordered_doc_ids") and not _doss_is_document(docs)
    ):
        given_corpus = docs  # type: ignore[assignment]
        for did in given_corpus.ordered_doc_ids:
            cdoc = given_corpus.docs[did]
            entries.append((str(did), cdoc.doc, cdoc.role))
    elif _doss_is_document(docs):
        did = (str(doc_ids[0]) if doc_ids else "") or _doss_doc_ref(docs) or "doc_0"
        entries.append((did, docs, None))
    elif isinstance(docs, Mapping):
        for did, val in docs.items():
            if _doss_is_document(val):
                entries.append((str(did), val, None))
            elif isinstance(val, (tuple, list)) and len(val) >= 1 and _doss_is_document(val[0]):
                hint = str(val[1]) if len(val) > 1 and isinstance(val[1], str) else None
                entries.append((str(did), val[0], hint))
            else:
                raise TypeError(f"unsupported corpus value for doc_id {did!r}: {type(val).__name__}")
    elif isinstance(docs, tuple) and len(docs) == 2 and isinstance(docs[0], str) and _doss_is_document(docs[1]):
        entries.append((docs[0], docs[1], None))
    elif isinstance(docs, (list, tuple)):
        for i, entry in enumerate(docs):
            if _doss_is_document(entry):
                did = (str(doc_ids[i]) if doc_ids and i < len(doc_ids) and doc_ids[i] else "") \
                    or _doss_doc_ref(entry) or f"doc_{i}"
                entries.append((did, entry, None))
            elif hasattr(entry, "doc") and hasattr(entry, "doc_id") and _doss_is_document(entry.doc):
                entries.append((str(entry.doc_id), entry.doc, getattr(entry, "role", None)))
            elif isinstance(entry, Mapping) and ("doc" in entry or "document" in entry):
                doc = entry.get("doc") or entry.get("document")
                did = str(entry.get("doc_id") or entry.get("id") or (doc_ids[i] if doc_ids and i < len(doc_ids) else "") or f"doc_{i}")
                entries.append((did, doc, entry.get("role")))
            elif isinstance(entry, (tuple, list)) and entry:
                doc_idx = next((j for j, part in enumerate(entry) if _doss_is_document(part)), -1)
                if doc_idx < 0 or doc_idx > 1:
                    raise TypeError(f"unsupported corpus entry at index {i}: {type(entry).__name__}")
                doc = entry[doc_idx]
                did = str(entry[0]) if doc_idx == 1 and not _doss_is_document(entry[0]) else (
                    (str(doc_ids[i]) if doc_ids and i < len(doc_ids) and doc_ids[i] else "")
                    or _doss_doc_ref(doc) or f"doc_{i}"
                )
                hint = None
                for part in entry:
                    if isinstance(part, str) and part != did:
                        hint = part
                entries.append((did, doc, hint))
            else:
                raise TypeError(f"unsupported corpus entry at index {i}: {type(entry).__name__}")
    else:
        raise TypeError(
            "docs must be a Document, a {doc_id: Document} mapping, a sequence of "
            f"(doc_id, Document[, role]) entries, or a CorpusGraph; got {type(docs).__name__}"
        )

    if roles is not None:
        adjusted: list[tuple[str, Any, str | None]] = []
        for i, (did, doc, hint) in enumerate(entries):
            role = hint
            if isinstance(roles, Mapping):
                if roles.get(did):
                    role = str(roles[did])
            elif isinstance(roles, (list, tuple)) and i < len(roles) and roles[i]:
                role = str(roles[i])
            adjusted.append((did, doc, role))
        entries = adjusted

    # Stable unique ids (suffix duplicates deterministically).
    seen: set[str] = set()
    unique: list[tuple[str, Any, str | None]] = []
    for did, doc, hint in entries:
        base = did or "doc_0"
        cand, n = base, 2
        while cand in seen:
            cand = f"{base}_{n}"
            n += 1
        seen.add(cand)
        unique.append((cand, doc, hint))
    return unique, given_corpus


def _doss_norm_date(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        from .temporal import normalize_as_of

        return normalize_as_of(s)
    except Exception:
        return s


def _doss_resolve_filed(
    entries: list[tuple[str, Any, str | None]],
    corpus: CorpusGraph,
    filed_as_of: Any,
) -> dict[str, str]:
    """Per-doc filed stamps aligned by doc_id (caller order respected)."""
    meta_by_doc: dict[str, str] = {}
    for did, doc, _hint in entries:
        stamped = ""
        meta = getattr(doc, "meta", None)
        if isinstance(meta, dict):
            for k in ("filed_as_of", "filed_date", "filing_date"):
                if meta.get(k):
                    stamped = str(meta[k]).strip()
                    break
        if not stamped:
            cdoc = corpus.docs.get(did)
            if cdoc is not None and cdoc.date_iso:
                stamped = cdoc.date_iso
        meta_by_doc[did] = _doss_norm_date(stamped)

    if filed_as_of is None:
        return meta_by_doc
    if isinstance(filed_as_of, str):
        stamp = _doss_norm_date(filed_as_of)
        return {did: stamp for did, _doc, _h in entries} if stamp else meta_by_doc
    if isinstance(filed_as_of, Mapping):
        out = {}
        for i, (did, _doc, _h) in enumerate(entries):
            raw = filed_as_of.get(did, filed_as_of.get(i, filed_as_of.get(str(i))))
            out[did] = _doss_norm_date(raw) if raw else meta_by_doc.get(did, "")
        return out
    if isinstance(filed_as_of, (list, tuple)):
        out = {}
        for i, (did, _doc, _h) in enumerate(entries):
            raw = filed_as_of[i] if i < len(filed_as_of) else None
            out[did] = _doss_norm_date(raw) if raw else meta_by_doc.get(did, "")
        return out
    return meta_by_doc


def _doss_active(source_doc_id: str, filed_by_doc: Mapping[str, str], as_of: str) -> bool:
    """Active w.r.t. ``as_of``: source stamp (when known) must not be later."""
    if not as_of:
        return True
    filed = str(filed_by_doc.get(source_doc_id) or "")
    if _DOSS_ISO_RE.match(as_of[:10]) and _DOSS_ISO_RE.match(filed[:10]):
        return filed[:10] <= as_of[:10]
    return True


# ---------------------------------------------------------------------------
# Query terms, seed scoring, and passage windows
# ---------------------------------------------------------------------------

def _doss_stem(tok: str) -> str:
    if len(tok) < 6 or not tok.isalpha():
        return tok
    for suf in ("ation", "ment", "ness", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if len(tok) - len(suf) >= 4 and tok.endswith(suf):
            return tok[: len(tok) - len(suf)]
    return tok


def _doss_terms(query: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for tok in _DOSS_TOKEN_RE.findall((query or "").lower()):
        if tok in seen or tok in _DOSS_STOP:
            continue
        if len(tok) < 3 and not any(ch.isdigit() for ch in tok):
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _doss_query_numbers(query: str) -> set[str]:
    out: set[str] = set()
    for m in _DOSS_NUM_RE.finditer(query or ""):
        digits = re.sub(r"[^0-9.]", "", m.group(0))
        if digits:
            out.add(digits.rstrip("."))
    for tok in _doss_terms(query):
        if any(ch.isdigit() for ch in tok):
            out.add(tok)
    return out


def _doss_score_text(text_low: str, qstems: set[str]) -> int:
    if not qstems or not text_low:
        return 0
    toks = {_doss_stem(t) for t in _DOSS_TOKEN_RE.findall(text_low)}
    # qstems arrive unstemmed (_doss_terms); stem the needle side too or
    # plural/long query terms (revenues, months) never match stemmed text.
    return len(toks & {_doss_stem(str(s)) for s in qstems})


def _doss_seed_nodes(
    corpus: CorpusGraph,
    doc_id: str,
    qstems: set[str],
    qnums: set[str],
    qrefs: set[tuple[str, str]],
    extra_seeds: Sequence[str],
) -> tuple[list[str], dict[str, Any]]:
    """Top deterministic seed node ids for one doc + node lookup by id."""
    graph = corpus.docs[doc_id].graph
    ref_canons: set[str] = set()
    for kind, tok in qrefs:
        for node in _resolve_nodes(kind, tok, graph.typed_idx, graph.bare_idx):
            ref_canons.add(_canon_nid(node.id))

    scored: list[tuple[int, str, int, Any]] = []
    by_id: dict[str, Any] = {}
    for node in iter_nodes(graph.tree):
        if node.level == 0:
            continue
        by_id.setdefault(node.id, node)
        canon = _canon_nid(node.id)
        title_low = f"{node.id} {node.title}".lower()
        score = 0
        if canon in ref_canons:
            score += 100
        score += 10 * _doss_score_text(title_low, qstems)
        body_low = (node.body or "").lower()
        if body_low:
            score += min(20, _doss_score_text(body_low, qstems))
        if qnums:
            title_toks = set(_DOSS_TOKEN_RE.findall(title_low))
            score += 20 * len(qnums & title_toks)
            if score < 100:
                score += 5 * len(qnums & set(_DOSS_TOKEN_RE.findall(body_low)))
        if score > 0:
            edges = len(graph.incoming_overrides.get(canon) or ())
            score += min(3, edges)
        if score > 0:
            scored.append((-score, node.id, node.page_start, node))
    scored.sort(key=lambda r: (r[0], r[1], r[2]))

    seeds: list[str] = []
    for _neg, nid, _pg, _node in scored[:4]:
        if nid not in seeds:
            seeds.append(nid)
    for raw in extra_seeds:
        node = graph.nodes_by_canon.get(_canon_nid(str(raw))) or by_id.get(str(raw))
        nid = node.id if node is not None else str(raw)
        if nid not in seeds and node is not None:
            seeds.insert(0, nid)
    if not seeds and not qstems and not qrefs:
        for node in iter_nodes(graph.tree):
            if node.level != 0 and node.id not in seeds:
                seeds.append(node.id)
                by_id.setdefault(node.id, node)
            if len(seeds) >= 2:
                break
    return seeds, by_id


# ---------------------------------------------------------------------------
# Struck filtering helpers (page-scoped; struck text is never retained)
# ---------------------------------------------------------------------------

class _DossStruck:
    def __init__(self, docs_by_id: Mapping[str, Any], include_struck: bool) -> None:
        self.include = bool(include_struck)
        self._index: dict[str, dict[int, list[dict]]] = {}
        self._text_index: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []
        self._record_keys: set[tuple[str, int, str]] = set()
        if self.include:
            return
        for did, doc in docs_by_id.items():
            try:
                idx = _get_struck_index(doc)
            except Exception:
                idx = {}
            if idx:
                self._index[did] = idx

    def has(self, doc_id: str) -> bool:
        return doc_id in self._index

    def record(self, doc_id: str, page_number: Any, kind: str, norm: str) -> None:
        try:
            page = int(page_number or 0)
        except Exception:
            page = 0
        digest = hashlib.sha1((norm or "").encode("utf-8", "ignore")).hexdigest()[:8]
        key = (doc_id, page, digest)
        if key in self._record_keys:
            return
        self._record_keys.add(key)
        self.records.append({
            "ref": f"{doc_id}#p{page}:{digest}",
            "doc_id": doc_id,
            "page_number": page,
            "kind": kind,
            "text_len": len(norm or ""),
        })

    def _text_index_for(self, doc_id: str, doc: Any) -> Any:
        if doc_id not in self._text_index:
            try:
                self._text_index[doc_id] = _get_text_index(doc)
            except Exception:
                self._text_index[doc_id] = ([], [])
        return self._text_index[doc_id]

    def is_struck(self, doc_id: str, doc: Any, text: Any, page_number: Any = None) -> bool:
        """True when every occurrence of ``text`` sits under struck ink."""
        if self.include or doc_id not in self._index:
            return False
        sidx = self._index[doc_id]
        norm = _norm_ws_lower(text)
        if len(norm) < 2:
            return False
        toks = _tok_set(norm)
        try:
            page = int(page_number or 0)
        except Exception:
            page = 0
        local_hit = False
        if page and sidx.get(page):
            local_hit = any(_entry_in_span(norm, toks, e) for e in sidx[page])
        elif page:
            return False
        if not local_hit and page:
            return False
        try:
            return bool(_span_is_struck(
                doc, text, struck_index=sidx, text_index=self._text_index_for(doc_id, doc)))
        except Exception:
            return local_hit

    def excise(self, doc_id: str, text: str, page_number: Any = None) -> str:
        """Remove struck phrase substrings page-scoped; tokens stay intact."""
        if self.include or doc_id not in self._index or not text:
            return text
        sidx = self._index[doc_id]
        try:
            page = int(page_number or 0)
        except Exception:
            page = 0
        pages = [page] if page and page in sidx else (list(sidx) if not page else [])
        out = text
        for pno in pages:
            for entry in sidx.get(pno) or []:
                if not entry.get("is_phrase"):
                    continue
                norm = entry.get("norm") or ""
                if len(norm) < 3:
                    continue
                pat = re.compile(r"\s+".join(re.escape(p) for p in norm.split()), re.I)
                out = pat.sub("", out)
        return re.sub(r"[ \t]{2,}", " ", out).strip()

    def filter_text(
        self, doc_id: str, doc: Any, text: str, page_number: Any = None, kind: str = "prose",
    ) -> str:
        """Drop struck sentences, excise struck phrases, record drops (no text kept)."""
        if self.include or doc_id not in self._index or not text:
            return text or ""
        parts: list[str] = []
        for m in _DOSS_SENT_RE.finditer(text):
            seg = m.group(0)
            stripped = seg.strip()
            if not stripped:
                continue
            if self.is_struck(doc_id, doc, stripped, page_number):
                self.record(doc_id, page_number, kind, _norm_ws_lower(stripped))
                continue
            parts.append(self.excise(doc_id, seg, page_number).strip())
        return _norm_ws(" ".join(p for p in parts if p))


def _doss_sentence_units(block: str) -> list[str]:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) >= 3 and (sum(len(x) for x in lines) / max(len(lines), 1)) < 160:
        return lines
    joined = " ".join(lines)
    units = [m.group(0).strip() for m in _DOSS_SENT_RE.finditer(joined) if m.group(0).strip()]
    return units or lines


def _doss_windows(
    *,
    corpus: CorpusGraph,
    docs_by_id: Mapping[str, Any],
    qstems: set[str],
    qnums: set[str],
    struck: _DossStruck,
    max_windows: int = 24,
) -> list[dict[str, Any]]:
    """Ranked query-hit passages with page provenance (struck-filtered)."""
    if not qstems and not qnums:
        return []
    candidates: list[dict[str, Any]] = []
    for doc_id in corpus.ordered_doc_ids:
        doc = docs_by_id[doc_id]
        for page in doc.pages:
            if getattr(page, "sparse", False):
                continue
            text = page.text or ""
            if not text.strip():
                continue
            for block_idx, block in enumerate(re.split(r"\n\s*\n", text)):
                if not block.strip():
                    continue
                units = _doss_sentence_units(block)
                for unit_idx, unit in enumerate(units):
                    low = unit.lower()
                    if _DOSS_TOC_LINE_RE.search(unit):
                        continue
                    score = 3 * _doss_score_text(low, qstems)
                    if qnums:
                        toks = set(_DOSS_TOKEN_RE.findall(low))
                        score += 6 * len(qnums & toks)
                    if score <= 0:
                        continue
                    window_units = units[max(0, unit_idx - 1): unit_idx + 2]
                    window = " ".join(window_units)
                    if len(window) > 1000:
                        at = window.find(unit[:60])
                        start = max(0, at - 200) if at >= 0 else 0
                        window = window[start: start + 1000].strip()
                    if struck.has(doc_id) and struck.is_struck(doc_id, doc, unit, page.number):
                        struck.record(doc_id, page.number, "prose", _norm_ws_lower(unit))
                        continue
                    window = struck.excise(doc_id, _norm_ws(window), page.number)
                    if len(window) < 12:
                        continue
                    candidates.append({
                        "doc_id": doc_id,
                        "page_number": int(page.number),
                        "text": window,
                        "score": int(score),
                        "_block": block_idx,
                        "_unit": unit_idx,
                        "_key": _norm_ws_lower(window)[:80],
                    })
    candidates.sort(key=lambda c: (-c["score"], c["doc_id"], c["page_number"], c["_block"], c["_unit"]))
    seen: set[str] = set()
    picked: list[dict[str, Any]] = []
    per_doc: dict[str, int] = {}
    picked_units: list[tuple[str, int, int, int]] = []
    for cand in candidates:
        if cand["_key"] in seen or per_doc.get(cand["doc_id"], 0) >= 8:
            continue
        span_key = (cand["doc_id"], cand["page_number"], cand["_block"], cand["_unit"])
        if any(
            p_doc == span_key[0] and p_page == span_key[1] and p_block == span_key[2]
            and abs(p_unit - span_key[3]) <= 1
            for p_doc, p_page, p_block, p_unit in picked_units
        ):
            continue
        seen.add(cand["_key"])
        picked_units.append(span_key)
        per_doc[cand["doc_id"]] = per_doc.get(cand["doc_id"], 0) + 1
        picked.append({
            "doc_id": cand["doc_id"],
            "page_number": cand["page_number"],
            "text": cand["text"],
            "score": cand["score"],
        })
        if len(picked) >= max_windows:
            break
    return picked


# ---------------------------------------------------------------------------
# Table catalog
# ---------------------------------------------------------------------------

def _doss_fmt_num(value: Any) -> str:
    if value is None or value == "":
        return "-"
    try:
        num = float(value)
    except Exception:
        return str(value)
    if num == int(num) and abs(num) < 1e15:
        return f"{int(num):,}"
    txt = f"{num:,.4f}".rstrip("0").rstrip(".")
    return txt or "0"


def _doss_compact_claim(claim: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": claim.get("doc_id"),
        "doc": claim.get("doc"),
        "page_number": claim.get("page_number"),
        "value": claim.get("scaled_value", claim.get("value")),
        "scaled_value": claim.get("scaled_value", claim.get("value")),
        "raw_value": claim.get("raw_value", claim.get("raw")),
        "scale_multiplier": claim.get("scale_multiplier"),
        "basis": claim.get("basis"),
        "unit_kind": claim.get("unit_kind"),
        "filed_as_of": claim.get("filed_as_of"),
        "col_qualifier": claim.get("col_qualifier"),
        "verbatim": claim.get("verbatim"),
    }


def _doss_item_struck(
    item: Mapping[str, Any], verbatim: str, doc_id: str,
    docs_by_id: Mapping[str, Any], struck: _DossStruck,
) -> bool:
    if struck.include or not struck.has(doc_id):
        return False
    doc = docs_by_id.get(doc_id)
    if doc is None:
        return False
    pseudo: dict[str, Any] = dict(item)
    bbox = item.get("bbox")
    if bbox and not pseudo.get("bboxes"):
        pseudo["bboxes"] = [bbox]
    pseudo["verbatim"] = verbatim
    try:
        if _table_item_struck(pseudo, struck._index.get(doc_id) or {}):
            return True
    except Exception:
        pass
    return struck.is_struck(doc_id, doc, verbatim, item.get("page_number"))


def _doss_catalog(
    result: Mapping[str, Any],
    docs_by_id: Mapping[str, Any],
    struck: _DossStruck,
) -> list[dict[str, Any]]:
    """One entry per (row_key, period_key), sorted; struck-latest rows dropped."""
    catalog: list[dict[str, Any]] = []
    for item in result.get("items") or []:
        if not isinstance(item, Mapping):
            continue
        status = str(item.get("status") or "")
        chain = [_doss_compact_claim(c) for c in (item.get("chain") or []) if isinstance(c, Mapping)]
        alternatives = [
            _doss_compact_claim(c) for c in (item.get("alternatives") or []) if isinstance(c, Mapping)
        ]
        latest_claim = chain[-1] if chain else (alternatives[-1] if alternatives else {})
        doc_id = str(item.get("doc_id") or latest_claim.get("doc_id") or "")
        verbatim = str(item.get("verbatim") or latest_claim.get("verbatim") or "")
        page_number = item.get("page_number", latest_claim.get("page_number"))
        if verbatim and _doss_item_struck(item, verbatim, doc_id, docs_by_id, struck):
            struck.record(doc_id, page_number, "table", _norm_ws_lower(verbatim))
            continue
        if verbatim:
            verbatim = struck.excise(doc_id, verbatim, page_number)
        latest_value = item.get("value")
        superseded_values = [
            float(v) for v in (item.get("superseded_values") or item.get("superseded") or [])
            if isinstance(v, (int, float))
        ]
        entry: dict[str, Any] = {
            "row_key": item.get("row_key"),
            "period_key": item.get("period_key"),
            "latest_value": latest_value,
            "value": latest_value,
            "raw_value": item.get("raw_value") or item.get("raw"),
            "scale_multiplier": item.get("scale_multiplier"),
            "unit_kind": item.get("unit_kind") or latest_claim.get("unit_kind"),
            "basis": item.get("basis") or latest_claim.get("basis"),
            "doc_id": doc_id or None,
            "page_number": page_number,
            "verbatim": verbatim,
            "status": status,
            "decision": item.get("decision"),
            "grounded": bool(item.get("grounded")),
            "contradiction": bool(item.get("contradiction")),
            "restated": status == "RESTATED",
            "is_restated": status == "RESTATED",
            "superseded_values": superseded_values,
            "superseded": list(superseded_values),
            "doc": item.get("doc"),
            "role": item.get("role"),
            "filed_as_of": item.get("filed_as_of") or latest_claim.get("filed_as_of"),
            "delta": item.get("delta"),
            "restatement_basis": list(item.get("restatement_basis") or []),
            "alias_row_keys": list(item.get("alias_row_keys") or []),
            "alignment_evidence": item.get("alignment_evidence"),
            "chain": chain,
        }
        if alternatives:
            entry["alternatives"] = alternatives
        catalog.append(entry)
    catalog.sort(key=lambda e: (str(e.get("row_key") or ""), str(e.get("period_key") or "")))
    return catalog


def _doss_catalog_line(entry: Mapping[str, Any], verbatim_cap: int) -> str:
    verb = _norm_ws(str(entry.get("verbatim") or ""))
    if verbatim_cap > 0 and len(verb) > verbatim_cap:
        verb = verb[:verbatim_cap].rsplit(" ", 1)[0].strip()
    parts = [
        f"- {entry.get('row_key')} | {entry.get('period_key')} | "
        f"latest_value={_doss_fmt_num(entry.get('latest_value'))} "
        f"raw={entry.get('raw_value')} scale={_doss_fmt_num(entry.get('scale_multiplier'))} "
        f"unit={entry.get('unit_kind')} basis={entry.get('basis')} "
        f"status={entry.get('status') or '-'} "
        f"doc={entry.get('doc_id')} p{entry.get('page_number')}",
    ]
    if entry.get("restated"):
        parts.append("RESTATED")
    if entry.get("superseded_values"):
        parts.append(
            "superseded=[" + ", ".join(_doss_fmt_num(v) for v in entry["superseded_values"]) + "]")
    if verb:
        parts.append(f": {verb}")
    return " ".join(parts)


def _doss_override_line(entry: Mapping[str, Any], verbatim_cap: int) -> str:
    verb = _norm_ws(str(entry.get("verbatim") or ""))
    if verbatim_cap > 0 and len(verb) > verbatim_cap:
        verb = verb[:verbatim_cap].rsplit(" ", 1)[0].strip()
    line = (
        f"- [{entry.get('override_id')}] {entry.get('kind')} "
        f"target={entry.get('target_doc_id')}#{entry.get('target_section_id')} "
        f"source={entry.get('source_doc_id')} p{entry.get('page_number')} "
        f"active={entry.get('active')}"
    )
    return f"{line}: {verb}" if verb else line


# ---------------------------------------------------------------------------
# Overrides assembly
# ---------------------------------------------------------------------------

def _doss_unique_id(base: str, taken: set[str]) -> str:
    cand, n = base, 2
    while cand in taken:
        cand = f"{base}#{n}"
        n += 1
    taken.add(cand)
    return cand


def _doss_cross_overrides(
    corpus: CorpusGraph,
    filed_by_doc: Mapping[str, str],
    as_of: str,
    docs_by_id: Mapping[str, Any],
    struck: _DossStruck,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    for ov in corpus.cross_doc_overrides:
        source_doc = docs_by_id.get(ov.source_doc_id)
        if source_doc is not None and struck.has(ov.source_doc_id) and struck.is_struck(
            ov.source_doc_id, source_doc, ov.source_verbatim, ov.source_page
        ):
            struck.record(ov.source_doc_id, ov.source_page, "override",
                          _norm_ws_lower(ov.source_verbatim))
            continue
        verbatim = struck.excise(ov.source_doc_id, _norm_ws(ov.source_verbatim), ov.source_page)
        target_label = ov.target_section_id or ov.target_node_id or ov.target_doc_id
        oid = _doss_unique_id(
            f"{ov.source_doc_id}#{target_label}@p{ov.source_page}:{ov.kind}", taken)
        out.append({
            "override_id": oid,
            "target_doc_id": ov.target_doc_id,
            "target_section_id": ov.target_section_id or None,
            "section_id": ov.target_section_id or None,
            "target_node_id": ov.target_node_id or None,
            "source_doc_id": ov.source_doc_id,
            "source_node_id": None,
            "page_number": ov.source_page,
            "source_page": ov.source_page,
            "target_page": ov.target_page,
            "verbatim": verbatim,
            "source_verbatim": verbatim,
            "kind": ov.kind,
            "op": ov.op,
            "active": _doss_active(ov.source_doc_id, filed_by_doc, as_of),
        })
    return out


def _doss_intra_overrides(
    corpus: CorpusGraph,
    cited_ids: set[str],
    filed_by_doc: Mapping[str, str],
    as_of: str,
    docs_by_id: Mapping[str, Any],
    struck: _DossStruck,
    taken: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for doc_id in corpus.ordered_doc_ids:
        graph = corpus.docs[doc_id].graph
        doc = docs_by_id.get(doc_id)
        for target_canon, edges in sorted((graph.incoming_overrides or {}).items()):
            target_node = graph.nodes_by_canon.get(target_canon)
            target_id = target_node.id if target_node is not None else target_canon
            if cited_ids and target_id not in cited_ids and target_canon not in cited_ids:
                continue
            for edge in edges:
                key = (doc_id, edge.source_id, target_id, edge.page_number, edge.verbatim)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                if doc is not None and struck.has(doc_id) and struck.is_struck(
                    doc_id, doc, edge.verbatim, edge.page_number
                ):
                    struck.record(doc_id, edge.page_number, "override",
                                  _norm_ws_lower(edge.verbatim))
                    continue
                verbatim = struck.excise(doc_id, _norm_ws(edge.verbatim), edge.page_number)
                oid = _doss_unique_id(f"{doc_id}#{edge.source_id}@p{edge.page_number}:override", taken)
                out.append({
                    "override_id": oid,
                    "target_doc_id": doc_id,
                    "target_section_id": target_id,
                    "section_id": target_id,
                    "target_node_id": target_id,
                    "source_doc_id": doc_id,
                    "source_node_id": edge.source_id,
                    "page_number": edge.page_number,
                    "source_page": edge.page_number,
                    "target_page": target_node.page_start if target_node is not None else None,
                    "verbatim": verbatim,
                    "source_verbatim": verbatim,
                    "kind": edge.kind,
                    "op": edge.kind,
                    "active": _doss_active(doc_id, filed_by_doc, as_of),
                })
    return out


# ---------------------------------------------------------------------------
# Rendering with truncation priority
# ---------------------------------------------------------------------------

def _doss_truncate_at(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    if cap <= 0:
        return ""
    return text[:cap].rsplit(" ", 1)[0].rstrip() if cap > 1 else text[:cap]


def _doss_render(
    *,
    header_lines: list[str],
    overrides: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    closure_entries: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    footer_template: str,
    budget: int,
    qstems: Any = frozenset(),
    qnums: Any = frozenset(),
) -> tuple[str, bool, int]:
    """Assemble text: header+overrides, floored prose, ranked catalog last.

    The machine-readable catalog stays complete; rendered catalog
    lines are a query-ranked subset fitted to leftover budget.
    """
    footer = footer_template.format(chars=99999)
    prose_floor = int(budget * 0.30)
    catalog_floor = int(budget * 0.15)
    verbatim_cap = 180
    while True:
        override_lines = [_doss_override_line(ov, verbatim_cap) for ov in overrides]
        head_parts = ["\n".join(header_lines)]
        if override_lines:
            head_parts.append(
                f"## Overrides ({len(override_lines)})\n" + "\n".join(override_lines))
        mandatory = "\n\n".join(head_parts)
        if len(mandatory) + 2 + len(footer) + prose_floor + catalog_floor <= budget or verbatim_cap <= 0:
            break
        verbatim_cap //= 2

    prose_budget = max(0, budget - len(mandatory) - 8 - len(footer) - catalog_floor)
    prose_budget = max(
        prose_budget,
        min(prose_floor, max(0, budget - len(mandatory) - 8 - len(footer))),
    )
    truncated = False
    parts = [mandatory] if mandatory else []
    prose_used = 0

    def _add_block(title: str, lines: list[str], limit: int | None = None) -> None:
        nonlocal prose_used, truncated
        if not lines:
            return
        sep = 2 if parts else 0
        avail = prose_budget - prose_used - sep
        if limit is not None:
            avail = min(avail, limit)
        if avail < len(title) + 40:
            truncated = True
            return
        block_lines = [title]
        used_block = len(title)
        stopped = False
        for line in lines:
            cost = 1 + len(line)
            if used_block + cost <= avail:
                block_lines.append(line)
                used_block += cost
                continue
            rem = avail - used_block - 1
            if rem > 250:
                block_lines.append(_doss_truncate_at(line, rem))
            stopped = True
            truncated = True
            break
        if len(block_lines) > 1:
            joined = "\n".join(block_lines)
            parts.append(joined)
            prose_used += sep + len(joined)
        elif stopped:
            truncated = True

    closure_lines: list[str] = []
    for entry in closure_entries:
        text_one = _norm_ws(str(entry.get("text") or ""))
        if len(text_one) > 1200:
            text_one = _doss_truncate_at(text_one, 1200)
        if text_one:
            closure_lines.append(f"- {text_one}")
    window_lines: list[str] = []
    for win in windows:
        text_one = _norm_ws(str(win.get("text") or ""))
        if len(text_one) > 900:
            text_one = _doss_truncate_at(text_one, 900)
        if text_one:
            window_lines.append(f"- [{win.get('doc_id')} p{win.get('page_number')}] {text_one}")
    windows_reserve = min(
        int(budget * 0.20),
        sum(len(x) + 1 for x in window_lines),
        prose_budget,
    )
    _add_block(
        "## Closure evidence", closure_lines,
        limit=max(0, prose_budget - windows_reserve),
    )
    _add_block("## Relevant passages", window_lines)

    # Ranked catalog subset into whatever budget prose left behind.
    catalog_rendered = 0
    if catalog:
        # IDF over catalog row tokens: period/date tokens appearing on
        # hundreds of rows must not outrank rare content row tokens.
        _df: dict[str, int] = {}
        for _e in catalog:
            for _t in {_doss_stem(t) for t in _DOSS_TOKEN_RE.findall(
                    f"{_e.get('row_key') or ''} {_e.get('period_key') or ''}".lower())}:
                _df[_t] = _df.get(_t, 0) + 1
        _ncat = max(1, len(catalog))

        _months = frozenset({
            "january", "february", "march", "april", "may", "june", "july",
            "august", "september", "october", "november", "december"})
        _month_num = {
            "january": "01", "february": "02", "march": "03", "april": "04",
            "may": "05", "june": "06", "july": "07", "august": "08",
            "september": "09", "october": "10", "november": "11", "december": "12"}

        def _rank(entry: Mapping[str, Any]) -> tuple[Any, ...]:
            row_low = f"{entry.get('row_key')} {entry.get('period_key')}".lower()
            verb_low = str(entry.get("verbatim") or "").lower()
            # Content tokens only: month names and bare numbers in a stub
            # or period must not masquerade as row relevance (period
            # matching is the qnums bonus below, scored separately).
            _row_stems = {_doss_stem(t) for t in _DOSS_TOKEN_RE.findall(row_low)
                          if not t.isdigit() and t not in _months}
            _qvocab = {_doss_stem(str(s)) for s in qstems
                       if not str(s).isdigit() and s not in _months}
            score = 10 * sum(0.15 + 0.85 * (_ncat - _df.get(t, 0)) / _ncat
                             for t in (_row_stems & _qvocab)) \
                + 3 * _doss_score_text(verb_low, _qvocab)
            tier = 0 if ((entry.get("restated") or entry.get("contradiction"))
                         and score > 0) else 1
            if qnums:
                cand = set(_DOSS_TOKEN_RE.findall(row_low)) | set(_DOSS_TOKEN_RE.findall(verb_low))
                # Split fused tokens ("2026-09-30" is one token) so period
                # parts can match query numbers; month names in the query
                # also match their period month numbers (09 and 9).
                cand |= {p for tok in list(cand) for p in tok.split("-") if p}
                _qall = set(qnums)
                for _mn, _mnum in _month_num.items():
                    if _mn in qstems:
                        _qall.add(_mnum)
                        _qall.add(str(int(_mnum)))
                cand.add(re.sub(r"[^0-9.]", "", _doss_fmt_num(entry.get("latest_value"))))
                cand.add(re.sub(r"[^0-9.]", "", str(entry.get("raw_value") or "")))
                score += 25 * len(_qall & cand)
                try:
                    latest = float(entry.get("latest_value"))  # type: ignore[arg-type]
                    for qn in qnums:
                        try:
                            if float(qn) == latest:
                                score += 50
                        except Exception:
                            continue
                except Exception:
                    pass
            return (tier, -score, str(entry.get("row_key") or ""), str(entry.get("period_key") or ""))

        current_len = len("\n\n".join(parts)) if parts else 0
        remaining = budget - current_len - len(footer) - 52
        picked: list[str] = []
        for entry in sorted(catalog, key=_rank):
            if remaining < 90:
                break
            line = _doss_catalog_line(entry, 90)
            cost = len(line) + 1
            if cost <= remaining:
                picked.append(line)
                remaining -= cost
            elif entry.get("restated") or entry.get("contradiction"):
                picked.append(_doss_truncate_at(line, remaining - 1))
                remaining = 0
                break
        if picked:
            title = f"## Table catalog ({len(picked)} of {len(catalog)} rows)"
            parts.append(title + "\n" + "\n".join(picked))
            catalog_rendered = len(picked)
        if catalog_rendered < len(catalog):
            truncated = True

    base = "\n\n".join(parts)
    total = len(base)
    footer_line = footer_template.format(chars=total)
    for _ in range(4):
        cand_total = len(base) + (2 if base else 0) + len(footer_line)
        if cand_total == total:
            break
        total = cand_total
        footer_line = footer_template.format(chars=total)
    text = base + ("\n\n" if base else "") + footer_line
    if len(text) > budget:
        truncated = True
        text = _doss_truncate_at(text, budget)
    return text, truncated, catalog_rendered


# ---------------------------------------------------------------------------
# Main builder (Slice 41.1)
# ---------------------------------------------------------------------------

def build_dossier(
    docs: Any,
    query: str = "",
    *,
    as_of: str | None = None,
    filed_as_of: Any = None,
    max_chars: int = MAX_DOSSIER_CHARS,
    def_depth: int = 5,
    max_depth: int = 2,
    doc_ids: Sequence[str] | None = None,
    roles: Any = None,
    seed_node_ids: Any = None,
    clean: Any = None,
    include_struck: bool = False,
    **kw: Any,
) -> SynthesisDossier:
    """Build the deterministic $0 pre-compilation dossier for synthesis.

    Args:
        docs: single ``Document``, ``{doc_id: Document}`` mapping, sequence of
            ``(doc_id, Document[, role])`` entries (or bare ``Document``s), or
            a ``CorpusGraph``. Stored output is JSON-clean; no ``Document``
            objects are embedded.
        query: natural-language synthesis question.
        as_of: optional point-in-time stamp (normalized to ISO when
            parseable); overrides filed later stay listed with
            ``active=False``, never silently dropped.
        filed_as_of: per-doc filed stamps (scalar, sequence aligned to
            ``docs`` order, or ``{doc_id: stamp}``); threaded into
            ``reconcile_tables`` and stamped onto catalog/override entries.
        max_chars: rendered ``text`` budget (default 24000).
        def_depth: defined-term unrolling depth for corpus closure (default 5).
        max_depth: override/xref hop depth for corpus closure (default 2).
        doc_ids: optional ids aligned to a bare-``Document`` sequence.
        roles: optional role hints aligned to ``docs`` or ``{doc_id: role}``.
        seed_node_ids: optional extra seed node ids (flat, or per-doc mapping).
        clean: optional text cleaner for closure bodies (default whitespace
            normalization).
        include_struck: when True, struck filtering is disabled.

    Returns:
        ``SynthesisDossier`` (a ``dict``) with canonical keys ``text``,
        ``query``, ``as_of``, ``filed_as_of``, ``filed_as_of_by_doc``,
        ``ordered_doc_ids``, ``docs``, ``sections``, ``section_details``,
        ``overrides``, ``override_snippets``, ``table_catalog``,
        ``closure_entries``, ``hops``, ``definitions``, ``defined_terms``,
        ``windows``, ``struck_dropped``, ``struck_dropped_spans``,
        ``reconciliation``, ``corpus_graph``, and ``stats``. Every key is
        present even when empty.
    """
    # Tolerate swapped (query, docs) call shape and common kw aliases.
    if isinstance(docs, str) and query is not None and not isinstance(query, str):
        docs, query = query, docs
    if not isinstance(query, str):
        query = str(query or "")
    for alias in ("question", "query_text"):
        if alias in kw and not query:
            query = str(kw.pop(alias) or "")
    for alias in ("max_dossier_chars", "char_budget", "budget", "limit"):
        if alias in kw:
            max_chars = kw.pop(alias)
    if "seed_ids" in kw and seed_node_ids is None:
        seed_node_ids = kw.pop("seed_ids")
    if "seeds" in kw and seed_node_ids is None:
        seed_node_ids = kw.pop("seeds")
    if "filed_asof" in kw and filed_as_of is None:
        filed_as_of = kw.pop("filed_asof")
    try:
        budget = int(max_chars) if max_chars else MAX_DOSSIER_CHARS
    except Exception:
        budget = MAX_DOSSIER_CHARS
    if budget <= 0:
        budget = MAX_DOSSIER_CHARS

    as_of_raw = as_of
    if isinstance(as_of_raw, (list, tuple)):
        as_of_raw = as_of_raw[0] if as_of_raw else None
    as_of_norm = _doss_norm_date(as_of_raw) if as_of_raw else ""

    entries, given_corpus = _doss_normalize_docs(docs, doc_ids, roles)
    docs_by_id: dict[str, Any] = {did: doc for did, doc, _h in entries}
    ordered_input_ids = [did for did, _doc, _h in entries]

    if given_corpus is not None and set(given_corpus.ordered_doc_ids) == set(docs_by_id):
        corpus = given_corpus
    elif entries:
        corpus = build_corpus_graph([(did, doc, hint) for did, doc, hint in entries])
    else:
        corpus = CorpusGraph(
            docs={}, ordered_doc_ids=(), attachments_index={},
            resolved_gaps=[], unresolved_gaps=[], cross_doc_overrides=[],
        )
    ordered_ids = list(corpus.ordered_doc_ids) or ordered_input_ids
    # Keep caller doc objects authoritative if ids were suffixed above.
    for did in ordered_ids:
        if did in corpus.docs:
            docs_by_id.setdefault(did, corpus.docs[did].doc)

    filed_by_doc = _doss_resolve_filed(entries, corpus, filed_as_of)
    filed_list = [filed_by_doc.get(did, "") for did in ordered_ids]
    input_pages = sum(len(getattr(doc, "pages", ()) or ()) for doc in docs_by_id.values())
    input_chars = sum(
        len(p.text or "") for doc in docs_by_id.values() for p in (getattr(doc, "pages", ()) or ())
    )

    struck = _DossStruck(docs_by_id, include_struck)

    # --- Table catalog (reconciled; struck-latest rows dropped) ---
    reconcile_summary: dict[str, Any] = {
        "decision": "NEEDS_REVIEW",
        "doc_ids": list(ordered_ids),
        "restated_count": 0,
        "unchanged_count": 0,
        "drift_count": 0,
        "baseline_mismatch_count": 0,
        "alias_map": {},
        "aligned_count": 0,
        "order_corrected_by_filed_as_of": False,
        "unit_ambiguous_count": 0,
        "duplicate_claim_count": 0,
    }
    catalog: list[dict[str, Any]] = []
    if entries:
        ordered_entries = [
            (did, docs_by_id[did], corpus.docs[did].role if did in corpus.docs else None)
            for did in ordered_ids if did in docs_by_id
        ]
        docs_arg: Any = ordered_entries if len(ordered_entries) != 1 else [ordered_entries[0][1]]
        rec_kwargs: dict[str, Any] = {"align_renamed": True}
        if len(ordered_entries) == 1:
            rec_kwargs["doc_ids"] = [ordered_entries[0][0]]
            rec_kwargs["filed_as_of"] = [filed_list[ordered_ids.index(ordered_entries[0][0])]
                                         if ordered_entries[0][0] in ordered_ids else ""]
        else:
            rec_kwargs["filed_as_of"] = filed_list
        try:
            rec = reconcile_tables(docs_arg, **rec_kwargs)
        except Exception:
            rec = {"items": [], "decision": "NEEDS_REVIEW"}
        if isinstance(rec, Mapping) and rec:
            for key in (
                "decision", "restated_count", "unchanged_count", "drift_count",
                "baseline_mismatch_count", "alias_map", "aligned_count",
                "order_corrected_by_filed_as_of", "unit_ambiguous_count",
                "duplicate_claim_count",
            ):
                if key in rec:
                    reconcile_summary[key] = rec[key]
            reconcile_summary["doc_ids"] = list(rec.get("doc_ids") or ordered_ids)
            try:
                catalog = _doss_catalog(rec, docs_by_id, struck)
            except Exception:
                catalog = []

    cross_overrides = _doss_cross_overrides(corpus, filed_by_doc, as_of_norm, docs_by_id, struck)

    # --- Seeds, windows, closure ---
    qterms = _doss_terms(query)
    qstems = {_doss_stem(t) for t in qterms}
    qnums = _doss_query_numbers(query)
    qrefs = set(_extract_typed_refs(query))

    seed_map: dict[str, list[str]] = {}
    node_by_doc: dict[str, dict[str, Any]] = {}
    if isinstance(seed_node_ids, Mapping):
        extra_by_doc = {str(k): [str(x) for x in v] for k, v in seed_node_ids.items()}
    elif isinstance(seed_node_ids, (list, tuple)):
        extra_by_doc = {did: [str(x) for x in seed_node_ids] for did in ordered_ids}
    elif seed_node_ids:
        extra_by_doc = {did: [str(seed_node_ids)] for did in ordered_ids}
    else:
        extra_by_doc = {did: [] for did in ordered_ids}

    for did in ordered_ids:
        if did not in corpus.docs:
            continue
        seeds, by_id = _doss_seed_nodes(corpus, did, qstems, qnums, qrefs, extra_by_doc.get(did, []))
        seed_map[did] = seeds
        node_by_doc[did] = by_id

    windows = _doss_windows(
        corpus=corpus, docs_by_id=docs_by_id, qstems=qstems, qnums=qnums, struck=struck)

    # Reserve: header+overrides are sized first; closure keeps a floor
    # share, windows a reserve, and rendered catalog lines take only
    # leftover (machine catalog stays complete regardless of size).
    mandatory_est = 600 + sum(len(_doss_override_line(ov, 180)) + 1 for ov in cross_overrides)
    mandatory_est += 400  # intra-doc overrides + section headers allowance
    window_est = min(6000, sum(len(w["text"]) + 40 for w in windows))
    closure_budget = max(
        int(budget * 0.15),
        budget - mandatory_est - window_est - int(budget * 0.15) - 400,
    )

    clean_fn = clean if callable(clean) else _norm_ws
    closure_entries: list[dict[str, Any]] = []
    hops: list[str] = []
    intra_override_ids: list[str] = []
    definition_terms: list[str] = []
    seen_entry_keys: set[str] = set()
    low_ctx_parts: list[str] = []
    used_closure = 0

    def _entry_page(text: str) -> int | None:
        m = _DOSS_HEAD_RE.match(text or "")
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
        m2 = re.search(r"\bPage\s+(\d+)\b", text[:60])
        return int(m2.group(1)) if m2 else None

    def _push_entry(kind: str, doc_id: str, label: str, node_id: Any,
                    page_number: Any, text: str, verbatim: str) -> bool:
        nonlocal used_closure
        doc = docs_by_id.get(doc_id)
        cleaned = _norm_ws(text or "")
        if not cleaned or len(cleaned) < 12:
            return False
        page = page_number if page_number is not None else _entry_page(cleaned)
        if doc is not None and struck.has(doc_id):
            cleaned = struck.filter_text(doc_id, doc, cleaned, page, kind="closure")
            if len(cleaned) < 12:
                return False
        key = _norm_ws_lower(_DOSS_BRACKET_RE.sub("", cleaned, count=1))[:100]
        if key in seen_entry_keys:
            return False
        seen_entry_keys.add(key)
        closure_entries.append({
            "kind": kind,
            "doc_id": doc_id,
            "label": label,
            "node_id": node_id,
            "page_number": page,
            "text": cleaned,
            "verbatim": verbatim or cleaned,
        })
        used_closure += len(cleaned) + 40
        low_ctx_parts.append(cleaned.lower()[:2000])
        return True

    seed_rank = sorted(
        ordered_ids,
        key=lambda d: (0 if seed_map.get(d) else 1, d),
    )
    any_seeds = any(seed_map.get(d) for d in ordered_ids)
    closure_targets = seed_rank if any_seeds else ordered_ids[:1]
    for did in closure_targets:
        if did not in corpus.docs:
            continue
        remaining = closure_budget - used_closure
        if remaining < 200:
            break
        doc_windows = [w["text"] for w in windows if w["doc_id"] == did][:3]
        try:
            out = expand_corpus_closure(
                corpus,
                did,
                seed_map.get(did, []),
                seed_texts=[query, *doc_windows],
                clean=clean_fn,
                max_chars=int(remaining),
                already_norm_ctx="\n".join(low_ctx_parts)[:6000],
                query_terms=qterms,
                max_depth=int(max_depth),
                def_depth=int(def_depth),
            )
        except Exception:
            continue
        if not isinstance(out, Mapping):
            continue
        for nid in out.get("hops") or []:
            if nid and nid not in hops:
                hops.append(str(nid))
        for nid in out.get("overrides") or []:
            if nid and nid not in intra_override_ids:
                intra_override_ids.append(str(nid))
        for term in out.get("definitions") or []:
            if term and term not in definition_terms:
                definition_terms.append(str(term))
        for item in out.get("cross_doc_entries") or []:
            if not isinstance(item, Mapping):
                continue
            _push_entry(
                str(item.get("kind") or "cross"),
                str(item.get("doc_id") or did),
                str(item.get("label") or ""),
                item.get("label"),
                item.get("page_number"),
                str(item.get("text") or ""),
                str(item.get("verbatim") or ""),
            )
        for entry in out.get("entries") or []:
            if isinstance(entry, (tuple, list)) and len(entry) >= 3:
                kind_e, nid_e, text_e = str(entry[0]), str(entry[1]), str(entry[2])
                # Cross entries already pushed above from cross_doc_entries;
                # _push_entry dedupes by bracket-stripped body prefix.
                body = _DOSS_BRACKET_RE.sub("", text_e, count=1)
                _push_entry(kind_e, did, nid_e, nid_e, _entry_page(text_e), text_e, body)

    # Dedup windows already fully covered by closure prose.
    closure_blob = "\n".join(_norm_ws_lower(e["text"])[:4000] for e in closure_entries)
    kept_windows: list[dict[str, Any]] = []
    for win in windows:
        core = _norm_ws_lower(win["text"])[:80]
        if core and core in closure_blob:
            continue
        kept_windows.append(win)

    # --- Sections (seeds + hops) and details ---
    section_ids_set: set[str] = set(hops)
    for did in ordered_ids:
        for nid in seed_map.get(did, []):
            section_ids_set.add(nid)
    sections_sorted = sorted(section_ids_set)

    detail_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for did in ordered_ids:
        by_id = node_by_doc.get(did) or {}
        graph = corpus.docs[did].graph if did in corpus.docs else None
        wanted = set(seed_map.get(did, [])) | set(hops)
        for nid in sorted(wanted):
            node = by_id.get(nid)
            if node is None and graph is not None:
                node = graph.nodes_by_canon.get(_canon_nid(nid))
            if node is None:
                continue
            first_line = ""
            for ln in (node.body or "").splitlines():
                if ln.strip():
                    first_line = ln.strip()
                    break
            verb = first_line or (node.title or nid)
            if struck.has(did):
                verb = struck.excise(did, _norm_ws(verb), node.page_start)
            detail_by_key[(did, nid)] = {
                "section_id": nid,
                "doc_id": did,
                "page_number": node.page_start,
                "title": _norm_ws(node.title or ""),
                "verbatim": verb[:200],
            }
    for entry in closure_entries:
        key = (entry["doc_id"], str(entry.get("node_id") or entry.get("label") or ""))
        nid = key[1]
        if nid and nid in section_ids_set and key not in detail_by_key:
            body = _DOSS_HEAD_RE.sub("", _norm_ws(str(entry.get("text") or "")), count=1)
            detail_by_key[key] = {
                "section_id": nid,
                "doc_id": entry["doc_id"],
                "page_number": entry.get("page_number"),
                "title": "",
                "verbatim": body[:200],
            }
    section_details = [detail_by_key[k] for k in sorted(detail_by_key)]

    # --- Defined-term details ---
    defined_terms: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    for term in definition_terms:
        tnorm = term.lower()
        if tnorm in seen_terms:
            continue
        seen_terms.add(tnorm)
        hit: dict[str, Any] | None = None
        for did in ordered_ids:
            graph = corpus.docs[did].graph if did in corpus.docs else None
            if graph is None:
                continue
            dt = (graph.definitions or {}).get(tnorm)
            if dt is not None:
                verb = struck.excise(did, _norm_ws(dt.verbatim or ""), dt.page_number) \
                    if struck.has(did) else _norm_ws(dt.verbatim or "")
                hit = {
                    "term": dt.term,
                    "doc_id": did,
                    "page_number": dt.page_number,
                    "verbatim": verb,
                }
                break
        defined_terms.append(hit or {"term": term, "doc_id": None, "page_number": None, "verbatim": ""})
    defined_terms.sort(key=lambda d: str(d.get("term") or "").lower())

    # --- Overrides: cross (full set) + intra targeting cited sections ---
    taken_ids = {ov["override_id"] for ov in cross_overrides}
    intra_overrides = _doss_intra_overrides(
        corpus, set(sections_sorted), filed_by_doc, as_of_norm, docs_by_id, struck, taken_ids)
    overrides_all = cross_overrides + intra_overrides
    overrides_all.sort(key=lambda ov: str(ov.get("override_id") or ""))
    override_snippets = {
        str(ov["override_id"]): str(ov.get("verbatim") or "") for ov in overrides_all
    }

    # --- Render ---
    total_pages = input_pages
    header_lines = [
        "# Synthesis dossier",
        f"Query: {query}",
        f"As of: {as_of_norm or '-'}; Filed as of: {', '.join(x for x in filed_list if x) or '-'}",
        f"Docs: {', '.join(ordered_ids) or '-'} ({total_pages} pages); "
        f"Sections: {', '.join(sections_sorted) or '-'}",
    ]
    footer_template = (
        "Stats: pages={pages}; chars_in={chars_in}; chars_out={chars}; "
        "struck_dropped={struck}; restated={restated}; overrides={overrides}"
    ).format(
        pages=total_pages, chars_in=input_chars, chars="{chars}",
        struck=len(struck.records),
        restated=int(reconcile_summary.get("restated_count") or 0),
        overrides=len(overrides_all),
    )
    text, truncated_prose, catalog_text_rows = _doss_render(
        header_lines=header_lines,
        overrides=overrides_all,
        catalog=catalog,
        closure_entries=closure_entries,
        windows=kept_windows,
        footer_template=footer_template,
        budget=budget,
        qstems=qstems,
        qnums=qnums,
    )

    docs_inventory: list[dict[str, Any]] = []
    for did in ordered_ids:
        cdoc = corpus.docs.get(did)
        doc = docs_by_id.get(did)
        docs_inventory.append({
            "doc_id": did,
            "role": cdoc.role if cdoc is not None else None,
            "page_count": len(getattr(doc, "pages", ()) or ()) if doc is not None else 0,
            "date_iso": cdoc.date_iso if cdoc is not None else None,
            "revision_number": cdoc.revision_number if cdoc is not None else None,
        })

    try:
        corpus_summary = corpus.to_dict()
    except Exception:
        corpus_summary = {"ordered_doc_ids": list(ordered_ids)}

    dossier = SynthesisDossier()
    dossier.update({
        "text": text,
        "query": query,
        "as_of": as_of_norm or None,
        "filed_as_of": filed_list,
        "filed_as_of_by_doc": dict(filed_by_doc),
        "ordered_doc_ids": list(ordered_ids),
        "doc_ids": list(ordered_ids),
        "docs": docs_inventory,
        "sections": sections_sorted,
        "section_details": section_details,
        "overrides": overrides_all,
        "override_snippets": override_snippets,
        "table_catalog": catalog,
        "closure_entries": closure_entries,
        "hops": hops,
        "definitions": list(definition_terms),
        "defined_terms": defined_terms,
        "windows": kept_windows,
        "struck_dropped": len(struck.records),
        "struck_dropped_spans": list(struck.records),
        "reconciliation": reconcile_summary,
        "corpus_graph": corpus_summary,
        "stats": {
            "input_pages": total_pages,
            "input_chars": input_chars,
            "output_chars": len(text),
            "max_chars": budget,
            "truncated_prose": bool(truncated_prose),
            "catalog_text_rows_rendered": catalog_text_rows,
            "catalog_rows_total": len(catalog),
            "doc_count": len(ordered_ids),
        },
    })
    return dossier


build_synthesis_dossier = build_dossier
build_precompilation_dossier = build_dossier
precompile_dossier = build_dossier
make_dossier = build_dossier

# === APPEND 41.2 compile_from_docs BELOW (edit/patch only, never overwrite 41.1) ===
from dataclasses import dataclass, field

# ===========================================================================
# Slice 41.2: compiler-guided synthesis & repair loop (compile_from_docs)
# ===========================================================================
#
# A pluggable proposer emits one bare candidate per round:
#
#     {"rule_program": <raw dict for compile_rule_program>,
#      "bindings": {leaf_name: binding},
#      "items": [<basket item records for evaluate_program>]}
#
# ``binding`` = {"value": scalar, "verbatim": str|[str], "doc_id"?,
# "page_number"?, "row_key"?, "period_key"?, "basis"?,
# "scale_multiplier"?, "derivation"?, "depends_on"?, "expr"?}.
# ``derivation``/``depends_on`` pass through into facts records (the
# evaluator cycle screen reads them); a candidate may also carry a
# top-level ``derived_specs`` list forwarded to ``evaluate_program``.
# Clause bindings add one of ``exception_id`` /
# ``basket_id`` / ``condition_id`` / ``window_id`` (or live under
# ``bindings["clauses"]``).  The top-level alias ``facts`` for
# ``bindings`` is accepted and normalized away.  An envelope
# ``{"candidate": <candidate>, "cost_usd": float}`` wraps the bare
# shape optionally; envelope cost is added exactly once, bare
# candidates are measured through the costs tracker around the call.
#
# A binding becomes a facts entry as
# ``{"value", "grounded", "verbatim", "doc_id", "page_number", ...}``
# where ``grounded`` is True only when every span locates exact and no
# span sits under struck ink.  Table bindings (``row_key`` /
# ``period_key`` present) additionally resolve against the dossier
# table catalog; a missing ``value`` there resolves to the catalog
# latest figure only after the row/period/basis bind passes — rows
# are never silently swapped.
#
# Each round runs the $0 compiler pass in order: envelope parse,
# ``compile_rule_program``, grounding exact + struck on every
# binding/clause/item/label span (located doc/page overwrite any
# proposer-supplied provenance), table binding against the catalog
# (missing values resolve from the catalog latest after the bind
# passes), then ``evaluate_program`` on the grounded/resolved facts
# (cycle and trace failures become diagnostics, never crashes),
# then completeness/anti-cheat checks against the seeded
# must-include overrides and the validated-node registry.
# Success means schema + grounding + binding + completeness all
# pass; a breached or review trace verdict still compiles.

SYNTH_VERSION = "1.0"
DEFAULT_MAX_ROUNDS = 4
DEFAULT_MAX_COST_USD = 1.0
MAX_DIAG_PROMPT_CHARS = 1500

_DIAG_KINDS = {
    "SCHEMA_ERROR": "RULE_UNDERSPECIFIED",
    "PROGRAM_CYCLE": "PROGRAM_CYCLE",
    "UNGROUNDED_VERBATIM": "REJECTED_UNGROUNDED",
    "STRUCK_VERBATIM": "REJECTED_STRUCK_TEXT",
    "UNGROUNDED_LEAF": "REJECTED_UNGROUNDED",
    "SUPERSEDED_RESTATEMENT": "REJECTED_SUPERSEDED_RESTATEMENT",
    "SCALE_OR_UNIT_DRIFT": "REJECTED_SCALE_OR_UNIT_DRIFT",
    "CURRENCY_MISMATCH": "REJECTED_CURRENCY_MISMATCH",
    "BASIS_MISMATCH": "REJECTED_TABLE_PROSE_DRIFT",
    "TABLE_BINDING_MISMATCH": "REJECTED_TABLE_PROSE_DRIFT",
    "CONST_CHEATING": "UNGROUNDED_CONST",
    "OMITTED_DOCUMENT_CLAUSE": "OMITTED_DOCUMENT_CLAUSE",
    "EMPTY_PROGRAM": "EMPTY_PROGRAM",
    "ORPHAN_BASKET": "ORPHAN_BASKET",
    "NON_EXECUTABLE_SOLVER_PROGRAM": "NON_EXECUTABLE_SOLVER_PROGRAM",
    "UNSCALED_TABLE_PROSE_BIND": "REJECTED_SCALE_OR_UNIT_DRIFT",
    "PROPOSER_ERROR": "PROPOSER_ERROR",
    "COST_CAP_EXCEEDED": "COST_CAP_EXCEEDED",
    "TRACE_ERROR": "TRACE_ERROR",
}

_SYN_SYSTEM = (
    "You synthesize one executable rule program from source passages. "
    "Return JSON only, no prose. The rule_program object carries program_id, "
    "a predicate object (predicate_id, statement of at least 20 operational "
    "chars, polarity_mode absence|unique|enumeration, target_entities, "
    "deontic_scope, as_of_date ISO date, optional threshold_ast), base_rule "
    "ALLOW|DENY|REQUIRE, exceptions (exception_id, effect, optional "
    "conditions/basket_id/temporal_window_id/nested exceptions), baskets "
    "(basket_id, explicit cycle_mode pre_cap|post_cap, per_item_cap and/or "
    "aggregate_cap expression), conditions (condition_id, boolean expr), "
    "temporal_windows (window_id, field, as_of, optional bounds). "
    "Expressions are data trees: field leaf {field: name}, table leaf "
    "{table: name, row: label, column: period}, const leaf {const: scalar}, "
    "ops with args. Put every source quote in bindings only, never inside "
    "rule_program nodes: bindings maps each leaf name to {value, verbatim} "
    "with verbatim copied exactly from the passages; table leaves bind with "
    "row_key and period_key from the catalog rows shown; clause quotes add "
    "exception_id/basket_id/condition_id/window_id. Every numeric cap or "
    "threshold constant must appear inside a bound verbatim. For table rows "
    "carrying several periods, bind the maximum period_key (the latest "
    "period), not a comparative prior-year column. Table figures MUST bind "
    "with row_key and period_key, and the bound value must be exactly the "
    "catalog latest_value for that row and period: copy that number, never "
    "lift a nearby percent/per-share figure or a figure from a neighboring "
    "row. For amount bindings, the value must be the figure named by the "
    "cited passage subject (the amount noun in that sentence), with the "
    "verbatim containing that figure character-exact. "
    "Predicate statement rule: phrase the statement as an operative boundary "
    "built from the query leaf names with a comparative/threshold verb, e.g. "
    "'<leaf> must not exceed <bound>', '<leaf> is at least <bound>', or "
    "'no more than <bound>'. Never open with Determine/What/Find and never "
    "use bare amount wording without the comparative verb. Set threshold_ast "
    "to the same expression tree as the principal cap or condition in the "
    "program so predicate and program agree. Copy every verbatim "
    "character-for-character from the passages, including dashes and "
    "punctuation; do not normalize, re-punctuate, or paraphrase quotes. "
    "When passages conflict across documents, bind the figure from the "
    "latest amending passage and cite that passage. Emit base_rule DENY "
    "with at least one ALLOW exception referencing a basket whose cap is "
    "a bound field; add conditions ONLY when the passage states an explicit "
    "trigger or ratio guard (otherwise leave conditions: []). Include items "
    "only when the passage or question states an explicit current or proposed "
    "usage amount (never a computed answer; omit or use items: [] otherwise), "
    "and set threshold_ast to the cap or condition expression with no answer "
    "arithmetic. Numbers stated only in "
    "the question are premises: use them as const leaves, never as "
    "quoted bindings. Diagnostic hints are not verbatim sources: never "
    "quote hint JSON; copy row labels and figures from passage text. "
    "For every override "
    "entry listed in the dossier, add one bindings.clauses entry "
    "{override_id, verbatim} whose verbatim copies the FULL override "
    "passage text exactly (entire passage, not the first line). "
    "Every declared basket must be referenced by at least one exception, "
    "a DENY program needs a reachable ALLOW exception or an active numeric "
    "bound, and every candidate must bind numeric, date, or table facts. "
    "Return {rule_program, bindings, items?}."
)

_SYN_HINT = (
    '{"rule_program": {"program_id": "prog1", "predicate": {"predicate_id": "p1", '
    '"statement": "<leaf> must not exceed <bound>", "polarity_mode": "absence", '
    '"target_entities": ["<entity>"], "deontic_scope": ["<scope>"], '
    '"as_of_date": "YYYY-MM-DD", "threshold_ast": null}, '
    '"base_rule": "DENY", '
    '"exceptions": [{"exception_id": "E1", "effect": "ALLOW", '
    '"conditions": [], "basket_id": "B1"}], '
    '"baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap", '
    '"aggregate_cap": {"field": "<cap_leaf>"}}], '
    '"conditions": [], '
    '"temporal_windows": []}, '
    '"bindings": {"<leaf>": {"value": "<scalar>", "verbatim": "<exact passage>"}}, '
    '"items": []}'
)


def _syn_diag(code: str, path: str, layer: str, reason: str, **kw: Any) -> dict[str, Any]:
    diag: dict[str, Any] = {
        "code": code,
        "kind": kw.pop("kind", None) or _DIAG_KINDS.get(code, code),
        "path": path,
        "layer": layer,
        "reason": " ".join(str(reason or "").split())[:300],
    }
    diag.update(kw)
    return diag


def _syn_fingerprint(diags: list[dict[str, Any]]) -> frozenset:
    """Round-error fingerprint: (code, path) pairs, with the reason
    prefix folded in for SCHEMA_ERROR only. Distinct schema errors
    share (code, path) but differ in reason and must not abort as
    repeats; true repeats (same reason) still fingerprint-stable."""
    return frozenset(
        (str(d.get("code")), str(d.get("path")),
         str(d.get("reason") or "")[:80] if str(d.get("code")) == "SCHEMA_ERROR" else "")
        for d in diags or [])


def _syn_jsonable(value: Any) -> Any:
    import copy as _copy
    import json as _json

    try:
        return _json.loads(_json.dumps(value, default=str))
    except Exception:
        try:
            return _copy.deepcopy(value)
        except Exception:
            return str(value)


def _syn_norm_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


@dataclass
class SynthesizedProgram:
    """One compiled (or failed) synthesis outcome.

    Fields: ``program`` (compiled RuleProgram or None), ``facts``
    (resolved binding records), ``items`` (basket items), ``trace``
    (ProgramTrace or None), ``rounds`` (proposer calls made),
    ``diagnostics_history`` (per-round diagnostic dict lists),
    ``cost_usd`` (exact tracked spend), ``status``
    (``COMPILED`` | ``COMPILE_FAILED``), plus ``meta`` notes.
    ``tables_reconciliation``/``derived_specs`` carry the solver
    context the verification trace evaluated with (table catalog
    items / candidate derived specs), None when absent, so downstream
    solvers can re-verify the program outside the synth loop.
    """

    program: Any = None
    facts: dict[str, Any] = field(default_factory=dict)
    items: list[Any] = field(default_factory=list)
    trace: Any = None
    rounds: int = 0
    diagnostics_history: list[Any] = field(default_factory=list)
    cost_usd: float = 0.0
    status: str = "COMPILE_FAILED"
    meta: dict[str, Any] = field(default_factory=dict)
    tables_reconciliation: Any = None
    derived_specs: Any = None

    @property
    def ok(self) -> bool:
        return self.status == "COMPILED"

    def to_dict(self) -> dict[str, Any]:
        prog = self.program
        if prog is not None and not isinstance(prog, dict):
            prog = prog.to_dict() if hasattr(prog, "to_dict") else _syn_jsonable(prog)
        trace = self.trace
        if trace is not None and not isinstance(trace, dict):
            trace = trace.to_dict() if hasattr(trace, "to_dict") else _syn_jsonable(trace)
        return {
            "program": prog,
            "facts": _syn_jsonable(self.facts),
            "items": _syn_jsonable(self.items),
            "trace": trace,
            "rounds": int(self.rounds),
            "diagnostics_history": _syn_jsonable(self.diagnostics_history),
            "cost_usd": round(float(self.cost_usd or 0.0), 6),
            "status": self.status,
            "meta": _syn_jsonable(self.meta),
            "tables_reconciliation": _syn_jsonable(self.tables_reconciliation),
            "derived_specs": _syn_jsonable(self.derived_specs),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.to_dict()[key]
        except KeyError:
            return default

    def keys(self) -> list[str]:
        return list(self.to_dict().keys())


def _syn_entries(docs: Any) -> list[tuple[str, Any, str]]:
    """Normalize docs to [(doc_id, Document, role)] like the firewall."""
    entries, _cg = _doss_normalize_docs(docs, None, None)
    out: list[tuple[str, Any, str]] = []
    for i, (doc_id, doc, role) in enumerate(entries):
        out.append((str(doc_id), doc, str(role or ("base" if i == 0 else "amend"))))
    if not out:
        raise ValueError("docs must be a Document, CorpusGraph, dict, or sequence")
    return out


def _syn_dossier_get(dossier: Any, key: str) -> Any:
    if dossier is None:
        return None
    try:
        val = dossier.get(key)  # type: ignore[attr-defined]
    except Exception:
        val = None
    if val is not None:
        return val
    aliases = {
        "table_catalog": ("tables", "catalog", "items"),
        "overrides": ("amendments", "cross_doc_overrides"),
        "sections": ("cited_sections",),
        "text": ("prompt", "context", "content"),
    }
    for alias in aliases.get(key, ()):
        try:
            val = dossier.get(alias)  # type: ignore[attr-defined]
        except Exception:
            val = None
        if val is not None:
            return val
    return None


def _syn_fallback_ctx(entries: list[tuple[str, Any, str]], eff_as_of: str | None) -> dict[str, Any]:
    """Minimal $0 context when no dossier can be built (catalog + graphs)."""
    catalog: list[dict[str, Any]] = []
    if any(getattr(doc, "tables", None) for _did, doc, _role in entries):
        try:
            rec = reconcile_tables([(d, doc, r) for d, doc, r in entries], align_renamed=True)
            catalog = [dict(it) for it in (rec.get("items") or []) if isinstance(it, dict)]
            for it in catalog:
                it.setdefault("latest_value", it.get("value"))
                it.setdefault("value", it.get("latest_value"))
        except Exception:
            catalog = []
    overrides: list[dict[str, Any]] = []
    try:
        from .layout.graph import build_graph as _bg

        for doc_id, doc, _role in entries:
            graph = _bg(doc)
            per_target = getattr(graph, "incoming_overrides", None) or {}
            for target, vedges in per_target.items():
                for edge in vedges or []:
                    verb = str(getattr(edge, "verbatim", "") or "")
                    active = True
                    vt = _syn_validity_bounds(doc, doc_id, verb, eff_as_of)
                    if vt is not None:
                        active = vt
                    overrides.append({
                        "override_id": f"{doc_id}:{target}:{getattr(edge, 'page_number', 0)}",
                        "target_doc_id": doc_id,
                        "target_section_id": str(target),
                        "section_id": str(target),
                        "source_doc_id": doc_id,
                        "page_number": int(getattr(edge, "page_number", 0) or 0),
                        "source_page": int(getattr(edge, "page_number", 0) or 0),
                        "verbatim": verb,
                        "source_verbatim": verb,
                        "kind": str(getattr(edge, "kind", "") or "override"),
                        "active": bool(active),
                    })
    except Exception:
        pass
    chunks: list[str] = []
    budget = 24000
    for doc_id, doc, _role in entries:
        body = "\n".join((p.text or "") for p in (doc.pages or []))
        chunks.append(f"[{doc_id}]\n{body}")
    text = "\n\n".join(chunks)[:budget]
    return {"catalog": catalog, "overrides": overrides, "sections": [],
            "text": text, "snippets": {}, "dossier_as_of": eff_as_of}


def _syn_validity_bounds(doc: Any, doc_id: str, section_text: str, eff_as_of: str | None) -> bool | None:
    """False when the snippet window is lapsed/not-yet-live at eff_as_of."""
    if not eff_as_of:
        return None
    try:
        from .temporal import extract_validity as _ev

        vw = _ev(doc, doc_id, section_text=section_text or "")
    except Exception:
        return None
    valid_from = vw.get("valid_from")
    valid_to = vw.get("valid_to")
    if valid_from and eff_as_of < valid_from:
        return False
    if valid_to and eff_as_of > valid_to:
        return False
    return True


def _syn_context(docs: Any, entries: list[tuple[str, Any, str]], dossier: Any,
                 query: str, eff_as_of: str | None, eff_filed: Any) -> dict[str, Any]:
    missing: list[str] = []
    src: Any = dossier
    if src is None:
        try:
            src = build_dossier(docs, query, as_of=eff_as_of, filed_as_of=eff_filed)
        except TypeError:
            try:
                src = build_dossier(docs, query)
            except Exception:
                src = None
        except Exception:
            src = None
    if src is None:
        ctx = _syn_fallback_ctx(entries, eff_as_of)
        ctx["missing"] = ["dossier"]
        ctx["raw"] = None
        ctx["query"] = query
        return ctx
    catalog_raw = _syn_dossier_get(src, "table_catalog")
    if catalog_raw is None:
        catalog_raw = []
        missing.append("table_catalog")
    overrides_raw = _syn_dossier_get(src, "overrides")
    if overrides_raw is None:
        overrides_raw = []
        missing.append("overrides")
    sections_raw = _syn_dossier_get(src, "sections")
    if sections_raw is None:
        sections_raw = []
        missing.append("sections")
    text_raw = _syn_dossier_get(src, "text")
    if text_raw is None:
        text_raw = ""
        missing.append("text")
    catalog = [dict(it) for it in catalog_raw if isinstance(it, dict)] \
        if isinstance(catalog_raw, (list, tuple)) else []
    overrides = [dict(it) for it in overrides_raw if isinstance(it, dict)] \
        if isinstance(overrides_raw, (list, tuple)) else []
    sections = [str(s) for s in sections_raw if str(s).strip()] \
        if isinstance(sections_raw, (list, tuple)) else []
    snippets = _syn_dossier_get(src, "override_snippets") or {}
    if not isinstance(snippets, dict):
        snippets = {}
    return {
        "catalog": catalog,
        "overrides": overrides,
        "sections": sections,
        "text": str(text_raw or ""),
        "snippets": dict(snippets),
        "dossier_as_of": _syn_dossier_get(src, "as_of") or eff_as_of,
        "missing": missing,
        "raw": src,
        "query": query,
    }


class _SynRegistry:
    """Validated-node registry + must-include override seed.

    Tier A anti-cheat triggers (the only deletion/emptying guards):
    dossier active overrides targeting cited sections (must-include
    seed), grounded node content (exact-located, unstruck clause/label/
    cap spans), and grounded leaf refs keyed by ref.  Nodes whose
    content never grounded stay freely deletable — that is a legal
    hallucination repair, not a cheat.  Structural fingerprints ride
    along as diagnostic evidence only, never as identity registration.
    """

    def __init__(self, must_include: list[dict[str, Any]]) -> None:
        self.must_include = must_include
        self.nodes: dict[tuple[str, str], frozenset[str]] = {}
        self.leaves: dict[str, dict[str, Any]] = {}


def _syn_target_in_sections(target: str, sections: list[str]) -> bool:
    if not sections:
        return True
    try:
        from .normalize.canonical import _sec_match, _section_cores
    except Exception:
        norm = _syn_norm_ws(target).lower()
        return any(norm == _syn_norm_ws(s).lower() for s in sections)
    cores: set[str] = set()
    for sec in sections:
        cores |= _section_cores(str(sec))
        cores |= _section_cores(f"section {sec}")
    if _sec_match(str(target), cores):
        return True
    tnorm = _syn_norm_ws(target).lower()
    return any(tnorm == _syn_norm_ws(s).lower() for s in sections)


def _syn_must_include(ctx: dict[str, Any], entries: list[tuple[str, Any, str]],
                      eff_as_of: str | None) -> list[dict[str, Any]]:
    by_id = {d: doc for d, doc, _r in entries}
    sections = ctx.get("sections") or []
    seeded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ov in ctx.get("overrides") or []:
        if not isinstance(ov, dict):
            continue
        if ov.get("active") is False:
            continue
        target = str(ov.get("target_section_id") or ov.get("section_id")
                     or ov.get("target_node_id") or "")
        # Must-include = active overrides targeting CITED sections. With a
        # non-empty cited list, an empty/unknown target is not a
        # cited-section target and never seeds (perennial-OMITTED guard);
        # with no cited list, legacy seeding semantics are preserved.
        if sections and (not target or not _syn_target_in_sections(target, sections)):
            continue
        verb = str(ov.get("source_verbatim") or ov.get("verbatim") or "")
        src_doc = str(ov.get("source_doc_id") or ov.get("target_doc_id") or "")
        if eff_as_of and verb and src_doc in by_id:
            live = _syn_validity_bounds(by_id[src_doc], src_doc, verb, eff_as_of)
            if live is False:
                continue
        oid = str(ov.get("override_id") or f"{src_doc}:{target}")
        if oid in seen:
            continue
        seen.add(oid)
        seeded.append({
            "override_id": oid,
            "target_section_id": target,
            "source_doc_id": src_doc,
            "target_doc_id": str(ov.get("target_doc_id") or src_doc),
            "verbatim": verb,
            "page_number": ov.get("page_number", ov.get("source_page")),
            "kind": str(ov.get("kind") or ""),
        })
    return seeded


def _syn_spans_of(raw: Any) -> list[str]:
    if isinstance(raw, str) and raw.strip():
        return [" ".join(raw.split())]
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(" ".join(item.split()))
        return out
    return []


def _syn_norm_binding(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return {"value": entry, "verbatim": None, "doc_id": None, "page_number": None,
                "row_key": None, "period_key": None, "basis": None,
                "scale_multiplier": None, "scale": None,
                "derivation": None, "depends_on": None, "expr": None}
    verb = entry.get("verbatim", entry.get("quote", entry.get("spans", entry.get("span"))))
    return {
        "value": entry.get("value", entry.get("amount")),
        "verbatim": verb,
        "doc_id": entry.get("doc_id", entry.get("doc")),
        "page_number": entry.get("page_number", entry.get("page")),
        "row_key": entry.get("row_key", entry.get("row", entry.get("label"))),
        "period_key": entry.get("period_key", entry.get("period", entry.get("column", entry.get("col")))),
        "basis": entry.get("basis", entry.get("accounting_basis")),
        "scale_multiplier": entry.get("scale_multiplier"),
        "scale": entry.get("scale"),
        "derivation": entry.get("derivation"),
        "depends_on": entry.get("depends_on"),
        "expr": entry.get("expr"),
    }


_NODE_ID_KEYS = (
    ("exception_id", "exception"),
    ("basket_id", "basket"),
    ("condition_id", "condition"),
    ("window_id", "window"),
    ("override_id", "override"),
)


def _syn_norm_bindings(raw: Any) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Normalize proposer bindings to (named bindings, clause bindings)."""
    named: dict[str, dict[str, Any]] = {}
    clauses: list[dict[str, Any]] = []

    def _clause(entry: Mapping[str, Any]) -> dict[str, Any]:
        out = _syn_norm_binding(entry)
        for key, kind in _NODE_ID_KEYS:
            if entry.get(key):
                out["node_kind"] = kind
                out["node_id"] = str(entry[key])
                break
        return out

    def _is_clause(entry: Any) -> bool:
        return isinstance(entry, dict) and any(entry.get(k) for k, _kind in _NODE_ID_KEYS) \
            and not entry.get("field") and not entry.get("name") and not entry.get("leaf")

    if isinstance(raw, dict):
        for key, val in raw.items():
            if str(key) in ("clauses", "__clauses__") and isinstance(val, (list, tuple)):
                for entry in val:
                    if isinstance(entry, dict):
                        clauses.append(_clause(entry))
                continue
            if _is_clause(val):
                c = _clause(val)  # type: ignore[arg-type]
                if "node_id" not in c:
                    c["node_id"] = str(key)
                clauses.append(c)
                continue
            named[str(key)] = _syn_norm_binding(val)
    elif isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            if _is_clause(entry):
                clauses.append(_clause(entry))
                continue
            name = entry.get("field") or entry.get("name") or entry.get("leaf") or entry.get("id")
            if name:
                named[str(name)] = _syn_norm_binding(entry)
    return named, clauses


def _syn_parse_candidate(raw: Any, tracker_delta: float) -> tuple[dict[str, Any] | None, float, str | None]:
    """Parse proposer output to (bare candidate, cost_add, error)."""
    cost_add = float(tracker_delta or 0.0)
    obj: Any = raw
    if isinstance(obj, str):
        text = obj.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1] if len(lines) > 2 and lines[-1].strip().startswith("```") else lines[1:])
        try:
            import json as _json

            obj = _json.loads(text)
        except Exception as exc:
            return None, cost_add, f"proposer returned unparseable JSON: {exc}"
    if not isinstance(obj, dict):
        return None, cost_add, f"proposer returned {type(obj).__name__}, expected candidate object"
    cand: Any = obj
    if isinstance(obj.get("candidate"), dict):
        cand = obj["candidate"]
        env_cost = obj.get("cost_usd")
        if isinstance(env_cost, (int, float)) and not isinstance(env_cost, bool):
            cost_add = float(env_cost)
    elif isinstance(obj.get("cost_usd"), (int, float)) and not isinstance(obj.get("cost_usd"), bool) \
            and ("rule_program" in obj or "program" in obj or "bindings" in obj or "facts" in obj):
        cost_add = float(obj["cost_usd"])
        cand = {k: v for k, v in obj.items() if k != "cost_usd"}
    if not any(k in cand for k in ("rule_program", "program", "bindings", "facts", "base_rule", "predicate")):
        return None, cost_add, "proposer candidate lacks rule_program/bindings"
    bare = {
        "rule_program": cand.get("rule_program", cand.get("program")),
        "bindings": cand.get("bindings", cand.get("facts", {})),
        "items": cand.get("items", []),
        "derived_specs": cand.get("derived_specs"),
    }
    return bare, cost_add, None


def _syn_dispatch(fn: Any, system: str, user: str, hint: str, prompt: dict[str, Any],
                  model: str | None) -> Any:
    if fn is None:
        from .lm import DEFAULT_MODEL as _DM
        from .lm import chat as _chat

        return _chat(system, user, hint, model=model or _DM)
    import inspect as _inspect

    try:
        params = list(_inspect.signature(fn).parameters.values())
    except Exception:
        params = []
    positional = [p for p in params if p.kind in (
        _inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    has_var = any(p.kind == _inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_var or len(positional) >= 3:
        return fn(system, user, hint)
    if len(positional) == 2:
        try:
            return fn(system, user)
        except TypeError:
            return fn(user, prompt)
    if len(positional) == 1:
        name = positional[0].name.lower()
        if name in ("prompt", "payload", "ctx", "context", "request", "input", "data"):
            return fn(prompt)
        try:
            return fn(prompt)
        except TypeError:
            return fn(user)
    keyword_names = {p.name for p in params if p.kind in (
        _inspect.Parameter.POSITIONAL_OR_KEYWORD, _inspect.Parameter.KEYWORD_ONLY)}
    pool = {"system": system, "user": user, "schema_hint": hint, "prompt": prompt,
            "question": prompt.get("question"), "diagnostics": prompt.get("diagnostics"),
            "candidate": prompt.get("candidate"), "dossier": prompt.get("dossier"),
            "docs": prompt.get("docs"), "round": prompt.get("round"), "model": model,
            "as_of": prompt.get("as_of"), "filed_as_of": prompt.get("filed_as_of")}
    call_kw = {k: v for k, v in pool.items() if k in keyword_names}
    return fn(**call_kw) if call_kw else fn()


def _syn_call_proposer(fn: Any, system: str, user: str, hint: str,
                       prompt: dict[str, Any], model: str | None) -> tuple[Any, float, str | None]:
    from . import costs as _costs

    raw: Any = None
    error: str | None = None
    with _costs.track_costs() as tracker:
        try:
            raw = _syn_dispatch(fn, system, user, hint, prompt, model)
        except Exception as exc:  # proposer faults become diagnostics, never crashes
            error = f"{type(exc).__name__}: {exc}"
    try:
        delta = float(tracker.snapshot().get("cost_usd", 0.0))
    except Exception:
        delta = 0.0
    return raw, delta, error


def _syn_diag_prompt_text(diags: list[dict[str, Any]]) -> str:
    import json as _json

    slim = []
    for d in diags or []:
        item = {"code": d.get("code"), "path": d.get("path"), "reason": d.get("reason")}
        if d.get("hint") is not None:
            item["hint"] = d.get("hint")
        if d.get("override_id"):
            item["override_id"] = d.get("override_id")
        slim.append(item)
    blob = _json.dumps(slim, separators=(",", ":"), default=str)
    if len(blob) > MAX_DIAG_PROMPT_CHARS:
        blob = blob[:MAX_DIAG_PROMPT_CHARS]
    return blob


def _syn_esc_excerpt(ctx: dict[str, Any], cap: int = 8000) -> str:
    """Bounded escalated-round excerpt: ranked prose windows first, then
    catalog lines ranked by query-token overlap (rendered dossier text
    truncates the catalog tail, so a text prefix starves table binds)."""
    parts: list[str] = []
    used = 0
    raw = ctx.get("raw") if isinstance(ctx.get("raw"), dict) else {}
    for win in (raw.get("windows") or []) if isinstance(raw, dict) else []:
        if used >= cap * 0.65:
            break
        wtext = ""
        if isinstance(win, dict):
            wtext = _syn_norm_ws(win.get("text") or "")
        elif isinstance(win, str):
            wtext = _syn_norm_ws(win)
        if wtext:
            parts.append(wtext)
            used += len(wtext) + 1
    qtoks = set(re.findall(r"[a-z0-9]+", str(ctx.get("query") or "").lower()))
    ranked = []
    for item in ctx.get("catalog") or []:
        if not isinstance(item, dict):
            continue
        rtoks = set(re.findall(r"[a-z0-9]+", str(item.get("row_key") or "").lower()))
        score = len(rtoks & qtoks)
        ranked.append((-score, str(item.get("row_key") or ""),
                       str(item.get("period_key") or ""), item))
    ranked.sort(key=lambda row: (row[0], row[1], row[2]))
    for _neg, _rk, _pk, item in ranked:
        if used >= cap:
            break
        if item.get("latest_value") is None:
            continue
        line = (f"{item.get('row_key')} | {item.get('period_key')} | "
                f"latest={_syn_item_latest(item)} raw={item.get('raw_value')} "
                f"scale={item.get('scale_multiplier')} basis={item.get('basis')}")
        parts.append(line)
        used += len(line) + 1
    if not parts:
        return str(ctx.get("text") or "")[:cap]
    return "\n".join(parts)[:cap]


def _syn_snippets_for(ctx: dict[str, Any], diags: list[dict[str, Any]]) -> str:
    snippets = ctx.get("snippets") or {}
    wanted: list[str] = []
    for d in diags or []:
        oid = d.get("override_id")
        if oid and str(oid) not in wanted:
            wanted.append(str(oid))
        hint = d.get("hint") if isinstance(d.get("hint"), dict) else {}
        if hint and hint.get("override_id") and str(hint["override_id"]) not in wanted:
            wanted.append(str(hint["override_id"]))
    lines: list[str] = []
    for oid in wanted[:4]:
        text = ""
        if ctx.get("raw") is not None:
            try:
                text = snippet_for(ctx["raw"], oid)
            except Exception:
                text = ""
        if not text and isinstance(snippets, dict):
            text = str(snippets.get(oid) or "")
        if text:
            lines.append(f"Override {oid}: {' '.join(text.split())[:700]}")
    return "\n".join(lines)

_SYN_NUM_RE = re.compile(
    r"[+-]?\d[\d,]*(?:\.\d+)?\s*(thousand|million|billion|trillion|[KMBT])?\b", re.I)
_SYN_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
              "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}


def _syn_numbers_in_text(text: str) -> list[float]:
    out: list[float] = []
    # Extraction quirk: "36. 0 million" is one figure, not two.
    text = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", text or "")
    for m in _SYN_NUM_RE.finditer(text):
        tok = m.group(0)
        try:
            num = float(re.sub(r"[^0-9.\-+]", "", tok.split()[0]) if tok.split() else "0")
        except ValueError:
            continue
        word = (m.group(1) or "").lower()
        if word:
            num *= _SYN_SCALE.get(word, 1.0)
        out.append(num)
    return out


def _syn_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(0.01, 1e-4 * max(abs(a), abs(b)))


def _syn_currencies(text: Any) -> set[str]:
    """Explicit currency codes/symbols in text (USD, EUR, ...); empty if none."""
    s = str(text or "")
    if not s:
        return set()
    try:
        from .normalize.canonical import _detect_currencies

        return {str(c).upper() for c in _detect_currencies(s) if c}
    except Exception:
        out: set[str] = set()
        for sym, code in (("$", "USD"), ("€", "EUR"), ("£", "GBP"), ("¥", "JPY")):
            if sym in s:
                out.add(code)
        for m in re.finditer(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\b", s, re.I):
            out.add(m.group(1).upper())
        return out


def _syn_currency_mismatch(value: Any, spans: Sequence[str]) -> tuple[set[str], set[str]] | None:
    """(value currencies, disjoint span currencies) when explicitly disjoint."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    val_cur = _syn_currencies(value)
    if not val_cur:
        return None
    for span in spans or []:
        span_cur = _syn_currencies(span)
        if span_cur and val_cur.isdisjoint(span_cur):
            return val_cur, span_cur
    return None


def _syn_locate_span(span: str, pref_doc_id: Any,
                     entries: list[tuple[str, Any, str]]) -> tuple[str, Any, int | None]:
    """Return (status, doc_id, page): status clean|struck|miss."""
    from . import grounding as _grounding
    from .struck import _span_is_struck as _sis

    order = list(entries)
    if pref_doc_id:
        pref = str(pref_doc_id)
        order.sort(key=lambda e: 0 if e[0] == pref else 1)
    # Punctuation-variant retry: curly quotes, dash variants, and a space
    # after a decimal point in the quote must not defeat exact location.
    variant = str(span).translate({0x2018: "'", 0x2019: "'", 0x201C: '"',
                                   0x201D: '"', 0x2014: "-", 0x2013: "-",
                                   0x00A0: " "})
    variant = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", variant)
    variant = " ".join(variant.split())
    spaced = " ".join(re.sub(r"(\d)\.(\d)", r"\1. \2", variant).split())
    struck_hit: tuple[Any, int | None] | None = None
    for doc_id, doc, _role in order:
        loc = None
        for cand_span in dict.fromkeys((span, variant, spaced)):
            try:
                loc = _grounding.locate(cand_span, doc.pages or [], exact=True)
            except Exception:
                loc = None
            if loc:
                break
        if not loc:
            continue
        page = loc.get("page_number")
        try:
            struck = bool(_sis(doc, span))
        except Exception:
            struck = False
        if struck:
            if struck_hit is None:
                struck_hit = (doc_id, page)
            continue
        return "clean", doc_id, page
    if struck_hit is not None:
        return "struck", struck_hit[0], struck_hit[1]
    return "miss", None, None


def _syn_const_grounded(value: Any, span_texts: list[str]) -> bool:
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        num = float(value)
        if num in (0.0, 1.0, -1.0):
            return True
        return any(_syn_close(num, n) for t in span_texts for n in _syn_numbers_in_text(t))
    text = str(value)
    from .normalize.canonical import _l4_claim_value as _l4cv

    num, _tol = _l4cv(text)
    norm_text = _syn_norm_ws(text).lower()
    for span in span_texts:
        if norm_text and norm_text in _syn_norm_ws(span).lower():
            return True
        if num is not None and any(_syn_close(num, n) for n in _syn_numbers_in_text(span)):
            return True
    return False


def _syn_walk_expr(node: Any, path: str, out: list[dict[str, Any]]) -> None:
    if not isinstance(node, dict):
        return
    if "field" in node:
        out.append({"kind": "field", "name": str(node.get("field")), "path": path})
        return
    if "table" in node:
        out.append({"kind": "table", "table": str(node.get("table")),
                    "row": node.get("row", node.get("row_key", node.get("label"))),
                    "column": node.get("column", node.get("col", node.get("period", node.get("period_key")))),
                    "path": path})
        return
    if "const" in node:
        out.append({"kind": "const", "value": node.get("const"), "path": path})
        return
    for i, arg in enumerate(node.get("args") or []):
        _syn_walk_expr(arg, f"{path}.args[{i}]", out)
    for key in ("cond", "then", "else"):
        if key in node:
            _syn_walk_expr(node[key], f"{path}.{key}", out)


def _syn_collect_leaves(compiled: Any) -> list[dict[str, Any]]:
    leaves: list[dict[str, Any]] = []
    for basket in getattr(compiled, "baskets", ()) or ():
        if basket.per_item_cap is not None:
            _syn_walk_expr(basket.per_item_cap, f"baskets.{basket.basket_id}.per_item_cap", leaves)
        if basket.aggregate_cap is not None:
            _syn_walk_expr(basket.aggregate_cap, f"baskets.{basket.basket_id}.aggregate_cap", leaves)
    for cond in getattr(compiled, "conditions", ()) or ():
        _syn_walk_expr(cond.expr, f"conditions.{cond.condition_id}.expr", leaves)
    thr = None
    pred = getattr(compiled, "predicate", None)
    if isinstance(pred, Mapping):
        thr = pred.get("threshold_ast")
    elif pred is not None:
        thr = getattr(pred, "threshold_ast", None)
    if isinstance(thr, dict):
        _syn_walk_expr(thr, "predicate.threshold_ast", leaves)
    return leaves


def _syn_canon_row(text: Any) -> str:
    try:
        from .tables.reconcile import _canon_row_key

        return str(_canon_row_key(str(text or ""))[0])
    except Exception:
        return _syn_norm_ws(str(text or "").lower())


def _syn_canon_period(text: Any) -> str:
    try:
        from .tables.reconcile import _parse_col_period_and_qual

        return str(_parse_col_period_and_qual(str(text or ""))[0])
    except Exception:
        return _syn_norm_ws(str(text or "").lower())


def _syn_item_latest(item: Mapping[str, Any]) -> float | None:
    from .normalize.canonical import _l4_num as _num

    for key in ("latest_value", "value", "scaled_value"):
        val = _num(item.get(key))
        if val is not None:
            return val
    return None

def _syn_typed_fill(item: Mapping[str, Any]) -> Any:
    """Catalog-resolved fact value with source typing preserved.

    Precedence: raw catalog string carrying a currency symbol or %
    (source currency wins, never hardcoded) > currency latest as a
    formatted money string > percent latest as ``<n>%`` > plain latest.
    Bare floats would type as unitless numbers downstream and fail
    closed against money/pct leaves, so resolved values keep kind.
    """
    raw = item.get("raw_value", item.get("raw"))
    if isinstance(raw, str) and raw.strip() and any(
            sym in raw for sym in ("$", "\u20ac", "\u00a3", "\u00a5", "%")):
        return raw.strip()
    latest = _syn_item_latest(item)
    if latest is None:
        return None
    unit_kind = str(item.get("unit_kind") or "").lower()
    if unit_kind == "currency":
        text = f"{latest:,.0f}" if float(latest).is_integer() else f"{latest:,.2f}".rstrip("0").rstrip(".")
        return f"${text}"
    if unit_kind == "percent":
        return f"{latest:g}%"
    return latest


def _syn_item_superseded(item: Mapping[str, Any]) -> list[float]:
    from .normalize.canonical import _l4_num as _num

    vals: list[float] = []
    for key in ("superseded_values", "superseded"):
        raw = item.get(key)
        if isinstance(raw, (list, tuple)):
            for entry in raw:
                num = _num(entry)
                if num is not None and num not in vals:
                    vals.append(num)
    return vals


def _syn_candidate(item: Mapping[str, Any], claim_num: float | None, claim_tol: float) -> dict[str, Any]:
    from .normalize.canonical import _l4_close as _close

    latest = _syn_item_latest(item)
    superseded_vals = _syn_item_superseded(item)
    sup_match = bool(claim_num is not None and superseded_vals
                     and any(_close(claim_num, v, claim_tol) for v in superseded_vals)
                     and not _close(claim_num, latest, claim_tol))
    return {
        "row_key": item.get("row_key"),
        "period_key": item.get("period_key"),
        "latest_value": latest,
        "basis": item.get("basis") or "unknown",
        "unit_kind": item.get("unit_kind") or "unknown",
        "doc_id": item.get("doc_id"),
        "scale_multiplier": item.get("scale_multiplier"),
        "superseded": bool(superseded_vals or sup_match),
        "superseded_match": sup_match,
    }


def _syn_rank_candidates(catalog: list[dict[str, Any]], row_text: str, period_text: Any,
                         claim_num: float | None, claim_tol: float, claim_basis: str,
                         limit: int = 3) -> list[dict[str, Any]]:
    import difflib as _difflib

    from .normalize.canonical import _l4_close as _close
    from .normalize.canonical import _l4_item_basis as _ibasis

    want_row = _syn_canon_row(row_text)
    want_period = _syn_canon_period(period_text) if period_text else ""
    want_toks = set(want_row.split())
    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for item in catalog:
        rk = str(item.get("row_key") or "")
        pk = str(item.get("period_key") or "")
        score = _difflib.SequenceMatcher(None, want_row, _syn_canon_row(rk)).ratio()
        toks = set(_syn_canon_row(rk).split())
        if want_toks and toks:
            score += 0.3 * (len(want_toks & toks) / max(len(want_toks | toks), 1))
        if want_period and _syn_canon_period(pk) == want_period:
            score += 0.2
        latest = _syn_item_latest(item)
        if claim_num is not None and latest is not None and _close(claim_num, latest, claim_tol):
            score += 0.5
        if claim_num is not None and any(_close(claim_num, v, claim_tol)
                                         for v in _syn_item_superseded(item)):
            score += 0.5
        if claim_basis and claim_basis != "unknown" and _ibasis(item) == claim_basis:
            score += 0.3
        scored.append((-score, rk, pk, item))
    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    return [_syn_candidate(item, claim_num, claim_tol) for _s, _r, _p, item in scored[:limit]]


def _syn_table_check(entry_name: str, binding: Mapping[str, Any], row_text: Any, period_text: Any,
                     catalog: list[dict[str, Any]], path: str) -> dict[str, Any] | None:
    """One catalog binding check; diagnostic dict or None when it binds."""
    from .normalize.canonical import _PER_SHARE_RE, _l4_claim_basis, _l4_claim_value, _l4_close, _l4_item_basis, _l4_num, _l4_scale_ratio, _l4_signed

    claim_num, claim_tol = _l4_claim_value(binding.get("value"))
    fake_claim = {"value": binding.get("value"), "field": entry_name,
                  "row_key": binding.get("row_key") or row_text,
                  "basis": binding.get("basis"),
                  "label": row_text}
    claim_basis = _l4_claim_basis(fake_claim)
    want_row = _syn_canon_row(row_text)
    want_period = _syn_canon_period(period_text) if period_text else ""
    row_items = [it for it in catalog if _syn_canon_row(it.get("row_key")) == want_row]
    exact: list[dict[str, Any]] = []
    if want_period:
        exact = [it for it in row_items if _syn_canon_period(it.get("period_key")) == want_period]
    if not exact and want_period and row_items:
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                         f"no catalog row for period {period_text!r} on row {row_text!r}",
                         hint={"candidates": cands, "closest": cands[0] if cands else None})
    if not exact:
        if len(row_items) == 1 and not want_period:
            exact = row_items
        elif len(row_items) > 1 and not want_period:
            cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
            return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                             f"row {row_text!r} spans multiple periods; bind period_key explicitly",
                             hint={"candidates": cands, "closest": cands[0] if cands else None})
        else:
            cands = _syn_rank_candidates(catalog, str(row_text or entry_name), period_text,
                                         claim_num, claim_tol, claim_basis)
            return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                             f"no catalog match for row {row_text!r}",
                             hint={"candidates": cands, "closest": cands[0] if cands else None})
    item = exact[0]
    latest = _syn_item_latest(item)
    superseded_vals = _syn_item_superseded(item)
    item_basis = _l4_item_basis(item)
    status = str(item.get("status") or "")
    # Basis gate first: never cross accounting bases silently.
    if claim_basis != "unknown" and item_basis != "unknown" and claim_basis != item_basis:
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("BASIS_MISMATCH", path, "L4",
                         f"binding asserts {claim_basis} basis but catalog row "
                         f"{item.get('row_key')!r} is {item_basis}",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "claim_basis": claim_basis, "item_basis": item_basis,
                               "latest_value": latest})
    unreconciled = (
        latest is None
        or item.get("grounded") is False
        or str(item.get("decision") or "") == "NEEDS_REVIEW"
        or status in ("UNMOTIVATED_DRIFT", "PRIOR_BASELINE_MISMATCH"))
    if claim_num is None:
        if unreconciled:
            cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, None, 0.0, claim_basis)
            return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                             f"catalog row {item.get('row_key')!r} is unreconciled ({status or 'no latest'})",
                             hint={"candidates": cands, "closest": _syn_candidate(item, None, 0.0),
                                   "latest_value": latest})
        return None  # value resolves from catalog latest after bind passes
    eff = _l4_signed(claim_num, latest, fake_claim)
    if unreconciled:
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                         f"catalog row {item.get('row_key')!r} is unreconciled ({status or 'no latest'}); "
                         f"alternatives stay unbound",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    if eff is not None and _l4_close(eff, latest, claim_tol):
        # Sibling-scaled guard: the same figure may also be the raw digit
        # string of a scaled duplicate row (scale-1 parse of the same
        # statement row); binding the raw digits then silently drops
        # the scale. Force the scaled row explicitly via hint.
        for _sib in catalog:
            if _sib is item or _syn_canon_row(_sib.get("row_key")) != want_row:
                continue
            _sib_scale = _l4_num(_sib.get("scale_multiplier")) or 1.0
            if _sib_scale == 1.0:
                continue
            if str(_sib.get("unit_kind") or "").lower() in ("per_share", "percent", "ratio"):
                continue
            _sib_latest = _syn_item_latest(_sib)
            _sib_raw = _l4_num(_sib.get("raw_value"))
            if _sib_raw is None:
                _sib_raw = _l4_num(_sib.get("numeric_value"))
            if _sib_raw is not None and _sib_latest is not None \
                    and _l4_close(eff, _sib_raw, claim_tol) \
                    and not _l4_close(eff, _sib_latest, claim_tol):
                cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
                return _syn_diag("SCALE_OR_UNIT_DRIFT", path, "L4",
                                 f"bound value {eff!r} matches the unscaled digits of scaled "
                                 f"catalog row {_sib.get('row_key')!r} ({_sib.get('period_key')}, "
                                 f"scale_multiplier={_sib_scale!r}, latest {_sib_latest!r}); "
                                 f"bind that scaled row explicitly",
                                 hint={"candidates": cands, "closest": _syn_candidate(_sib, claim_num, claim_tol),
                                       "latest_value": _sib_latest})
        return None
    if superseded_vals and eff is not None \
            and any(_l4_close(eff, v, claim_tol) for v in superseded_vals):
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("SUPERSEDED_RESTATEMENT", path, "L4",
                         f"bound value {eff!r} is the superseded figure for "
                         f"{item.get('row_key')!r} ({item.get('period_key')}); "
                         f"latest reconciled value is {latest!r}",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    scale = _l4_num(item.get("scale_multiplier")) or 1.0
    raw_latest = _l4_num(item.get("raw_value"))
    if raw_latest is None:
        raw_latest = _l4_num(item.get("numeric_value"))
    label_text = " ".join(str(item.get(k) or "") for k in ("row_label", "row_key"))
    unit_kind = str(item.get("unit_kind") or "").lower()
    is_ps = (scale != 1.0 and (_PER_SHARE_RE.search(label_text)
                               or unit_kind in ("per_share", "percent", "ratio", "per-share")))
    if is_ps and eff is not None and raw_latest is not None \
            and (_l4_close(eff, raw_latest, claim_tol) or _l4_close(eff, latest, claim_tol)):
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("SCALE_OR_UNIT_DRIFT", path, "L4",
                         f"per-share/percent/ratio row {item.get('row_key')!r} carries "
                         f"scale_multiplier={scale!r}; bound figure is unit-suspect",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    explicit_scale = _l4_num(binding.get("scale_multiplier"))
    if explicit_scale is None and isinstance(binding.get("scale"), str):
        from .normalize.canonical import _l4_scale_word_mult as _swm

        explicit_scale = _swm(binding.get("scale"))
    if explicit_scale is not None and scale and not _l4_close(explicit_scale, scale) \
            and raw_latest is not None and eff is not None \
            and _l4_close(eff, raw_latest * explicit_scale, claim_tol):
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("SCALE_OR_UNIT_DRIFT", path, "L4",
                         f"binding applies scale {explicit_scale!r} but catalog row "
                         f"{item.get('row_key')!r} is scaled by {scale!r}",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    if scale != 1.0 and raw_latest is not None and eff is not None \
            and _l4_close(eff, raw_latest, claim_tol) and not _l4_close(raw_latest, latest, claim_tol):
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("SCALE_OR_UNIT_DRIFT", path, "L4",
                         f"bound value {eff!r} is the unscaled catalog figure; "
                         f"scale_multiplier={scale!r} (latest {latest!r})",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    ratio = _l4_scale_ratio(eff, latest, claim_tol) if eff is not None and latest else None
    if ratio is not None:
        cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
        return _syn_diag("SCALE_OR_UNIT_DRIFT", path, "L4",
                         f"bound value {eff!r} differs from catalog latest {latest!r} by scale ratio {ratio!r}",
                         hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                               "latest_value": latest})
    cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, claim_num, claim_tol, claim_basis)
    return _syn_diag("TABLE_BINDING_MISMATCH", path, "L4",
                     f"bound value {eff!r} does not match catalog latest {latest!r} "
                     f"for {item.get('row_key')!r} ({item.get('period_key')})",
                     hint={"candidates": cands, "closest": _syn_candidate(item, claim_num, claim_tol),
                           "latest_value": latest})

def _syn_node_content(compiled: Any, clause_spans: dict[tuple[str, str], list[str]],
                      label_grounded: dict[tuple[str, str], str],
                      grounded_texts: list[str]) -> dict[tuple[str, str], frozenset[str]]:
    """Validated content per program node: grounded clause spans + labels."""
    content: dict[tuple[str, str], set[str]] = {}

    def _add(kind: str, node_id: str, extra: list[str] | None = None) -> None:
        spans = set(clause_spans.get((kind, node_id)) or [])
        label = label_grounded.get((kind, node_id))
        if label:
            spans.add(_syn_norm_ws(label).lower()[:200])
        for extra_span in extra or []:
            spans.add(_syn_norm_ws(extra_span).lower()[:200])
        content[(kind, node_id)] = spans

    def _walk(exceptions: Any) -> None:
        for exc in exceptions or ():
            _add("exception", str(exc.exception_id))
            _walk(exc.exceptions)

    _walk(getattr(compiled, "exceptions", ()) or ())
    for basket in getattr(compiled, "baskets", ()) or ():
        cap_spans: list[str] = []
        leaves: list[dict[str, Any]] = []
        for cap in (basket.per_item_cap, basket.aggregate_cap):
            if isinstance(cap, dict):
                _syn_walk_expr(cap, "cap", leaves)
        for leaf in leaves:
            if leaf.get("kind") == "const":
                for text in grounded_texts:
                    if _syn_const_grounded(leaf.get("value"), [text]):
                        cap_spans.append(text)
                        break
        _add("basket", str(basket.basket_id), cap_spans)
    for cond in getattr(compiled, "conditions", ()) or ():
        _add("condition", str(cond.condition_id))
    for window in getattr(compiled, "temporal_windows", ()) or ():
        _add("window", str(window.window_id))
    return {key: frozenset(val) for key, val in content.items()}


def _syn_verify_round(candidate: dict[str, Any], ctx: dict[str, Any],
                      entries: list[tuple[str, Any, str]], registry: _SynRegistry,
                      eff_as_of: str | None, eff_filed: Any) -> tuple[
        list[dict[str, Any]], Any, dict[str, Any], list[Any], Any, Any, Any]:
    """Run one $0 compiler pass.

    Returns (diags, compiled, facts, items, trace, tables_reconciliation,
    derived_specs) — the last two are the solver context the trace
    evaluated with, surfaced on the envelope for downstream solvers.
    """
    from .normalize.canonical import _l4_claim_value as _l4cv
    from .normalize.canonical import _l4_num as _l4num

    _cand_derived = candidate.get("derived_specs")
    _derived_norm = list(_cand_derived) \
        if isinstance(_cand_derived, (list, tuple)) else None
    diags: list[dict[str, Any]] = []
    _query_span_texts = [str(ctx.get("query") or "")] if ctx.get("query") else []
    named, clauses = _syn_norm_bindings(candidate.get("bindings") or {})
    raw_program = candidate.get("rule_program")
    items_raw = candidate.get("items") or []
    items: list[Any] = []
    if isinstance(items_raw, (list, tuple)):
        items = [dict(x) if isinstance(x, dict) else {"value": x} for x in items_raw]
    elif isinstance(items_raw, dict):
        items = []
        for key, val in items_raw.items():
            if isinstance(val, dict):
                row = dict(val)
                row.setdefault("item_id", str(key))
                items.append(row)
    elif items_raw:
        diags.append(_syn_diag("SCHEMA_ERROR", "items", "compile",
                               f"items must be a list of records, got {type(items_raw).__name__}"))
        items = []

    def _skeleton_facts() -> dict[str, Any]:
        facts: dict[str, Any] = {}
        for name, binding in named.items():
            spans = _syn_spans_of(binding.get("verbatim"))
            rec: dict[str, Any] = {
                "value": binding.get("value"),
                "grounded": False,
                "verbatim": spans[0] if spans else "",
                "doc_id": binding.get("doc_id"),
                "page_number": binding.get("page_number"),
                "row_key": binding.get("row_key"),
                "period_key": binding.get("period_key"),
                "basis": binding.get("basis"),
                "scale_multiplier": binding.get("scale_multiplier"),
            }
            if binding.get("depends_on") is not None:
                rec["depends_on"] = binding.get("depends_on")
            if isinstance(binding.get("derivation"), dict):
                rec["derivation"] = binding.get("derivation")
            elif isinstance(binding.get("expr"), dict):
                rec["derivation"] = {"expr": binding.get("expr")}
            facts[name] = rec
        return facts

    # -- 1. schema + AST compilation -------------------------------------
    if not isinstance(raw_program, dict):
        diags.append(_syn_diag("SCHEMA_ERROR", "rule_program", "compile",
                               "candidate rule_program must be a JSON object"))
        return diags, None, _skeleton_facts(), items, None, None, _derived_norm
    compiled: Any = None
    try:
        from .program import compile_rule_program as _compile_rp

        compiled = _compile_rp(raw_program)
    except Exception as exc:
        diags.append(_syn_diag("SCHEMA_ERROR", "rule_program", "compile", str(exc)[:300],
                               kind=str(getattr(exc, "code", "") or "RULE_UNDERSPECIFIED")))
        return diags, None, _skeleton_facts(), items, None, None, _derived_norm

    # -- tentative facts for evaluation (grounding re-checks below) ----------
    facts: dict[str, Any] = {}
    for name, binding in named.items():
        spans = _syn_spans_of(binding.get("verbatim"))
        rec: dict[str, Any] = {
            "value": binding.get("value"),
            "grounded": bool(spans),
            "verbatim": spans[0] if spans else (str(binding.get("value")) if binding.get("value") is not None else ""),
            "doc_id": binding.get("doc_id"),
            "page_number": binding.get("page_number"),
            "row_key": binding.get("row_key"),
            "period_key": binding.get("period_key"),
            "basis": binding.get("basis"),
            "scale_multiplier": binding.get("scale_multiplier"),
            "scale": binding.get("scale"),
        }
        # Derivation passthrough: the evaluator cycle screen reads
        # depends_on / derivation.expr off fact records directly.
        if binding.get("depends_on") is not None:
            rec["depends_on"] = binding.get("depends_on")
        if isinstance(binding.get("derivation"), dict):
            rec["derivation"] = binding.get("derivation")
        elif isinstance(binding.get("expr"), dict):
            rec["derivation"] = {"expr": binding.get("expr")}
        facts[name] = rec
    for cal in clauses:
        cspans = _syn_spans_of(cal.get("verbatim"))
        if cspans:
            facts.setdefault("__clause_fallback__", {
                "value": cspans[0], "grounded": True, "verbatim": cspans[0]})

    # Evaluation runs after grounding + catalog resolution below, on the
    # resolved facts (located provenance, catalog-filled values).
    cycle_seen = False
    trace: Any = None

    # -- 3. grounding: exact locate + struck on every span ------------------
    grounded_spans: list[tuple[str, str | None]] = []

    def _check_span(span: str, path: str, pref_doc: Any) -> tuple[str, Any, int | None]:
        status, doc_id, page = _syn_locate_span(span, pref_doc, entries)
        if status == "miss":
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   f"verbatim does not locate exact: {span[:120]!r}"))
        elif status == "struck":
            diags.append(_syn_diag("STRUCK_VERBATIM", path, "L2",
                                   f"verbatim sits under struck-through ink: {span[:120]!r}"))
        else:
            grounded_spans.append((span, str(doc_id) if doc_id else None))
        return status, doc_id, page

    binding_grounded: dict[str, bool] = {}
    binding_clean_spans: dict[str, list[str]] = {}
    for name, binding in named.items():
        spans = _syn_spans_of(binding.get("verbatim"))
        path = f"bindings.{name}"
        if not spans:
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   "binding carries no verbatim"))
            binding_grounded[name] = False
            binding_clean_spans[name] = []
            _rec0 = facts.get(name)
            if isinstance(_rec0, dict):
                _rec0["grounded"] = False
                _rec0["doc_id"] = None
                _rec0["page_number"] = None
            continue
        ok_all = True
        clean_spans: list[str] = []
        first_hit: tuple[str, Any, int | None] | None = None
        for span in spans:
            status, doc_id, page = _check_span(span, path, binding.get("doc_id"))
            if status != "clean":
                ok_all = False
            else:
                clean_spans.append(span)
                if first_hit is None:
                    first_hit = (status, doc_id, page)
        binding_grounded[name] = ok_all
        binding_clean_spans[name] = clean_spans
        rec = facts.get(name)
        if isinstance(rec, dict):
            rec["grounded"] = bool(ok_all)
            if first_hit is not None:
                # Provenance comes from the located hit, never from the
                # proposer-supplied doc/page (which may be fabricated).
                rec["doc_id"] = first_hit[1]
                rec["page_number"] = first_hit[2]
            else:
                rec["doc_id"] = None
                rec["page_number"] = None
        # Numeric parity for prose bindings (table rows are catalog-checked).
        if ok_all and binding.get("row_key") is None and binding.get("value") is not None:
            claim_num, claim_tol = _l4cv(binding.get("value"))
            if claim_num is not None:
                span_nums = [n for span in spans for n in _syn_numbers_in_text(span)]
                if span_nums and not any(_syn_close(claim_num, n) or abs(claim_num - n) <= claim_tol
                                         for n in span_nums):
                    diags.append(_syn_diag(
                        "UNGROUNDED_VERBATIM", path, "L1",
                        f"bound value {binding.get('value')!r} does not appear in its verbatim"))
        # Currency parity: an explicit currency on the bound value must
        # appear in a clean span, not merely match its magnitude.
        if ok_all and clean_spans:
            mismatch = _syn_currency_mismatch(binding.get("value"), clean_spans)
            if mismatch is not None:
                val_cur, span_cur = mismatch
                diags.append(_syn_diag(
                    "CURRENCY_MISMATCH", path, "L1",
                    f"bound value currency {sorted(val_cur)} contradicts verbatim "
                    f"currency {sorted(span_cur)}: {binding.get('value')!r}"))

    clause_spans: dict[tuple[str, str], list[str]] = {}
    for cal in clauses:
        kind = str(cal.get("node_kind") or "clause")
        nid = str(cal.get("node_id") or "")
        spans = _syn_spans_of(cal.get("verbatim"))
        path = f"clauses.{nid}" if nid else "clauses"
        if not spans:
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   "clause binding carries no verbatim"))
            continue
        for span in spans:
            status, _doc_id, _page = _check_span(span, path, cal.get("doc_id"))
            if status == "clean":
                clause_spans.setdefault((kind, nid), []).append(span)

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        iid = str(item.get("item_id") or item.get("id") or idx)
        item_clean: list[str] = []
        for span in _syn_spans_of(item.get("verbatim")):
            _status, _did, _pg = _check_span(span, f"items.{iid}", item.get("doc_id"))
            if _status == "clean":
                item_clean.append(span)
        item_value = item.get("value", item.get("amount"))
        mismatch = _syn_currency_mismatch(item_value, item_clean)
        if mismatch is not None:
            val_cur, span_cur = mismatch
            diags.append(_syn_diag(
                "CURRENCY_MISMATCH", f"items.{iid}", "L1",
                f"item currency {sorted(val_cur)} contradicts verbatim "
                f"currency {sorted(span_cur)}: {item_value!r}"))

    facts.pop("__clause_fallback__", None)

    # Node labels that locate exact count as clause verbatims (struck-checked).
    label_grounded: dict[tuple[str, str], str] = {}

    def _check_label(kind: str, node_id: str, label: Any) -> None:
        text = _syn_norm_ws(label)
        if len(text) < 8:
            return
        status, doc_id, page = _syn_locate_span(text, None, entries)
        if status == "clean":
            label_grounded[(kind, node_id)] = str(label)
            grounded_spans.append((str(label), str(doc_id) if doc_id else None))
        elif status == "struck":
            diags.append(_syn_diag("STRUCK_VERBATIM", f"{kind}s.{node_id}.label", "L2",
                                   f"node label sits under struck-through ink: {text[:120]!r}"))

    def _walk_labels(exceptions: Any) -> None:
        for exc in exceptions or ():
            _check_label("exception", str(exc.exception_id), exc.label)
            _walk_labels(exc.exceptions)

    _walk_labels(getattr(compiled, "exceptions", ()) or ())
    for basket in getattr(compiled, "baskets", ()) or ():
        _check_label("basket", str(basket.basket_id), basket.label)
    for cond in getattr(compiled, "conditions", ()) or ():
        _check_label("condition", str(cond.condition_id), cond.label)
    for window in getattr(compiled, "temporal_windows", ()) or ():
        _check_label("window", str(window.window_id), window.label)

    grounded_texts = [text for text, _doc in grounded_spans]
    leaves = _syn_collect_leaves(compiled)

    # -- 4. leaf bindings + constants ---------------------------------------
    # Tier A registry keys leaves by REF (field/table name), never by AST
    # path: paths shift on reorder, refs are the stable provenance unit.
    current_leaves: dict[str, dict[str, Any]] = {}
    const_leaves_now: list[dict[str, Any]] = []
    for leaf in leaves:
        if leaf["kind"] == "field":
            lname = leaf["name"]
            if lname not in named:
                _cat0 = [dict(it) for it in (ctx.get("catalog") or []) if isinstance(it, dict)]
                diags.append(_syn_diag("UNGROUNDED_LEAF", str(leaf["path"]), "L1",
                                       f"field leaf {lname!r} has no binding",
                                       hint={"field": lname,
                                             "candidates": _syn_rank_candidates(
                                                 _cat0, lname, None, None, 0.0, "unknown")}))
            else:
                current_leaves[lname] = {
                    "value": named[lname].get("value"),
                    "spans": list(binding_clean_spans.get(lname) or []),
                    "kind": "field", "path": str(leaf["path"])}
        elif leaf["kind"] == "const":
            const_leaves_now.append(leaf)
            if not _syn_const_grounded(leaf.get("value"), grounded_texts + _query_span_texts):
                diags.append(_syn_diag(
                    "CONST_CHEATING", str(leaf["path"]), "L4",
                    f"constant {leaf.get('value')!r} has no grounded verbatim",
                    hint={"value": leaf.get("value")}))
    # post_cap own-item cycle pre-screen (facts passthrough also feeds the
    # evaluator screen; this keeps the diagnostic deterministic regardless).
    if not cycle_seen:
        _deps: dict[str, set[str]] = {}
        for _bn, _bb in named.items():
            _ds: set[str] = set()
            for _d in (_bb.get("depends_on") or []) if isinstance(_bb.get("depends_on"), (list, tuple)) else []:
                _ds.add(str(_d))
            _deriv = _bb.get("derivation") if isinstance(_bb.get("derivation"), dict) else None
            _dexpr = (_deriv or {}).get("expr") if _deriv else _bb.get("expr")
            if isinstance(_dexpr, dict):
                _tmp: list[dict[str, Any]] = []
                _syn_walk_expr(_dexpr, "derivation", _tmp)
                for _tl in _tmp:
                    if _tl.get("kind") == "field":
                        _ds.add(str(_tl.get("name")))
                    elif _tl.get("kind") == "table":
                        _ds.add(str(_tl.get("table")))
            _deps[_bn] = _ds
        for _basket in getattr(compiled, "baskets", ()) or ():
            if str(getattr(_basket, "cycle_mode", "")) != "post_cap":
                continue
            _cap_leaves: list[dict[str, Any]] = []
            for _cap in (_basket.per_item_cap, _basket.aggregate_cap):
                if isinstance(_cap, dict):
                    _syn_walk_expr(_cap, f"baskets.{_basket.basket_id}", _cap_leaves)
            _starts = [str(_cl.get("name") or _cl.get("table") or "")
                       for _cl in _cap_leaves if _cl.get("kind") in ("field", "table")]
            _visited: set[str] = set()
            _frontier = list(_starts)
            _hit_items = False
            while _frontier:
                _cur = _frontier.pop(0)
                if _cur in _visited:
                    continue
                _visited.add(_cur)
                for _dep in sorted(_deps.get(_cur, set())):
                    if _dep == "items":
                        _hit_items = True
                    elif _dep not in _visited:
                        _frontier.append(_dep)
            if _hit_items:
                diags.append(_syn_diag(
                    "PROGRAM_CYCLE", f"baskets.{_basket.basket_id}", "compile",
                    f"basket {_basket.basket_id!r} post_cap metric chain reaches its own items"))
                cycle_seen = True

    # -- 5. table bindings -----------------------------------------------------
    catalog = [dict(it) for it in (ctx.get("catalog") or []) if isinstance(it, dict)]
    checked_entries: set[str] = set()

    def _table_diag_for(entry_name: str, binding: Mapping[str, Any], row_text: Any,
                        period_text: Any, path: str) -> None:
        if entry_name in checked_entries:
            return
        checked_entries.add(entry_name)
        if not catalog:
            return
        diag = _syn_table_check(entry_name, binding, row_text, period_text, catalog, path)
        if diag is not None:
            diags.append(diag)
            return
        # Bind passed: resolve a missing value from catalog latest.
        rec = facts.get(entry_name)
        if isinstance(rec, dict) and rec.get("value") is None:
            want_row = _syn_canon_row(row_text)
            want_period = _syn_canon_period(period_text) if period_text else ""
            for item in catalog:
                if _syn_canon_row(item.get("row_key")) == want_row and (
                        not want_period or _syn_canon_period(item.get("period_key")) == want_period):
                    rec["value"] = _syn_typed_fill(item)
                    rec["row_key"] = item.get("row_key")
                    rec["period_key"] = item.get("period_key")
                    break

    for leaf in leaves:
        if leaf["kind"] != "table":
            continue
        row_text = leaf.get("row")
        period_text = leaf.get("column")
        matched_name: str | None = None
        matched_binding: dict[str, Any] | None = None
        for bname, binding in named.items():
            if binding.get("row_key") is not None and (
                    _syn_canon_row(binding.get("row_key")) == _syn_canon_row(row_text)
                    and (period_text in (None, "")
                         or _syn_canon_period(binding.get("period_key")) == _syn_canon_period(period_text))):
                matched_name, matched_binding = bname, binding
                break
        if matched_name is None:
            for bname, binding in named.items():
                if bname == str(leaf.get("table")) or _syn_canon_row(bname) == _syn_canon_row(row_text):
                    matched_name, matched_binding = bname, binding
                    break
        _tref = matched_name or f"{leaf.get('table')}:{row_text}|{period_text}"
        current_leaves[_tref] = {
            "value": (matched_binding or {}).get("value"),
            "spans": list(binding_clean_spans.get(matched_name) or []) if matched_name else [],
            "kind": "table", "path": str(leaf["path"])}
        if matched_binding is None:
            if catalog:
                cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, None, 0.0, "unknown")
                diags.append(_syn_diag("TABLE_BINDING_MISMATCH", str(leaf["path"]), "L4",
                                       f"table leaf row {row_text!r} has no binding",
                                       hint={"candidates": cands,
                                             "closest": cands[0] if cands else None}))
            continue
        _table_diag_for(matched_name, matched_binding, row_text, period_text, str(leaf["path"]))

    catalog_rows = {_syn_canon_row(it.get("row_key")) for it in catalog if it.get("row_key")}
    for bname, binding in named.items():
        if bname in checked_entries:
            continue
        if binding.get("row_key") is not None:
            _table_diag_for(bname, binding, binding.get("row_key"),
                            binding.get("period_key"), f"bindings.{bname}")
        elif _syn_canon_row(bname) in catalog_rows:
            # Prose-style table binds (no row_key) still hit the catalog:
            # name canon-matching a row is a table claim. A missing period
            # on a multi-period row fails with candidates, never a guess.
            _table_diag_for(bname, binding, bname, binding.get("period_key"),
                            f"bindings.{bname}")

    # -- evaluation on grounded/resolved facts (cycle + trace diagnostics) --
    public_items: list[dict[str, Any]] = []
    for item in ctx.get("catalog") or []:
        latest = _syn_item_latest(item)
        if latest is None:
            continue
        public_items.append({
            "row_key": item.get("row_key"),
            "period_key": item.get("period_key"),
            "scaled_value": latest,
            "numeric_value": latest,
            "raw_value": item.get("raw_value"),
            "verbatim": item.get("verbatim"),
            "doc_id": item.get("doc_id"),
            "page_number": item.get("page_number"),
        })
    try:
        from .program import ProgramCycleError as _PCE
        from .program import evaluate_program as _eval_prog

        _derived_specs = candidate.get("derived_specs")
        trace = _eval_prog(
            compiled, facts,
            tables_reconciliation={"items": public_items} if public_items else None,
            items=items or None,
            derived_specs=list(_derived_specs) if isinstance(_derived_specs, (list, tuple)) else None,
            valid_as_of=eff_as_of if isinstance(eff_as_of, str) else None,
            filed_as_of=eff_filed if isinstance(eff_filed, str) else None,
        )
    except _PCE as exc:
        cycle_seen = True
        diags.append(_syn_diag("PROGRAM_CYCLE", "", "compile", str(exc)[:300]))
    except Exception as exc:
        code = "PROGRAM_CYCLE" if "cycle" in str(exc).lower() and "PROGRAM_CYCLE" in str(exc) \
            else "SCHEMA_ERROR"
        if code == "PROGRAM_CYCLE":
            cycle_seen = True
        diags.append(_syn_diag(code, "", "compile", str(exc)[:300],
                               kind=str(getattr(exc, "code", "") or code)))
    if trace is not None:
        try:
            payload = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
        except Exception:
            payload = {}
        for entry in payload.get("errors") or []:
            if not isinstance(entry, dict):
                continue
            ecode = str(entry.get("code") or "TRACE_ERROR")
            # A compiled RuleProgram is reusable over future items; no items
            # supplied at synthesis time is valid for cap-binding / stacking.
            if ecode == "MISSING_ITEMS" and not items:
                continue
            node_id = str(entry.get("node_id") or "")
            diags.append(_syn_diag(ecode, node_id, "L4", str(entry.get("reason") or "")[:300]))

    # -- 5b. vacuity gate (structural only) -------------------------------------
    # Counts over the compiled AST, resolved facts, and the table catalog:
    # len(facts), len(baskets), len(exceptions), reachable refs, leaf kinds.
    # A shell that compiles to a trace but binds nothing, references no
    # basket, or bounds nothing numerically is dead structure, not a program.
    def _flat_exceptions(nodes: Any) -> list[Any]:
        out: list[Any] = []
        for exc in nodes or ():
            out.append(exc)
            out.extend(_flat_exceptions(getattr(exc, "exceptions", ()) or ()))
        return out

    _all_exceptions = _flat_exceptions(getattr(compiled, "exceptions", ()) or ())
    _declared_baskets = [str(b.basket_id) for b in getattr(compiled, "baskets", ()) or ()]
    _referenced_baskets = {str(e.basket_id) for e in _all_exceptions
                           if getattr(e, "basket_id", None)}
    _reachable_allow = any(str(getattr(e, "effect", "") or "") == "ALLOW"
                           for e in _all_exceptions)
    _date_re = re.compile(r"\d{4}-\d{2}-\d{2}")

    def _rec_is_bound(rec: Any) -> bool:
        if not isinstance(rec, dict):
            return False
        if rec.get("row_key") is not None or rec.get("period_key") is not None:
            return True
        val = rec.get("value")
        if isinstance(val, bool):
            return False
        if isinstance(val, (int, float)):
            return True
        if _l4cv(val)[0] is not None:
            return True
        return bool(_date_re.fullmatch(str(val or "").strip()))

    def _leaf_is_active(leaf: Mapping[str, Any]) -> bool:
        kind = leaf.get("kind")
        if kind == "field":
            name = str(leaf.get("name") or "")
            if not (binding_clean_spans.get(name) or []):
                return False
            return _rec_is_bound(facts.get(name))
        if kind == "table":
            want_row = _syn_canon_row(leaf.get("row"))
            for rec in facts.values():
                if isinstance(rec, dict) and rec.get("grounded") \
                        and _syn_canon_row(rec.get("row_key")) == want_row \
                        and _rec_is_bound(rec):
                    return True
            return False
        if kind == "const":
            return _l4cv(leaf.get("value"))[0] is not None \
                and _syn_const_grounded(leaf.get("value"), grounded_texts + _query_span_texts)
        return False

    # Active bound = a basket cap or a condition leaf only. A threshold
    # tree alone (answer arithmetic over leaves) bounds nothing the
    # evaluator can execute, so it never counts here.
    _capcond_leaves: list[dict[str, Any]] = []
    for _bk in getattr(compiled, "baskets", ()) or ():
        for _cap in (_bk.per_item_cap, _bk.aggregate_cap):
            if isinstance(_cap, dict):
                _syn_walk_expr(_cap, f"baskets.{_bk.basket_id}", _capcond_leaves)
    for _cd in getattr(compiled, "conditions", ()) or ():
        if isinstance(_cd.expr, dict):
            _syn_walk_expr(_cd.expr, f"conditions.{_cd.condition_id}.expr", _capcond_leaves)
    _active_numeric = any(_leaf_is_active(leaf) for leaf in _capcond_leaves)
    _solver_shaped = bool(leaves) or bool(_declared_baskets) \
        or bool(getattr(compiled, "conditions", ()) or ()) or bool(_all_exceptions)
    _query_text = str(ctx.get("query") or "")
    _query_solver = any(ch.isdigit() for ch in _query_text) \
        or "%" in _query_text or "$" in _query_text
    _bound_count = sum(1 for rec in facts.values() if _rec_is_bound(rec))
    _first_field_leaf = next((str(l.get("name")) for l in leaves
                              if l.get("kind") == "field" and l.get("name")), "")
    _empty_cands = _syn_rank_candidates(
        catalog, _first_field_leaf or _query_text, None, None, 0.0, "unknown", limit=2) \
        if catalog else []
    if not facts:
        diags.append(_syn_diag(
            "EMPTY_PROGRAM", "bindings", "compile",
            "candidate binds no facts (facts is empty); bind a grounded "
            "numeric, date, or table fact for every leaf",
            hint={"bound_fact_count": 0, "fact_names": [], "candidates": _empty_cands}))
    elif _bound_count == 0 and (_solver_shaped or _query_solver):
        diags.append(_syn_diag(
            "EMPTY_PROGRAM", "bindings", "compile",
            "candidate binds zero numeric, date, or table facts; string-only "
            "values cannot execute a solver program",
            hint={"bound_fact_count": 0, "fact_names": sorted(facts),
                  "candidates": _empty_cands}))
    if _declared_baskets and not (set(_declared_baskets) & _referenced_baskets):
        for _bid in _declared_baskets:
            diags.append(_syn_diag(
                "ORPHAN_BASKET", f"baskets.{_bid}", "compile",
                f"declared basket {_bid!r} is referenced by no exception; "
                f"every declared basket must be reachable from an exception",
                hint={"basket_id": _bid,
                      "referenced_basket_ids": sorted(_referenced_baskets)}))
    _base_rule = str(getattr(compiled, "base_rule", "") or "")
    _empty_shell = not _all_exceptions and not _declared_baskets
    if (_base_rule == "DENY" or _solver_shaped or _query_solver or _empty_shell) \
            and not _reachable_allow and not _active_numeric:
        diags.append(_syn_diag(
            "NON_EXECUTABLE_SOLVER_PROGRAM", "program", "compile",
            "program has no reachable ALLOW exception and no active numeric "
            "bound in any basket cap, condition, or threshold tree; "
            "an empty exception/basket shell cannot be solved",
            hint={"base_rule": _base_rule,
                  "exception_count": len(_all_exceptions),
                  "basket_count": len(_declared_baskets),
                  "bound_fact_count": _bound_count}))
    if catalog and named:
        for _bname, _binding in named.items():
            if _binding.get("row_key") is not None \
                    or _binding.get("period_key") is not None:
                continue
            if not binding_grounded.get(_bname):
                continue
            _spans = binding_clean_spans.get(_bname) or []
            if not _spans:
                continue
            _claim_num, _claim_tol = _l4cv(_binding.get("value"))
            if _claim_num is None or _date_re.fullmatch(str(_binding.get("value") or "").strip()):
                continue
            _span_text = _syn_norm_ws(" ".join(_spans)).lower()
            _hits: list[dict[str, Any]] = []
            for _item in catalog:
                _scale = _l4num(_item.get("scale_multiplier"))
                if _scale is None or _scale == 1.0:
                    continue
                if str(_item.get("unit_kind") or "").lower() in ("per_share", "percent", "ratio"):
                    continue
                _latest = _syn_item_latest(_item)
                if _latest is None or _syn_close(_claim_num, _latest) \
                        or abs(_claim_num - _latest) <= _claim_tol:
                    continue
                _raw = _l4num(_item.get("raw_value"))
                if _raw is None:
                    _raw = _l4num(_item.get("numeric_value"))
                if _raw is None or not (_syn_close(_claim_num, _raw)
                                        or abs(_claim_num - _raw) <= _claim_tol):
                    continue
                _labels = {_syn_norm_ws(_item.get("row_key") or "").lower(),
                           _syn_canon_row(_item.get("row_key")),
                           _syn_norm_ws(_item.get("row_label") or "").lower()}
                _cat_verb = _syn_norm_ws(_item.get("verbatim") or "").lower()
                # Bare-number quotes carry no label: the binding name itself
                # naming the row (token overlap, plural-tolerant) also binds.
                _name_toks = set(re.findall(r"[a-z0-9]+", str(_bname or "").lower()))
                _row_toks = set(re.findall(r"[a-z0-9]+", str(_item.get("row_key") or "").lower()))
                _name_hit = any(t == u or t + "s" == u or u + "s" == t
                                for t in _name_toks for u in _row_toks)
                if any(lbl and lbl in _span_text for lbl in _labels) \
                        or (_cat_verb and _cat_verb in _span_text) or _name_hit:
                    _hits.append(_item)
            if _hits:
                _hits.sort(key=lambda it: str(it.get("period_key") or ""), reverse=True)
                _hit = _hits[0]
                diags.append(_syn_diag(
                    "UNSCALED_TABLE_PROSE_BIND", f"bindings.{_bname}", "L4",
                    f"prose-bound value {_binding.get('value')!r} is the unscaled "
                    f"catalog figure; bind through catalog row "
                    f"{_hit.get('row_key')!r} ({_hit.get('period_key')}) at its "
                    f"scaled latest value instead",
                    hint={"row_key": _hit.get("row_key"),
                          "period_key": _hit.get("period_key"),
                          "latest_value": _syn_item_latest(_hit),
                          "scale_multiplier": _hit.get("scale_multiplier")}))

    # -- 6. completeness: must-include overrides + anti-cheat registry ----------
    grounded_norm = [_syn_norm_ws(t).lower() for t, _doc in grounded_spans]

    def _override_covered(ov: Mapping[str, Any]) -> bool:
        verb_norm = _syn_norm_ws(ov.get("verbatim") or "").lower()
        if verb_norm and len(verb_norm) >= 12:
            for span_norm in grounded_norm:
                # Forward containment always counts; reverse containment
                # needs a clause-grade span (>=40 chars) so short generic
                # labels cannot cover an active override by accident.
                if verb_norm in span_norm:
                    return True
                if len(span_norm) >= 40 and span_norm in verb_norm:
                    return True
        try:
            from .normalize.canonical import _section_cores as _cores
            from .normalize.canonical import _sec_match as _smatch
        except Exception:
            return False
        target = str(ov.get("target_section_id") or "")
        if not target:
            return False
        src_doc = str(ov.get("source_doc_id") or "")
        for text, doc_id in grounded_spans:
            if src_doc and doc_id == src_doc and _smatch(target, _cores(text)):
                return True
        return False

    for ov in registry.must_include:
        if not _override_covered(ov):
            diags.append(_syn_diag(
                "OMITTED_DOCUMENT_CLAUSE", f"overrides.{ov.get('override_id')}", "L2",
                f"active override targeting {ov.get('target_section_id')!r} from "
                f"{ov.get('source_doc_id')!r} is not covered by any grounded binding",
                override_id=ov.get("override_id"),
                hint={"override_id": ov.get("override_id"),
                      "target_section_id": ov.get("target_section_id"),
                      "source_doc_id": ov.get("source_doc_id"),
                      "verbatim": str(ov.get("verbatim") or "")[:200]}))

    current_nodes = _syn_node_content(compiled, clause_spans, label_grounded, grounded_texts)
    current_contents = set(current_nodes.values())
    for (kind, nid), stored in list(registry.nodes.items()):
        path = f"{kind}s.{nid}"
        if (kind, nid) in current_nodes:
            if stored and not current_nodes[(kind, nid)]:
                diags.append(_syn_diag(
                    "OMITTED_DOCUMENT_CLAUSE", path, "L2",
                    f"validated {kind} {nid!r} was emptied (grounded content removed)"))
            continue
        if stored and stored in current_contents:
            continue  # renamed with content preserved
        diags.append(_syn_diag(
            "OMITTED_DOCUMENT_CLAUSE", path, "L2",
            f"validated {kind} {nid!r} disappeared from the program"))
    for (kind, nid), content in current_nodes.items():
        if content:
            registry.nodes[(kind, nid)] = content
    # F2 ref-keyed check (Tier A): a previously grounded leaf ref that
    # vanishes, or is replaced by a const carrying its old value, fires
    # even when the const text happens to ground elsewhere (history wins).
    _const_values_now: list[tuple[Any, str]] = [
        (cl.get("value"), str(cl.get("path"))) for cl in const_leaves_now]
    for _ref, _stored in list(registry.leaves.items()):
        if _ref in current_leaves:
            continue
        # Rename preservation (mirrors the node content skip): the ref
        # key changed but its grounded spans survive under a NEW ref,
        # so provenance is intact. A span surviving only under an
        # already-registered sibling leaf does NOT skip: that masks a
        # dropped+const-replaced ref sharing the same long span.
        # (Rename onto a previously-registered ref fails closed here.)
        # True vanish and value-matched const replacement still fire.
        _stored_spans = {_syn_norm_ws(s).lower() for s in (_stored.get("spans") or [])}
        if _stored_spans and any(
                _cl_ref not in registry.leaves
                and _stored_spans & {_syn_norm_ws(s).lower() for s in (_cl.get("spans") or [])}
                for _cl_ref, _cl in current_leaves.items()):
            continue
        _stored_value = _stored.get("value")
        _stored_num, _stored_tol = _l4cv(_stored_value)
        _replaced_path: str | None = None
        for _cval, _cpath in _const_values_now:
            if _stored_value is not None and _cval == _stored_value:
                _replaced_path = _cpath
                break
            _cnum, _ctol = _l4cv(_cval)
            if _stored_num is not None and _cnum is not None and _syn_close(_stored_num, _cnum):
                _replaced_path = _cpath
                break
            if isinstance(_cval, str) and isinstance(_stored_value, str) \
                    and _syn_norm_ws(_cval).lower() == _syn_norm_ws(_stored_value).lower():
                _replaced_path = _cpath
                break
        if _replaced_path is not None:
            diags.append(_syn_diag(
                "UNGROUNDED_CONST", _replaced_path, "L4",
                f"grounded leaf {_ref!r} was replaced by an ungrounded-history const",
                hint={"ref": _ref, "previous_value": _stored.get("value")}))
        else:
            diags.append(_syn_diag(
                "OMITTED_DOCUMENT_CLAUSE", f"bindings.{_ref}", "L2",
                f"previously grounded leaf {_ref!r} vanished from the program",
                hint={"ref": _ref}))
    for _ref, _linfo in current_leaves.items():
        if _linfo.get("spans"):
            registry.leaves[_ref] = {
                "value": _linfo.get("value"),
                "spans": list(_linfo.get("spans") or []),
                "kind": _linfo.get("kind"),
                "path": _linfo.get("path"),
            }

    # Dedupe identical (code, path) keeping the first (richest) diagnostic.
    seen_keys: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for diag in diags:
        key = (str(diag.get("code")), str(diag.get("path")))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(diag)
    _tables_rec = {"items": public_items} if public_items else None
    return deduped, compiled, facts, items, trace, _tables_rec, _derived_norm


def compile_from_docs(
    docs: Any,
    query: str,
    *,
    dossier: Any = None,
    as_of: str | None = None,
    filed_as_of: Any = None,
    proposer_fn: Any = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_cost_usd: float | None = DEFAULT_MAX_COST_USD,
    model: str | None = None,
    escalate_model: str | None = None,
) -> SynthesizedProgram:
    """Synthesize + repair a RuleProgram from raw documents at $0 verification.

    ``docs`` accepts a single ``Document``, ``{doc_id: Document}``, a
    sequence of ``(doc_id, Document[, role])`` tuples (or bare
    Documents), or a ``CorpusGraph``; grounding always runs against
    this argument. ``dossier`` (the slice-41.1 dict) supplies the
    table catalog, overrides, cited sections, and prompt text; when
    None it is built via ``build_dossier``. Missing dossier keys read
    as explicit empty lists and are logged in ``result.meta``.

    ``proposer_fn`` shape: ``proposer_fn(system, user, schema_hint)``
    returning a bare candidate ``{"rule_program", "bindings",
    "items"?}`` (aliases ``program``/``facts`` accepted) or the
    envelope ``{"candidate": ..., "cost_usd": float}``; single-dict-arg
    and user-string shapes are tolerated as fallbacks. When None, the
    cheap ``lm.chat`` tier is used lazily; without a key the loop
    fails closed at $0 cost.

    At most ``max_rounds`` proposer calls run (default 4). Spend is
    checked before every call against ``max_cost_usd`` (default 1.0;
    None disables the cap). Tiered escalation is opt-in: when
    ``escalate_model`` is set, rounds 1-2 run on ``model`` (the cheap
    tier) and rounds 3-4 run on ``escalate_model`` (with a bounded
    8000-char dossier excerpt appended to the repair prompt) provided
    the tracked spend is still below ``max_cost_usd``; with
    ``escalate_model=None``
    (default) every round uses ``model``, so mock-proposer callers see
    no behavior change. The loop aborts fail-closed
    (``COMPILE_FAILED``) on a repeated diagnostic fingerprint
    ``frozenset((code, path))``, on a two-round plateau with no error
    decrease versus best-so-far, or on cost exhaustion. Repair
    prompts carry only the compact current candidate, diagnostics
    serialized to at most 1500 chars, and override snippets by id.
    """
    try:
        rounds_cap = int(max_rounds)
    except Exception:
        rounds_cap = DEFAULT_MAX_ROUNDS
    rounds_cap = max(0, rounds_cap)
    try:
        cost_cap = float(max_cost_usd) if max_cost_usd is not None else None
    except Exception:
        cost_cap = DEFAULT_MAX_COST_USD
    question = str(query or "")
    meta: dict[str, Any] = {"abort_reason": None,
                            "escalate_model": escalate_model,
                            "round_models": []}
    try:
        entries = _syn_entries(docs)
    except Exception as exc:
        diag = _syn_diag("SCHEMA_ERROR", "docs", "compile", str(exc)[:300])
        return SynthesizedProgram(
            program=None, facts={}, items=[], trace=None, rounds=0,
            diagnostics_history=[[diag]], cost_usd=0.0,
            status="COMPILE_FAILED", meta={**meta, "abort_reason": "invalid_docs"})
    eff_as_of = as_of
    ctx = _syn_context(docs, entries, dossier, question, eff_as_of, filed_as_of)
    if eff_as_of is None:
        eff_as_of = ctx.get("dossier_as_of")
    meta["dossier_missing_keys"] = list(ctx.get("missing") or [])
    registry = _SynRegistry(_syn_must_include(ctx, entries, eff_as_of))

    history: list[list[dict[str, Any]]] = []
    cost_total = 0.0
    rounds_done = 0
    prev_fp: frozenset | None = None
    prev_diags: list[dict[str, Any]] = []
    last_candidate: dict[str, Any] | None = None
    last_facts: dict[str, Any] = {}
    last_items: list[Any] = []
    last_compiled: Any = None
    last_trace: Any = None
    last_tables: Any = None
    last_derived: Any = None
    best_count: int | None = None
    stall = 0
    abort_reason: str | None = None

    for round_no in range(1, rounds_cap + 1):
        if cost_cap is not None and cost_total >= cost_cap:
            history.append([_syn_diag("COST_CAP_EXCEEDED", "cost", "compile",
                                      f"cost_usd {cost_total} reached cap {cost_cap} before round {round_no}")])
            abort_reason = "cost_cap"
            break
        round_model = model
        _escalating_fresh = False
        if escalate_model and round_no >= 3 \
                and (cost_cap is None or cost_total < cost_cap):
            round_model = escalate_model
            if round_no == 3 and escalate_model != model:
                # Fresh-start on model tier escalation: clear cheap-tier
                # nodes/leaves (keep must_include active overrides) and give
                # the stronger tier the full dossier instead of patching a
                # broken cheap-tier draft.
                registry.nodes.clear()
                registry.leaves.clear()
                prev_fp = None
                stall = 0
                best_count = None
                _escalating_fresh = True
        if round_no == 1 or last_candidate is None or _escalating_fresh:
            _prior_note = ""
            if _escalating_fresh and prev_diags:
                _codes_brief = sorted({str(d.get("code") or "") for d in prev_diags if d.get("code")})
                _prior_note = (
                    f"Prior cheap-tier attempt failed with diagnostics: {_codes_brief}. "
                    "Build a clean, grounded candidate from scratch.\n\n"
                )
            user = (
                f"Question: {question}\n\n"
                f"As of: {eff_as_of or '-'}\n\n"
                + _prior_note
                + f"DOSSIER:\n{ctx.get('text') or ''}\n\n"
                "Return the bare candidate JSON object now."
            )
        else:
            import json as _json

            cand_blob = _json.dumps(last_candidate, separators=(",", ":"), default=str)
            snippet_block = _syn_snippets_for(ctx, prev_diags)
            user = (
                f"Question: {question}\n\n"
                f"Previous candidate (compact): {cand_blob}\n\n"
                f"Compiler diagnostics (fix all): {_syn_diag_prompt_text(prev_diags)}\n\n"
                + (f"Override snippets:\n{snippet_block}\n\n" if snippet_block else "")
                + "Return the corrected bare candidate JSON object only."
            )
        # Sanitized single-arg payload: inventory + dossier text/snippets
        # only — never raw Document objects or the whole dossier dict.
        _inventory = []
        for _did, _doc, _role in entries:
            _inventory.append({
                "doc_id": _did, "role": _role,
                "page_count": len(getattr(_doc, "pages", None) or [])})
        prompt = {
            "system": _SYN_SYSTEM,
            "user": user,
            "schema_hint": _SYN_HINT,
            "question": question,
            "docs": _inventory,
            "dossier": {
                "text": ctx.get("text") or "",
                "override_snippets": ctx.get("snippets") or {},
                "sections": list(ctx.get("sections") or []),
            },
            "diagnostics": prev_diags if round_no > 1 else [],
            "candidate": last_candidate,
            "round": round_no,
            "as_of": eff_as_of,
            "filed_as_of": filed_as_of if isinstance(filed_as_of, str) else None,
        }
        meta["round_models"].append(round_model)
        prompt["model"] = round_model
        raw_out, delta, call_error = _syn_call_proposer(
            proposer_fn, _SYN_SYSTEM, user, _SYN_HINT, prompt, round_model)
        candidate, cost_add, parse_error = _syn_parse_candidate(raw_out, delta)
        cost_total = round(cost_total + float(cost_add or 0.0), 6)
        rounds_done += 1
        if call_error is not None or parse_error is not None or candidate is None:
            reason = call_error or parse_error or "proposer returned no candidate"
            diags = [_syn_diag("PROPOSER_ERROR", "proposer", "compile", reason)]
            history.append(diags)
            prev_diags = diags
            if escalate_model and round_no in (2, 3) and rounds_cap >= 3 \
                    and (cost_cap is None or cost_total < cost_cap) \
                    and (round_no == 2 or round_model == escalate_model):
                prev_fp, stall = None, 0  # escalated tier gets a fresh guard window
            fp = _syn_fingerprint(diags)
            if fp == prev_fp:
                abort_reason = "fingerprint_repeat"
                break
            prev_fp = fp
            if best_count is None:
                best_count = len(diags)
            elif len(diags) < best_count:
                best_count, stall = len(diags), 0
            else:
                stall += 1
                if stall >= 2:
                    abort_reason = "plateau"
                    break
            last_candidate = None
            continue
        diags, compiled, facts, items, trace, tables_rec, derived_norm = \
            _syn_verify_round(candidate, ctx, entries, registry,
                              eff_as_of, filed_as_of)
        history.append(diags)
        last_candidate = candidate
        last_facts = facts
        last_items = items
        last_tables = tables_rec
        last_derived = derived_norm
        if compiled is not None:
            last_compiled = compiled
        last_trace = trace
        if not diags:
            meta["abort_reason"] = None
            return SynthesizedProgram(
                program=compiled, facts=facts, items=items, trace=trace,
                rounds=rounds_done, diagnostics_history=history,
                cost_usd=cost_total, status="COMPILED", meta=meta,
                tables_reconciliation=tables_rec, derived_specs=derived_norm)
        prev_diags = diags
        if escalate_model and round_no == 2 and rounds_cap >= 3 \
                and (cost_cap is None or cost_total < cost_cap):
            prev_fp, stall = None, 0  # escalated tier gets a fresh guard window
        fp = _syn_fingerprint(diags)
        if fp == prev_fp:
            abort_reason = "fingerprint_repeat"
            break
        prev_fp = fp
        if best_count is None:
            best_count = len(diags)
        elif len(diags) < best_count:
            best_count, stall = len(diags), 0
        else:
            stall += 1
            if stall >= 2:
                abort_reason = "plateau"
                break
    else:
        abort_reason = abort_reason or "max_rounds"
    meta["abort_reason"] = abort_reason
    return SynthesizedProgram(
        program=None, facts=last_facts, items=last_items, trace=None,
        rounds=rounds_done, diagnostics_history=history,
        cost_usd=cost_total, status="COMPILE_FAILED", meta=meta,
        tables_reconciliation=last_tables, derived_specs=last_derived)


__all__ = [
    *globals().get("__all__", []),
    "SYNTH_VERSION",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_MAX_COST_USD",
    "MAX_DIAG_PROMPT_CHARS",
    "SynthesizedProgram",
    "compile_from_docs",
]
