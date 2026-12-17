"""Deterministic pre-compilation dossier for synthesis (Slice 41.1).

$0 closure (overrides/definitions) + reconciled table catalog, rendered
into a bounded ``text`` (default <=24,000 chars): header+overrides first,
floored prose next, query-ranked catalog lines last. The machine-readable
``table_catalog`` always stays complete. Zero model calls.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from ..corpus import build_corpus_graph, expand_corpus_closure
from ..corpus.types import CorpusGraph
from ..ingest.types import Document
from ..layout.graph import _canon_bare, _canon_nid, _extract_typed_refs, _norm_ws, _resolve_nodes
from ..layout.tree import iter_nodes
from ..struck import (
    _entry_in_span,
    _get_struck_index,
    _get_text_index,
    _norm_ws_lower,
    _span_is_struck,
    _table_item_struck,
    _tok_set,
)
from ..tables.drift import reconcile_tables

__all__ = [
    "MAX_DOSSIER_CHARS", "DOSSIER_MAX_CHARS", "DEFAULT_MAX_CHARS", "SHARD_MAX_CHARS",
    "SynthesisDossier", "Dossier", "PreCompilationDossier", "build_dossier",
    "build_synthesis_dossier", "build_precompilation_dossier",
    "precompile_dossier", "make_dossier", "snippet_for", "get_override",
    "discover_covenant_shards", "build_shard_dossier", "shard_cross_edges",
]

MAX_DOSSIER_CHARS = DOSSIER_MAX_CHARS = DEFAULT_MAX_CHARS = 24000

_DOSS_STOP = frozenset(
    "the and for with that this from what when which does shall will under over per are was were has have had how much many who whom into onto upon than then them they its it is as at by of on in to a an or be do if so such any all each other about".split()
)
_DOSS_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_DOSS_NUM_RE = re.compile(r"\$?\s*[\d][\d,]*(?:\.\d+)?\s*(?:%|million|billion|thousand)?", re.I)
_DOSS_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DOSS_TOC_LINE_RE = re.compile(r"(?:\.{3,}\s*\d+\s*$|\s{3,}\d{1,4}\s*$)")
_DOSS_HEAD_RE = re.compile(r"^\[Page\s+(\d+)[^\]]*\]\s*")
_DOSS_BRACKET_RE = re.compile(r"^\[[^\]]*\]\s*")
_DOSS_SENT_RE = re.compile(r"[^.!?;\n]+(?:[.!?;]+|$)")


_DOSS_ALIASES = {
    "prompt": "text", "prompt_text": "text", "rendered": "text", "rendered_text": "text",
    "content": "text", "dossier_text": "text", "context": "text",
    "tables": "table_catalog", "catalog": "table_catalog", "items": "table_catalog",
    "table_rows": "table_catalog", "amendments": "overrides", "cross_doc_overrides": "overrides",
    "cross_overrides": "overrides", "closure": "closure_entries", "entries": "closure_entries",
    "evidence": "closure_entries", "defined_terms_list": "defined_terms",
    "excluded_struck": "struck_dropped_spans", "excluded_struck_spans": "struck_dropped_spans",
    "struck": "struck_dropped_spans", "corpus": "corpus_graph", "corpus_summary": "corpus_graph",
    "doc_inventory": "docs", "documents": "docs", "cited_sections": "sections",
    "metrics": "stats", "snippets": "windows"}

class SynthesisDossier(dict):
    """JSON-clean dossier mapping; canonical keys stored, aliases resolve on access."""

    def _alias_value(self, key: str) -> Any:
        if key in ("by_key", "tables_by_key", "table_by_key"):
            return {f"{i.get('row_key')}|{i.get('period_key')}": i
                    for i in dict.get(self, "table_catalog") or []}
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
        return dict.__contains__(self, key) or (isinstance(key, str) and (
            key in _DOSS_ALIASES or key in ("by_key", "tables_by_key", "table_by_key")))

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

    def __str__(self) -> str:
        text = dict.get(self, "text")
        return text if isinstance(text, str) else dict.__str__(self)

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
    get = getattr(dossier, "get", None)
    if get is None:
        return ""
    try:
        snippets, overrides = get("override_snippets"), get("overrides") or []
    except Exception:
        return ""
    if isinstance(snippets, Mapping) and isinstance(snippets.get(override_id), str):
        return snippets[override_id]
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
        return None
    for ov in overrides:
        if isinstance(ov, Mapping) and ov.get("override_id") == override_id:
            return dict(ov)
    return None


# --- Input normalization (Document, mapping, sequence, or CorpusGraph) ---

def _doss_is_document(obj: Any) -> bool:
    if isinstance(obj, Document):
        return True
    pages = getattr(obj, "pages", None)
    return isinstance(pages, (list, tuple)) and hasattr(obj, "format")

def _doss_doc_ref(obj: Any) -> str:
    meta = getattr(obj, "meta", None)
    if isinstance(meta, dict):
        return next((str(meta[k]) for k in ("doc_id", "id", "name", "title") if meta.get(k)), "")
    return ""

def _doss_normalize_docs(
    docs: Any,
    doc_ids: Sequence[str] | None,
) -> tuple[list[tuple[str, Any, str | None]], CorpusGraph | None]:
    """Return ``[(doc_id, Document, role_hint)]`` in caller order + graph if given."""
    entries: list[tuple[str, Any, str | None]] = []
    given_corpus: CorpusGraph | None = None

    if isinstance(docs, CorpusGraph):
        given_corpus = docs
        for did in given_corpus.ordered_doc_ids:
            cdoc = given_corpus.docs[did]
            entries.append((str(did), cdoc.doc, cdoc.role))
    elif _doss_is_document(docs):
        did = (str(doc_ids[0]) if doc_ids else "") or _doss_doc_ref(docs) or "doc_0"
        entries.append((did, docs, None))
    elif isinstance(docs, Mapping):
        for did, val in docs.items():
            if not _doss_is_document(val):
                raise TypeError(f"unsupported corpus value for doc_id {did!r}: {type(val).__name__}")
            entries.append((str(did), val, None))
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
        from ..temporal import normalize_as_of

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


# --- Query terms, seed scoring, and passage windows ---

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
        if node is not None and node.id not in seeds:
            seeds.insert(0, node.id)
    if not seeds and not qstems and not qrefs:
        for node in iter_nodes(graph.tree):
            if node.level != 0 and node.id not in seeds:
                seeds.append(node.id)
                by_id.setdefault(node.id, node)
            if len(seeds) >= 2:
                break
    return seeds, by_id


# --- Struck filtering helpers (page-scoped; struck text is never retained) ---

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
            "ref": f"{doc_id}#p{page}:{digest}", "doc_id": doc_id, "page_number": page,
            "kind": kind, "text_len": len(norm or "")})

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
        if page:
            local_hit = any(_entry_in_span(norm, toks, e) for e in sidx.get(page) or [])
            if not local_hit:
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
                norm = entry.get("norm") or ""
                if not entry.get("is_phrase") or len(norm) < 3:
                    continue
                out = re.sub(r"\s+".join(re.escape(p) for p in norm.split()), "", out, flags=re.I)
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
                        "doc_id": doc_id, "page_number": int(page.number), "text": window,
                        "score": int(score), "_block": block_idx, "_unit": unit_idx,
                        "_key": _norm_ws_lower(window)[:80]})
    candidates.sort(key=lambda c: (-c["score"], c["doc_id"], c["page_number"], c["_block"], c["_unit"]))
    seen: set[str] = set()
    picked: list[dict[str, Any]] = []
    per_doc: dict[str, int] = {}
    picked_units: list[tuple[str, int, int, int]] = []
    for cand in candidates:
        if cand["_key"] in seen or per_doc.get(cand["doc_id"], 0) >= 8:
            continue
        span_key = (cand["doc_id"], cand["page_number"], cand["_block"], cand["_unit"])
        if any(pd == span_key[0] and pp == span_key[1] and pb == span_key[2]
               and abs(pu - span_key[3]) <= 1 for pd, pp, pb, pu in picked_units):
            continue
        seen.add(cand["_key"])
        picked_units.append(span_key)
        per_doc[cand["doc_id"]] = per_doc.get(cand["doc_id"], 0) + 1
        picked.append({"doc_id": cand["doc_id"], "page_number": cand["page_number"],
                       "text": cand["text"], "score": cand["score"]})
        if len(picked) >= max_windows:
            break
    return picked


# --- Table catalog ---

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
    scaled = claim.get("scaled_value", claim.get("value"))
    return {
        "doc_id": claim.get("doc_id"), "doc": claim.get("doc"),
        "page_number": claim.get("page_number"), "value": scaled, "scaled_value": scaled,
        "raw_value": claim.get("raw_value", claim.get("raw")),
        "scale_multiplier": claim.get("scale_multiplier"), "basis": claim.get("basis"),
        "unit_kind": claim.get("unit_kind"), "filed_as_of": claim.get("filed_as_of"),
        "col_qualifier": claim.get("col_qualifier"), "verbatim": claim.get("verbatim")}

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
            "row_key": item.get("row_key"), "period_key": item.get("period_key"),
            "latest_value": latest_value, "value": latest_value,
            "raw_value": item.get("raw_value") or item.get("raw"),
            "scale_multiplier": item.get("scale_multiplier"),
            "unit_kind": item.get("unit_kind") or latest_claim.get("unit_kind"),
            "basis": item.get("basis") or latest_claim.get("basis"),
            "doc_id": doc_id or None, "page_number": page_number, "verbatim": verbatim,
            "status": status, "decision": item.get("decision"),
            "grounded": bool(item.get("grounded")), "contradiction": bool(item.get("contradiction")),
            "restated": status == "RESTATED", "is_restated": status == "RESTATED",
            "superseded_values": superseded_values, "superseded": list(superseded_values),
            "doc": item.get("doc"), "role": item.get("role"),
            "filed_as_of": item.get("filed_as_of") or latest_claim.get("filed_as_of"),
            "delta": item.get("delta"),
            "restatement_basis": list(item.get("restatement_basis") or []),
            "alias_row_keys": list(item.get("alias_row_keys") or []),
            "alignment_evidence": item.get("alignment_evidence"), "chain": chain}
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


# --- Overrides assembly ---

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
            "override_id": oid, "target_doc_id": ov.target_doc_id,
            "target_section_id": ov.target_section_id or None,
            "section_id": ov.target_section_id or None,
            "target_node_id": ov.target_node_id or None,
            "source_doc_id": ov.source_doc_id, "source_node_id": None,
            "page_number": ov.source_page, "source_page": ov.source_page,
            "target_page": ov.target_page, "verbatim": verbatim, "source_verbatim": verbatim,
            "kind": ov.kind, "op": ov.op,
            "active": _doss_active(ov.source_doc_id, filed_by_doc, as_of)})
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
                    "override_id": oid, "target_doc_id": doc_id,
                    "target_section_id": target_id, "section_id": target_id,
                    "target_node_id": target_id, "source_doc_id": doc_id,
                    "source_node_id": edge.source_id, "page_number": edge.page_number,
                    "source_page": edge.page_number,
                    "target_page": target_node.page_start if target_node is not None else None,
                    "verbatim": verbatim, "source_verbatim": verbatim,
                    "kind": edge.kind, "op": edge.kind,
                    "active": _doss_active(doc_id, filed_by_doc, as_of)})
    return out


# --- Rendering with truncation priority ---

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

    _avail = max(0, budget - len(mandatory) - 8 - len(footer))
    prose_budget = max(0, _avail - catalog_floor, min(prose_floor, _avail))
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

    closure_lines = [f"- {t}" for e in closure_entries
                     if (t := _doss_truncate_at(_norm_ws(str(e.get("text") or "")), 1200))]
    window_lines = [f"- [{w.get('doc_id')} p{w.get('page_number')}] {t}" for w in windows
                    if (t := _doss_truncate_at(_norm_ws(str(w.get("text") or "")), 900))]
    windows_reserve = min(int(budget * 0.20), sum(len(x) + 1 for x in window_lines), prose_budget)
    _add_block("## Closure evidence", closure_lines, limit=max(0, prose_budget - windows_reserve))
    _add_block("## Relevant passages", window_lines)

    # Ranked catalog subset into whatever budget prose left behind.
    catalog_rendered = 0
    if catalog:
        # IDF over catalog row tokens: period/date tokens appearing on
        # hundreds of rows must not outrank rare content row tokens.
        _df: dict[str, int] = {}
        for _e in catalog:
            for _t in {_doss_stem(t) for t in _DOSS_TOKEN_RE.findall(f"{_e.get('row_key') or ''} {_e.get('period_key') or ''}".lower())}:
                _df[_t] = _df.get(_t, 0) + 1
        _ncat = max(1, len(catalog))

        _months = frozenset("january february march april may june july august september october november december".split())
        _month_num = dict(zip(
            "january february march april may june july august september october november december".split(),
            ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12")))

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
                _qall = set(qnums) | {m for mn, mnum in _month_num.items() if mn in qstems
                                       for m in (mnum, str(int(mnum)))}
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


# --- Main builder (Slice 41.1) ---

def _doss_build_catalog(entries: Any, ordered_ids: Any, docs_by_id: Any, corpus: Any, filed_list: Any, struck: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # --- Table catalog (reconciled; struck-latest rows dropped) ---
    reconcile_summary: dict[str, Any] = {
        "decision": "NEEDS_REVIEW", "doc_ids": list(ordered_ids), "restated_count": 0,
        "unchanged_count": 0, "drift_count": 0, "baseline_mismatch_count": 0, "alias_map": {},
        "aligned_count": 0, "order_corrected_by_filed_as_of": False,
        "unit_ambiguous_count": 0, "duplicate_claim_count": 0}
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

    return catalog, reconcile_summary


def _doss_run_closure(corpus: Any, ordered_ids: Any, seed_map: Any, windows: Any, closure_budget: Any,
                      clean_fn: Any, query: Any, qterms: Any, max_depth: Any, def_depth: Any,
                      docs_by_id: Any, struck: Any) -> tuple[list[dict[str, Any]], list[str], list[str], list[str], list[dict[str, Any]], int]:
    closure_entries: list[dict[str, Any]] = []
    hops: list[str] = []
    intra_override_ids: list[str] = []
    definition_terms: list[str] = []
    seen_entry_keys: set[str] = set()
    low_ctx_parts: list[str] = []
    used_closure = 0

    def _entry_page(text: str) -> int | None:
        m = _DOSS_HEAD_RE.match(text or "") or re.search(r"\bPage\s+(\d+)\b", (text or "")[:60])
        try:
            return int(m.group(1)) if m else None
        except Exception:
            return None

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
            "kind": kind, "doc_id": doc_id, "label": label, "node_id": node_id,
            "page_number": page, "text": cleaned, "verbatim": verbatim or cleaned})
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
                corpus, did, seed_map.get(did, []), seed_texts=[query, *doc_windows],
                clean=clean_fn, max_chars=int(remaining),
                already_norm_ctx="\n".join(low_ctx_parts)[:6000], query_terms=qterms,
                max_depth=int(max_depth), def_depth=int(def_depth))
        except Exception:
            continue
        if not isinstance(out, Mapping):
            continue
        for _key, _target in (("hops", hops), ("overrides", intra_override_ids),
                              ("definitions", definition_terms)):
            for _x in out.get(_key) or []:
                if _x and str(_x) not in _target:
                    _target.append(str(_x))
        for item in out.get("cross_doc_entries") or []:
            if not isinstance(item, Mapping):
                continue
            _push_entry(str(item.get("kind") or "cross"), str(item.get("doc_id") or did),
                        str(item.get("label") or ""), item.get("label"),
                        item.get("page_number"), str(item.get("text") or ""),
                        str(item.get("verbatim") or ""))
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
    return closure_entries, hops, intra_override_ids, definition_terms, kept_windows, used_closure


def _doss_section_details(ordered_ids: Any, seed_map: Any, hops: Any, node_by_doc: Any, corpus: Any, struck: Any, closure_entries: Any) -> tuple[set[str], list[str], list[dict[str, Any]]]:
    section_ids_set = set(hops) | {nid for did in ordered_ids for nid in seed_map.get(did, [])}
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
            first_line = next((ln.strip() for ln in (node.body or "").splitlines() if ln.strip()), "")
            verb = first_line or (node.title or nid)
            if struck.has(did):
                verb = struck.excise(did, _norm_ws(verb), node.page_start)
            detail_by_key[(did, nid)] = {
                "section_id": nid, "doc_id": did, "page_number": node.page_start,
                "title": _norm_ws(node.title or ""), "verbatim": verb[:200]}
    for entry in closure_entries:
        key = (entry["doc_id"], str(entry.get("node_id") or entry.get("label") or ""))
        nid = key[1]
        if nid and nid in section_ids_set and key not in detail_by_key:
            body = _DOSS_HEAD_RE.sub("", _norm_ws(str(entry.get("text") or "")), count=1)
            detail_by_key[key] = {
                "section_id": nid, "doc_id": entry["doc_id"],
                "page_number": entry.get("page_number"), "title": "", "verbatim": body[:200]}
    section_details = [detail_by_key[k] for k in sorted(detail_by_key)]
    return section_ids_set, sections_sorted, section_details


def _doss_defined_terms(definition_terms: Any, ordered_ids: Any, corpus: Any, struck: Any) -> list[dict[str, Any]]:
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
                hit = {"term": dt.term, "doc_id": did, "page_number": dt.page_number,
                       "verbatim": verb}
                break
        defined_terms.append(hit or {"term": term, "doc_id": None, "page_number": None, "verbatim": ""})
    defined_terms.sort(key=lambda d: str(d.get("term") or "").lower())
    return defined_terms


# --- Cold-start section sharding (H3): covenant discovery + shard dossiers -
# Stage-1 map units are covenant sections (Indebtedness / Liens / Investments
# / Restricted Payments / Financial Covenants, plus bundled Negative
# Covenants sections) isolated from DocumentGraph article subtrees. Inline
# ``Section X.YY. Title.`` headings inside an article body are split locally
# because real Exhibit 10.1 trees often keep a whole article in one node.

SHARD_MAX_CHARS = 16000

_DOSS_SECT_HEAD_RE = re.compile(
    r"(?i)\b(?:SECTION|Section)\s+(\d+\.\d{1,3})\s*\.\s+"
    r"([A-Z][A-Za-z0-9 ,;&'/()\-]{2,110}?)\.\s+(?=[A-Z(\[])")
_DOSS_SECT_HEAD2_RE = re.compile(
    r"(?i)\bSection\s+(\d+\.\d{1,3})\s+"
    r"([A-Z][A-Za-z0-9 ,;&'/()\-]{2,110}?)(?:\.\s+(?=[A-Z(\[])|\s{2,}(?=[A-Z]))")
_DOSS_SECT_TITLE_RE = re.compile(
    r"(?i)^\s*(?:SECTION|Section|SEC\.?)\s+(\d+\.\d{1,3})\.?\s*(.*)$")
_DOSS_ARTICLE_HEAD2_RE = re.compile(
    r"(?i)\b(?:ARTICLE|SECTION)\s+([IVXLC]{1,6}|\d{1,2})(?!\.\d)(?:\.\s+|\s+)(?-i:(?![a-z]))")
_DOSS_BARE_ARTICLE_RE = re.compile(
    r"(?m)^[ \t\xa0]*§?\s*([IVXLC]{1,6}|\d{1,2})\.[ \t\xa0]+([A-Z][A-Z0-9 \t\xa0&,\-/]{4,70})\.?\s*$")
_DOSS_BARE_SECT_RE = re.compile(
    r"(?<![\d.])§?\s*(\d+\.\d{1,3})\.?\s+"
    r"([A-Z][A-Za-z0-9 ,;&'/()\-]{2,65}?)\.(?:\s+(?=[A-Z(\[])|[ \t\xa0]*\n)")
_DOSS_COV_INTRO_RE = re.compile(
    r"(?i)negative\s+covenants?|covenants?\s+(?:and\s+agrees|of\s+the\s+(?:borrower|company))")
_DOSS_COV_CATEGORIES = (
    ("financial", re.compile(
        r"(?i)financial\s+covenants?|leverage\s+ratio|fixed\s+charge|interest\s+coverage"
        r"|debt\s+service\s+coverage|maximum\s+.{0,30}ratio|minimum\s+.{0,30}ratio")),
    ("restricted_payments", re.compile(
        r"(?i)restricted\s+payments?|dividends?|restricted\s+dividends?|\bdistributions?\b")),
    ("investments", re.compile(r"(?i)\binvestments?\b")),
    ("liens", re.compile(r"(?i)\bliens?\b|secured\s+debt|encumbrances?")),
    ("asset_sales", re.compile(r"(?i)asset\s+sales?|asset\s+dispositions?")),
    ("sale_leaseback", re.compile(r"(?i)sale[\s.\-/]*and[\s.\-/]*leaseback|sale[\s.\-/]*leaseback")),
    ("designations", re.compile(
        r"(?i)designation\s+of\s+(?:restricted|unrestricted)|unrestricted\s+subsidiaries")),
    ("affiliate_transactions", re.compile(r"(?i)transactions?\s+with\s+affiliates?")),
    ("change_of_control", re.compile(r"(?i)change\s+of\s+control")),
    ("indebtedness", re.compile(
        r"(?i)indebtedness|incurrence\s+of\s+debt|subsidiary\s+debt|\bdebt\b")),
    ("negative_covenants", re.compile(r"(?i)negative\s+covenants?")),
)
_DOSS_CLAUSE_MARK_RE = re.compile(r"(?:^|[\n;])\s*\(([a-z])\)\s+(?=[A-Za-z])")
_DOSS_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")


_DOSS_COV_EXCLUDE_RE = re.compile(
    r"(?i)trustee\s+not\s+fiduciary|investment\s+grade|dissolution|liquidation|subrogation")
_DOSS_AMEND_SKIP_RE = re.compile(
    r"(?i)notation\s+on|trustee\s+(?:to\s+sign|protected)|trust\s+indenture\s+act|\btia\b"
    r"|effect\s+of\s+(?:execution|supplemental)|evidence\s+of\s+(?:action|compliance)"
    r"|revocation\s+and\s+effect|execution\s+of\s+(?:this\s+amendment|supplemental\s+indenture)"
    r"|amendments?\s+to\s+be\s+in\s+supplemental|additional\s+voting\s+terms"
    r"|date\s+certificate|upon\s+the\s+occurrence"
    r"|of\s+the\s+(?:amended|first\s+supplemental)")


def _doss_cov_category(title: str) -> str | None:
    if _DOSS_COV_EXCLUDE_RE.search(title or ""):
        return None
    for name, rx in _DOSS_COV_CATEGORIES:
        if rx.search(title or ""):
            return name
    return None


def _doss_inline_sections(text: str) -> list[dict[str, Any]]:
    """Split text on inline ``Section X.YY. Title.`` headings (H3 sharding)."""
    # Length-preserving whitespace normalization: real filings wrap
    # headings across lines and use narrow/no-break spaces, which would
    # otherwise break title capture; offsets stay valid for page mapping.
    text = re.sub(r"\s", " ", text or "")
    hits: list[tuple[int, str, str]] = []
    seen_starts: set[int] = set()
    for rx in (_DOSS_SECT_HEAD_RE, _DOSS_SECT_HEAD2_RE):
        for m in rx.finditer(text or ""):
            if m.start() in seen_starts:
                continue
            title = _norm_ws(m.group(2))
            if not (2 <= len(title) <= 110) or len(title.split()) > 14:
                continue
            seen_starts.add(m.start())
            hits.append((m.start(), m.group(1).rstrip("."), title))
    hits.sort()
    out: list[dict[str, Any]] = []
    for i, (start, sid, title) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        span = (text[start:end] or "").strip()
        if len(span) >= 40:
            out.append({"section_id": sid, "title": title, "text": span, "start": start})
    return out


def _doss_clause_chunks(text: str) -> list[tuple[str, str]]:
    """Group sequential ``(a) (b) ...`` clause markers into <=~7k-char chunks."""
    seq: list[tuple[int, str]] = []
    expect = "a"
    for m in _DOSS_CLAUSE_MARK_RE.finditer(text or ""):
        tok = m.group(1)
        if not seq:
            if tok == "a":
                seq.append((m.start(), tok))
                expect = "b"
            continue
        if tok < expect or tok > chr(ord(expect) + 2):
            continue  # back-reference / nested sublist marker, not a clause head
        seq.append((m.start(), tok))
        expect = chr(ord(tok) + 1)
        if expect > "z":
            break
    if len(seq) < 3:
        return [("", text)]
    chunks: list[tuple[str, str]] = []
    i = 0
    while i < len(seq):
        j = i
        while j + 1 < len(seq) and seq[j + 1][0] - seq[i][0] < 7000:
            j += 1
        end = seq[j + 1][0] if j + 1 < len(seq) else len(text)
        suffix = f"({seq[i][1]}-{seq[j][1]})" if j > i else f"({seq[i][1]})"
        chunks.append((suffix, text[:seq[i][0]] + text[seq[i][0]:end] if i == 0
                       else text[seq[i][0]:end]))
        i = j + 1
    # Trailing proviso text after the last clause can still dwarf the bound;
    # halve oversized chunks at the nearest sentence boundary to the middle.
    out: list[tuple[str, str]] = []
    for suffix, chunk in chunks:
        while len(chunk) > 9000:
            mid = len(chunk) // 2
            cut = chunk.rfind(".\n", 0, mid + 2000) or chunk.rfind(". ", 0, mid + 2000)
            if cut <= 0:
                break
            out.append((suffix, chunk[:cut + 1]))
            chunk = chunk[cut + 1:]
        out.append((suffix, chunk))
    return out


def _doss_is_covenant_article(node: Any) -> bool:
    if node is None or getattr(node, "level", 0) == 0:
        return False
    title = str(getattr(node, "title", "") or "")
    nid = str(getattr(node, "id", "") or "")
    if not (re.search(r"(?i)\barticle\b", nid) or getattr(node, "level", 0) == 1):
        return False
    if re.search(r"(?i)covenants?", title):
        return True
    head = _norm_ws(str(getattr(node, "body", "") or "")[:800]
                    or str(node.full_body() or "")[:800])
    if re.search(r"(?i)general\s+terms", title):
        try:
            full_head = _norm_ws(str(node.full_body() or "")[:8000])
        except Exception:
            full_head = head
        if re.search(r"(?i)limitation\s+on|restricted\s+payments?"
                     r"|sale[\s.\-/]*leaseback|asset\s+sales?", full_head):
            return True
    return bool(re.search(r"(?i)negative\s+covenants?", head[:300])
                or _DOSS_COV_INTRO_RE.search(head[:300]))


_DOSS_AMEND_ARTICLE_RE = re.compile(r"(?i)amendments?|supplemental\s+indentures?")
_DOSS_AMEND_SECT_RE = re.compile(
    r"(?i)amendments?\b|supplemental\s+indentures?\b"
    r"|with\s+consent\s+of\s+holders?\b|without\s+consent\s+of\s+holders?\b")


def _doss_is_amendment_article(node: Any) -> bool:
    if node is None or getattr(node, "level", 0) == 0:
        return False
    nid = str(getattr(node, "id", "") or "")
    if not (re.search(r"(?i)\barticle\b", nid) or getattr(node, "level", 0) == 1):
        return False
    return bool(_DOSS_AMEND_ARTICLE_RE.search(str(getattr(node, "title", "") or "")))


def _doss_raw_amendment_spans(doc: Any) -> list[dict[str, Any]]:
    """Fallback amendment scan: sections titled as amendments/consents."""
    pages = [(int(getattr(p, "number", i + 1) or (i + 1)), str(getattr(p, "text", "") or ""))
             for i, p in enumerate(getattr(doc, "pages", ()) or ())]
    if not pages:
        return []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for num, txt in pages:
        offsets.append((pos, num))
        pos += len(txt) + 1
    full = "\n".join(t for _n, t in pages)

    def _page_at(off: int) -> int:
        page = pages[0][0]
        for start, num in offsets:
            if start > off:
                break
            page = num
        return page

    spans = _doss_inline_sections(full)
    seen_starts = {s["start"] for s in spans}
    spans.extend(s for s in _doss_bare_sections(full) if s["start"] not in seen_starts)
    out: list[dict[str, Any]] = []
    for span in spans:
        if len(span["text"]) < 300:
            continue
        if not _DOSS_AMEND_SECT_RE.search(span["title"]):
            continue
        span = dict(span)
        span["page_start"] = _page_at(span["start"])
        span["article_id"] = ""
        out.append(span)
    return out


def _doss_bare_sections(text: str) -> list[dict[str, Any]]:
    """Split on bare ``9.05 Title.`` headings (no SECTION prefix, fallback only)."""
    text = re.sub(r"\s", " ", text or "")
    hits: list[tuple[int, str, str]] = []
    for m in _DOSS_BARE_SECT_RE.finditer(text or ""):
        title = _norm_ws(m.group(2))
        if not (2 <= len(title) <= 70) or len(title.split()) > 8:
            continue
        hits.append((m.start(), m.group(1).rstrip("."), title))
    hits.sort()
    out: list[dict[str, Any]] = []
    for i, (start, sid, title) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        span = (text[start:end] or "").strip()
        if len(span) >= 40:
            out.append({"section_id": sid, "title": title, "text": span, "start": start})
    return out


def _doss_raw_covenant_spans(doc: Any) -> list[dict[str, Any]]:
    """Fallback when the tree is root-only: scan page text for ARTICLE spans."""
    pages = [(int(getattr(p, "number", i + 1) or (i + 1)), str(getattr(p, "text", "") or ""))
             for i, p in enumerate(getattr(doc, "pages", ()) or ())]
    if not pages:
        return []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for num, txt in pages:
        offsets.append((pos, num))
        pos += len(txt) + 1
    full = "\n".join(t for _n, t in pages)

    def _page_at(off: int) -> int:
        page = pages[0][0]
        for start, num in offsets:
            if start > off:
                break
            page = num
        return page

    def _collect(heads: list[re.Match[str]]) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for i, m in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(full)
            head_txt = full[m.start():m.start() + 400]
            if re.search(r"(?i)\baffirmative\s+covenants?\b", head_txt[:140]):
                continue
            covenant = bool(re.search(r"(?i)covenants?", head_txt[:220])
                            or _DOSS_COV_INTRO_RE.search(full[m.end():m.end() + 600])
                            or re.search(r"(?i)limitation\s+on|restricted\s+payments?"
                                         r"|sale[\s.\-/]*leaseback|asset\s+sales?",
                                         full[m.end():m.end() + 4000]))
            if not covenant or end - m.end() < 400:
                continue
            seg = full[m.end():end]
            spans = _doss_inline_sections(seg)
            seen_starts = {s["start"] for s in spans}
            spans.extend(s for s in _doss_bare_sections(seg) if s["start"] not in seen_starts)
            spans.sort(key=lambda s: s["start"])
            for span in spans:
                if len(span["text"]) < 300:
                    continue
                span = dict(span)
                span["page_start"] = _page_at(m.end() + span["start"])
                span["article_id"] = f"Article {m.group(1)}"
                found.append(span)
        return found

    out = _collect(list(_DOSS_ARTICLE_HEAD2_RE.finditer(full)))
    if not out:
        out = _collect(list(_DOSS_BARE_ARTICLE_RE.finditer(full)))
    return out


def discover_covenant_shards(docs: Any, *, max_shards: int | None = None) -> list[dict[str, Any]]:
    """Discover covenant section shards (H3 Stage-1 map units) deterministically.

    Walks each document's ``DocumentGraph`` tree: covenant articles (title or
    intro naming covenants) are split on inline ``Section`` headings, child
    section nodes contribute their own spans, huge bundled sections are
    grouped by sequential letter clauses, and root-only trees fall back to a
    raw ARTICLE-span scan. Shards keep only Indebtedness / Liens /
    Investments / Restricted Payments / Financial / bundled Negative
    Covenants categories; deduped by ``(doc_id, section_id)`` in doc order.
    """
    entries, _given = _doss_normalize_docs(docs, None)
    if not entries:
        return []
    try:
        corpus = build_corpus_graph([(d, doc, h) for d, doc, h in entries])
    except Exception:
        return []
    shards: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    chunked_bases: set[tuple[str, str]] = set()
    plain_bases: set[tuple[str, str]] = set()

    def _add(doc_id: str, sid: str, title: str, text: str, *, article_id: str,
             page_start: int | None, page_end: int | None,
             seeds: list[str], category_override: str | None = None) -> None:
        category = category_override or _doss_cov_category(title)
        _tlow = (title or "").lower()
        if category is None or "[reserved]" in _tlow or "intentionally omitted" in _tlow or _tlow.strip() == "reserved":
            return
        text = (text or "").strip()
        if len(text) < 40:
            return
        if category == "amendments" and (len(text) < 300 or _DOSS_AMEND_SKIP_RE.search(title or "")):
            return
        chunks = _doss_clause_chunks(text) if len(text) > 18000 else [("", text)]
        if len(chunks) > 1:
            if (doc_id, sid) in plain_bases or (doc_id, sid) in chunked_bases:
                return
            chunked_bases.add((doc_id, sid))
        elif (doc_id, sid) in chunked_bases:
            return
        for suffix, chunk in chunks:
            if not suffix:
                plain_bases.add((doc_id, sid))
            sec_id = f"{sid}{suffix}"
            key = (doc_id, sec_id)
            if key in seen:
                continue
            seen.add(key)
            slug = re.sub(r"[^A-Za-z0-9]+", "-", str(doc_id)).strip("-")[:24] or "doc"
            if category == "financial":
                _guide = (" Emit exactly one basket with aggregate_cap {\"field\": \"max_ratio\"}; "
                          "bind max_ratio to the headline maximum ratio figure exactly as written "
                          "(for a step-down table, the first ratio in the table), e.g. value \"3.50\" "
                          "with verbatim containing that figure. Add no conditions, no "
                          "temporal_windows, no pro_forma and no other leaves. The exception must "
                          "reference the basket.")
            elif category == "amendments":
                _guide = (" Emit governance_rules for this amendment section (no baskets "
                          "unless it states a numeric basket cap, at most 2). Emit exactly one "
                          "is_default rule whose threshold_pct is the majority percentage stated "
                          "for amendments with holder or lender consent (e.g. 50.1 for 'a majority' "
                          "in principal amount); add one non-default rule per sacred, each-holder, "
                          "each-lender or each-affected-holder item in any enumerated list: "
                          "threshold_pct 100.0, scope_tags from short snake_case keywords of that "
                          "item, section_id this section id, verbatim the exact item text. "
                          "For a 'Without Consent' section (no holder vote required), emit one "
                          "non-default rule {rule_id: G_NOCONSENT, threshold_pct: 0.0, "
                          "scope_tags: ['administrative'], section_id, verbatim} copying exact "
                          "passage text. When governance_rules carry exact verbatims from the "
                          "passage, bindings may stay {} unless a numeric cap is stated. "
                          "Never invent a threshold that is not stated. Always also emit "
                          "base_rule DENY with baskets=[] (unless a numeric cap is stated) and "
                          "exactly one ALLOW exception with no basket_id.")
            elif category == "negative_covenants":
                _guide = (" Emit at most 4 baskets for numeric caps stated in this section or in "
                          "the definitions of the baskets it incorporates. Every basket must carry "
                          "aggregate_cap {\"field\": \"<bound leaf>\"} (never omit the cap, never "
                          "use pro_forma, add no temporal_windows) and must be referenced by "
                          "exactly its exception. Bind cap values as plain numeric amounts "
                          "(e.g. $200,000,000), never phrases. Use one condition "
                          "{condition_id: C1, expr: {const: true}} for all exceptions; never invent "
                          "condition fields. Clauses with no numeric cap anywhere get no basket "
                          "and no exception; never emit an empty program.")
            else:
                _guide = (" Emit at most 4 baskets, only for clauses in this section that state a "
                          "numeric dollar cap or percent-of-defined-term cap. Every basket must carry "
                          "aggregate_cap {\"field\": \"<bound or derived leaf>\"} (never omit the cap, "
                          "never use pro_forma, never use table leaves when no table catalog is shown, "
                          "add no temporal_windows) and must be referenced by exactly its exception. "
                          "Bind fixed dollar caps as plain numeric amounts (e.g. $200,000,000). "
                          "Use one condition {condition_id: C1, expr: {const: true}} for all exceptions; "
                          "never invent condition fields. "
                          "If a clause or ## Referenced Definitions states a formula cap over a defined "
                          "term (e.g. 15% of Consolidated Net Tangible Assets, a percent of Consolidated "
                          "EBITDA, Total Assets less goodwill, or a synergy add-back cap), emit "
                          "derived_fields [{name, expr}] (e.g. {op:'mul', args:[{const:0.15}, {field:'cnta'}]}), "
                          "reference that derived name in the basket cap, and bind each symbolic input "
                          "leaf with {value: null, verbatim: '<exact clause/definition sentence>'}. "
                          "If this section states no numeric cap, ratio, or percent-of-term amount "
                          "at all (prohibition-only), emit base_rule DENY with baskets: [], conditions: [], "
                          "and exactly one ALLOW exception with no basket_id; bind any stated numeric "
                          "timing amount (e.g. 60 days).")
            shards.append({
                "shard_id": f"{slug}-{sec_id.replace('.', '_').replace('(', '').replace(')', '').replace('-', '_')}",
                "doc_id": doc_id, "section_id": sec_id, "base_section_id": sid,
                "title": f"{title} {suffix}".strip(), "category": category,
                "article_id": article_id, "page_start": page_start, "page_end": page_end,
                "seed_node_ids": list(seeds), "text": chunk, "char_len": len(chunk),
                "query": (f"Section {sec_id} {title}: maximum permitted amount, basket "
                          f"caps, sublimit limits and ratio tests under this covenant.{_guide}"),
            })

    for doc_id, _doc, _hint in entries:
        cdoc = corpus.docs.get(doc_id) if corpus is not None else None
        if cdoc is None:
            continue
        graph = cdoc.graph

        def _walk(node: Any, in_cov: bool, article: Any,
                  in_amend: bool = False, amend_art: Any = None) -> None:
            is_art = _doss_is_covenant_article(node)
            is_amend = _doss_is_amendment_article(node)
            now_cov = in_cov or is_art
            now_art = node if is_art else article
            now_amend = in_amend or is_amend
            now_amend_art = node if is_amend else amend_art
            if is_art:
                for span in _doss_inline_sections(node.full_body() or ""):
                    _add(doc_id, span["section_id"], span["title"], span["text"],
                         article_id=str(node.id or ""),
                         page_start=int(node.page_start or 0) or None,
                         page_end=int(node.page_end or 0) or None,
                         seeds=[str(node.id or "")])
            elif is_amend:
                for span in _doss_inline_sections(node.full_body() or ""):
                    _add(doc_id, span["section_id"], span["title"], span["text"],
                         article_id=str(node.id or ""),
                         page_start=int(node.page_start or 0) or None,
                         page_end=int(node.page_end or 0) or None,
                         seeds=[str(node.id or "")], category_override="amendments")
            elif now_cov and getattr(node, "level", 0) > 0:
                m = _DOSS_SECT_TITLE_RE.match(_norm_ws(str(getattr(node, "title", "") or "")))
                body = node.full_body() or ""
                inline = _doss_inline_sections(body)
                if len(inline) >= 2:
                    for span in inline:
                        _add(doc_id, span["section_id"], span["title"], span["text"],
                             article_id=str(now_art.id if now_art else ""),
                             page_start=int(node.page_start or 0) or None,
                             page_end=int(node.page_end or 0) or None,
                             seeds=[str(now_art.id if now_art else ""), str(node.id or "")])
                elif m:
                    _add(doc_id, m.group(1), _norm_ws(m.group(2)) or _norm_ws(str(node.title or "")),
                         body, article_id=str(now_art.id if now_art else ""),
                         page_start=int(node.page_start or 0) or None,
                         page_end=int(node.page_end or 0) or None,
                         seeds=[str(now_art.id if now_art else ""), str(node.id or "")])
            elif now_amend and getattr(node, "level", 0) > 0:
                m = _DOSS_SECT_TITLE_RE.match(_norm_ws(str(getattr(node, "title", "") or "")))
                body = node.full_body() or ""
                inline = _doss_inline_sections(body)
                if len(inline) >= 2:
                    for span in inline:
                        _add(doc_id, span["section_id"], span["title"], span["text"],
                             article_id=str(now_amend_art.id if now_amend_art else ""),
                             page_start=int(node.page_start or 0) or None,
                             page_end=int(node.page_end or 0) or None,
                             seeds=[str(now_amend_art.id if now_amend_art else ""), str(node.id or "")],
                             category_override="amendments")
                elif m:
                    _add(doc_id, m.group(1), _norm_ws(m.group(2)) or _norm_ws(str(node.title or "")),
                         body, article_id=str(now_amend_art.id if now_amend_art else ""),
                         page_start=int(node.page_start or 0) or None,
                         page_end=int(node.page_end or 0) or None,
                         seeds=[str(now_amend_art.id if now_amend_art else ""), str(node.id or "")],
                         category_override="amendments")
            for ch in list(getattr(node, "children", ()) or ()):
                _walk(ch, now_cov, now_art, now_amend, now_amend_art)

        _walk(graph.tree, False, None)
        # Always merge raw-scan spans too (deduped by section): tree shapes
        # vary wildly across filers and either path alone misses sections.
        for span in _doss_raw_covenant_spans(_doc):
            _add(doc_id, span["section_id"], span["title"], span["text"],
                 article_id=str(span.get("article_id") or ""),
                 page_start=span.get("page_start"), page_end=span.get("page_start"),
                 seeds=[])
        for span in _doss_raw_amendment_spans(_doc):
            _add(doc_id, span["section_id"], span["title"], span["text"],
                 article_id=str(span.get("article_id") or ""),
                 page_start=span.get("page_start"), page_end=span.get("page_start"),
                 seeds=[], category_override="amendments")
    if max_shards is not None and max_shards >= 0:
        shards = shards[: int(max_shards)]
    return shards


_DOSS_FORMULA_DEF_RE = re.compile(
    r"(?i)%|percent|ratio\s+of|\bless\b|\bplus\b|\bminus\b|greater\s+of|not\s+to\s+exceed|\bsum\b|multiplied|divided")


def _doss_shard_referenced_defs(docs: Any, doc_id: str, span: str,
                                *, max_chars: int = 2400) -> tuple[str, list[str]]:
    """Extract formulaic Article 1 definitions referenced inside ``span`` ($0)."""
    if not span:
        return "", []
    entries, given = _doss_normalize_docs(docs, None)
    target_doc = next((d for did, d, _h in entries if did == doc_id), None)
    if target_doc is None and entries:
        target_doc = entries[0][1]
    if target_doc is None:
        return "", []
    graph = None
    if given is not None and doc_id in given.docs:
        graph = given.docs[doc_id].graph
    else:
        try:
            from ..layout.graph import build_graph

            graph = build_graph(target_doc)
        except Exception:
            return "", []
    defs = getattr(graph, "definitions", None) or {}
    if not defs:
        return "", []
    pages_by_num = {int(getattr(p, "number", i + 1) or (i + 1)): str(getattr(p, "text", "") or "")
                    for i, p in enumerate(getattr(target_doc, "pages", ()) or ())}
    span_low = span.lower()
    hits: list[tuple[int, str, int, str]] = []
    for d in defs.values():
        term = str(getattr(d, "term", "") or "").strip()
        if len(term) < 4 or term.lower() not in span_low:
            continue
        verb = _norm_ws(str(getattr(d, "verbatim", "") or ""))
        pg = int(getattr(d, "page_number", 0) or 0)
        if len(verb) < 220 and pg in pages_by_num:
            ptxt = _norm_ws(pages_by_num[pg])
            idx = ptxt.find(verb[:40]) if len(verb) >= 20 else ptxt.lower().find(term.lower())
            if idx >= 0:
                verb = ptxt[idx: idx + 650]
        if not verb or not _DOSS_FORMULA_DEF_RE.search(verb):
            continue
        score = (3 if ("%" in verb or "percent" in verb.lower()) else 0) + (
            2 if re.search(r"(?i)ratio\s+of|greater\s+of|\bless\b|\bplus\b", verb) else 0) + min(2, len(term.split()))
        hits.append((score, term, pg, verb[:650]))
    if not hits:
        return "", []
    hits.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
    lines: list[str] = ["## Referenced Definitions"]
    terms: list[str] = []
    used = len(lines[0]) + 1
    for _sc, term, pg, verb in hits[:6]:
        line = f"- [Page {pg}] {verb}"
        if used + len(line) + 1 > max_chars and terms:
            break
        lines.append(line)
        terms.append(term)
        used += len(line) + 1
    return "\n".join(lines), terms


def build_shard_dossier(docs: Any, shard: Mapping[str, Any], *,
                        max_chars: int = SHARD_MAX_CHARS) -> SynthesisDossier:
    """Bounded dossier for one shard: seeded $0 dossier + guaranteed section text.

    The deterministic ``build_dossier`` is seeded at the shard's article /
    section nodes; when the rendered text does not already carry the shard
    span (inline sections are not tree nodes), the span head is spliced in
    front, bounded by ``max_chars``, so per-shard prompts stay tight (3-8k
    tokens) even on 150-page agreements.
    """
    try:
        budget = int(max_chars) if max_chars else SHARD_MAX_CHARS
    except Exception:
        budget = SHARD_MAX_CHARS
    if budget <= 0:
        budget = SHARD_MAX_CHARS
    doc_id = str(shard.get("doc_id") or "")
    seeds = [str(s) for s in (shard.get("seed_node_ids") or ()) if str(s).strip()]
    seed_map = {doc_id: seeds} if doc_id and seeds else None
    dossier = build_dossier(docs, str(shard.get("query") or ""), max_chars=budget,
                            seed_node_ids=seed_map)
    span = str(shard.get("text") or "").strip()
    text = str(dossier.get("text") or "")
    # Shard must-include scope: only overrides targeting this shard's section
    # (or quoted inside the shard span) may gate a shard compile; unrelated
    # cited-section overrides must not fail a single-section unit. Article
    # targets are excluded: "Article 5" normalizes onto every shard in the
    # article (LYB Section 5.11 merger override seeded must-include into
    # 5.09/5.10/5.12/5.15, forcing an unrelated verbatim bind per shard).
    def _tgt_norm(raw: str) -> str:
        # Strip only section/article type words: "Schedule 6.01" must never
        # normalize onto shard "6.01" (Section 6.01).
        return re.sub(r"^(?:section|sec\.?|article|art\.?)\s+", "", _canon_nid(raw or ""))

    _targets = {_tgt_norm(str(shard.get("section_id") or "")),
                _tgt_norm(str(shard.get("base_section_id") or ""))}
    _targets.discard("")
    _span_norm = _norm_ws(span).lower()
    _kept_overrides = []
    for _ov in dossier.get("overrides") or ():
        if not isinstance(_ov, Mapping):
            continue
        _tgt = str(_ov.get("target_section_id") or _ov.get("section_id") or "")
        _verb = _norm_ws(str(_ov.get("verbatim") or _ov.get("source_verbatim") or "")).lower()
        if (_tgt_norm(_tgt) in _targets
                or (len(_verb) >= 40 and _verb[:80] in _span_norm)):
            _kept_overrides.append(dict(_ov))
    if len(_kept_overrides) != len(dossier.get("overrides") or ()):
        dossier["overrides"] = _kept_overrides
        dossier["override_snippets"] = {
            str(o.get("override_id") or ""): str(o.get("verbatim") or "")
            for o in _kept_overrides}
        # Text was rendered from the unfiltered list: rebuild its Overrides
        # block so prompt text and the ctx list agree (a phantom override in
        # text invites an ungroundable clause binding every round).
        _ov_lines = [_doss_override_line(o, 180) for o in _kept_overrides]
        _ov_block = (f"## Overrides ({len(_ov_lines)})\n" + "\n".join(_ov_lines)) if _ov_lines else ""
        text = re.sub(r"## Overrides \(\d+\)\n.*?(?=\n## |\Z)",
                      lambda _m: _ov_block, text, count=1, flags=re.S)
        text = re.sub(r"overrides=\d+", f"overrides={len(_kept_overrides)}", text)
        if not _kept_overrides:
            # Neutralize closure "[Page N Override X]" tags once no overrides
            # apply to this shard so the proposer does not bind phantom clauses.
            text = re.sub(r"(\[Page \d+\s+)Override(\s+)", r"\1Context\2", text)
        dossier["text"] = text
    # Splice the shard span when seeded text does not already carry it
    # token-wise. (A trailing-probe match inside one window masked missing
    # tails: JJILL 9.05 coverage 0.28 with no splice.) Full span goes first
    # when it leaves room for seeded closure; oversized spans keep the
    # half-budget head so definition evidence is not evicted entirely.
    _span_toks = _DOSS_TOKEN_RE.findall(span.lower())
    if _span_toks:
        from collections import Counter as _Counter

        _cov = sum((_Counter(_span_toks)
                    & _Counter(_DOSS_TOKEN_RE.findall(text.lower()))).values()) / len(_span_toks)
    else:
        _cov = 1.0
    def_block, def_terms = ("", []) if str(shard.get("category") or "") == "amendments" \
        else _doss_shard_referenced_defs(docs, doc_id, span)
    if def_terms:
        existing_defs = list(dossier.get("defined_terms") or [])
        for _dt in def_terms:
            if _dt not in existing_defs:
                existing_defs.append(_dt)
        dossier["defined_terms"] = existing_defs
    if span and (_cov < 0.98 or def_block):
        _def_part = (def_block + "\n\n") if def_block else ""
        _reserve = min(3000, budget // 4) + len(_def_part)
        _head_span = span if len(span) <= max(4000, budget - _reserve) else span[: max(4000, (budget - len(_def_part)) // 2)]
        head = (f"## Shard Section {shard.get('section_id') or ''} "
                f"{shard.get('title') or ''} ({doc_id})\n{_head_span}\n\n{_def_part}")
        text = (head + text)[:budget]
        dossier["text"] = text
        stats = dossier.get("stats")
        if isinstance(stats, dict):
            stats["output_chars"] = len(text)
            stats["shard_spliced"] = True
            stats["shard_token_coverage"] = round(float(_cov), 3)
            stats["referenced_def_count"] = len(def_terms)
    return dossier


def shard_cross_edges(docs: Any, shards: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Cross-section reference edges between shards (H3 Stage-2 link inputs).

    Extracts typed refs (``Section 6.01``, ``Section 6.04(g)``) from each
    shard's sentences plus ``DocumentGraph`` outgoing edges whose verbatim
    lies in a shard, keeping only edges whose target base section is itself
    a discovered shard in the same document. Deterministic, deduped.
    """
    shard_list = [dict(s) for s in shards or ()]
    by_doc_base: dict[tuple[str, str], dict[str, Any]] = {}
    for s in shard_list:
        base = str(s.get("base_section_id") or s.get("section_id") or "").split("(")[0]
        by_doc_base.setdefault((str(s.get("doc_id") or ""), base), s)
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _emit(src: Mapping[str, Any], tok: str, verbatim: str, page: Any, kind: str) -> None:
        base = str(tok or "").split("(")[0].rstrip(".")
        doc_id = str(src.get("doc_id") or "")
        if not base or base == str(src.get("base_section_id") or "").split("(")[0]:
            return
        tgt = by_doc_base.get((doc_id, base))
        if tgt is None:
            return
        verb = _norm_ws(verbatim)[:500]
        if len(verb) < 20:
            return
        key = (str(src.get("shard_id") or ""), base, str(tok or ""), verb[:60])
        if key in seen:
            return
        seen.add(key)
        edges.append({
            "source_shard_id": str(src.get("shard_id") or ""),
            "source_section": str(src.get("section_id") or ""),
            "target_shard_id": str(tgt.get("shard_id") or ""),
            "target_section": base, "ref": str(tok or ""), "kind": kind,
            "doc_id": doc_id, "page_number": page, "verbatim": verb,
        })

    for s in shard_list:
        # Whitespace-normalized split keeps "Section 6.01" intact (a naive
        # [.!?] split would shred the section number itself).
        flat = _norm_ws(str(s.get("text") or ""))
        for sent in _DOSS_SENT_SPLIT_RE.split(flat):
            for _kind, tok in _extract_typed_refs(sent):
                _emit(s, tok, sent, s.get("page_start"), "xref")
    try:
        entries, _given = _doss_normalize_docs(docs, None)
        corpus = build_corpus_graph([(d, doc, h) for d, doc, h in entries]) if entries else None
    except Exception:
        corpus = None
    if corpus is not None:
        for s in shard_list:
            cdoc = corpus.docs.get(str(s.get("doc_id") or ""))
            if cdoc is None:
                continue
            text = str(s.get("text") or "")
            for src_canon, elist in (cdoc.graph.outgoing or {}).items():
                for e in elist or ():
                    verb = str(getattr(e, "verbatim", "") or "")
                    if verb and verb[:80] in text:
                        _emit(s, _canon_bare(str(getattr(e, "target_id", "") or "")),
                              verb, getattr(e, "page_number", None),
                              str(getattr(e, "kind", "") or "xref"))
    edges.sort(key=lambda e: (e["source_shard_id"], e["target_section"], e["ref"], e["verbatim"][:40]))
    return edges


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
    seed_node_ids: Any = None,
    clean: Any = None,
    include_struck: bool = False,
    **kw: Any,
) -> SynthesisDossier:
    """Build the deterministic $0 pre-compilation dossier for synthesis.

    ``docs``: single ``Document``, ``{doc_id: Document}`` mapping, sequence of
    ``(doc_id, Document[, role])`` entries (or bare ``Document``s), or a
    ``CorpusGraph``; output is JSON-clean (no ``Document`` objects embedded).
    ``as_of``: point-in-time stamp; later overrides stay listed ``active=False``.
    ``filed_as_of``: per-doc stamps (scalar or sequence aligned to ``docs``).
    Returns a ``SynthesisDossier`` with canonical keys ``text``, ``query``,
    ``as_of``, ``filed_as_of``, ``filed_as_of_by_doc``, ``ordered_doc_ids``,
    ``docs``, ``sections``, ``section_details``, ``overrides``,
    ``override_snippets``, ``table_catalog``, ``closure_entries``, ``hops``,
    ``definitions``, ``defined_terms``, ``windows``, ``struck_dropped``,
    ``struck_dropped_spans``, ``reconciliation``, ``corpus_graph``, ``stats``
    (every key present even when empty).
    """
    if not isinstance(query, str):
        query = str(query or "")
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

    entries, given_corpus = _doss_normalize_docs(docs, doc_ids)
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

    catalog, reconcile_summary = _doss_build_catalog(entries, ordered_ids, docs_by_id, corpus, filed_list, struck)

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
    closure_budget = max(int(budget * 0.15),
                         budget - mandatory_est - window_est - int(budget * 0.15) - 400)

    clean_fn = clean if callable(clean) else _norm_ws
    closure_entries, hops, intra_override_ids, definition_terms, kept_windows, used_closure = _doss_run_closure(
        corpus, ordered_ids, seed_map, windows, closure_budget, clean_fn, query,
        qterms, max_depth, def_depth, docs_by_id, struck)

    section_ids_set, sections_sorted, section_details = _doss_section_details(
        ordered_ids, seed_map, hops, node_by_doc, corpus, struck, closure_entries)

    defined_terms = _doss_defined_terms(definition_terms, ordered_ids, corpus, struck)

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
        "# Synthesis dossier", f"Query: {query}",
        f"As of: {as_of_norm or '-'}; Filed as of: {', '.join(x for x in filed_list if x) or '-'}",
        f"Docs: {', '.join(ordered_ids) or '-'} ({total_pages} pages); Sections: {', '.join(sections_sorted) or '-'}"]
    footer_template = (
        "Stats: pages={pages}; chars_in={chars_in}; chars_out={chars}; "
        "struck_dropped={struck}; restated={restated}; overrides={overrides}").format(
        pages=total_pages, chars_in=input_chars, chars="{chars}", struck=len(struck.records),
        restated=int(reconcile_summary.get("restated_count") or 0), overrides=len(overrides_all))
    text, truncated_prose, catalog_text_rows = _doss_render(
        header_lines=header_lines, overrides=overrides_all, catalog=catalog,
        closure_entries=closure_entries, windows=kept_windows,
        footer_template=footer_template, budget=budget, qstems=qstems, qnums=qnums)

    docs_inventory: list[dict[str, Any]] = []
    for did in ordered_ids:
        cdoc = corpus.docs.get(did)
        doc = docs_by_id.get(did)
        docs_inventory.append({
            "doc_id": did, "role": cdoc.role if cdoc is not None else None,
            "page_count": len(getattr(doc, "pages", ()) or ()) if doc is not None else 0,
            "date_iso": cdoc.date_iso if cdoc is not None else None,
            "revision_number": cdoc.revision_number if cdoc is not None else None})

    try:
        corpus_summary = corpus.to_dict()
    except Exception:
        corpus_summary = {"ordered_doc_ids": list(ordered_ids)}

    dossier = SynthesisDossier()
    dossier.update({
        "text": text, "query": query, "as_of": as_of_norm or None,
        "filed_as_of": filed_list, "filed_as_of_by_doc": dict(filed_by_doc),
        "ordered_doc_ids": list(ordered_ids), "doc_ids": list(ordered_ids),
        "docs": docs_inventory, "sections": sections_sorted,
        "section_details": section_details, "overrides": overrides_all,
        "override_snippets": override_snippets, "table_catalog": catalog,
        "closure_entries": closure_entries, "hops": hops,
        "definitions": list(definition_terms), "defined_terms": defined_terms,
        "windows": kept_windows, "struck_dropped": len(struck.records),
        "struck_dropped_spans": list(struck.records), "reconciliation": reconcile_summary,
        "corpus_graph": corpus_summary,
        "stats": {"input_pages": total_pages, "input_chars": input_chars,
                  "output_chars": len(text), "max_chars": budget,
                  "truncated_prose": bool(truncated_prose),
                  "catalog_text_rows_rendered": catalog_text_rows,
                  "catalog_rows_total": len(catalog), "doc_count": len(ordered_ids)}})
    return dossier


build_synthesis_dossier = build_dossier
build_precompilation_dossier = build_dossier
precompile_dossier = build_dossier
make_dossier = build_dossier
