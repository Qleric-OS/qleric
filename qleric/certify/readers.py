"""Plug-in ``PredicateReader`` protocol + deterministic readers (Leg 34.1),
plus corpus-unit enumeration and the unit scorer used by the Leg 34.2
partitioner (``eliminate.py``).

Slice 34.1 readers score whole corpora: ``read(docs, spec)`` returns grounded
:class:`ReaderCandidate` spans from independent, stateless readers —
deterministic pack extraction, defined-term alias-graph expansion,
synonym-group paraphrase scanning, structural table/visual/struck
scanning, and an optional LLM-backed reader whose every span is
grounding-gated against the slice it was shown.
``docs`` accepts ``Document`` (doc_id ``""``), ``(doc_id, Document[, role])``
tuples, or ``{doc_id: Document}`` dicts.

Slice 34.2 support: :func:`iter_units` enumerates classifiable corpus units
(page/section/table/visual_region) mirroring ingest/graph truth, and
:class:`DeterministicPredicateReader` scores one unit against a spec for the
partitioner. (Distinct interfaces by design: corpus readers emit candidate
spans; the unit scorer grades salience per unit.)
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..ingest.types import Document
from .predicate import PredicateSpec, compile_predicate

__all__ = [
    "READERS_VERSION",
    "PAGE", "SECTION", "TABLE", "VISUAL_REGION", "UNIT_KINDS",
    "MATCH_FLOOR", "OPERATIVE_FLOOR",
    "CorpusUnit", "PredicateMatch", "PredicateReader", "ReaderCandidate",
    "DeterministicExtractorReader", "AliasGraphReader",
    "DeterministicParaphraseReader",
    "StructuralTableVisualReader", "SemanticLLMReader",
    "DeterministicPredicateReader", "normalize_corpus", "iter_units",
]

READERS_VERSION = "1.0"

PAGE = "page"
SECTION = "section"
TABLE = "table"
VISUAL_REGION = "visual_region"
UNIT_KINDS = (PAGE, SECTION, TABLE, VISUAL_REGION)

#: Salience at/above which a unit is a lexical/structural predicate candidate.
MATCH_FLOOR = 0.20
#: Salience at/above which a candidate is operative-grade (pre-composition).
OPERATIVE_FLOOR = 0.50

_STOP = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "has", "have", "was", "were", "been", "from", "they", "who",
    "which", "their", "there", "with", "that", "this", "these", "those",
    "into", "upon", "under", "over", "such", "than", "then", "also",
    "other", "each", "between", "through", "during", "before", "after",
    "above", "below", "herein", "thereof", "hereby", "shall", "will",
    "must", "may", "should", "could", "would", "might", "done", "does",
    "did", "its", "his", "her", "him", "she", "our", "one", "two",
    "per", "via", "section", "page", "pages", "pursuant",
    "including", "without", "within", "date", "cutoff", "operative",
})
_STEM_SUFFIXES = ("ments", "ment", "ings", "ing", "ions", "ion", "tion", "sion", "ed", "es", "s")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")
_DEF_RE = re.compile(
    r'["“]([^"”]{1,80})["”]\s+(?:means|shall\s+mean|has\s+the\s+meaning|'
    r'refers\s+to|is\s+defined\s+as)\b\s*(.+)$', re.I | re.S)


def _stem(tok: str) -> str:
    for suf in _STEM_SUFFIXES:
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def _content_stems(text: str) -> set[str]:
    return {_stem(t) for t in _TOKEN_RE.findall((text or "").lower())
            if len(t) >= 3 and t not in _STOP and not t.isdigit()}


def _stem_hit(need: str, have: set[str]) -> bool:
    """Stem equality, or a >=5-char prefix relation (restriction ~ restrict)."""
    if need in have:
        return True
    for h in have:
        if min(len(need), len(h)) >= 5 and (h.startswith(need) or need.startswith(h)):
            return True
    return False


_RHS_HEAD_STRIP = frozenset({
    "a", "an", "the", "any", "such", "this", "that", "each", "every",
    "other", "all", "and"})


def _rhs_head_words(rhs: str, limit: int = 8) -> list[str]:
    """Leading content words of a definition RHS, articles/quantifiers dropped.

    Only the head of the RHS can establish a direct equivalence or
    specialization edge: ``"Trigger Event" means a Change of Control``
    heads with the aliased term, while ``"Agreement" means this agreement
    with the Company`` heads with itself — the Company is an incidental
    later mention and must not become an alias of ``Agreement``.
    """
    words: list[str] = []
    for tok in _norm_ws(rhs).lower().split():
        w = tok.strip(".,;:()[]{}<>\"“”‘’")
        if not w:
            continue
        if not words and w in _RHS_HEAD_STRIP:
            continue
        words.append(w)
        if len(words) >= limit:
            break
    return words


def _norm_ws(s: Any) -> str:
    return " ".join(str(s or "").split())


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s and s.strip()]


def _coerce_spec(spec: Any) -> PredicateSpec:
    return spec if isinstance(spec, PredicateSpec) else compile_predicate(spec)


def _reader_docs(docs: Any) -> list[tuple[str, Document]]:
    """34.1 corpus shapes: bare Document -> doc_id "", tuples/dicts carry ids."""
    if docs is None:
        return []
    if isinstance(docs, Document):
        return [("", docs)]
    if isinstance(docs, dict):
        return [(str(k), v) for k, v in docs.items() if isinstance(v, Document)]
    out: list[tuple[str, Document]] = []
    if isinstance(docs, (list, tuple)):
        for entry in docs:
            if isinstance(entry, Document):
                out.append(("", entry))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2 \
                    and isinstance(entry[1], Document):
                out.append((str(entry[0]), entry[1]))
            elif isinstance(entry, dict) and isinstance(
                    entry.get("doc", entry.get("document")), Document):
                out.append((str(entry.get("doc_id", entry.get("id", ""))),
                            entry.get("doc", entry.get("document"))))
    return out


# ---------------------------------------------------------------------------
# 34.1 candidate type + protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReaderCandidate:
    """One grounded candidate span emitted by a ``PredicateReader``."""

    span: str
    doc_id: str
    page_number: int
    reader_id: str
    raw_score: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        try:
            score = float(self.raw_score)
        except (TypeError, ValueError):
            score = 0.0
        object.__setattr__(self, "raw_score", min(1.0, max(0.0, score)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "span": self.span,
            "doc_id": self.doc_id,
            "page_number": self.page_number,
            "reader_id": self.reader_id,
            "raw_score": self.raw_score,
            "reason": self.reason,
        }


@runtime_checkable
class PredicateReader(Protocol):
    """Plug-in corpus reader: docs + spec -> grounded candidate spans.

    Stateless and deterministic: ``read`` called twice on the same inputs
    returns equal lists. ``slices`` (used by the LLM reader) optionally
    restricts what a reader may inspect.
    """

    reader_id: str

    def read(self, docs: Any, spec: PredicateSpec,
             slices: Any = None) -> list[ReaderCandidate]:
        ...


class DeterministicExtractorReader:
    """Field-anchor extraction: spec targets naming caller-supplied fields
    emit grounded sentences anchored by the field's own ``anchors``
    (reason ``pack:<field>``). Field definitions are injected by the caller
    via ``fields=[...]``; this mechanism module never imports field packs,
    and with no fields injected it emits nothing."""

    reader_id = "deterministic-extractor"

    def __init__(self, fields: list[dict[str, Any]] | None = None) -> None:
        self._fields = [f for f in (fields or [])
                        if isinstance(f, dict) and f.get("name")]

    def read(self, docs: Any, spec: Any, slices: Any = None) -> list[ReaderCandidate]:
        spec = _coerce_spec(spec)
        want: dict[str, dict[str, Any]] = {}
        for pf in self._fields:
            want[_norm_ws(str(pf["name"]).replace("_", " ")).lower()] = pf
        fields = [want[_norm_ws(e).lower()] for e in spec.target_entities
                  if _norm_ws(e).lower() in want]
        out: list[ReaderCandidate] = []
        seen: set[tuple[str, int, str, str]] = set()
        for doc_id, doc in _reader_docs(docs):
            for pf in fields:
                anchors = [str(a).lower() for a in (pf.get("anchors") or []) if a]
                if not anchors:
                    anchors = [_norm_ws(str(pf["name"]).replace("_", " ")).lower()]
                for page in doc.pages or []:
                    for sent in _sentences(page.text or ""):
                        low = _norm_ws(sent).lower()
                        if not any(a in low for a in anchors):
                            continue
                        key = (doc_id, int(page.number), sent, str(pf["name"]))
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append(ReaderCandidate(
                            span=sent, doc_id=doc_id, page_number=int(page.number),
                            reader_id=self.reader_id, raw_score=1.0,
                            reason=f"pack:{pf['name']}"))
        return out


class AliasGraphReader:
    """Defined-term expansion over direct equivalence/specialization edges
    (depth-capped at 5).

    Nodes are defined-term norms collected from every document; an edge
    links a term to another term (defined or a spec target entity) only
    when that other term heads the definition RHS — ``"Alias" means a
    Target`` and ``"Target" means an Alias ...`` link, as does a
    specialization head (``"Affiliate" means any Person ...``). Incidental
    RHS mentions create no edge: ``"Agreement" means this agreement with
    the Company`` and ``"Person" means ... limited liability company``
    must not make Agreement/Person aliases of Company, or generic terms
    (Party, Services, Notice) flood every unrelated document within a
    few undirected hops. BFS starts at the spec target entities (depth 0,
    including entities that are only ever a definition RHS head, i.e.
    reverse aliases) with a visited-set cycle guard. Emits reached
    definition sentences plus citing sentences that use a reached alias
    (depth >= 1) outside its definition (``alias cite: <term>``); hop-0
    identity mentions are the lexical reader's job, not alias cites.
    """

    reader_id = "alias-graph"
    max_hops = 5

    def read(self, docs: Any, spec: Any, slices: Any = None) -> list[ReaderCandidate]:
        spec = _coerce_spec(spec)
        corpus = _reader_docs(docs)
        # norm -> [(doc_id, display, rhs, sentence, page)] in corpus order
        defs: dict[str, list[tuple[str, str, str, str, int]]] = {}
        order: list[str] = []
        pages_by_doc: list[tuple[str, list[tuple[int, list[str]]]]] = []
        for doc_id, doc in corpus:
            pages: list[tuple[int, list[str]]] = []
            for page in doc.pages or []:
                sents = _sentences(page.text or "")
                pages.append((int(page.number), sents))
                for sent in sents:
                    m = _DEF_RE.search(sent)
                    if not m:
                        continue
                    term = _norm_ws(m.group(1))
                    if not term:
                        continue
                    norm = term.lower()
                    # Junk quoted phrases ("$", "[***]", "including", ...)
                    # are definition-parse artifacts, not defined terms.
                    if norm in _STOP or not _TOKEN_RE.search(norm):
                        continue
                    if norm not in defs:
                        defs[norm] = []
                        order.append(norm)
                    defs[norm].append((doc_id, term, m.group(2).strip(), sent, int(page.number)))
            pages_by_doc.append((doc_id, pages))
        if not defs:
            return []

        _patterns: dict[str, re.Pattern] = {}

        def _pattern(norm: str) -> re.Pattern:
            pat = _patterns.get(norm)
            if pat is None:
                pat = re.compile(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])")
                _patterns[norm] = pat
            return pat

        def _term_in_norm(norm: str, norm_text: str) -> bool:
            # Substring pre-check (C speed) before the boundary regex; a regex
            # match implies the substring, so semantics are unchanged.
            return norm in norm_text and _pattern(norm).search(norm_text) is not None

        display: dict[str, str] = {n: defs[n][0][1] for n in order}
        entity_norms: list[str] = []
        for e in spec.target_entities:
            en = _norm_ws(str(e)).lower()
            if not en or en in entity_norms:
                continue
            entity_norms.append(en)
            display.setdefault(en, _norm_ws(str(e)))
        term_set = set(order) | set(entity_norms)

        # Direct head-equivalence/specialization edges only, per definition
        # (never an aggregate RHS across documents): the longest RHS-head
        # prefix that is a known term links both ways; a self-head links
        # nothing.
        neighbors: dict[str, set[str]] = {}
        for norm in order:
            for _doc_id, _term, rhs, _sent, _page in defs[norm]:
                head = _rhs_head_words(rhs)
                match: str | None = None
                for k in range(min(len(head), 8), 0, -1):
                    cand = " ".join(head[:k])
                    if cand in term_set:
                        match = cand
                        break
                if match is None or match == norm:
                    continue
                neighbors.setdefault(norm, set()).add(match)
                neighbors.setdefault(match, set()).add(norm)
        rank = {n: i for i, n in enumerate(dict.fromkeys([*order, *entity_norms]))}

        depth_of: dict[str, int] = {}
        queue: deque[str] = deque()
        for en in entity_norms:
            if en not in depth_of:
                depth_of[en] = 0
                queue.append(en)
        bfs: list[tuple[str, int]] = []
        while queue:
            node = queue.popleft()
            depth = depth_of[node]
            bfs.append((node, depth))
            if depth >= self.max_hops:
                continue
            for nb in sorted(neighbors.get(node, ()), key=lambda n: rank.get(n, 1 << 30)):
                if nb not in depth_of:
                    depth_of[nb] = depth + 1
                    queue.append(nb)

        out: list[ReaderCandidate] = []
        for norm, depth in bfs:
            for doc_id, term, _rhs, sent, page in defs.get(norm, ()):
                out.append(ReaderCandidate(
                    span=sent, doc_id=doc_id, page_number=page,
                    reader_id=self.reader_id,
                    raw_score=max(0.1, 1.0 - 0.15 * depth),
                    reason=f"defined-term hop{depth}: {term}"))
        # Cites fire only for actual defined terms at depth >= 1: a seed
        # entity (depth 0) is an identity mention the lexical reader
        # already sees, and stamping it as an alias cite on every mention
        # floods the corpus.
        reached_norms = [n for n, depth in bfs if n in defs and depth >= 1]
        cited: set[tuple[str, int, str]] = set()
        for doc_id, pages in pages_by_doc:
            for page_no, sents in pages:
                for sent in sents:
                    if _DEF_RE.search(sent):
                        continue  # definition sentences are nodes, not citations
                    sent_norm = _norm_ws(sent).lower()
                    hit = next((n for n in reached_norms if _term_in_norm(n, sent_norm)), None)
                    if hit is None or (doc_id, page_no, sent) in cited:
                        continue
                    cited.add((doc_id, page_no, sent))
                    out.append(ReaderCandidate(
                        span=sent, doc_id=doc_id, page_number=page_no,
                        reader_id=self.reader_id, raw_score=0.9,
                        reason=f"alias cite: {display[hit]}"))
        return out


class StructuralTableVisualReader:
    """Structural candidates: matching table rows (``table@…``), scored
    vector/visual regions (``visual:<kind>``, score ≥ 0.5), and struck spans
    (``struck@…``, coverage ≥ 0.5) from ingest metadata."""

    reader_id = "structural-table-visual"
    visual_score_floor = 0.5
    struck_coverage_floor = 0.5

    def read(self, docs: Any, spec: Any, slices: Any = None) -> list[ReaderCandidate]:
        spec = _coerce_spec(spec)
        deontic_stems = _content_stems(" ".join(spec.deontic_scope))
        out: list[ReaderCandidate] = []
        for doc_id, doc in _reader_docs(docs):
            for ti, t in enumerate(getattr(doc, "tables", None) or []):
                for ri, row in enumerate(t.rows or []):
                    row_text = " | ".join(str(c) for c in row)
                    low = row_text.lower()
                    ent_hit = any(_norm_ws(e).lower() in low for e in spec.target_entities if e)
                    deo_hit = any(_stem_hit(s, _content_stems(row_text)) for s in deontic_stems)
                    if not (ent_hit or deo_hit):
                        continue
                    out.append(ReaderCandidate(
                        span=row_text, doc_id=doc_id, page_number=int(t.page_number),
                        reader_id=self.reader_id, raw_score=1.0,
                        reason=f"table@{int(t.page_number)}:{ti}:{ri}"))
            meta = doc.meta if isinstance(getattr(doc, "meta", None), dict) else {}
            for key in ("vector_regions", "visual_regions"):
                regions = meta.get(key) or []
                if not isinstance(regions, (list, tuple)):
                    continue
                for r in regions:
                    if not isinstance(r, dict):
                        continue
                    try:
                        score = float(r.get("score", 1.0))
                    except (TypeError, ValueError):
                        score = 0.0
                    if score < self.visual_score_floor:
                        continue
                    kind = str(r.get("kind") or "visual")
                    try:
                        page = int(r.get("page_number", 0) or 0)
                    except (TypeError, ValueError):
                        page = 0
                    span = f"{kind} {r.get('bbox', '')}".strip()
                    out.append(ReaderCandidate(
                        span=span, doc_id=doc_id, page_number=page,
                        reader_id=self.reader_id, raw_score=score,
                        reason=f"visual:{kind}"))
            for r in meta.get("struck_spans") or []:
                if not isinstance(r, dict):
                    continue
                try:
                    cov = float(r.get("coverage", 1.0))
                except (TypeError, ValueError):
                    cov = 0.0
                if cov < self.struck_coverage_floor:
                    continue
                try:
                    page = int(r.get("page_number", 0) or 0)
                except (TypeError, ValueError):
                    page = 0
                out.append(ReaderCandidate(
                    span=str(r.get("text", "")), doc_id=doc_id, page_number=page,
                    reader_id=self.reader_id, raw_score=cov,
                    reason=f"struck@{page}"))
        return out


class DeterministicParaphraseReader:
    """Synonym-group paraphrase reader (caller-injected lexicon).

    Domain-free mechanism, like :class:`DeterministicExtractorReader`:
    the caller supplies ``synonym_groups`` -- one group per spec concept,
    each a list of alternative phrases expressing that concept -- and a
    sentence is emitted when it expresses at least ``min_groups`` groups
    through those phrases, even if it shares no lexical token with the
    spec. With no groups injected it emits nothing, so a lexical-only
    stack honestly cannot recover paraphrase needles. Emitted spans are
    verbatim corpus sentences (grounded by construction).
    """

    reader_id = "deterministic-paraphrase"

    def __init__(self, synonym_groups: Any = None, *, min_groups: int = 2) -> None:
        groups: list[tuple[str, ...]] = []
        for group in synonym_groups or []:
            if isinstance(group, str):
                phrases = (_norm_ws(group).lower(),)
            else:
                phrases = tuple(
                    _norm_ws(str(p)).lower() for p in (group or [])
                    if _norm_ws(str(p)))
            phrases = tuple(p for p in phrases if p)
            if phrases:
                groups.append(phrases)
        self._groups = tuple(groups)
        try:
            self._min_groups = max(1, int(min_groups))
        except (TypeError, ValueError):
            self._min_groups = 2

    def read(self, docs: Any, spec: Any, slices: Any = None) -> list[ReaderCandidate]:
        if not self._groups:
            return []
        spec = _coerce_spec(spec)
        out: list[ReaderCandidate] = []
        seen: set[tuple[str, int, str]] = set()
        for doc_id, doc in _reader_docs(docs):
            for page in doc.pages or []:
                for sent in _sentences(page.text or ""):
                    low = _norm_ws(sent).lower()
                    hits = [
                        gi for gi, phrases in enumerate(self._groups)
                        if any(re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", low)
                               for p in phrases)
                    ]
                    if len(hits) < self._min_groups:
                        continue
                    score = len(hits) / len(self._groups)
                    if score < MATCH_FLOOR:
                        continue
                    key = (doc_id, int(page.number), sent)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(ReaderCandidate(
                        span=sent, doc_id=doc_id, page_number=int(page.number),
                        reader_id=self.reader_id, raw_score=score,
                        reason=f"paraphrase groups:{','.join(str(h) for h in hits)}"))
        return out


class SemanticLLMReader:
    """LLM-backed reader behind a grounding gate.

    ``fn(text) -> [{"span": ..., "score": ..., "reason": ...}]`` is shown only
    the given ``slices`` — or, by default, only sentences containing a spec
    target entity (seed hits). Every returned span must appear verbatim
    (whitespace-normalized) in the slice shown, else it is dropped. With no
    ``fn`` the reader emits nothing.

    Seed hits alone can never surface a zero-overlap paraphrase (such a
    sentence contains no spec entity by construction), so pass
    ``scan_all_slices=True`` to show ``fn`` every corpus sentence on a
    direct ``read`` call. ``partition_corpus`` likewise supplies
    all-sentence slices when this reader is passed via ``readers=`` --
    the caller opting into a semantic reader accepts that cost.
    """

    reader_id = "semantic-llm"

    def __init__(self, fn: Any = None, *, scan_all_slices: bool = False) -> None:
        self._fn = fn
        self._scan_all_slices = bool(scan_all_slices)

    def read(self, docs: Any, spec: Any, slices: Any = None) -> list[ReaderCandidate]:
        if self._fn is None:
            return []
        spec = _coerce_spec(spec)
        if slices is None:
            slices = (self._all_slices(docs) if self._scan_all_slices
                      else self._seed_slices(docs, spec))
        out: list[ReaderCandidate] = []
        seen: set[tuple[str, int, str, str]] = set()
        for entry in slices or []:
            try:
                doc_id, page_no, text = str(entry[0]), int(entry[1]), str(entry[2])
            except (TypeError, ValueError, IndexError):
                continue
            try:
                results = self._fn(text) or []
            except Exception:
                continue
            text_norm = _norm_ws(text)
            for item in results:
                if not isinstance(item, dict):
                    continue
                span = _norm_ws(item.get("span", ""))
                if not span or span not in text_norm:
                    continue  # grounding gate: span must be in the shown slice
                reason = str(item.get("reason", "") or "")
                key = (doc_id, page_no, span, reason)
                if key in seen:
                    continue
                seen.add(key)
                score = item.get("score", item.get("raw_score", 1.0))
                out.append(ReaderCandidate(
                    span=span, doc_id=doc_id, page_number=page_no,
                    reader_id=self.reader_id, raw_score=score, reason=reason))
        return out

    def _seed_slices(self, docs: Any, spec: PredicateSpec) -> list[tuple[str, int, str]]:
        if not spec.target_entities:
            return []
        needles = [_norm_ws(e).lower() for e in spec.target_entities if e]
        out: list[tuple[str, int, str]] = []
        for doc_id, doc in _reader_docs(docs):
            for page in doc.pages or []:
                for sent in _sentences(page.text or ""):
                    if any(n in _norm_ws(sent).lower() for n in needles):
                        out.append((doc_id, int(page.number), sent))
        return out

    def _all_slices(self, docs: Any) -> list[tuple[str, int, str]]:
        out: list[tuple[str, int, str]] = []
        for doc_id, doc in _reader_docs(docs):
            for page in doc.pages or []:
                for sent in _sentences(page.text or ""):
                    out.append((doc_id, int(page.number), sent))
        return out


# ---------------------------------------------------------------------------
# 34.2 support: corpus units + per-unit scorer for the partitioner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorpusUnit:
    """One classifiable corpus unit: a page, section, table, or visual region."""

    doc_id: str
    kind: str
    unit_id: str
    page_number: int
    text: str
    page_end: int | None = None
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "kind": self.kind,
            "unit_id": self.unit_id,
            "page_number": self.page_number,
            "page_end": self.page_end if self.page_end is not None else self.page_number,
            "title": self.title,
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class PredicateMatch:
    """Deterministic per-unit verdict: salience + matched dimensions."""

    salience: float
    entity_hits: tuple[str, ...] = ()
    deontic_hits: tuple[str, ...] = ()
    content_hits: tuple[str, ...] = ()
    content_total: int = 0

    @property
    def matched(self) -> bool:
        return self.salience >= MATCH_FLOOR

    @property
    def operative_grade(self) -> bool:
        return self.salience >= OPERATIVE_FLOOR

    def to_dict(self) -> dict[str, Any]:
        return {
            "salience": self.salience,
            "entity_hits": list(self.entity_hits),
            "deontic_hits": list(self.deontic_hits),
            "content_hits": list(self.content_hits),
            "content_total": self.content_total,
            "matched": self.matched,
            "operative_grade": self.operative_grade,
        }


class DeterministicPredicateReader:
    """Per-unit lexical/structural scorer for the Leg 34.2 partitioner.

    Salience is the weighted mean of the available dimensions —
    target-entity presence (0.45), deontic-scope token presence (0.25),
    statement content-token presence (0.30) — renormalized over the
    dimensions the spec actually constrains. Stem-prefix matching makes
    ``restriction`` hit ``restrict``; regex-only, no I/O. (Not to be confused
    with the 34.1 corpus-level :class:`PredicateReader` protocol.)
    """

    def read(self, unit: CorpusUnit, spec: PredicateSpec) -> PredicateMatch:
        text = " ".join((unit.text or "").split())
        low = text.lower()
        have = _content_stems(text)

        entity_hits = tuple(
            e for e in spec.target_entities
            if e and re.search(rf"(?<![a-z0-9]){re.escape(' '.join(e.split()).lower())}(?![a-z0-9])", low)
        )
        deontic_stems = _content_stems(" ".join(spec.deontic_scope))
        deontic_hits = tuple(sorted(s for s in deontic_stems if _stem_hit(s, have)))
        entity_stems: set[str] = set()
        for e in spec.target_entities:
            entity_stems |= _content_stems(e)
        content_stems = _content_stems(spec.statement) - entity_stems - deontic_stems
        content_hits = tuple(sorted(s for s in content_stems if _stem_hit(s, have)))

        weighed: list[tuple[float, float]] = [(0.30, len(content_hits) / len(content_stems)
                                              if content_stems else 0.0)]
        if spec.target_entities:
            weighed.append((0.45, len(entity_hits) / len(spec.target_entities)))
        if deontic_stems:
            weighed.append((0.25, len(deontic_hits) / len(deontic_stems)))
        wsum = sum(w for w, _ in weighed)
        salience = round(sum(w * f for w, f in weighed) / wsum, 6) if wsum else 0.0
        return PredicateMatch(
            salience=salience,
            entity_hits=entity_hits,
            deontic_hits=deontic_hits,
            content_hits=content_hits,
            content_total=len(content_stems),
        )


def normalize_corpus(docs: Any) -> list[dict[str, Any]]:
    """Accept Document | CorpusGraph | {id: Document} | sequence of Document/tuple/dict.

    Mirrors ``firewall._normalize_corpus`` acceptance (kept local so the
    certify package never imports the firewall, avoiding an import cycle).
    Used by the 34.2 partitioner; 34.1 readers use :func:`_reader_docs`.
    """
    if isinstance(docs, Document):
        return [{"doc_id": "doc_0", "doc": docs, "role": "base"}]
    if hasattr(docs, "ordered_doc_ids") and hasattr(docs, "docs"):
        out: list[dict[str, Any]] = []
        for did in docs.ordered_doc_ids:
            cdoc = docs.docs[did]
            out.append({"doc_id": str(did), "doc": cdoc.doc, "role": cdoc.role or "base"})
        if not out:
            raise ValueError("empty corpus graph")
        return out
    if isinstance(docs, dict):
        items = list(docs.items())
        if not items:
            raise ValueError("empty docs dict")
        norm: list[dict[str, Any]] = []
        for i, (did, doc) in enumerate(items):
            if not isinstance(doc, Document):
                raise ValueError(f"docs[{did!r}] is not a Document")
            norm.append({"doc_id": str(did), "doc": doc, "role": "base" if i == 0 else "amend"})
        return norm
    if isinstance(docs, (list, tuple)):
        if not docs:
            raise ValueError("empty docs list")
        norm = []
        for i, entry in enumerate(docs):
            if isinstance(entry, Document):
                norm.append({"doc_id": f"doc_{i}", "doc": entry, "role": "base" if i == 0 else "amend"})
            elif isinstance(entry, (list, tuple)) and 2 <= len(entry) <= 3:
                did, doc = entry[0], entry[1]
                role = entry[2] if len(entry) == 3 and entry[2] else ("base" if i == 0 else "amend")
                if not isinstance(doc, Document):
                    raise ValueError(f"corpus entry {i} is not a (doc_id, Document[, role]) tuple")
                norm.append({"doc_id": str(did), "doc": doc, "role": str(role)})
            elif isinstance(entry, dict) and isinstance(entry.get("doc", entry.get("document")), Document):
                doc = entry.get("doc", entry.get("document"))
                did = entry.get("doc_id", entry.get("id", f"doc_{i}"))
                role = entry.get("role") or ("base" if i == 0 else "amend")
                norm.append({"doc_id": str(did), "doc": doc, "role": str(role)})
            else:
                raise ValueError(f"corpus entry {i} is not a Document, tuple, or {{doc_id, doc, role}} dict")
        seen: set[str] = set()
        for e in norm:
            if e["doc_id"] in seen:
                raise ValueError(f"duplicate doc_id in corpus: {e['doc_id']!r}")
            seen.add(e["doc_id"])
        return norm
    raise ValueError(f"docs must be a Document, CorpusGraph, dict, or sequence; got {type(docs).__name__}")


def _visual_units(doc: Document, doc_id: str) -> list[CorpusUnit]:
    meta = doc.meta if isinstance(getattr(doc, "meta", None), dict) else {}
    out: list[CorpusUnit] = []
    covered_pages: set[int] = set()
    regions = meta.get("visual_regions") or meta.get("unhandled_visual_regions") or []
    if isinstance(regions, (list, tuple)):
        for i, r in enumerate(regions):
            if not isinstance(r, dict):
                continue
            try:
                page = int(r.get("page_number", 0) or 0)
            except (TypeError, ValueError):
                page = 0
            rid = str(r.get("region_id") or r.get("id") or f"visual:{page}:{i}")
            text = str(r.get("text") or r.get("caption") or "")
            out.append(CorpusUnit(
                doc_id=doc_id, kind=VISUAL_REGION, unit_id=rid, page_number=page,
                page_end=page, text=text,
                meta={"inspected": bool(r.get("inspected")), "region_id": rid},
            ))
            covered_pages.add(page)
    visual_pages: list[int] = []
    for key in ("uninspected_visual_pages", "unverified_visual_pages"):
        pages = meta.get(key) or []
        if isinstance(pages, (list, tuple)):
            for p in pages:
                try:
                    visual_pages.append(int(p))
                except (TypeError, ValueError):
                    continue
    for page in sorted(set(visual_pages)):
        if page in covered_pages:
            continue
        out.append(CorpusUnit(
            doc_id=doc_id, kind=VISUAL_REGION, unit_id=f"visual:{page}", page_number=page,
            page_end=page, text="",
            meta={"inspected": False, "region_id": f"visual:{page}"},
        ))
    return out


def iter_units(doc: Document, doc_id: str, graph: Any = None) -> list[CorpusUnit]:
    """Enumerate every classifiable unit of one document, in corpus order."""
    from ..layout.graph import build_graph as _build_graph
    from ..layout.tree import iter_nodes

    units: list[CorpusUnit] = []
    for p in doc.pages or []:
        units.append(CorpusUnit(
            doc_id=doc_id, kind=PAGE, unit_id=f"page:{p.number}",
            page_number=int(p.number), page_end=int(p.number), text=p.text or "",
        ))
    if graph is None:
        try:
            graph = _build_graph(doc)
        except Exception:
            graph = None
    if graph is not None:
        for node in iter_nodes(graph.tree):
            if node.level == 0:
                continue  # synthesized root; its pre-heading text lives in page units
            body = (node.title or "").strip()
            own = (node.body or "").strip()
            text = f"{body}\n{own}".strip() if own else body
            units.append(CorpusUnit(
                doc_id=doc_id, kind=SECTION, unit_id=node.id,
                page_number=int(node.page_start), page_end=int(node.page_end),
                text=text, title=node.title or "",
            ))
    for i, t in enumerate(doc.tables or []):
        lines = []
        if t.headers:
            lines.append(" | ".join(str(h) for h in t.headers))
        for row in t.rows or []:
            lines.append(" | ".join(str(c) for c in row))
        units.append(CorpusUnit(
            doc_id=doc_id, kind=TABLE, unit_id=f"table:{t.page_number}:{i}",
            page_number=int(t.page_number), page_end=int(t.page_number),
            text="\n".join(lines), title=" | ".join(str(h) for h in t.headers),
        ))
    units.extend(_visual_units(doc, doc_id))
    return units
