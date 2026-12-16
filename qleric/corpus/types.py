"""Cross-document dependency graph, external-gap resolution, and corpus closure.

Pure stdlib + internal qleric mechanism modules only. Zero LLM calls, zero ML deps,
zero domain vocabularies. Every resolved edge, override link, and pulled cross-doc
entry carries an exact verbatim span verified against source document pages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
VALID_ROLES = frozenset({"base", "amendment", "attachment", "supplement"})

_QUALIFIER_RE = r"(?:(?:Amended\s+and\s+Restated|Restated|Revised|Replacement|Updated|Supplemental)\s+)?"
_ORDINAL_PREFIX_RE = (
    r"(?:(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|"
    r"1st|2nd|3rd|\d+th)\s+(?:Amended\s+(?:and\s+Restated\s+)?)?)?"
)
_CORPUS_ATTACH_HEAD_RE = re.compile(
    rf"^\s*{_ORDINAL_PREFIX_RE}{_QUALIFIER_RE}"
    r"(Schedule|Exhibit|Appendix|Annex|Addendum|Attachment)\s+"
    r"(?:No\.?\s*)?([IVXLC]+|\d+(?:\.\d+)*|[A-Z](?:-\d+|\.\d+)*)\b(.*)$",
    re.I,
)
_AMENDED_HEAD_RE = re.compile(
    r"(?i)\b(?:amended\s+and\s+restated|restated|revised|replacement|superseding|updated)\b"
)
_PROSE_LEAD_RE = re.compile(
    r"(?i)^\s*(?:see|pursuant\s+to|attached\s+(?:hereto|as)|refer\s+to|as\s+set\s+forth\s+in|"
    r"described\s+in|defined\s+in|under|subject\s+to|except\s+as)\b"
)
_FILENAME_ATTACH_RE = re.compile(
    r"(?i)^(?:(?:\d+[_.-]+)|(?:doc[_.-]+))?(schedule|exhibit|appendix|annex|addendum|attachment)"
    r"[ _.-]*(?:no\.?[ _.-]*)?([ivxlc]+|\d+(?:\.\d+)*|[a-z](?:-\d+|\.\d+)*)\b"
)
_FILENAME_STOP_TOKS = frozenset({
    "list", "index", "summary", "master", "main", "form", "all",
    "draft", "template", "blank", "sample", "copy", "final",
})

_ROLE_AMD_RE = re.compile(
    r"(?i)\b(?:amendment|restatement|modification|first\s+amendment|"
    r"second\s+amendment|third\s+amendment|amended\s+and\s+restated)\b"
)
_ROLE_SUPP_RE = re.compile(
    r"(?i)\b(?:supplement|supplemental|side\s+letter|rider|joinder)\b"
)
_SUPERSESSION_RE = re.compile(
    r"(?i)\b(?:supersedes?\s+(?:and\s+replaces?\s+)?(?:in\s+its\s+entirety\s+)?"
    r"(?:the\s+)?(?:prior|previous|original|base|existing)?|"
    r"amended\s+and\s+restated\s+(?:in\s+its\s+entirety|schedule|exhibit|annex|appendix)|"
    r"amends?\s+(?:and\s+modifies?\s+)?that\s+certain)\b"
)
_PATCH_TRIGGER_RE = re.compile(
    r"(?i)\b(?:deleted|replaced|substituted|amended|restated|revised|supersedes|"
    r"in\s+its\s+entirety|revoked|repealed|reserved|replace|revise|substitute)\b"
)

_ORDINAL_WORDS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}
_REV_NUM_RE = re.compile(
    r"(?i)\b(?:amendment|addendum|supplement)\s*(?:no\.?|number|#)?\s*(\d+)\b|"
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"1st|2nd|3rd|\d+th)\s+(?:amendment|addendum|supplement)\b"
)
_FILE_REV_RE = re.compile(r"(?i)(?:amd|amend|amendment|rev|v|supp)[_.-]*(\d+)\b")

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MDY_TEXT_DATE_RE = re.compile(
    r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"
)
_DMY_TEXT_DATE_RE = re.compile(
    r"(?i)\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?,?\s+(\d{4})\b"
)
_SUBTITLE_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "under", "schedule",
    "exhibit", "annex", "appendix", "addendum", "attachment", "amended",
    "restated", "revised", "section", "clause", "article", "page",
})
_WORD4_RE = re.compile(r"[a-z]{4,}")


@dataclass(frozen=True)
class AttachmentIdentity:
    """Grounded identity of a standalone or peer-embedded schedule/exhibit attachment."""

    kind: str
    token: str
    ref: str
    title: str
    doc_id: str
    node_id: str
    page_number: int
    verbatim: str
    match_source: str
    is_amended: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "token": self.token,
            "ref": self.ref,
            "title": self.title,
            "doc_id": self.doc_id,
            "node_id": self.node_id,
            "page_number": self.page_number,
            "verbatim": self.verbatim,
            "match_source": self.match_source,
            "is_amended": self.is_amended,
        }


@dataclass(frozen=True)
class ResolvedGapEdge:
    """Grounded link resolving an ExternalGap in one document to a peer corpus document."""

    citing_doc_id: str
    source_node_id: str
    citing_page: int
    citing_verbatim: str
    ref: str
    ref_kind: str
    ref_token: str
    target_doc_id: str
    target_node_id: str
    target_page: int
    target_verbatim: str
    match_source: str
    confidence: str
    kind: str = "RESOLVED_IN_CORPUS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "citing_doc_id": self.citing_doc_id,
            "source_node_id": self.source_node_id,
            "citing_page": self.citing_page,
            "citing_verbatim": self.citing_verbatim,
            "ref": self.ref,
            "ref_kind": self.ref_kind,
            "ref_token": self.ref_token,
            "target_doc_id": self.target_doc_id,
            "target_node_id": self.target_node_id,
            "target_page": self.target_page,
            "target_verbatim": self.target_verbatim,
            "match_source": self.match_source,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class CorpusExternalGap:
    """Genuinely missing attachment reference across the entire corpus."""

    citing_doc_id: str
    source_node_id: str
    citing_page: int
    citing_verbatim: str
    ref: str
    ref_kind: str
    ref_token: str
    reason: str
    kind: str = "CORPUS_EXTERNAL_GAP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "citing_doc_id": self.citing_doc_id,
            "source_node_id": self.source_node_id,
            "citing_page": self.citing_page,
            "citing_verbatim": self.citing_verbatim,
            "ref": self.ref,
            "ref_kind": self.ref_kind,
            "ref_token": self.ref_token,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CrossDocOverrideEdge:
    """Grounded cross-document amendment, patch, or attachment supersession edge."""

    source_doc_id: str
    target_doc_id: str
    kind: str
    op: str
    target_section_id: str
    source_page: int
    source_verbatim: str
    target_page: int | None
    target_node_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_doc_id": self.source_doc_id,
            "target_doc_id": self.target_doc_id,
            "kind": self.kind,
            "op": self.op,
            "target_section_id": self.target_section_id,
            "source_page": self.source_page,
            "source_verbatim": self.source_verbatim,
            "target_page": self.target_page,
            "target_node_id": self.target_node_id,
        }


@dataclass
class CorpusDoc:
    """Normalized document record inside a CorpusGraph."""

    doc_id: str
    doc: Document
    role: str
    order_index: int
    date_iso: str | None
    revision_number: int | None
    attachments: tuple[AttachmentIdentity, ...]
    graph: DocumentGraph


@dataclass
class CorpusGraph:
    """Cross-document dependency graph over an unordered or ordered deal-room corpus."""

    docs: dict[str, CorpusDoc]
    ordered_doc_ids: tuple[str, ...]
    attachments_index: dict[tuple[str, str], list[AttachmentIdentity]]
    resolved_gaps: list[ResolvedGapEdge]
    unresolved_gaps: list[CorpusExternalGap]
    cross_doc_overrides: list[CrossDocOverrideEdge]
    resolved_by_doc: dict[str, list[ResolvedGapEdge]] = field(default_factory=dict)
    unresolved_by_doc: dict[str, list[CorpusExternalGap]] = field(default_factory=dict)
    overrides_targeting_doc: dict[str, list[CrossDocOverrideEdge]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordered_doc_ids": list(self.ordered_doc_ids),
            "docs": {
                did: {
                    "doc_id": cdoc.doc_id,
                    "role": cdoc.role,
                    "order_index": cdoc.order_index,
                    "date_iso": cdoc.date_iso,
                    "revision_number": cdoc.revision_number,
                    "attachments": [att.to_dict() for att in cdoc.attachments],
                    "page_count": len(cdoc.doc.pages),
                }
                for did, cdoc in self.docs.items()
            },
            "resolved_gaps": [g.to_dict() for g in self.resolved_gaps],
            "unresolved_gaps": [g.to_dict() for g in self.unresolved_gaps],
            "cross_doc_overrides": [e.to_dict() for e in self.cross_doc_overrides],
        }


def _canon_ref_pair(ref_kind: str, ref_str: str) -> tuple[str, str]:
    kind = (ref_kind or "").strip().lower()
    m = _CORPUS_ATTACH_HEAD_RE.match((ref_str or "").strip())
    if m:
        return m.group(1).lower(), m.group(2).lower().rstrip(".")
    toks = _TOKEN_EXTRACT_RE.findall(ref_str or "")
    tok = toks[-1].lower().rstrip(".") if toks else ""
    return kind, tok


def _verify_line_in_doc(line: str, pages: list[Page], fallback_pages: list[Page]) -> str | None:
    s = (line or "").strip()
    if len(s) < 3:
        return None
    if len(s) > 220:
        s = s[:220].rsplit(" ", 1)[0].strip() or s[:220]
    hit = grounding.locate(s, pages, exact=True)
    if hit:
        return s
    if fallback_pages is not pages:
        hit = grounding.locate(s, fallback_pages, exact=True)
        if hit:
            return s
    return None


def _first_grounded_line(doc: Document) -> tuple[int, str]:
    for p in doc.pages:
        for raw in (p.text or "").splitlines():
            s = raw.strip()
            if len(s) < 4:
                continue
            v = _verify_line_in_doc(s, [p], doc.pages)
            if v:
                return p.number, v
    if doc.pages:
        return doc.pages[0].number, (doc.pages[0].text or "").strip()[:120]
    return 1, ""


def _extract_date_iso(doc: Document, doc_id: str) -> str | None:
    head = (doc.pages[0].text or "")[:800] if doc.pages else ""
    m = _ISO_DATE_RE.search(head) or _ISO_DATE_RE.search(doc_id)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= yr <= 2100 and 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}"
    m = _MDY_TEXT_DATE_RE.search(head)
    if m:
        mo = _MONTHS.get(m.group(1).lower().rstrip("."))
        dy, yr = int(m.group(2)), int(m.group(3))
        if mo and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}"
    m = _DMY_TEXT_DATE_RE.search(head)
    if m:
        dy = int(m.group(1))
        mo = _MONTHS.get(m.group(2).lower().rstrip("."))
        yr = int(m.group(3))
        if mo and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}"
    return None


def _extract_revision_number(doc: Document, doc_id: str) -> int | None:
    head = (doc.pages[0].text or "")[:600] if doc.pages else ""
    m = _REV_NUM_RE.search(head)
    if m:
        if m.group(1):
            return int(m.group(1))
        if m.group(2):
            w = m.group(2).lower()
            if w in _ORDINAL_WORDS:
                return _ORDINAL_WORDS[w]
            if w.endswith("th") and w[:-2].isdigit():
                return int(w[:-2])
    stem = os.path.splitext(os.path.basename(doc_id))[0]
    m2 = _FILE_REV_RE.search(stem)
    if m2:
        return int(m2.group(1))
    return None


def _extract_filename_identity(doc_id: str) -> tuple[str, str] | None:
    stem = os.path.splitext(os.path.basename(doc_id))[0]
    # Remove version suffixes like _v2 so token stays clean
    clean_stem = re.sub(r"(?i)[_.-]+v\d+$", "", stem)
    m = _FILENAME_ATTACH_RE.search(clean_stem)
    if not m:
        return None
    kind = m.group(1).lower()
    tok = m.group(2).lower().rstrip(".")
    if kind not in _ATTACHABLE_KINDS or not tok or tok in _FILENAME_STOP_TOKS:
        return None
    if len(tok) > 8 and not any(ch.isdigit() for ch in tok):
        return None
    return kind, tok

