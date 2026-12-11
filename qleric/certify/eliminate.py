"""Deterministic risk-surface partitioner & ``ExclusionWitness`` emitter (Leg 34.2).

``partition_corpus`` classifies every corpus unit (``page``, ``section``,
``table``, ``visual_region``) at ``$0`` against a compiled predicate:

* ``OPERATIVE_POSITIVE`` — grounded active match surviving composition.
* ``RULED_OUT_WITNESS`` — lexical/structural candidate neutralized for one
  replayable reason, emitting a canonical :class:`ExclusionWitness`:
  ``STRUCK_THROUGH``, ``SUPERSEDED_BY_AMENDMENT``, ``WAIVED_ON_DATE``,
  ``WAIVER_INACTIVE_ON_DATE``, ``BELOW_AST_THRESHOLD``, ``OUT_OF_PARTY_SCOPE``,
  ``NON_MATCHING_DEFINED_TERM_DEF`` (checked in that order). Later
  instruments whose validity window has lapsed (or not yet begun) at
  ``as_of_date`` never supersede: the base section snaps back operative,
  while an in-force temporary waiver suppresses its target section.
* ``UNCERTIFIED_HOLE`` — unreadable OCR (``LOW_QUALITY_SCAN``), uninspected
  visual region (``UNINSPECTED_VISUAL_REGION``), or unresolved external
  reference (``UNRESOLVED_EXTERNAL_REF``); any hole forces
  ``ABSENT_CONDITIONAL`` (see :attr:`PartitionResult.absence_disposition`).
* ``RESIDUAL_BOUNDARY`` — readable, unexcluded candidate not deterministically
  resolvable at ``$0``; :attr:`PartitionResult.residual_queue` is the exact
  queue handed to Leg 36 residual auditing.
* ``NON_CANDIDATE`` — no lexical/structural predicate signal (boilerplate);
  recorded so the partition is complete and auditable.

Precedence (first hit wins): hole > struck > superseded > waived-on-date >
waiver-inactive > below-threshold > party-scope > defined-term > operative > residual.
Composition reuses the firewall's lower-layer machinery (DocumentGraph
overrides, section patches, cross-doc amendment edges, struck-ink index,
bitemporal validity, algebra threshold evaluation) without importing the
firewall module itself.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .. import grounding
from .. import struck as _struck
from ..layout.graph import _canon_nid, build_graph
from ..layout.tree import iter_nodes
from ..normalize.canonical import _clause_figures
from ..temporal import extract_validity
from .predicate import PredicateSpec, compile_predicate
from .readers import (
    CorpusUnit,
    AliasGraphReader,
    DeterministicPredicateReader,
    PredicateMatch,
    SemanticLLMReader,
    _content_stems,
    iter_units,
    normalize_corpus,
)

__all__ = [
    "OPERATIVE_POSITIVE", "RULED_OUT_WITNESS", "UNCERTIFIED_HOLE",
    "RESIDUAL_BOUNDARY", "NON_CANDIDATE", "CLASSIFICATIONS",
    "STRUCK_THROUGH", "SUPERSEDED_BY_AMENDMENT", "WAIVER_INACTIVE_ON_DATE", "WAIVED_ON_DATE",
    "BELOW_AST_THRESHOLD", "OUT_OF_PARTY_SCOPE", "NON_MATCHING_DEFINED_TERM_DEF",
    "LOW_QUALITY_SCAN", "UNINSPECTED_VISUAL_REGION", "UNRESOLVED_EXTERNAL_REF",
    "ExclusionWitness", "PartitionedUnit", "PartitionResult", "partition_corpus",
    "verify_partition",
]

OPERATIVE_POSITIVE = "OPERATIVE_POSITIVE"
RULED_OUT_WITNESS = "RULED_OUT_WITNESS"
UNCERTIFIED_HOLE = "UNCERTIFIED_HOLE"
RESIDUAL_BOUNDARY = "RESIDUAL_BOUNDARY"
NON_CANDIDATE = "NON_CANDIDATE"
CLASSIFICATIONS = (OPERATIVE_POSITIVE, RULED_OUT_WITNESS, UNCERTIFIED_HOLE,
                   RESIDUAL_BOUNDARY, NON_CANDIDATE)

STRUCK_THROUGH = "STRUCK_THROUGH"
SUPERSEDED_BY_AMENDMENT = "SUPERSEDED_BY_AMENDMENT"
WAIVER_INACTIVE_ON_DATE = "WAIVER_INACTIVE_ON_DATE"
WAIVED_ON_DATE = "WAIVED_ON_DATE"
BELOW_AST_THRESHOLD = "BELOW_AST_THRESHOLD"
OUT_OF_PARTY_SCOPE = "OUT_OF_PARTY_SCOPE"
NON_MATCHING_DEFINED_TERM_DEF = "NON_MATCHING_DEFINED_TERM_DEF"

LOW_QUALITY_SCAN = "LOW_QUALITY_SCAN"
UNINSPECTED_VISUAL_REGION = "UNINSPECTED_VISUAL_REGION"
UNRESOLVED_EXTERNAL_REF = "UNRESOLVED_EXTERNAL_REF"

_WAIVER_RE = re.compile(r"(?i)\b(?:waiv\w*|temporar\w*|suspend\w*|forbear\w*)\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")
_SEC_REF_RE = re.compile(
    r"\b(section|sections|sec\.?|secs\.?|article|articles|art\.?|clause|clauses|"
    r"exhibit|exhibits|schedule|schedules|appendix|appendices|annex|annexes|"
    r"addendum|attachment|item|items|part|parts|chapter|chapters|paragraph|para\.?|"
    r"table|tables)\s+(?:no\.?\s+)?"
    r"([IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*)"
    r"(?![A-Za-z0-9])", re.I)
_SECT_SYM_RE = re.compile(r"§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:\([a-z0-9]{1,3}\))*)")
_SEC_KIND_NORM = {
    "sections": "section", "sec": "section", "secs": "section",
    "articles": "article", "art": "article", "clauses": "clause",
    "items": "item", "parts": "part", "chapters": "chapter",
    "paragraphs": "paragraph", "para": "paragraph", "tables": "table",
    "exhibits": "exhibit", "schedules": "schedule",
    "appendices": "appendix", "appendix": "appendix", "annexes": "annex",
    "annex": "annex", "attachments": "attachment", "attachment": "attachment",
}
_OVR_ACTIVE_RE = re.compile(
    r"(?i)\b(?:notwithstanding|supersedes?|overrid(?:es?|ing)|modif(?:y|ies|ied)|"
    r"amends?|amended|in\s+lieu\s+of|controls?\s+over|prevails?\s+over|carves?\s+out)\b")
_OVR_DEFER_RE = re.compile(
    r"(?i)\b(?:subject\s+to|except\s+as\s+(?:otherwise\s+)?(?:provided|set\s+forth|"
    r"expressly\s+stated|specified)\s+in|save\s+as\s+(?:provided|set\s+forth)\s+in)\b")
_QUOTE_ENTITY_RE = re.compile(r'["“]([^"”]{3,80})["”]')
_PARTY_RE = re.compile(r"\bParty\s+[A-Z0-9][\w.\-]*")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,8}\b")
_TITLE_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\-]*(?:\s+(?:of|for|the|and|[A-Z][A-Za-z0-9&.\-]*)){1,4})")
_TITLE_STOP = frozenset({"the", "this", "that", "these", "those", "section", "article", "clause",
                         "exhibit", "schedule", "page", "table", "item", "part", "amendment"})
_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_FIG_TOKEN_RE = re.compile(
    r"(?:[$€£¥]\s*[\d,]+(?:\.\d+)?\s*(?:thousand|million|billion|trillion|[KMBT])?"
    r"|[\d,]+(?:\.\d+)?\s*(?:%|percent|thousand|million|billion|trillion|[KMBT])?)", re.I)


def _norm_ws(s: Any) -> str:
    return " ".join(str(s or "").split())


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s and s.strip()]


def _section_cores(text: str) -> set[str]:
    out: set[str] = set()
    for m in _SEC_REF_RE.finditer(text or ""):
        kind = _SEC_KIND_NORM.get(m.group(1).lower(), m.group(1).lower())
        out.add(f"{kind}:{m.group(2).lower().rstrip('.')}")
    for m in _SECT_SYM_RE.finditer(text or ""):
        out.add(f"§:{m.group(1).lower()}")
    return out


def _sec_match(canon_id: str, cores: set[str]) -> bool:
    if not canon_id or not cores:
        return False
    probe = {_norm_ws(canon_id).lower()}
    probe |= _section_cores(canon_id)
    probe |= _section_cores(f"section {canon_id}")
    for core in cores:
        kind, _, tok = core.partition(":")
        if core in probe:
            return True
        for p in probe:
            pk, _, ptok = p.partition(":")
            if ptok and ptok == tok and (pk == kind or pk in {"", "section"} or kind in {"", "section"}):
                return True
    low = _norm_ws(canon_id).lower()
    for core in cores:
        tok = core.partition(":")[2]
        if tok and re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low):
            return True
    return False


def _figures_conflict(a: dict[str, set[float]], b: dict[str, set[float]]) -> bool:
    """Same-kind figures on both sides with empty intersection (deterministic)."""
    return any(a[k] and b[k] and a[k].isdisjoint(b[k]) for k in ("money", "pct", "dur"))


def _node_body(graph: Any, nid: str) -> str:
    if graph is None or not nid:
        return ""
    by_canon = getattr(graph, "nodes_by_canon", None) or {}
    node = by_canon.get(_canon_nid(nid))
    if node is None:
        wanted = _canon_nid(nid)
        for cand in iter_nodes(graph.tree):
            if _canon_nid(cand.id) == wanted:
                node = cand
                break
    return (node.full_body() if node is not None else "")[:3000]


# ---------------------------------------------------------------------------
# Witness + result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExclusionWitness:
    """Canonical, replayable record of why one candidate unit was ruled out."""

    reason: str
    doc_id: str
    unit_kind: str
    unit_id: str
    page_number: int
    evidence: dict[str, Any] = field(default_factory=dict)

    def canonical(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "doc_id": self.doc_id,
            "unit_kind": self.unit_kind,
            "unit_id": self.unit_id,
            "page_number": self.page_number,
            "evidence": dict(self.evidence),
        }

    @property
    def witness_id(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"witness_id": self.witness_id, **self.canonical()}


@dataclass(frozen=True)
class PartitionedUnit:
    unit: CorpusUnit
    classification: str
    reason: str = ""
    salience: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    match: PredicateMatch | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.unit.to_dict(),
            "classification": self.classification,
            "reason": self.reason,
            "salience": self.salience,
            "evidence": dict(self.evidence),
            "match": self.match.to_dict() if self.match is not None else None,
        }



def _partition_digest(units: list[PartitionedUnit], witnesses: list[ExclusionWitness],
                      predicate_id: str, as_of_date: str) -> str:
    """Deterministic sha256 over every unit assignment + witness (canonical JSON)."""
    payload = {
        "predicate_id": predicate_id,
        "as_of_date": as_of_date,
        "units": [[u.unit.doc_id, u.unit.kind, u.unit.unit_id, u.unit.page_number,
                   u.classification, u.reason, round(float(u.salience), 6)]
                  for u in units],
        "witnesses": [w.canonical() for w in witnesses],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class PartitionResult:
    units: list[PartitionedUnit]
    witnesses: list[ExclusionWitness]
    predicate_id: str
    as_of_date: str
    partition_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.partition_sha256:
            self.partition_sha256 = _partition_digest(
                self.units, self.witnesses, self.predicate_id, self.as_of_date)

    @property
    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in CLASSIFICATIONS}
        for u in self.units:
            out[u.classification] = out.get(u.classification, 0) + 1
        return out

    def by_classification(self, classification: str) -> list[PartitionedUnit]:
        return [u for u in self.units if u.classification == classification]

    @property
    def residual_queue(self) -> list[PartitionedUnit]:
        """Exact queue for Leg 36 residual auditing (corpus order)."""
        return self.by_classification(RESIDUAL_BOUNDARY)

    @property
    def holes(self) -> list[PartitionedUnit]:
        return self.by_classification(UNCERTIFIED_HOLE)

    @property
    def absence_disposition(self) -> str:
        if self.counts.get(OPERATIVE_POSITIVE):
            return "PRESENT_WITH_HOLES" if self.holes else "PRESENT"
        if self.holes:
            return "ABSENT_CONDITIONAL"
        if self.residual_queue:
            return "ABSENT_PENDING_RESIDUAL_AUDIT"
        return "ABSENT_ELIGIBLE"

    @property
    def shrinkage_ratio(self) -> float:
        """1 - residual volume / readable volume over primary (page) units.

        Page units tile the corpus without overlap; section/table/visual
        children sit inside pages and are excluded so they cannot distort
        the ratio. Hole pages are not readable and leave the denominator.
        """
        residual = readable = 0
        for u in self.units:
            if u.unit.kind != "page":
                continue
            vol = len(u.unit.text or "")
            if u.classification == RESIDUAL_BOUNDARY:
                residual += vol
            if u.classification != UNCERTIFIED_HOLE:
                readable += vol
        if not readable:
            return 1.0 if not residual else 0.0
        return max(0.0, 1.0 - residual / readable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate_id": self.predicate_id,
            "as_of_date": self.as_of_date,
            "counts": self.counts,
            "absence_disposition": self.absence_disposition,
            "partition_sha256": self.partition_sha256,
            "shrinkage_ratio": self.shrinkage_ratio,
            "units": [u.to_dict() for u in self.units],
            "witnesses": [w.to_dict() for w in self.witnesses],
            "residual_queue": [
                {"doc_id": u.unit.doc_id, "kind": u.unit.kind, "unit_id": u.unit.unit_id,
                 "page_number": u.unit.page_number}
                for u in self.residual_queue
            ],
            "holes": [
                {"doc_id": u.unit.doc_id, "kind": u.unit.kind, "unit_id": u.unit.unit_id,
                 "page_number": u.unit.page_number, "reason": u.reason}
                for u in self.holes
            ],
        }


# ---------------------------------------------------------------------------
# Hole detection (mirrors firewall._compute_holes sources)
# ---------------------------------------------------------------------------

def _hole_sets(doc: Any) -> tuple[set[int], set[int]]:
    meta = getattr(doc, "meta", None) or {}
    low: set[int] = set()
    vis: set[int] = set()
    if isinstance(meta, dict):
        for key in ("low_quality_scan_pages", "low_quality_pages", "ocr_failed_pages"):
            for p in meta.get(key) or []:
                try:
                    low.add(int(p))
                except (TypeError, ValueError):
                    continue
        for key in ("uninspected_visual_pages", "unverified_visual_pages"):
            for p in meta.get(key) or []:
                try:
                    vis.add(int(p))
                except (TypeError, ValueError):
                    continue
    return low, vis


def _doc_gaps(doc_id: str, graph: Any, corpus_graph: Any) -> list[dict[str, Any]]:
    gaps: list[dict[str, Any]] = []
    if corpus_graph is not None:
        by_doc = getattr(corpus_graph, "unresolved_by_doc", None) or {}
        src = by_doc.get(doc_id)
        if src is None:
            src = [g for g in (getattr(corpus_graph, "unresolved_gaps", None) or [])
                   if str(getattr(g, "citing_doc_id", "")) == doc_id]
        for g in src or []:
            gaps.append({
                "ref": str(getattr(g, "ref", "") or ""),
                "citing_page": int(getattr(g, "citing_page", 0) or 0),
                "citing_verbatim": str(getattr(g, "citing_verbatim", "") or ""),
            })
        return gaps
    for g in (getattr(graph, "external_gaps", None) or []) if graph is not None else []:
        gaps.append({
            "ref": str(getattr(g, "ref", "") or ""),
            "citing_page": int(getattr(g, "citing_page", 0) or 0),
            "citing_verbatim": str(getattr(g, "citing_verbatim", "") or ""),
        })
    return gaps


def _hole_for(unit: CorpusUnit, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    if unit.kind == "visual_region" and not unit.meta.get("inspected", True):
        return UNINSPECTED_VISUAL_REGION, {
            "region_id": str(unit.meta.get("region_id", unit.unit_id)),
            "page_number": unit.page_number,
        }
    low: set[int] = ctx["low_pages"]
    if unit.kind == "page" and unit.page_number in low:
        return LOW_QUALITY_SCAN, {"page_number": unit.page_number}
    if unit.kind == "page" and unit.page_number in ctx["vis_pages"]:
        return UNINSPECTED_VISUAL_REGION, {"page_number": unit.page_number}
    if unit.kind in ("section", "table"):
        pages = set(range(unit.page_number, (unit.page_end or unit.page_number) + 1))
        if pages and pages <= low:
            return LOW_QUALITY_SCAN, {"page_number": unit.page_number,
                                      "page_end": unit.page_end or unit.page_number}
        if pages and pages <= ctx["vis_pages"]:
            return UNINSPECTED_VISUAL_REGION, {"page_number": unit.page_number,
                                              "page_end": unit.page_end or unit.page_number}
    text_low = _norm_ws(unit.text).lower()
    for g in ctx["gaps"]:
        ref, cpage, verb = g["ref"], g["citing_page"], g["citing_verbatim"]
        hit = False
        if unit.kind == "page" and cpage == unit.page_number:
            hit = True
        elif unit.kind == "section" and unit.page_number <= cpage <= (unit.page_end or unit.page_number):
            hit = bool(verb) and _norm_ws(verb)[:160].lower() in text_low
        elif unit.kind == "table" and cpage == unit.page_number:
            hit = bool(ref) and _norm_ws(ref).lower() in text_low
        if hit:
            return UNRESOLVED_EXTERNAL_REF, {
                "ref": ref, "citing_page": cpage, "citing_verbatim": verb[:300],
            }
    return None


# ---------------------------------------------------------------------------
# Exclusion checks (prompt order; first replayable reason wins)
# ---------------------------------------------------------------------------

def _struck_evidence(unit: CorpusUnit, ctx: dict[str, Any]) -> dict[str, Any] | None:
    sidx = ctx["struck_index"]
    if not sidx:
        return None
    doc, spec_stems = ctx["doc"], ctx["spec_stems"]
    checked = 0
    for sent in _sentences(unit.text):
        stems = _content_stems(sent)
        if not (stems & spec_stems) and not any(
                min(len(a), len(b)) >= 5 and (b.startswith(a) or a.startswith(b))
                for a in stems for b in spec_stems):
            continue
        checked += 1
        if checked > 24:
            break
        try:
            norm = _struck._norm_ws_lower(sent)
            toks = _struck._tok_set(norm)
            if unit.kind in ("page", "section", "table"):
                for pno in range(unit.page_number, (unit.page_end or unit.page_number) + 1):
                    if _struck._occurrence_struck(pno, None, norm, toks, sidx):
                        return {"sentence": sent[:300], "page_number": pno}
            if _struck._span_is_struck(doc, sent, struck_index=sidx):
                return {"sentence": sent[:300], "page_number": unit.page_number}
        except Exception:
            continue
    return None


def _superseded_evidence(unit: CorpusUnit, ctx: dict[str, Any],
                         unit_cores: set[str]) -> dict[str, Any] | None:
    doc_id = unit.doc_id
    unit_figs = _clause_figures(unit.text)

    # (a) Cross-doc amendment edges from the CorpusGraph.
    edges = (getattr(ctx["corpus_graph"], "overrides_targeting_doc", None) or {}).get(doc_id, []) \
        if ctx["corpus_graph"] is not None else []
    for edge in edges or []:
        tgt = str(getattr(edge, "target_section_id", "") or getattr(edge, "target_node_id", ""))
        if not _instrument_active((ctx.get("validity") or {}).get(str(getattr(edge, "source_doc_id", ""))) or {}, ctx["spec"].as_of_date):
            continue  # lapsed / not-yet-active instrument: base snaps back
        whole_doc = getattr(edge, "kind", "") in ("restatement", "supersession", "amendment")
        if not whole_doc and not (unit_cores and _sec_match(tgt, unit_cores)):
            continue
        src_graph = ctx["graphs"].get(str(getattr(edge, "source_doc_id", "")))
        challenger = f"{getattr(edge, 'source_verbatim', '')} " + (
            _node_body(src_graph, str(getattr(edge, "target_node_id", ""))) if src_graph else "")
        if _figures_conflict(unit_figs, _clause_figures(challenger)):
            return {"via": "cross_doc_override",
                    "via_doc_id": str(getattr(edge, "source_doc_id", "")),
                    "via_page": int(getattr(edge, "source_page", 0) or 0),
                    "via_verbatim": str(getattr(edge, "source_verbatim", ""))[:300],
                    "kind": str(getattr(edge, "kind", "") or "")}

    # (b) Section patches in later instruments.
    pos = ctx["order_ids"].index(doc_id) if doc_id in ctx["order_ids"] else 0
    for lid in ctx["order_ids"][pos + 1:]:
        if not _instrument_active((ctx.get("validity") or {}).get(lid) or {}, ctx["spec"].as_of_date):
            continue  # lapsed / not-yet-active instrument: ignore its patches
        for p in ctx["patches"].get(lid, []) or []:
            canon = str(p.get("canon_id") or "")
            if not any(_sec_match(canon, {c}) or _sec_match(str(p.get("target_id") or ""), {c})
                       for c in unit_cores):
                continue
            body = str(p.get("body") or p.get("verbatim") or "")
            if any(unit_figs[k] & _clause_figures(body)[k] for k in ("money", "pct", "dur")):
                continue  # unit already carries the amended figures
            return {"via": "section_patch", "via_doc_id": lid,
                    "via_page": int(p.get("via_page", 0) or 0),
                    "via_verbatim": str(p.get("verbatim") or body)[:300],
                    "op": str(p.get("op", "") or ""), "target_id": str(p.get("target_id", "") or "")}

    # (c) Intra-doc active overrides + global overrides (DocumentGraph edges).
    graph = ctx["graph"]
    if graph is not None:
        unit_canon = _canon_nid(unit.unit_id) if unit.kind == "section" else ""
        for tcanon, eedges in (getattr(graph, "incoming_overrides", None) or {}).items():
            if unit_canon and _canon_nid(str(tcanon)) == unit_canon:
                matched = True
            elif unit_cores:
                matched = _sec_match(str(tcanon), unit_cores)
            else:
                matched = False
            if not matched:
                continue
            for edge in eedges or []:
                verb = str(getattr(edge, "verbatim", "") or "")
                if _OVR_DEFER_RE.search(verb) and not _OVR_ACTIVE_RE.search(verb):
                    continue  # deferral weakens the citing section, not its target
                if unit_canon and _canon_nid(str(getattr(edge, "source_id", ""))) == unit_canon:
                    continue  # unit IS the controlling section
                if verb and _norm_ws(verb).lower() in _norm_ws(unit.text).lower():
                    continue  # unit is the override text itself
                challenger = f"{verb} {_node_body(graph, str(getattr(edge, 'source_id', '')))}"
                if _figures_conflict(unit_figs, _clause_figures(challenger)):
                    return {"via": "intra_doc_override",
                            "source_id": str(getattr(edge, "source_id", "?")),
                            "via_page": int(getattr(edge, "page_number", 0) or 0),
                            "via_verbatim": verb[:300]}
        for node_id, gpage, gverb in (getattr(graph, "global_overrides", None) or []):
            if gverb and _norm_ws(gverb).lower() in _norm_ws(unit.text).lower():
                continue
            challenger = f"{gverb} {_node_body(graph, str(node_id))}"
            if _figures_conflict(unit_figs, _clause_figures(challenger)):
                return {"via": "global_override", "source_id": str(node_id),
                        "via_page": int(gpage or 0), "via_verbatim": str(gverb)[:300]}
    return None

def _instrument_active(validity: dict[str, Any], as_of: str) -> bool:
    """A later instrument counts at ``as_of`` unless its window has lapsed
    (``valid_to < as_of``) or has not yet begun (``valid_from > as_of``).
    No window at all -> always active (ordinary amendments)."""
    if not as_of:
        return True
    valid_to = validity.get("valid_to")
    valid_from = validity.get("valid_from")
    if valid_to and valid_to < as_of:
        return False
    if valid_from and valid_from > as_of:
        return False
    return True


def _cores_hit(a_cores: set[str], b_cores: set[str]) -> bool:
    for ac in a_cores:
        ak, _, at = ac.partition(":")
        for bc in b_cores:
            bk, _, bt = bc.partition(":")
            if at and at == bt and (ak == bk or ak == "section" or bk == "section"):
                return True
    return False


def _active_waiver_evidence(unit: CorpusUnit, ctx: dict[str, Any],
                            unit_cores: set[str]) -> dict[str, Any] | None:
    """Base section suppressed while a later temporary waiver is in force:
    waiver-cued sentence targeting the unit's section, window covering as_of."""
    as_of = ctx["spec"].as_of_date
    if not as_of or not unit_cores:
        return None
    validity_by_doc = ctx.get("validity") or {}
    full_texts = ctx.get("full_texts") or {}
    order_ids = ctx["order_ids"]
    pos = order_ids.index(unit.doc_id) if unit.doc_id in order_ids else 0
    for lid in order_ids[pos + 1:]:
        validity = validity_by_doc.get(lid) or {}
        valid_from, valid_to = validity.get("valid_from"), validity.get("valid_to")
        if not valid_to or valid_to < as_of or (valid_from and valid_from > as_of):
            continue  # not a temporary instrument in force at as_of
        for sent in _sentences(full_texts.get(lid, "")):
            if not _WAIVER_RE.search(sent):
                continue
            if not _cores_hit(_section_cores(sent), unit_cores):
                continue
            loc = grounding.locate(sent[:300], ctx["docs_by_id"][lid].pages, exact=True)
            return {"via": "active_waiver", "via_doc_id": lid,
                    "via_page": int(loc["page_number"]) if loc else 0,
                    "via_verbatim": sent[:300],
                    "valid_from": valid_from or "", "valid_to": valid_to, "as_of": as_of}
    return None


def _waiver_evidence(unit: CorpusUnit, ctx: dict[str, Any]) -> dict[str, Any] | None:
    if not _WAIVER_RE.search(unit.text or ""):
        return None
    as_of = ctx["spec"].as_of_date
    if not as_of:
        return None
    try:
        validity = extract_validity(ctx["doc"], unit.doc_id, section_text=(unit.text or "")[:4000])
    except Exception:
        return None
    valid_from, valid_to = validity.get("valid_from"), validity.get("valid_to")
    lapsed = bool(valid_to and valid_to < as_of)
    not_yet = bool(valid_from and valid_from > as_of)
    if not (lapsed or not_yet):
        return None
    return {"valid_from": valid_from or "", "valid_to": valid_to or "", "as_of": as_of,
            "from_verbatim": str(validity.get("from_verbatim", ""))[:200],
            "to_verbatim": str(validity.get("to_verbatim", ""))[:200]}


def _near_field_figure(text: str, field_name: str) -> str | None:
    words = [w for w in re.split(r"[_\s]+", field_name.lower()) if w]
    if not words:
        return None
    pat = re.escape(words[0]) + "".join(rf"[^a-z0-9]*{re.escape(w)}" for w in words[1:])
    m = re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", text or "", re.I)
    if not m:
        return None
    window = text[m.end():m.end() + 80]
    fm = _FIG_TOKEN_RE.search(window)
    return fm.group(0).strip() if fm else None


def _threshold_verdict(text: str, spec: PredicateSpec) -> tuple[str, dict[str, Any]]:
    """``below`` only when every deterministically evaluable binding fails the AST."""
    ast = spec.threshold_ast
    if not ast:
        return "unresolvable", {}
    try:
        from ..algebra import collect_leaf_refs, compile_expr, evaluate
        compiled = compile_expr(ast)
        refs = collect_leaf_refs(compiled)
    except Exception:
        return "unresolvable", {}
    field_names: list[str] = []
    for r in refs:
        if r.get("table"):
            return "unresolvable", {}
        f = str(r.get("field") or "")
        if f and f not in field_names:
            field_names.append(f)
    if not field_names:
        return "unresolvable", {}

    def _eval(fields: dict[str, Any]) -> bool | None:
        try:
            er = evaluate(compiled, fields)
        except Exception:
            return None
        return er.get("value") if er.get("kind") == "bool" else None

    # Tier 1: bind every leaf field from a figure near its name in the unit.
    bound = {f: _near_field_figure(text, f) for f in field_names}
    if all(bound.values()):
        rec = {f: {"value": bound[f], "verbatim": (text or "")[:200], "grounded": True}
               for f in field_names}
        res = _eval(rec)
        if res is not None:
            return ("above" if res else "below"), {"evaluated": [res], "bound": bound}

    # Tier 2: single-field ASTs bind to each figure the unit carries.
    if len(field_names) == 1:
        f = field_names[0]
        figs = _clause_figures(text)
        cands: list[str] = []
        for v in sorted(figs["money"]):
            cands.append(f"${v:,.2f}")
        for v in sorted(figs["pct"]):
            cands.append(f"{v:g}%")
        for m in _NUM_RE.finditer(text or ""):
            cands.append(m.group(0))
        seen: set[str] = set()
        results: list[bool] = []
        for c in cands:
            if c in seen:
                continue
            seen.add(c)
            if len(results) >= 12:
                break
            res = _eval({f: {"value": c, "verbatim": (text or "")[:200], "grounded": True}})
            if res is not None:
                results.append(bool(res))
        if results and not any(results):
            return "below", {"evaluated": results, "field": f}
        if any(results):
            return "above", {"evaluated": results, "field": f}
    return "unresolvable", {}


def _other_entities(text: str, target_lows: set[str], defined_lows: set[str]) -> list[str]:
    out: list[str] = []

    def _add(v: str) -> None:
        v = _norm_ws(v)
        lv = v.lower()
        if v and lv not in target_lows and lv not in defined_lows and v not in out:
            out.append(v)

    for m in _QUOTE_ENTITY_RE.finditer(text or ""):
        _add(m.group(1))
    for m in _PARTY_RE.finditer(text or ""):
        _add(m.group(0))
    for m in _TITLE_PHRASE_RE.finditer(text or ""):
        phrase = _norm_ws(m.group(1))
        toks = phrase.split()
        if len(toks) < 2 or len(phrase) < 5 or toks[0].lower() in _TITLE_STOP:
            continue
        if ". " in phrase.rstrip("."):
            continue  # spans a sentence boundary (heading + next sentence): noise
        if sum(1 for t in toks if t[:1].isupper()) >= 2:
            _add(phrase)
    for m in _ACRONYM_RE.finditer(text or ""):
        _add(m.group(0))
    return out


def _defined_term_evidence(unit: CorpusUnit, ctx: dict[str, Any],
                           match: PredicateMatch) -> dict[str, Any] | None:
    graph = ctx["graph"]
    if graph is None or match.entity_hits:
        return None
    definitions = getattr(graph, "definitions", None) or {}
    if not definitions:
        return None
    spec_stems: set[str] = set()
    for s in (ctx["spec"].statement, " ".join(ctx["spec"].target_entities),
              " ".join(ctx["spec"].deontic_scope)):
        spec_stems |= _content_stems(s)
    low = _norm_ws(unit.text).lower()
    for d in definitions.values():
        term = str(getattr(d, "term", "") or "")
        if not term:
            continue
        if not re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", low):
            continue
        if _content_stems(term) & spec_stems:
            continue
        if _content_stems(str(getattr(d, "verbatim", "") or "")) & spec_stems:
            continue
        return {"term": term,
                "definition": str(getattr(d, "verbatim", "") or "")[:300],
                "definition_page": int(getattr(d, "page_number", 0) or 0),
                "definition_node": str(getattr(d, "node_id", "") or "")}
    return None


def _alias_term_of(hit: Any) -> str:
    """Display alias term carried by an alias-reader hit reason, else ''."""
    reason = str(getattr(hit, "reason", "") or "")
    if reason.startswith("alias cite:"):
        return _norm_ws(reason.split(":", 1)[1])
    m = re.match(r"defined-term hop\d+:\s*(.+)$", reason)
    return _norm_ws(m.group(1)) if m else ""


def _is_alias_hit(hit: Any) -> bool:
    """True for AliasGraphReader hits (cites and defined-term hops)."""
    if str(getattr(hit, "reader_id", "") or "") == AliasGraphReader.reader_id:
        return True
    reason = str(getattr(hit, "reason", "") or "")
    return reason.startswith("alias cite:") or bool(
        re.match(r"defined-term hop\d+:\s*.+$", reason))


def _alias_weighted_salience(match: PredicateMatch, spec: PredicateSpec,
                             deontic_total: int, *, alias_present: bool) -> float:
    """Weighted salience recomputed for an alias hit, mirroring
    :class:`DeterministicPredicateReader` (entity 0.45 / deontic 0.25 /
    content 0.30, renormalized over constrained dimensions). An alias hit
    is the reader's assertion that a surface form of a target entity is
    present in the unit, so the entity dimension is satisfied (boolean,
    like ``entity_ok`` downstream) — but deontic/content dimensions still
    score 0 without lexical evidence, so an alias-only mention cannot
    blindly reach the operative floor the way ``max(salience, 0.9)`` did.
    """
    weighed: list[tuple[float, float]] = [(0.30, len(match.content_hits) / match.content_total
                                          if match.content_total else 0.0)]
    if spec.target_entities:
        entity_frac = 1.0 if alias_present else len(match.entity_hits) / len(spec.target_entities)
        weighed.append((0.45, min(1.0, entity_frac)))
    if deontic_total:
        weighed.append((0.25, len(match.deontic_hits) / deontic_total))
    wsum = sum(w for w, _ in weighed)
    return round(sum(w * f for w, f in weighed) / wsum, 6) if wsum else 0.0


def _matching_hits(unit: CorpusUnit, hits: Any) -> list[Any]:
    """Reader hits grounded in this unit: same doc (caller-scoped), page in the
    unit's page span, and span occurring in unit text (visual units match by
    page alone — their text is empty/caption-only)."""
    if not hits:
        return []
    page_end = unit.page_end if unit.page_end is not None else unit.page_number
    text_norm = _norm_ws(unit.text).lower()
    out: list[Any] = []
    for h in hits:
        try:
            hp = int(getattr(h, "page_number", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not (unit.page_number <= hp <= page_end):
            continue
        if unit.kind == "visual_region":
            out.append(h)
            continue
        span = _norm_ws(str(getattr(h, "span", "") or "")).lower()
        if span and span in text_norm:
            out.append(h)
    return out


def _hits_evidence(hits: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for h in hits:
        if hasattr(h, "to_dict"):
            out.append(h.to_dict())
        else:
            out.append({"span": str(getattr(h, "span", "") or ""),
                        "doc_id": str(getattr(h, "doc_id", "") or ""),
                        "page_number": int(getattr(h, "page_number", 0) or 0),
                        "reader_id": str(getattr(h, "reader_id", "") or ""),
                        "raw_score": float(getattr(h, "raw_score", 0.0) or 0.0),
                        "reason": str(getattr(h, "reason", "") or "")})
    return out

# ---------------------------------------------------------------------------
# Partitioner
# ---------------------------------------------------------------------------

def partition_corpus(docs: Any, spec: Any, *, reader: Any = None,
                     readers: Any = None, corpus_graph: Any = None,
                     check_struck: bool = True, include_tables: bool = True,
                     check_holes: bool = True) -> PartitionResult:
    """Classify every corpus unit of ``docs`` against ``spec`` (dict or PredicateSpec).

    ``docs`` accepts the firewall corpus forms (Document | CorpusGraph |
    ``{id: Document}`` | sequence of Document/(id, Document[, role])/dict).
    ``reader`` is any object satisfying :class:`PredicateReader`; the
    deterministic lexical reader is the default. ``corpus_graph`` may be
    supplied to reuse an already-built CorpusGraph (amendment edges + gaps);
    with >1 document one is built at ``$0`` when not supplied.
    ``readers`` supplies Slice 34.1 :class:`PredicateReader` plug-ins
    (``.read(docs, spec)`` -> grounded candidates): hits matching a unit
    promote it out of ``NON_CANDIDATE`` (and can raise its salience /
    entity hits), alias hits expand the party-scope target set, and hits are
    recorded in unit evidence. Alias hits recompute weighted salience
    (entity dimension satisfied, deontic/content still lexical) and an
    alias-only unit reaches ``OPERATIVE_POSITIVE`` only with deontic or
    content evidence when ``deontic_scope`` is constrained; non-alias
    (paraphrase/semantic) hits keep raw-score promotion. Holes still win
    over reader promotion.
    Defaults to ``(AliasGraphReader(),)`` so $0 alias closure is safe by
    default; pass ``readers=()`` to disable reader promotion entirely.
    The default stack is lexical/alias only: a zero-overlap paraphrase
    unit stays ``NON_CANDIDATE`` unless a semantic/paraphrase reader
    (``SemanticLLMReader`` -- supplied all-sentence slices here -- or a
    ``DeterministicParaphraseReader`` plugin) is passed via ``readers=``.
    Component toggles (default all on; used for crippled-pipeline drills):
    ``check_struck=False`` skips struck-ink exclusion, ``include_tables=False``
    drops table units from classification entirely (table scanner off), and
    ``check_holes=False`` disables hole detection (no ``UNCERTIFIED_HOLE``).
    """
    spec = spec if isinstance(spec, PredicateSpec) else compile_predicate(spec)
    reader = reader if reader is not None else DeterministicPredicateReader()
    if readers is None:
        readers = (AliasGraphReader(),)
    corpus = normalize_corpus(docs)
    graphs: dict[str, Any] = {}
    for e in corpus:
        if corpus_graph is not None and hasattr(corpus_graph, "docs") \
                and e["doc_id"] in getattr(corpus_graph, "docs", {}):
            graphs[e["doc_id"]] = corpus_graph.docs[e["doc_id"]].graph
        else:
            try:
                graphs[e["doc_id"]] = build_graph(e["doc"])
            except Exception:
                graphs[e["doc_id"]] = None
    if corpus_graph is None and len(corpus) > 1:
        try:
            from ..corpus import build_corpus_graph
            corpus_graph = build_corpus_graph(
                [(e["doc_id"], e["doc"], e["role"]) for e in corpus])
        except Exception:
            corpus_graph = None
    order_ids = [e["doc_id"] for e in corpus]
    if corpus_graph is not None:
        ordered = [str(d) for d in getattr(corpus_graph, "ordered_doc_ids", ()) or ()]
        present = [d for d in ordered if d in set(order_ids)]
        order_ids = present + [d for d in order_ids if d not in present]

    by_id = {e["doc_id"]: e["doc"] for e in corpus}
    patches: dict[str, list[dict[str, Any]]] = {}
    try:
        from ..resolve.patches import _extract_section_patches
    except Exception:
        _extract_section_patches = None  # type: ignore[assignment]
    full_texts = {did: "\n".join(p.text or "" for p in by_id[did].pages or [])
                  for did in order_ids}
    validity: dict[str, dict[str, Any]] = {}
    for e in corpus:
        try:
            validity[e["doc_id"]] = extract_validity(e["doc"], e["doc_id"]) or {}
        except Exception:
            validity[e["doc_id"]] = {}
    if _extract_section_patches is not None:
        for lid in order_ids:
            text = full_texts.get(lid, "")
            try:
                raw = _extract_section_patches(text) or []
            except Exception:
                raw = []
            for p in raw:
                verb = str(p.get("verbatim") or p.get("body") or "")[:300]
                loc = grounding.locate(verb, by_id[lid].pages, exact=True) if verb else None
                p["via_page"] = int(loc["page_number"]) if loc else 0
            patches[lid] = raw

    spec_stems: set[str] = set()
    for s in (spec.statement, " ".join(spec.target_entities), " ".join(spec.deontic_scope)):
        spec_stems |= _content_stems(s)
    deontic_total = len(_content_stems(" ".join(spec.deontic_scope)))
    target_lows = {_norm_ws(e).lower() for e in spec.target_entities}
    reader_hits: dict[str, list[Any]] = {}
    if readers:
        _rpc_docs = [(e["doc_id"], e["doc"], e["role"]) for e in corpus]
        # SemanticLLMReader gets ALL sentence slices here (not its direct-read
        # seed hits): a zero-overlap paraphrase contains no spec entity, so
        # seed-only slices would never show it to the LLM and it could never
        # be recovered. Other readers keep the plain read(docs, spec) call
        # so custom plugins without a ``slices`` parameter still work.
        _semantic_slices: list[tuple[str, int, str]] | None = None
        if any(isinstance(_r, SemanticLLMReader) for _r in readers):
            _semantic_slices = [
                (e["doc_id"], int(p.number), s)
                for e in corpus for p in (e["doc"].pages or [])
                for s in _sentences(p.text or "")]
        for _r in readers:
            try:
                if isinstance(_r, SemanticLLMReader):
                    _found = _r.read(_rpc_docs, spec, slices=_semantic_slices) or []
                else:
                    _found = _r.read(_rpc_docs, spec) or []
            except Exception:
                _found = []
            for _h in _found:
                reader_hits.setdefault(str(getattr(_h, "doc_id", "")), []).append(_h)
    alias_lows: set[str] = set()
    for _found in reader_hits.values():
        for _h in _found:
            _t = _alias_term_of(_h)
            if _t:
                alias_lows.add(_t.lower())
    for _g in graphs.values():
        if _g is None:
            continue
        for _d in (getattr(_g, "definitions", None) or {}).values():
            _verb = _norm_ws(str(getattr(_d, "verbatim", "") or "")).lower()
            if any(t and t in _verb for t in target_lows):
                _tn = _norm_ws(str(getattr(_d, "term_norm", "") or getattr(_d, "term", "") or "")).lower()
                if _tn:
                    alias_lows.add(_tn)
    target_lows |= alias_lows

    corpus_defined_lows: set[str] = set()
    for _g in graphs.values():
        if _g is None:
            continue
        for _d in (getattr(_g, "definitions", None) or {}).values():
            corpus_defined_lows.add(_norm_ws(getattr(_d, "term", "")).lower())
            corpus_defined_lows.add(_norm_ws(getattr(_d, "term_norm", "")).lower())

    partitioned: list[PartitionedUnit] = []
    witnesses: list[ExclusionWitness] = []
    for e in corpus:
        doc, did, graph = e["doc"], e["doc_id"], graphs.get(e["doc_id"])
        low_pages, vis_pages = _hole_sets(doc)
        try:
            sidx = _struck._get_struck_index(doc)
        except Exception:
            sidx = {}
        defined_lows = set(corpus_defined_lows)
        if graph is not None:
            for d in (getattr(graph, "definitions", None) or {}).values():
                defined_lows.add(_norm_ws(getattr(d, "term", "")).lower())
                defined_lows.add(_norm_ws(getattr(d, "term_norm", "")).lower())
        ctx: dict[str, Any] = {
            "doc": doc, "graph": graph, "graphs": graphs, "corpus_graph": corpus_graph,
            "order_ids": order_ids, "patches": patches, "struck_index": sidx,
            "low_pages": low_pages, "vis_pages": vis_pages,
            "gaps": _doc_gaps(did, graph, corpus_graph),
            "spec": spec, "spec_stems": spec_stems, "defined_lows": defined_lows,
            "validity": validity, "full_texts": full_texts, "docs_by_id": by_id,
        }
        for unit in iter_units(doc, did, graph):
            if unit.kind == "table" and not include_tables:
                continue  # table scanner disabled: tables never classified
            match = reader.read(unit, spec)
            unit_hits = _matching_hits(unit, reader_hits.get(did, ()))
            hits_ev: list[dict[str, Any]] = _hits_evidence(unit_hits) if unit_hits else []
            alias_only = False
            if unit_hits:
                _alias_hits = [_h for _h in unit_hits if _is_alias_hit(_h)]
                _other_hits = [_h for _h in unit_hits if not _is_alias_hit(_h)]
                alias_only = bool(_alias_hits) and not _other_hits
                _low_text = _norm_ws(unit.text).lower()
                _alias_hit = ""
                for _h in _alias_hits:
                    _t = _alias_term_of(_h)
                    if _t and _t.lower() in _low_text:
                        _alias_hit = _t
                        break
                _entity_hits = match.entity_hits
                if _alias_hit and _alias_hit not in _entity_hits:
                    _entity_hits = (*_entity_hits, _alias_hit)
                # Alias hits populate entity_hits and recompute weighted
                # salience; they never blindly inherit raw_score (0.9).
                # Non-alias readers (paraphrase/semantic/structural/
                # extractor) keep raw-score promotion so zero-overlap
                # paraphrases can still surface as operative.
                _salience = match.salience
                if _other_hits:
                    _salience = max(
                        _salience,
                        max(float(getattr(_h, "raw_score", 0.0) or 0.0) for _h in _other_hits))
                if _alias_hits:
                    _salience = max(
                        _salience,
                        _alias_weighted_salience(
                            match, spec, deontic_total, alias_present=True))
                if _salience != match.salience or _entity_hits != match.entity_hits:
                    match = PredicateMatch(
                        salience=_salience, entity_hits=_entity_hits,
                        deontic_hits=match.deontic_hits, content_hits=match.content_hits,
                        content_total=match.content_total)
            hole = _hole_for(unit, ctx) if check_holes else None
            if hole is not None:
                reason, ev = hole
                partitioned.append(PartitionedUnit(
                    unit, UNCERTIFIED_HOLE, reason, match.salience, ev, match))
                continue
            if not match.matched:
                partitioned.append(PartitionedUnit(
                    unit, NON_CANDIDATE, "", match.salience, {}, match))
                continue
            unit_cores = _section_cores(unit.text)
            if unit.kind == "section":
                unit_cores |= _section_cores(f"section {unit.unit_id}")
            exclusion: tuple[str, dict[str, Any]] | None = None
            ev = _struck_evidence(unit, ctx) if check_struck else None
            if ev is not None:
                exclusion = (STRUCK_THROUGH, ev)
            if exclusion is None:
                ev = _superseded_evidence(unit, ctx, unit_cores)
                if ev is not None:
                    exclusion = (SUPERSEDED_BY_AMENDMENT, ev)
            if exclusion is None:
                ev = _active_waiver_evidence(unit, ctx, unit_cores)
                if ev is not None:
                    exclusion = (WAIVED_ON_DATE, ev)
            if exclusion is None:
                ev = _waiver_evidence(unit, ctx)
                if ev is not None:
                    exclusion = (WAIVER_INACTIVE_ON_DATE, ev)
            verdict = ""
            if exclusion is None and spec.threshold_ast is not None:
                verdict, ev = _threshold_verdict(unit.text, spec)
                if verdict == "below":
                    exclusion = (BELOW_AST_THRESHOLD, ev)
            if exclusion is None and spec.target_entities and not match.entity_hits:
                others = _other_entities(unit.text, target_lows, ctx["defined_lows"])
                if others:
                    exclusion = (OUT_OF_PARTY_SCOPE, {
                        "target_entities": list(spec.target_entities),
                        "found_entities": others[:5],
                    })
            if exclusion is None:
                ev = _defined_term_evidence(unit, ctx, match)
                if ev is not None:
                    exclusion = (NON_MATCHING_DEFINED_TERM_DEF, ev)
            if exclusion is not None:
                reason, ev = exclusion
                if hits_ev:
                    ev = {**ev, "reader_hits": hits_ev}
                partitioned.append(PartitionedUnit(
                    unit, RULED_OUT_WITNESS, reason, match.salience, ev, match))
                witnesses.append(ExclusionWitness(
                    reason=reason, doc_id=did, unit_kind=unit.kind,
                    unit_id=unit.unit_id, page_number=unit.page_number, evidence=ev))
                continue
            entity_ok = not spec.target_entities or bool(match.entity_hits) or verdict == "above"
            # Alias-only promotion needs lexical deontic/content evidence
            # when the spec constrains deontic scope; paraphrase/semantic
            # (non-alias) hits are exempt so zero-overlap paraphrases
            # still surface as operative.
            alias_gate_ok = not (
                alias_only and spec.deontic_scope
                and not match.deontic_hits and not match.content_hits)
            if match.operative_grade and entity_ok and alias_gate_ok:
                partitioned.append(PartitionedUnit(
                    unit, OPERATIVE_POSITIVE, "", match.salience,
                    {"reader_hits": hits_ev} if hits_ev else {}, match))
            else:
                partitioned.append(PartitionedUnit(
                    unit, RESIDUAL_BOUNDARY, "", match.salience,
                    {"reader_hits": hits_ev} if hits_ev else {}, match))
    return PartitionResult(units=partitioned, witnesses=witnesses,
                           predicate_id=spec.predicate_id, as_of_date=spec.as_of_date)


def verify_partition(result: Any, docs: Any, spec: Any, *,
                     readers: Any = None, reader: Any = None,
                     corpus_graph: Any = None, check_struck: bool = True,
                     include_tables: bool = True,
                     check_holes: bool = True) -> dict[str, Any]:
    """$0 offline replay: re-run the partition and check digest + witnesses.

    ``result`` may be a live :class:`PartitionResult` or its serialized
    ``to_dict()``/JSON form (Leg 37 offline certificate audit). Returns
    ``{ok, errors, partition_sha256, checked_witnesses, counts}``. Any
    deleted/altered witness, flipped classification, or edited digest
    fails closed. ``readers``/``reader``/component toggles must match the
    original run.
    """
    from collections.abc import Mapping
    from types import SimpleNamespace

    errors: list[str] = []
    if isinstance(result, Mapping):
        units = [
            SimpleNamespace(
                unit=SimpleNamespace(doc_id=str(u.get("doc_id") or ""),
                                     kind=str(u.get("kind") or ""),
                                     unit_id=str(u.get("unit_id") or ""),
                                     page_number=int(u.get("page_number") or 0)),
                classification=str(u.get("classification") or ""),
                reason=str(u.get("reason") or ""),
                salience=float(u.get("salience") or 0.0))
            for u in result.get("units") or [] if isinstance(u, Mapping)
        ]
        witnesses = [
            ExclusionWitness(reason=str(w.get("reason") or ""),
                             doc_id=str(w.get("doc_id") or ""),
                             unit_kind=str(w.get("unit_kind") or ""),
                             unit_id=str(w.get("unit_id") or ""),
                             page_number=int(w.get("page_number") or 0),
                             evidence=dict(w.get("evidence") or {}))
            for w in result.get("witnesses") or [] if isinstance(w, Mapping)
        ]
        sha = str(result.get("partition_sha256") or "")
        counts = dict(result.get("counts") or {})
        predicate_id = str(result.get("predicate_id") or "")
        as_of_date = str(result.get("as_of_date") or "")
    else:
        units, witnesses = result.units, result.witnesses
        sha, counts = result.partition_sha256, result.counts
        predicate_id, as_of_date = result.predicate_id, result.as_of_date
    expected = _partition_digest(units, witnesses, predicate_id, as_of_date)
    if sha != expected:
        errors.append("partition_sha256 does not match result units/witnesses")
    replay = partition_corpus(docs, spec, reader=reader, readers=readers,
                              corpus_graph=corpus_graph, check_struck=check_struck,
                              include_tables=include_tables, check_holes=check_holes)
    if replay.partition_sha256 != sha:
        errors.append("replay partition_sha256 mismatch")

    def _canon(w: ExclusionWitness) -> Any:  # JSON-normalized (tuple->list safe)
        return json.loads(json.dumps(w.canonical(), default=str))

    got = [_canon(w) for w in witnesses]
    want = [_canon(w) for w in replay.witnesses]
    if got != want:
        errors.append(f"witness replay mismatch (result {len(got)} != replay {len(want)})")
    if counts != replay.counts:
        errors.append("classification counts mismatch on replay")
    return {
        "ok": not errors,
        "errors": errors,
        "partition_sha256": sha,
        "checked_witnesses": len(got),
        "counts": counts,
    }
