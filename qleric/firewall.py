"""Zero-trust external-agent verification firewall ($0, offline).

``certify_external`` re-verifies claims emitted by external LLMs/VLMs (Claude,
GPT, Gemini) across four deterministic layers:

* **L1 Grounding Lock** — verbatim exact check (OCR homoglyph quarantine),
  numeric/currency/negation/entity parity, corpus-wide search.
* **L2 Composition & Redline Radar** — ``DocumentGraph``/``CorpusGraph``
  overrides, section-patch amendments, waiver snap-back, ``struck.py`` ink.
* **L3 Completeness & Arithmetic Lock** — external gaps, low-quality scans,
  visual holes, ``algebra.py``/invariant/table arithmetic, and fail-closed
  downgrade of bare external ``"No"``/``null`` claims.
* **L4 Quantitative, Restatement & Program Lock** — multi-filing reconciled
  tables (``tables/reconcile.py`` + ``tables/align.py``), ``RuleProgram``
  carve-out/basket derivations (``certify/logic.py``), and ``heal.py`` visual
  crop traces. Typed rejections: superseded restatement values, scale/unit
  drift, table-vs-prose drift, omitted carve-outs, breached basket caps.

Never calls a model; never calls ``core.query``. Paraphrases that preserve
normalized values, deontic polarity, and entities repair instead of reject;
numeric, polarity, entity, override, amendment, arithmetic, restatement,
scale, program, and crop contradictions hard-reject.
"""
from __future__ import annotations

import re
import copy
import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any

from . import grounding
from . import struck as _struck
from .certify.predicate import (
    PREDICATE_UNDERSPECIFIED,
    PredicateError,
    PredicateSpec,
    compile_predicate,
)
from .ingest.types import Document
from .layout.graph import _canon_nid, build_graph
from .normalize.canonical import _canon_scalar
from .temporal import polarity as _polarity

FIREWALL_VERSION = "1.1"

VERIFIED = "VERIFIED"
CERTIFIED_WITH_REPAIR = "CERTIFIED_WITH_REPAIR"
ABSENT_CERTIFIED = "ABSENT_CERTIFIED"
NEEDS_REVIEW = "NEEDS_REVIEW"

REJECTED_UNGROUNDED = "REJECTED_UNGROUNDED"
REJECTED_NUMERIC_MISMATCH = "REJECTED_NUMERIC_MISMATCH"
REJECTED_CURRENCY_MISMATCH = "REJECTED_CURRENCY_MISMATCH"
REJECTED_NEGATION_FLIP = "REJECTED_NEGATION_FLIP"
REJECTED_ENTITY_MISMATCH = "REJECTED_ENTITY_MISMATCH"
REJECTED_STALE_OVERRIDE = "REJECTED_STALE_OVERRIDE"
REJECTED_SUPERSEDED_BY_AMENDMENT = "REJECTED_SUPERSEDED_BY_AMENDMENT"
REJECTED_STRUCK_TEXT = "REJECTED_STRUCK_TEXT"
REJECTED_ARITHMETIC_VIOLATION = "REJECTED_ARITHMETIC_VIOLATION"
REJECTED_SUPERSEDED_RESTATEMENT = "REJECTED_SUPERSEDED_RESTATEMENT"
REJECTED_SCALE_OR_UNIT_DRIFT = "REJECTED_SCALE_OR_UNIT_DRIFT"
REJECTED_TABLE_PROSE_DRIFT = "REJECTED_TABLE_PROSE_DRIFT"
REJECTED_CARVE_OUT_OMITTED = "REJECTED_CARVE_OUT_OMITTED"
REJECTED_BASKET_CAP_BREACHED = "REJECTED_BASKET_CAP_BREACHED"

UNCERTIFIED_ABSENCE_CLAIM = "UNCERTIFIED_ABSENCE_CLAIM"
UNCERTIFIED_EXTERNAL_GAP = "UNCERTIFIED_EXTERNAL_GAP"
UNCERTIFIED_LOW_QUALITY_SCAN = "UNCERTIFIED_LOW_QUALITY_SCAN"
UNCERTIFIED_VISUAL_GAP = "UNCERTIFIED_VISUAL_GAP"
UNCERTIFIED_COMPLETENESS_GAP = "UNCERTIFIED_COMPLETENESS_GAP"

_PASS_VERDICTS = frozenset({VERIFIED, CERTIFIED_WITH_REPAIR, ABSENT_CERTIFIED})

__all__ = [
    "FIREWALL_VERSION",
    "VERIFIED",
    "CERTIFIED_WITH_REPAIR",
    "ABSENT_CERTIFIED",
    "NEEDS_REVIEW",
    "REJECTED_UNGROUNDED",
    "REJECTED_NUMERIC_MISMATCH",
    "REJECTED_CURRENCY_MISMATCH",
    "REJECTED_NEGATION_FLIP",
    "REJECTED_ENTITY_MISMATCH",
    "REJECTED_STALE_OVERRIDE",
    "REJECTED_SUPERSEDED_BY_AMENDMENT",
    "REJECTED_STRUCK_TEXT",
    "REJECTED_ARITHMETIC_VIOLATION",
    "REJECTED_SUPERSEDED_RESTATEMENT",
    "REJECTED_SCALE_OR_UNIT_DRIFT",
    "REJECTED_TABLE_PROSE_DRIFT",
    "REJECTED_CARVE_OUT_OMITTED",
    "REJECTED_BASKET_CAP_BREACHED",
    "UNCERTIFIED_ABSENCE_CLAIM",
    "UNCERTIFIED_EXTERNAL_GAP",
    "UNCERTIFIED_LOW_QUALITY_SCAN",
    "UNCERTIFIED_VISUAL_GAP",
    "UNCERTIFIED_COMPLETENESS_GAP",
    "certify_external",
]

# ---------------------------------------------------------------------------
# Lexical helpers (generic English + structural refs; no domain vocabularies)
# ---------------------------------------------------------------------------

_NULL_TOKENS = frozenset({
    "", "null", "none", "n/a", "na", "nil", "absent", "not found",
    "not present", "no", "no match", "negative", "not applicable", "unknown",
})
_ABSENT_KINDS = frozenset({"absence", "absent", "null", "negative", "no", "none"})

_MONEY_RE = re.compile(
    r"[$€£¥]\s*([\d,]+(?:\.\d+)?)\s*(thousand|million|billion|trillion|[KMBT])?\b", re.I)
_MONEY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\s*([\d,]+(?:\.\d+)?)")
_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent|pct)(?![a-z])", re.I)
_DUR_RE = re.compile(
    r"(?:([a-z]+)\s*\(\s*(\d+)\s*\)|(\d+(?:\.\d+)?)|([a-z]+))\s+(day|week|month|year)s?\b", re.I)
_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\b", re.I)
_SYM_CODE = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY"}

_WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
_SCALE_MULT = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
    "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12,
}

_SEC_REF_RE = re.compile(
    r"\b(section|sections|sec\.?|secs\.?|article|articles|art\.?|clause|clauses|"
    r"exhibit|exhibits|schedule|schedules|appendix|appendices|annex|annexes|"
    r"addendum|attachment|item|items|part|parts|chapter|chapters|paragraph|para\.?|"
    r"table|tables)\s+(?:no\.?\s+)?"
    r"([IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*)"
    r"(?![A-Za-z0-9])", re.I)
_SEC_KIND_NORM = {
    "sections": "section", "sec": "section", "sec.": "section", "secs": "section",
    "secs.": "section", "articles": "article", "art": "article", "art.": "article",
    "clauses": "clause", "exhibits": "exhibit", "schedules": "schedule",
    "appendices": "appendix", "annexes": "annex", "items": "item", "parts": "part",
    "chapters": "chapter", "para": "paragraph", "para.": "paragraph", "tables": "table",
}
_SECT_SYM_RE = re.compile(r"§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:\([a-z0-9]{1,3}\))*)")
_QUOTE_RE = re.compile(r'["“]([^"”]{3,80})["”]')
_PARTY_RE = re.compile(r"\bParty\s+[A-Z0-9][\w.\-]*")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,8}\b")
_TITLE_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\-]*(?:\s+(?:of|for|the|and|[A-Z][A-Za-z0-9&.\-]*)){1,4})")
_TITLE_STOP = frozenset({
    "the", "this", "that", "these", "those", "section", "article", "clause",
    "exhibit", "schedule", "page", "table", "item", "part", "amendment",
})

_OVERRIDE_ACTIVE_RE = re.compile(
    r"(?i)\b(?:notwithstanding|supersedes?|overrid(?:es?|ing)|controls?\s+over|"
    r"prevails?\s+over|in\s+lieu\s+of)\b")
_OVERRIDE_DEFER_RE = re.compile(r"(?i)\b(?:subject\s+to|except\s+as|save\s+as)\b")
_OVERRIDE_CUE_RE = re.compile(
    r"(?i)\b(?:notwithstanding|supersedes?|overrid(?:es?|ing)|controls?\s+over|"
    r"prevails?\s+over|in\s+lieu\s+of|subject\s+to|except\s+as|save\s+as)\b")
_RESTATE_HEAD_RE = re.compile(
    r"(?i)\b(?:amendment|amended\s+and\s+restated|restatement|as\s+restated|"
    r"supersedes?\s+(?:and\s+replaces?\s+)?(?:in\s+its\s+entirety)?|"
    r"supplemental\s+(?:agreement|filing|instrument)|modification\s+(?:no\.?|#)?\s*\d+|"
    r"(?:first|second|third|fourth|fifth|1st|2nd|3rd|\d+th)\s+amendment)\b")
_WAIVER_RE = re.compile(r"(?i)\b(?:waiv\w*|temporar\w*|suspend\w*|forbear\w*)\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")

_CONTENT_STOP = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "has", "have", "was", "were", "been", "from", "they", "who",
    "which", "their", "there", "with", "that", "this", "these", "those",
    "into", "upon", "under", "over", "such", "than", "then", "also",
    "other", "each", "between", "through", "during", "before", "after",
    "above", "below", "herein", "thereof", "hereby", "shall", "will",
    "must", "may", "should", "could", "would", "might", "done", "does",
    "did", "its", "his", "her", "him", "she", "our", "out", "one", "two",
    "per", "via", "section", "page", "pages", "pursuant",
    "including", "without", "within",
})
_NEITHER_RE = re.compile(r"(?i)\b(?:neither|nor|never|cannot|can\s+not)\b")


def _norm_ws(s: Any) -> str:
    return " ".join(str(s or "").split())


def _figures(text: str) -> dict[str, set[float]]:
    """Canonical money/pct/duration figures (short-scale aware: $50M)."""
    money: set[float] = set()
    for m in _MONEY_RE.finditer(text or ""):
        try:
            num = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        mult = _SCALE_MULT.get((m.group(2) or "").lower(), 1.0)
        money.add(round(num * mult, 2))
    for m in _MONEY_CODE_RE.finditer(text or ""):
        try:
            money.add(round(float(m.group(2).replace(",", "")), 2))
        except ValueError:
            pass
    pct: set[float] = set()
    for m in _PCT_RE.finditer(text or ""):
        try:
            pct.add(round(float(m.group(1)), 4))
        except ValueError:
            pass
    dur: set[float] = set()
    for m in _DUR_RE.finditer(text or ""):
        raw_n = m.group(2) or m.group(3)
        if raw_n:
            try:
                n = float(raw_n)
            except ValueError:
                continue
        else:
            wn = (m.group(1) or m.group(4) or "").lower()
            n = float(_WORD_NUMS.get(wn, -1))
        if n >= 0:
            dur.add(round(n * _UNIT_DAYS[m.group(5).lower()], 2))
    return {"money": money, "pct": pct, "dur": dur}


def _plain_numbers(text: str) -> set[float]:
    folded = re.sub(
        r"[A-Za-z]+",
        lambda m: str(_WORD_NUMS[m.group(0).lower()]) if m.group(0).lower() in _WORD_NUMS else m.group(0),
        text or "",
    )
    out: set[float] = set()
    for m in _NUM_RE.finditer(folded):
        try:
            out.add(round(float(m.group(0).replace(",", "")), 6))
        except ValueError:
            pass
    return out


def _detect_currencies(text: str) -> set[str]:
    found: set[str] = set()
    for sym, code in _SYM_CODE.items():
        if sym in (text or ""):
            found.add(code)
    for m in _CODE_RE.finditer(text or ""):
        found.add(m.group(1).upper())
    return found


def _pol2(text: str) -> str:
    """Deontic polarity extended with neither/nor/never negatives."""
    if _NEITHER_RE.search(text or ""):
        return "negative"
    return _polarity(text or "")


_STEM_SUFFIXES = ("ments", "ment", "ings", "ing", "ions", "ion", "tion", "sion", "ed", "es", "s")


def _stem(tok: str) -> str:
    for suf in _STEM_SUFFIXES:
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {
        _stem(t) for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if t not in _CONTENT_STOP and not t.isdigit()
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _explicit_entities(text: str) -> set[str]:
    """Quoted terms, Party-X, section refs, acronyms (no Title-Case phrases)."""
    out: set[str] = set()
    s = text or ""
    for m in _QUOTE_RE.finditer(s):
        t = _norm_ws(m.group(1))
        if len(t) >= 3:
            out.add(t.lower())
    for m in _PARTY_RE.finditer(s):
        out.add(_norm_ws(m.group(0)).lower())
    for m in _SEC_REF_RE.finditer(s):
        kind = _SEC_KIND_NORM.get(m.group(1).lower(), m.group(1).lower())
        out.add(f"{kind} {m.group(2).lower().rstrip('.')}")
    for m in _SECT_SYM_RE.finditer(s):
        out.add(f"§ {m.group(1).lower()}")
    for m in _ACRONYM_RE.finditer(s):
        if m.group(0) not in {"US", "UK", "EU", "LLC", "INC", "NO", "CO", "LTD", "PLC",
                              "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "CNY", "INR"}:
            out.add(m.group(0).lower())
    return out


def _title_entities(text: str) -> set[str]:
    """Bare Title-Case phrases (noisy: summary phrases, sentence starts)."""
    out: set[str] = set()
    for m in _TITLE_PHRASE_RE.finditer(text or ""):
        phrase = _norm_ws(m.group(1))
        toks = phrase.split()
        if len(toks) < 2 or len(phrase) < 5:
            continue
        if toks[0].lower() in _TITLE_STOP:
            continue
        ups = sum(1 for t in toks if t[:1].isupper())
        if ups >= 2:
            out.add(phrase.lower())
    return out


def _entities(text: str) -> set[str]:
    """Quoted terms, Party-X, section refs, acronyms, Title-Case phrases."""
    return _explicit_entities(text) | _title_entities(text)


def _section_cores(text: str) -> set[str]:
    """Normalized ``kind:token`` section identities for override/patch matching."""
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
    # Bare-token fallback: "Section 8.2" id text contains the same token.
    low = _norm_ws(canon_id).lower()
    for core in cores:
        tok = core.partition(":")[2]
        if tok and re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low):
            return True
    return False


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s and s.strip()]


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

def _normalize_corpus(docs: Any) -> list[dict[str, Any]]:
    """Accept Document | CorpusGraph | {id: Document} | sequence of Document/tuple/dict."""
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
        seen = set()
        for e in norm:
            if e["doc_id"] in seen:
                raise ValueError(f"duplicate doc_id in corpus: {e['doc_id']!r}")
            seen.add(e["doc_id"])
        return norm
    raise ValueError(f"docs must be a Document, CorpusGraph, dict, or sequence; got {type(docs).__name__}")


def _normalize_claims(claims: Any) -> list[dict[str, Any]]:
    if claims is None:
        return []
    if isinstance(claims, dict):
        if isinstance(claims.get("claims"), list):
            return _normalize_claims(claims["claims"])
        claims = [claims]
    if not isinstance(claims, (list, tuple)):
        raise ValueError(f"claims must be a list of dicts, got {type(claims).__name__}")
    out: list[dict[str, Any]] = []
    for i, c in enumerate(claims):
        if not isinstance(c, dict):
            raise ValueError(f"claim {i} must be a dict, got {type(c).__name__}")
        item = dict(c)
        item.setdefault("claim_id", c.get("id", f"claim_{i}"))
        item["claim_id"] = str(item["claim_id"])
        out.append(item)
    return out


def _claim_spans(claim: dict[str, Any]) -> list[str]:
    spans: list[str] = []
    for key in ("verbatim", "quote", "quotes", "span", "spans"):
        raw = claim.get(key)
        if isinstance(raw, str) and raw.strip():
            spans.append(" ".join(raw.split()))
        elif isinstance(raw, (list, tuple)):
            for s in raw:
                if isinstance(s, str) and s.strip():
                    spans.append(" ".join(s.split()))
    # Dedupe, preserve order.
    return list(dict.fromkeys(spans))


def _claim_value_str(claim: dict[str, Any]) -> str:
    v = claim.get("value", None)
    if v is None or isinstance(v, bool):
        return ""
    if isinstance(v, (int, float)):
        return str(v)
    return _norm_ws(v)


def _is_answer_label(value: Any) -> bool:
    """Short 'No'/'null' answer labels (not corpus-absence assertions by themselves)."""
    if value is None or value is False:
        return True
    if not isinstance(value, str):
        return False
    return value.strip().strip(".'\"").lower() in _NULL_TOKENS


def _is_absence_claim(claim: dict[str, Any]) -> bool:
    """Bare null/absent assertions route to surface accounting (Leg 34)."""
    if claim.get("absent") is True:
        return True
    kind = str(claim.get("kind", claim.get("type", ""))).strip().lower()
    if kind in _ABSENT_KINDS:
        return True
    spans = _claim_spans(claim)
    v = claim.get("value", None)
    if v is None and not spans:
        return True
    if isinstance(v, str) and _is_answer_label(v) and not spans:
        return True
    return False


def _claim_field(claim: dict[str, Any]) -> str:
    for key in ("field", "predicate_id", "name"):
        if isinstance(claim.get(key), str) and claim[key].strip():
            return claim[key].strip()
    return claim.get("claim_id", "claim")


# ---------------------------------------------------------------------------
# L1 — Grounding lock
# ---------------------------------------------------------------------------

def _window_for(doc: Document, page_number: int | None, needle: str, radius: int = 260) -> str:
    pages = doc.pages or []
    page = None
    for p in pages:
        if int(getattr(p, "number", -1)) == int(page_number or -1):
            page = p
            break
    if page is None and pages:
        page = pages[0]
    text = (page.text or "") if page is not None else ""
    if not text:
        return ""
    low, target = text.lower(), grounding.normalize_text_for_matching(needle or "")
    idx = low.find((needle or "").lower().strip()[:60]) if needle else -1
    if idx < 0 and target:
        # Fall back to first long token of the needle.
        toks = [t for t in target.split() if len(t) >= 6]
        for t in toks[:4]:
            idx = low.find(t)
            if idx >= 0:
                break
    if idx < 0:
        return text[: 2 * radius].strip()
    return text[max(0, idx - radius): idx + len(needle or "") + radius].strip()


def _locate_span(span: str, corpus: list[dict[str, Any]],
                 claimed_doc_id: str | None = None,
                 claimed_page: int | None = None) -> dict[str, Any] | None:
    ordered = sorted(corpus, key=lambda e: 0 if e["doc_id"] == claimed_doc_id else 1)
    if claimed_page is not None:
        for entry in ordered:
            subset = [p for p in (entry["doc"].pages or [])
                      if int(getattr(p, "number", -1)) == int(claimed_page)]
            if subset:
                hit = grounding.locate(span, subset, exact=True)
                if hit:
                    return {"doc_id": entry["doc_id"], "page_number": int(hit["page_number"]),
                            "snippet": hit.get("snippet", span[:160])}
    for entry in ordered:
        hit = grounding.locate(span, entry["doc"].pages, exact=True)
        if hit:
            return {"doc_id": entry["doc_id"], "page_number": int(hit["page_number"]),
                    "snippet": hit.get("snippet", span[:160])}
    return None


def _locate_ocr(span: str, corpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in corpus:
        pages = entry["doc"].pages or []
        if not any(bool(getattr(p, "ocr", False)) for p in pages):
            continue
        hit = grounding.locate(span, pages, exact=True, ocr_tolerant=True)
        if hit:
            by_num = {int(getattr(p, "number", i)): p for i, p in enumerate(pages)}
            pg = by_num.get(int(hit["page_number"]))
            if pg is not None and bool(getattr(pg, "ocr", False)):
                return {"doc_id": entry["doc_id"], "page_number": int(hit["page_number"]),
                        "snippet": hit.get("snippet", span[:160])}
    return None


def _paraphrase_search(span: str, value_str: str, corpus: list[dict[str, Any]],
                       full_texts: dict[str, str]) -> dict[str, Any]:
    """Paraphrase-tolerant repair: same figures + polarity + topic, or a
    high-overlap numeric/polarity conflict (drift evidence)."""
    claim_text = f"{value_str} {span}".strip()
    claim_figs = _figures(claim_text)
    claim_toks = _content_tokens(claim_text)
    claim_pol = _pol2(claim_text)
    has_figs = any(claim_figs.values())
    best: dict[str, Any] | None = None
    conflict: dict[str, Any] | None = None
    for entry in corpus:
        did = entry["doc_id"]
        for page in entry["doc"].pages or []:
            for sent in _sentences(page.text or ""):
                if len(sent) < 12:
                    continue
                sent_figs = _figures(sent)
                fig_conflict = False
                fig_shared = False
                for kind in ("money", "pct", "dur"):
                    if not claim_figs[kind]:
                        continue
                    if sent_figs[kind] & claim_figs[kind]:
                        fig_shared = True
                    elif sent_figs[kind]:
                        fig_conflict = True
                sent_toks = _content_tokens(sent)
                overlap = _jaccard(claim_toks, sent_toks)
                sent_pol = _pol2(sent)
                pol_conflict = (
                    claim_pol in ("negative", "positive")
                    and sent_pol in ("negative", "positive")
                    and claim_pol != sent_pol
                )
                if (fig_conflict or pol_conflict) and overlap >= 0.35:
                    cand = {"doc_id": did, "page_number": int(getattr(page, "number", 1)),
                            "snippet": sent[:300],
                            "kind": "numeric" if fig_conflict else "polarity",
                            "overlap": round(overlap, 3)}
                    if conflict is None or overlap > conflict["overlap"]:
                        conflict = cand
                    continue
                if fig_conflict or pol_conflict:
                    continue
                if has_figs and not fig_shared:
                    continue
                floor = 0.45 if has_figs else 0.70
                if len(claim_toks) <= 3:
                    floor = 0.60 if has_figs else 0.80
                if overlap >= floor:
                    cand = {"doc_id": did, "page_number": int(getattr(page, "number", 1)),
                            "snippet": sent[:300], "overlap": round(overlap, 3)}
                    if best is None or overlap > best["overlap"]:
                        best = cand
    _ = full_texts
    return {"best": best, "conflict": conflict}


def _l1_verify(claim: dict[str, Any], corpus: list[dict[str, Any]],
               full_texts: dict[str, str], corpus_blob: str) -> dict[str, Any]:
    """L1: exact grounding + parity. Returns status dict (fail-fast codes)."""
    spans = _claim_spans(claim)
    value_str = _claim_value_str(claim)
    claimed_doc = claim.get("doc_id", claim.get("doc"))
    claimed_doc = str(claimed_doc) if claimed_doc else None
    claimed_page = claim.get("page_number", claim.get("page"))
    try:
        claimed_page = int(claimed_page) if claimed_page is not None else None
    except (TypeError, ValueError):
        claimed_page = None
    label_only = _is_answer_label(claim.get("value", None))

    if not spans:
        # Bare scalar value: ground the value text itself.
        if not value_str:
            return {"status": "absence", "code": UNCERTIFIED_ABSENCE_CLAIM}
        hit = _locate_span(value_str, corpus, claimed_doc, claimed_page)
        if hit is not None:
            repaired = (
                (claimed_doc is not None and hit["doc_id"] != claimed_doc)
                or (claimed_page is not None and hit["page_number"] != claimed_page)
                or True  # missing quote repaired from value text
            )
            doc = next(e["doc"] for e in corpus if e["doc_id"] == hit["doc_id"])
            window = _window_for(doc, hit["page_number"], value_str)
            out = {"status": "repaired" if repaired else "grounded",
                   "doc_id": hit["doc_id"], "page_number": hit["page_number"],
                   "snippet": hit["snippet"], "window": window, "spans": [],
                   "repair": "missing_quote_from_value"}
            par = _parity_checks(claim, value_str, "", window, corpus_blob, label_only=True)
            if par is not None:
                return par
            return out
        figs = _figures(value_str)
        if any(figs.values()):
            rep = _paraphrase_search("", value_str, corpus, full_texts)
            if rep["best"] is not None:
                b = rep["best"]
                doc = next(e["doc"] for e in corpus if e["doc_id"] == b["doc_id"])
                out = {"status": "repaired", "doc_id": b["doc_id"],
                       "page_number": b["page_number"], "snippet": b["snippet"],
                       "window": b["snippet"], "spans": [],
                       "repair": "missing_quote_canonical_value"}
                par = _parity_checks(claim, value_str, "", b["snippet"], corpus_blob, label_only=True)
                if par is not None:
                    return par
                return out
            if rep["conflict"] is not None and rep["conflict"]["kind"] == "numeric":
                return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                        "reason": f"value {value_str!r} contradicts grounded figure: {rep['conflict']['snippet']!r}",
                        "evidence": rep["conflict"], "layer": "L1"}
            blob_figs = _figures(corpus_blob)
            if any(figs[k] and blob_figs[k] and figs[k].isdisjoint(blob_figs[k]) for k in figs):
                return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                        "reason": f"value figures {value_str!r} contradict corpus figures of the same kind",
                        "evidence": {"value": value_str[:200]}, "layer": "L1"}
        return {"status": "fail", "code": REJECTED_UNGROUNDED,
                "reason": f"value {value_str!r} has no verbatim and matches no corpus text",
                "evidence": {"value": value_str[:200]}, "layer": "L1"}

    hits: list[dict[str, Any]] = []
    for span in spans:
        hit = _locate_span(span, corpus, claimed_doc, claimed_page)
        if hit is not None:
            hits.append({**hit, "span": span[:200], "mode": "exact"})
            continue
        ocr = _locate_ocr(span, corpus)
        if ocr is not None:
            hits.append({**ocr, "span": span[:200], "mode": "ocr_quarantine"})
            continue
        rep = _paraphrase_search(span, value_str, corpus, full_texts)
        if rep["conflict"] is not None and rep["conflict"]["kind"] == "numeric":
            return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                    "reason": f"quote figures contradict grounded text: {rep['conflict']['snippet']!r}",
                    "evidence": {**rep["conflict"], "span": span[:200]}, "layer": "L1"}
        if rep["conflict"] is not None and rep["conflict"]["kind"] == "polarity":
            return {"status": "fail", "code": REJECTED_NEGATION_FLIP,
                    "reason": f"quote polarity contradicts grounded text: {rep['conflict']['snippet']!r}",
                    "evidence": {**rep["conflict"], "span": span[:200]}, "layer": "L1"}
        if rep["best"] is not None:
            hits.append({**rep["best"], "span": span[:200], "mode": "paraphrase"})
            continue
        return {"status": "fail", "code": REJECTED_UNGROUNDED,
                "reason": f"quote matches no corpus text exactly or by value-preserving paraphrase: {span[:160]!r}",
                "evidence": {"span": span[:200]}, "layer": "L1"}

    first = hits[0]
    doc = next(e["doc"] for e in corpus if e["doc_id"] == first["doc_id"])
    if first["mode"] == "exact":
        window = _window_for(doc, first["page_number"], spans[0])
    else:
        window = first.get("snippet", "")
    repaired = (
        any(h["mode"] != "exact" for h in hits)
        or (claimed_doc is not None and first["doc_id"] != claimed_doc)
        or (claimed_page is not None and first["page_number"] != claimed_page)
        or len({h["doc_id"] for h in hits}) > 1
    )
    repair_kind = None
    if any(h["mode"] == "ocr_quarantine" for h in hits):
        repair_kind = "homoglyph_quarantine"
    elif any(h["mode"] == "paraphrase" for h in hits):
        repair_kind = "value_preserving_paraphrase"
    elif claimed_doc is not None and first["doc_id"] != claimed_doc:
        repair_kind = "wrong_doc_repair"
    elif claimed_page is not None and first["page_number"] != claimed_page:
        repair_kind = "wrong_page_repair"
    out = {"status": "repaired" if repaired else "grounded",
           "doc_id": first["doc_id"], "page_number": first["page_number"],
           "snippet": first.get("snippet", spans[0][:160]), "window": window,
           "spans": spans, "hits": hits}
    if repair_kind:
        out["repair"] = repair_kind
    # Parity: value-vs-source always (unless answer label); span-vs-source on repair.
    # Negation compares against the grounded sentence (local); figures keep the wide window.
    local = _local_sentence(doc, first["page_number"], spans[0], window)
    par = _parity_checks(claim, value_str, "" if label_only else " ".join(spans),
                         window, corpus_blob, label_only=label_only,
                         check_spans=any(h["mode"] != "exact" for h in hits),
                         local=local)
    if par is not None:
        return par
    return out


def _local_sentence(doc: Document, page_number: int, span: str, window: str) -> str:
    """Grounded sentence containing the span (negation scope).

    Both sides are whitespace-normalized before matching: extracted spans
    collapse newlines/indentation to single spaces, while page text keeps
    the raw ``\\n`` layout, so a raw substring test misses multiline spans
    and falls back to the whole window.
    """
    key = _norm_ws(span).lower()[:60]
    if key:
        for p in doc.pages or []:
            if int(getattr(p, "number", -1)) != int(page_number):
                continue
            for sent in _sentences(p.text or ""):
                if key in _norm_ws(sent).lower():
                    return sent
            break
        # Page lookup missed (page drift / span across sentences): narrow
        # the window to its sentence containing the span instead of
        # treating the whole window as the negation scope.
        for sent in _sentences(window or ""):
            if key in _norm_ws(sent).lower():
                return sent
    return (window or "")[:500]


def _parity_checks(claim: dict[str, Any], value_str: str, span_text: str,
                   window: str, corpus_blob: str, *, label_only: bool,
                   check_spans: bool = True, local: str | None = None) -> dict[str, Any] | None:
    """Numeric/currency/negation/entity parity; None when all pass."""
    win_figs = _figures(window)
    # -- numeric: claim value figures must intersect source figures --
    if not label_only and value_str:
        val_figs = _figures(value_str)
        for kind in ("money", "pct", "dur"):
            if val_figs[kind] and win_figs[kind] and not (val_figs[kind] & win_figs[kind]):
                return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                        "reason": f"value {kind} {sorted(val_figs[kind])} contradicts source {sorted(win_figs[kind])}",
                        "evidence": {"value": value_str[:200], "snippet": window[:300]}, "layer": "L1"}
            if val_figs[kind] and not win_figs[kind]:
                # Scalar value with figures but a figure-less window: the value
                # must still exist somewhere in the corpus (drift guard).
                blob_figs = _figures(corpus_blob)
                if not (val_figs[kind] & blob_figs[kind]):
                    return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                            "reason": f"value {kind} {sorted(val_figs[kind])} appears nowhere in the corpus",
                            "evidence": {"value": value_str[:200]}, "layer": "L1"}
        # Scalar-typed values must canonically match the window figure.
        ck, cv = _canon_scalar(value_str)
        if ck in ("money", "pct", "dur"):
            want = {float(cv)} if isinstance(cv, (int, float)) else set()
            if want and win_figs.get(ck) and not (want & win_figs[ck]):
                # Tolerance: money rounds to cents already; dur/pct exact.
                if not any(abs(a - b) <= 1e-6 for a in want for b in win_figs[ck]):
                    return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                            "reason": f"scalar value {value_str!r} != source {ck} {sorted(win_figs[ck])}",
                            "evidence": {"value": value_str[:200], "snippet": window[:300]}, "layer": "L1"}
    if check_spans and span_text:
        span_figs = _figures(span_text)
        for kind in ("money", "pct", "dur"):
            if span_figs[kind] and win_figs[kind] and not (span_figs[kind] & win_figs[kind]):
                return {"status": "fail", "code": REJECTED_NUMERIC_MISMATCH,
                        "reason": f"quote {kind} {sorted(span_figs[kind])} contradicts source {sorted(win_figs[kind])}",
                        "evidence": {"snippet": window[:300]}, "layer": "L1"}
    # -- currency --
    if not label_only and value_str:
        cur_v = _detect_currencies(value_str)
        cur_w = _detect_currencies(window)
        if cur_v and cur_w and cur_v.isdisjoint(cur_w):
            return {"status": "fail", "code": REJECTED_CURRENCY_MISMATCH,
                    "reason": f"value currency {sorted(cur_v)} contradicts source {sorted(cur_w)}",
                    "evidence": {"value": value_str[:200], "snippet": window[:300]}, "layer": "L1"}
    if check_spans and span_text:
        cur_s = _detect_currencies(span_text)
        cur_w = _detect_currencies(window)
        if cur_s and cur_w and cur_s.isdisjoint(cur_w):
            return {"status": "fail", "code": REJECTED_CURRENCY_MISMATCH,
                    "reason": f"quote currency {sorted(cur_s)} contradicts source {sorted(cur_w)}",
                    "evidence": {"snippet": window[:300]}, "layer": "L1"}
    # -- negation / deontic polarity (grounded-sentence scope; cross-section
    # contradictions belong to L2 composition, not L1 parity). Only a
    # deontic polarity inversion flips: a summary that merely omits a
    # benign qualifier ("without offset or deduction") keeps the source
    # polarity, however many raw negators the grounded sentence carries. --
    scope = local or window
    if not label_only and value_str and len(value_str.split()) >= 2:
        pv, pw = _pol2(value_str), _pol2(scope)
        if pv in ("negative", "positive") and pw in ("negative", "positive") and pv != pw:
            return {"status": "fail", "code": REJECTED_NEGATION_FLIP,
                    "reason": f"value polarity {pv} contradicts source polarity {pw}",
                    "evidence": {"value": value_str[:200], "snippet": scope[:300]}, "layer": "L1"}
    # -- entity: claimed identifiers must exist somewhere in the corpus.
    # Value and quote run separately: concatenating them invents phantom
    # cross-boundary Title-Case phrases. Bare title phrases reject only
    # when wholly novel (no content token in the corpus); summary phrases
    # built from source words pass. --
    if span_text or (value_str and not label_only):
        blob_low = corpus_blob.lower()
        for ent in _explicit_entities(value_str) | _explicit_entities(span_text):
            if ent not in blob_low:
                return {"status": "fail", "code": REJECTED_ENTITY_MISMATCH,
                        "reason": f"claimed entity {ent!r} appears nowhere in the corpus",
                        "evidence": {"entity": ent}, "layer": "L1"}
        titles = {e for e in _title_entities(value_str) | _title_entities(span_text)
                  if e not in blob_low}
        if titles:
            blob_toks = _content_tokens(corpus_blob)
            for ent in sorted(titles):
                if _content_tokens(ent) & blob_toks:
                    continue
                return {"status": "fail", "code": REJECTED_ENTITY_MISMATCH,
                        "reason": f"claimed entity {ent!r} appears nowhere in the corpus",
                        "evidence": {"entity": ent}, "layer": "L1"}
    _ = claim
    return None


# ---------------------------------------------------------------------------
# L2 — Composition & redline radar
# ---------------------------------------------------------------------------

def _node_body(graph: Any, canon_id: str) -> str:
    try:
        node = (graph.nodes_by_canon or {}).get(_canon_nid(canon_id or ""))
    except Exception:
        return ""
    if node is None:
        return ""
    try:
        body = node.full_body() or ""
    except Exception:
        body = getattr(node, "body", "") or ""
    title = getattr(node, "title", "") or ""
    return f"{title} {body}".strip()


def _relevant_conflict(value_str: str, window: str, challenger: str) -> bool:
    """True when challenger text plausibly contradicts the claim on figures,
    polarity, or shared topic (same subject matter)."""
    if not challenger or len(challenger) < 8:
        return False
    chal_figs = _figures(challenger)
    for kind in ("money", "pct", "dur"):
        claim_figs = _figures(f"{value_str} {window}")
        if chal_figs[kind] and claim_figs[kind] and chal_figs[kind].isdisjoint(claim_figs[kind]):
            return True
    pc, pw = _pol2(challenger), _pol2(f"{value_str} {window}")
    if pc in ("negative", "positive") and pw in ("negative", "positive") and pc != pw:
        return True
    shared = _content_tokens(challenger) & _content_tokens(f"{value_str} {window}")
    if len(shared) >= 3:
        return True
    if _entities(challenger) & _entities(f"{value_str} {window}") and len(shared) >= 1:
        return True
    return False


def _claim_node_canon(doc: Document, span: str) -> str:
    try:
        from .layout.tree import build_tree, find_node_for_span
    except Exception:
        return ""
    try:
        nodes = find_node_for_span(build_tree(doc), span)
    except Exception:
        return ""
    return _canon_nid(nodes[0].id) if nodes else ""


_GLOBAL_OVERRIDE_RE = re.compile(
    r"(?i)\bnotwithstanding\s+anything(?:\s+else)?\s+to\s+the\s+contrary\b")


def _text_override_hits(full_text: str, cores: set[str]) -> list[str]:
    """Regex fallback: override sentences citing the claim's sections (works
    even when the section tree has no matching heading nodes). Global
    'notwithstanding anything' sentences apply to every section."""
    hits: list[str] = []
    for sent in _sentences(full_text or ""):
        if len(sent) < 20 or not _OVERRIDE_CUE_RE.search(sent):
            continue
        if _GLOBAL_OVERRIDE_RE.search(sent):
            hits.append(sent)
        elif cores and (_section_cores(sent) & cores or any(
            _sec_match(sent, {c}) for c in cores
        )):
            hits.append(sent)
    return hits[:8]

def _heading_cores(sent: str) -> set[str]:
    """Section cores when *sent* is a short heading line, else empty."""
    s = _norm_ws(sent)
    if not s or len(s) > 90:
        return set()
    m = _SEC_REF_RE.match(s) or _SECT_SYM_RE.match(s)
    if not m:
        return set()
    rest = s[m.end():].strip()
    if rest and rest[0].islower() and rest.split(" ", 1)[0] not in {
            "of", "for", "the", "and"}:
        return set()  # body sentence opening with a reference, not a heading
    return _section_cores(s[: m.end()])


def _sentence_owners(sents: list[str]) -> list[set[str]]:
    """Owning-section cores per sentence (nearest preceding heading)."""
    owners: list[set[str]] = []
    cur: set[str] = set()
    for s in sents or []:
        h = _heading_cores(s)
        if h:
            cur = h
        owners.append(set(cur))
    return owners


def _span_owner_cores(sents: list[str], owners: list[set[str]],
                      spans: list[str]) -> set[str]:
    """Section cores owning the cited span(s). Window cores span the whole
    page, so ownership comes from the span's own sentence instead."""
    out: set[str] = set()
    for span in spans or []:
        nspan = _norm_ws(span).lower()
        if len(nspan) < 4:
            continue
        for i, s in enumerate(sents or []):
            ns = _norm_ws(s).lower()
            if nspan in ns or ns.strip(".") in nspan:
                if i < len(owners):
                    out |= owners[i]
                break
        else:
            out |= _heading_cores(span)
    return out


def _cores_overlap(a: set[str], b: set[str]) -> bool:
    return bool(a & b) or any(_sec_match(x, b) for x in a)


def _deferral_targets(sent: str) -> set[str]:
    """Sections a deferral cue points to (the refs following the cue)."""
    m = _OVERRIDE_DEFER_RE.search(sent or "")
    return _section_cores(sent[m.end():]) if m else _section_cores(sent)


def _genuine_conflict(value_str: str, claim_text: str, challenger: str) -> bool:
    chal_figs, claim_figs = _figures(challenger), _figures(claim_text)
    for kind in ("money", "pct", "dur"):
        if chal_figs[kind] and claim_figs[kind] and chal_figs[kind].isdisjoint(claim_figs[kind]):
            return True
    pc, pw = _pol2(challenger), _pol2(value_str)
    return pc in ("negative", "positive") and pw in ("negative", "positive") and pc != pw


def _deferral_conflict(value_str: str, spans: list[str], challenger: str,
                       citing_sent: str) -> bool:
    """True when a claim grounded in the *citing* section contradicts the
    deferral target's terms. A deferral ("subject to" / "except as provided
    in" X) weakens the citing section, never X itself; target terms already
    incorporated in the claim value do not conflict."""
    claim_text = f"{value_str} {' '.join(spans or [])}"
    if _genuine_conflict(value_str, claim_text, challenger):
        return True
    chal_toks = _content_tokens(challenger)
    distinctive = chal_toks - _content_tokens(citing_sent)
    if distinctive and len(distinctive & _content_tokens(value_str)) >= min(2, len(distinctive)):
        return False
    return bool(chal_toks & _content_tokens(claim_text))


def _l2_verify(claim: dict[str, Any], ground: dict[str, Any],
               corpus: list[dict[str, Any]], graphs: dict[str, Any],
               corpus_graph: Any, full_texts: dict[str, str],
               order_ids: list[str], spec: PredicateSpec | None) -> dict[str, Any] | None:
    """L2 checks; returns a failure dict or None when the claim survives."""
    doc_id = ground["doc_id"]
    doc = next(e["doc"] for e in corpus if e["doc_id"] == doc_id)
    page = int(ground.get("page_number") or 1)
    spans: list[str] = ground.get("spans") or []
    window = ground.get("window", "")
    value_str = _claim_value_str(claim)
    cited = f"{value_str} {' '.join(spans)} {window}"
    cores = _section_cores(cited)
    aware = bool(_OVERRIDE_CUE_RE.search(f"{value_str} {' '.join(spans)}"))
    graph = graphs.get(doc_id)

    # -- struck ink: the cited occurrence must not sit under redline ink --
    try:
        sidx = _struck._get_struck_index(doc)
    except Exception:
        sidx = {}
    # Bare-value claims carry no spans (repaired from value text); their
    # grounded snippet is the cited occurrence, so check it too instead
    # of skipping the struck-ink gate whenever spans == [].
    check_texts = spans or ([ground["snippet"], _local_sentence(doc, page, ground["snippet"], window)] if ground.get("snippet") else [])
    if sidx and check_texts:
        for span in check_texts:
            try:
                norm = _struck._norm_ws_lower(span)
                toks = _struck._tok_set(norm)
                if _struck._occurrence_struck(page, None, norm, toks, sidx):
                    return {"status": "fail", "code": REJECTED_STRUCK_TEXT,
                            "reason": f"cited quote on p.{page} sits under struck-through ink",
                            "evidence": {"doc_id": doc_id, "page_number": page,
                                         "span": span[:200]}, "layer": "L2"}
                if _struck._span_is_struck(doc, span, struck_index=sidx):
                    return {"status": "fail", "code": REJECTED_STRUCK_TEXT,
                            "reason": "cited quote is struck-through redline text",
                            "evidence": {"doc_id": doc_id, "span": span[:200]}, "layer": "L2"}
            except Exception:
                continue

    if not aware:
        _all_sents = _sentences(full_texts.get(doc_id, ""))
        _all_owners = _sentence_owners(_all_sents)
        owning = _span_owner_cores(_all_sents, _all_owners, spans)
        # -- intra-doc overrides (graph edges) --
        if graph is not None:
            try:
                incoming = graph.incoming_overrides or {}
            except Exception:
                incoming = {}
            for tcanon, edges in incoming.items():
                for edge in edges or []:
                    _verb = getattr(edge, "verbatim", "") or ""
                    if _OVERRIDE_DEFER_RE.search(_verb) and not _OVERRIDE_ACTIVE_RE.search(_verb):
                        continue  # deferral weakens the citing section, not its target
                    if owning and _sec_match(getattr(edge, "source_id", ""), owning):
                        continue  # claim grounded in the controlling section itself
                    if any(_norm_ws(s) and _norm_ws(s).lower() in _norm_ws(_verb).lower()
                           for s in spans):
                        continue  # the override IS the cited text
                    if not (_sec_match(getattr(edge, "target_id", "") or tcanon, cores)
                            or (not cores and _claim_node_canon(doc, spans[0] if spans else window[:200])
                                and _canon_nid(getattr(edge, "target_id", "")) == _claim_node_canon(
                                    doc, spans[0] if spans else window[:200]))):
                        continue
                    challenger = f"{getattr(edge, 'verbatim', '')} {_node_body(graph, getattr(edge, 'source_id', ''))}"
                    if _relevant_conflict(value_str, window, challenger):
                        return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                                "reason": f"Section overridden by {getattr(edge, 'source_id', '?')}: "
                                          f"{getattr(edge, 'verbatim', '')[:160]!r}",
                                "evidence": {"doc_id": doc_id,
                                             "override_page": int(getattr(edge, "page_number", 0) or 0),
                                             "override_verbatim": getattr(edge, "verbatim", "")[:300]},
                                "layer": "L2"}
            # -- outgoing defer edges ("subject to X": claim must respect X) --
            try:
                outgoing = graph.outgoing or {}
            except Exception:
                outgoing = {}
            claim_canon = ""
            if not cores and spans:
                claim_canon = _claim_node_canon(doc, spans[0])
            for scanon, edges in outgoing.items():
                if owning:
                    if not _sec_match(scanon, owning):
                        continue
                elif cores and not _sec_match(scanon, cores):
                    continue
                elif not cores and claim_canon and _canon_nid(scanon) != claim_canon:
                    continue
                elif not cores and not claim_canon:
                    continue
                for edge in edges or []:
                    if getattr(edge, "kind", "") != "override":
                        continue
                    _verb = getattr(edge, "verbatim", "") or ""
                    _is_defer = bool(_OVERRIDE_DEFER_RE.search(_verb))
                    if _OVERRIDE_ACTIVE_RE.search(_verb) and not (
                            _is_defer and _sec_match(getattr(edge, "target_id", ""),
                                                     _deferral_targets(_verb))):
                        continue  # active overrides handled via incoming edges
                    if owning and _sec_match(getattr(edge, "target_id", ""), owning):
                        continue  # claim grounded in the deferral target section
                    challenger = f"{_verb} {_node_body(graph, getattr(edge, 'target_id', ''))}"
                    if _is_defer and not owning:
                        _conflict = _genuine_conflict(
                            value_str, f"{value_str} {' '.join(spans)}", challenger)
                    elif _is_defer:
                        _conflict = _deferral_conflict(value_str, spans, challenger, _verb)
                    else:
                        _conflict = _relevant_conflict(value_str, window, challenger)
                    if _conflict:
                        return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                                "reason": f"Claim ignores deferral to {getattr(edge, 'target_id', '?')}: "
                                          f"{getattr(edge, 'verbatim', '')[:160]!r}",
                                "evidence": {"doc_id": doc_id,
                                             "override_verbatim": getattr(edge, "verbatim", "")[:300]},
                                "layer": "L2"}
            # -- global overrides --
            try:
                globals_ = graph.global_overrides or []
            except Exception:
                globals_ = []
            for node_id, gpage, gverb in globals_:
                if any(_norm_ws(s) and _norm_ws(s).lower() in _norm_ws(gverb).lower()
                       for s in spans):
                    continue  # the global override IS the cited text
                challenger = f"{gverb} {_node_body(graph, node_id)}"
                if _relevant_conflict(value_str, window, challenger):
                    return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                            "reason": f"Claim ignores global override: {gverb[:160]!r}",
                            "evidence": {"doc_id": doc_id, "override_page": int(gpage or 0),
                                         "override_verbatim": gverb[:300]}, "layer": "L2"}
        # -- text fallback for heading-less trees --
        full = full_texts.get(doc_id, "")
        if cores or _GLOBAL_OVERRIDE_RE.search(full):
            for sent in _text_override_hits(full, cores):
                loc = grounding.locate(sent, doc.pages, exact=True)
                if not loc:
                    continue
                is_defer_only = bool(_OVERRIDE_DEFER_RE.search(sent)) and not _OVERRIDE_ACTIVE_RE.search(sent)
                if is_defer_only:
                    # Deferral weakens the CITING section; the referenced
                    # target section controls. Only a claim grounded in the
                    # citing section can be stale under a deferral.
                    targets = _deferral_targets(sent)
                    sents = _all_sents
                    owners = _all_owners
                    try:
                        sidx = sents.index(sent)
                    except ValueError:
                        sidx = -1
                    citing = owners[sidx] if 0 <= sidx < len(owners) else set()
                    if owning and citing and not _cores_overlap(owning, citing):
                        continue
                    if owning and targets and _cores_overlap(owning, targets) \
                            and not (citing and _cores_overlap(owning, citing)):
                        continue  # claim grounded in the controlling target section
                    others = [s for i, s in enumerate(sents)
                              if i != sidx and targets and _cores_overlap(owners[i], targets)]
                    if not others:
                        for i, s in enumerate(sents):
                            if s != sent and (_section_cores(s) & targets):
                                others.append(s)
                                others.extend(sents[j] for j in (i + 1, i + 2)
                                              if j < len(sents) and sents[j] != sent)
                    challenger = " ".join(list(dict.fromkeys(others))[:4])
                    if not challenger:
                        continue
                    if not owning and any(
                            _norm_ws(sp) and _norm_ws(sp).lower() in _norm_ws(challenger).lower()
                            for sp in spans):
                        continue  # cited text is the target section's own terms
                    _conflict = (_deferral_conflict(value_str, spans, challenger, sent)
                                 if (owning and citing and _cores_overlap(owning, citing))
                                 else _genuine_conflict(
                                     value_str, f"{value_str} {' '.join(spans)}", challenger))
                    if _conflict:
                        return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                                "reason": f"Claim ignores deferral target terms: {challenger[:160]!r}",
                                "evidence": {"doc_id": doc_id,
                                             "override_page": int(loc["page_number"]),
                                             "override_verbatim": sent[:300]}, "layer": "L2"}
                    continue
                if owning and _heading_cores(sent) and _cores_overlap(owning, _heading_cores(sent)):
                    continue  # heading of the claim's own (controlling) section
                _refs = _section_cores(sent)
                if owning and _refs and not _GLOBAL_OVERRIDE_RE.search(sent) \
                        and not _cores_overlap(owning, _refs):
                    continue  # override targets other sections; claim unaffected
                ctx = _window_for(doc, int(loc["page_number"]), sent)
                if _relevant_conflict(value_str, window, f"{sent} {ctx}"):
                    # The override must not BE the cited text itself.
                    if any(_norm_ws(sent) in _norm_ws(s) or _norm_ws(s) in _norm_ws(sent) for s in spans):
                        continue
                    return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                            "reason": f"Claim ignores intra-doc override: {sent[:160]!r}",
                            "evidence": {"doc_id": doc_id,
                                         "override_page": int(loc["page_number"]),
                                         "override_verbatim": sent[:300]}, "layer": "L2"}

    # -- cross-doc amendments (later instruments win) --
    if len(corpus) > 1:
        try:
            pos = order_ids.index(doc_id)
        except ValueError:
            pos = 0
        later_ids = order_ids[pos + 1:]
        # (a) CorpusGraph cross-doc override edges.
        targeted: list[Any] = []
        if corpus_graph is not None:
            try:
                targeted = (corpus_graph.overrides_targeting_doc or {}).get(doc_id, []) or []
            except Exception:
                targeted = []
        for edge in targeted:
            tgt = getattr(edge, "target_section_id", "") or getattr(edge, "target_node_id", "")
            whole_doc = getattr(edge, "kind", "") in ("restatement", "supersession", "amendment")
            if cores and not whole_doc and not _sec_match(str(tgt), cores):
                continue
            if not cores and not whole_doc:
                continue
            src_graph = graphs.get(getattr(edge, "source_doc_id", ""))
            challenger = f"{getattr(edge, 'source_verbatim', '')} " + (
                _node_body(src_graph, getattr(edge, "target_node_id", "")) if src_graph else "")
            if _relevant_conflict(value_str, window, challenger):
                return {"status": "fail", "code": REJECTED_SUPERSEDED_BY_AMENDMENT,
                        "reason": f"Citation superseded by {getattr(edge, 'source_doc_id', '?')}: "
                                  f"{getattr(edge, 'source_verbatim', '')[:160]!r}",
                        "evidence": {"doc_id": doc_id,
                                     "via_doc_id": getattr(edge, "source_doc_id", ""),
                                     "via_page": int(getattr(edge, "source_page", 0) or 0),
                                     "via_verbatim": getattr(edge, "source_verbatim", "")[:300]},
                        "layer": "L2"}
        # (b) Section-patch scan over later instruments (no query calls).
        try:
            from .resolve.patches import _canon_sec_id, _extract_section_patches
        except Exception:
            _extract_section_patches = None  # type: ignore
            _canon_sec_id = None  # type: ignore
        if _extract_section_patches is not None and cores:
            by_id = {e["doc_id"]: e["doc"] for e in corpus}
            for lid in later_ids:
                later_text = full_texts.get(lid, "")
                try:
                    patches = _extract_section_patches(later_text)
                except Exception:
                    continue
                for p in patches:
                    canon = str(p.get("canon_id") or "")
                    if not any(_sec_match(canon, {c}) or _sec_match(str(p.get("target_id") or ""), {c})
                               for c in cores):
                        continue
                    body = str(p.get("body") or p.get("verbatim") or "")
                    # Value already matches the amendment body: not stale.
                    if value_str and _figures(value_str) and _figures(body):
                        if any(_figures(value_str)[k] & _figures(body)[k] for k in ("money", "pct", "dur")):
                            continue
                    loc = grounding.locate((p.get("verbatim") or body)[:300], by_id[lid].pages, exact=True)
                    if not loc and p.get("op") != "delete":
                        continue
                    return {"status": "fail", "code": REJECTED_SUPERSEDED_BY_AMENDMENT,
                            "reason": f"Section patched by later instrument {lid} "
                                      f"({p.get('op')}: {str(p.get('verbatim') or '')[:140]!r})",
                            "evidence": {"doc_id": doc_id, "via_doc_id": lid,
                                         "via_page": int(loc["page_number"]) if loc else 0,
                                         "via_verbatim": str(p.get("verbatim") or body)[:300]},
                            "layer": "L2"}
                # Whole-doc restatement fallback: same section, conflicting figures.
                head = later_text[:900]
                if _RESTATE_HEAD_RE.search(head):
                    for sent in _sentences(later_text):
                        if not (_section_cores(sent) & cores):
                            continue
                        if _relevant_conflict(value_str, window, sent):
                            loc = grounding.locate(sent, by_id[lid].pages, exact=True)
                            return {"status": "fail", "code": REJECTED_SUPERSEDED_BY_AMENDMENT,
                                    "reason": f"Section restated by later instrument {lid}: {sent[:140]!r}",
                                    "evidence": {"doc_id": doc_id, "via_doc_id": lid,
                                                 "via_page": int(loc["page_number"]) if loc else 0,
                                                 "via_verbatim": sent[:300]}, "layer": "L2"}

    # -- bitemporal waiver snap-back (lightweight, $0: no temporal index/query) --
    if spec is not None and spec.as_of_date:
        snap = _waiver_snapback_check(claim, ground, corpus, full_texts, cores, spec.as_of_date)
        if snap is not None:
            return snap
    return None


def _waiver_snapback_check(claim: dict[str, Any], ground: dict[str, Any],
                           corpus: list[dict[str, Any]], full_texts: dict[str, str],
                           cores: set[str], as_of: str) -> dict[str, Any] | None:
    """Catch claims that quote a lapsed waiver as if still operative."""
    if len(corpus) < 2:
        return None
    try:
        from .temporal import extract_validity
    except Exception:
        return None
    value_str = _claim_value_str(claim)
    claim_figs = _figures(f"{value_str} {ground.get('window', '')}")
    if not any(claim_figs.values()):
        return None
    base_figs: dict[str, set[float]] = {"money": set(), "pct": set(), "dur": set()}
    for i, entry in enumerate(corpus):
        did = entry["doc_id"]
        text = full_texts.get(did, "")
        if cores:
            ctx_sents = [s for s in _sentences(text) if _section_cores(s) & cores]
            ctx = " ".join(ctx_sents[:4]) or text[:1200]
        else:
            ctx = text[:1200]
        if i == 0:
            for k in base_figs:
                base_figs[k] |= _figures(ctx)[k]
            continue
        if not _WAIVER_RE.search(ctx):
            continue
        try:
            vw = extract_validity(entry["doc"], did, section_text=ctx)
        except Exception:
            continue
        valid_to = vw.get("valid_to")
        if not valid_to or valid_to >= as_of:
            continue
        wfigs = _figures(ctx)
        matches_waiver = any(claim_figs[k] & wfigs[k] for k in base_figs)
        matches_base = any(claim_figs[k] & base_figs[k] for k in base_figs)
        if matches_waiver and not matches_base:
            return {"status": "fail", "code": REJECTED_STALE_OVERRIDE,
                    "reason": f"Claim quotes a waiver lapsed {valid_to} (as_of {as_of}); room snapped back",
                    "evidence": {"doc_id": ground["doc_id"], "via_doc_id": did,
                                 "valid_to": valid_to, "as_of": as_of}, "layer": "L2"}
    return None


# ---------------------------------------------------------------------------
# L3 — Completeness & arithmetic lock
# ---------------------------------------------------------------------------

def _compute_holes(corpus: list[dict[str, Any]], graphs: dict[str, Any],
                   corpus_graph: Any) -> dict[str, list[dict[str, Any]]]:
    low: list[dict[str, Any]] = []
    vis: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    for entry in corpus:
        did = entry["doc_id"]
        meta = getattr(entry["doc"], "meta", None) or {}
        if isinstance(meta, dict):
            for key in ("low_quality_scan_pages", "low_quality_pages", "ocr_failed_pages"):
                pages = meta.get(key) or []
                if isinstance(pages, (list, tuple)):
                    for p in pages:
                        try:
                            low.append({"doc_id": did, "page_number": int(p)})
                        except (TypeError, ValueError):
                            continue
            for key in ("uninspected_visual_pages", "unverified_visual_pages"):
                pages = meta.get(key) or []
                if isinstance(pages, (list, tuple)):
                    for p in pages:
                        try:
                            vis.append({"doc_id": did, "page_number": int(p)})
                        except (TypeError, ValueError):
                            continue
            regions = meta.get("visual_regions") or meta.get("unhandled_visual_regions") or []
            if isinstance(regions, (list, tuple)):
                for r in regions:
                    if isinstance(r, dict) and not r.get("inspected"):
                        vis.append({"doc_id": did,
                                    "page_number": int(r.get("page_number", 0) or 0),
                                    "region": str(r.get("region_id", r.get("kind", "visual")))})
    if corpus_graph is not None:
        try:
            for g in corpus_graph.unresolved_gaps or []:
                gaps.append({"doc_id": getattr(g, "citing_doc_id", ""),
                             "ref": getattr(g, "ref", ""),
                             "page_number": int(getattr(g, "citing_page", 0) or 0)})
        except Exception:
            pass
    else:
        for entry in corpus:
            g = graphs.get(entry["doc_id"])
            if g is None:
                continue
            try:
                ext = g.external_gaps or []
            except Exception:
                ext = []
            for gap in ext:
                gaps.append({"doc_id": entry["doc_id"], "ref": getattr(gap, "ref", ""),
                             "page_number": int(getattr(gap, "citing_page", 0) or 0)})
    # Dedupe.
    def _dedup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple] = set()
        out: list[dict[str, Any]] = []
        for r in rows:
            key = tuple(sorted(r.items()))
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out
    return {"low_quality_scan": _dedup(low), "visual": _dedup(vis), "external_gaps": _dedup(gaps)}


def _holes_empty(holes: dict[str, list]) -> bool:
    return not holes["low_quality_scan"] and not holes["visual"] and not holes["external_gaps"]


def _absence_evidence_ok(evidence: Any) -> tuple[bool, str]:
    """Validate Leg 34–36 style coverage/boundary evidence for an absence claim."""
    if not isinstance(evidence, dict):
        return False, "no coverage/boundary evidence supplied"
    ratio = evidence.get("coverage_ratio", evidence.get("coverage"))
    full = False
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and float(ratio) >= 0.9999:
        full = True
    insp, total = evidence.get("pages_inspected"), evidence.get("pages_total")
    if isinstance(insp, int) and isinstance(total, int) and total > 0 and insp >= total:
        full = True
    if not full:
        return False, f"coverage incomplete (ratio={ratio!r})"
    holes = evidence.get("holes", [])
    if isinstance(holes, list) and holes:
        return False, f"evidence itemizes {len(holes)} hole(s)"
    for key in ("low_quality_scan_pages", "uninspected_visual_pages",
                "uninspected_pages", "external_gaps", "unverified_holes"):
        val = evidence.get(key) or []
        if isinstance(val, list) and val:
            return False, f"evidence lists {key}={val!r}"
    cleared = (
        evidence.get("residual_cleared") is True
        or evidence.get("residual_audit_cleared") is True
        or evidence.get("audit_cleared") is True
        or (isinstance(evidence.get("residual_audit"), dict)
            and evidence["residual_audit"].get("status") in ("cleared", "passed"))
    )
    if not cleared:
        return False, "residual boundary audit not cleared"
    return True, ""


def _values_equal(a: Any, b: Any, tol: float = 0.01) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) is bool(b)
    ka, va = _canon_scalar(str(a))
    kb, vb = _canon_scalar(str(b))
    if ka == kb and ka in ("money", "pct", "dur"):
        try:
            return abs(float(va) - float(vb)) <= max(tol, 1e-9)
        except (TypeError, ValueError):
            return False
    if ka == "num" or kb == "num":
        try:
            return abs(float(str(a).replace(",", "")) - float(str(b).replace(",", ""))) <= max(tol, 1e-9)
        except (TypeError, ValueError):
            pass
    try:
        return abs(float(a) - float(b)) <= max(tol, 1e-9)
    except (TypeError, ValueError):
        return _norm_ws(a).lower() == _norm_ws(b).lower()


def _parse_num_cell(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw or "").strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.match(r"^([+-]?[\d.]+)\s*(thousand|million|billion|trillion|[KMBT])?$", s, re.I)
    if not m:
        return None
    try:
        return float(m.group(1)) * _SCALE_MULT.get((m.group(2) or "").lower(), 1.0)
    except ValueError:
        return None


def _corpus_figures(corpus_blob: str) -> set[float]:
    """All numeric figures present in the corpus (money/pct/duration/plain)."""
    out: set[float] = set()
    for s in _figures(corpus_blob).values():
        out |= s
    out |= _plain_numbers(corpus_blob)
    return out


def _figure_in_corpus(raw: Any, value: float, corpus_figs: set[float], tol: float) -> bool:
    """True when a client-supplied figure (in any equivalent form) is in the corpus."""
    cands = {value}
    for s in _figures(str(raw)).values():
        cands |= s
    kind, val = _canon_scalar(str(raw))
    if kind in ("money", "pct", "dur"):
        try:
            cands.add(float(val))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
    limit = max(tol, 1e-9)
    return any(abs(c - f) <= limit for c in cands for f in corpus_figs)


def _check_table_payload(payload: Any, corpus_blob: str | None = None) -> tuple[bool, str]:
    """Verify an explicit {cells, total} table-math assertion.

    Arithmetic alone trusts the client: any self-consistent invented
    cells/total pair sums correctly. When ``corpus_blob`` is given (the
    ``certify_external`` path), every cell and the total must also exist
    as figures in the corpus.
    """
    if not isinstance(payload, dict):
        return False, "table_check must be an object"
    cells = payload.get("cells", payload.get("parts", []))
    total = payload.get("total", payload.get("sum"))
    if not isinstance(cells, (list, tuple)) or not cells or total is None:
        return False, "table_check needs {cells: [...], total: ...}"
    tol = payload.get("tolerance", 0.01)
    try:
        tol = float(tol)
    except (TypeError, ValueError):
        tol = 0.01
    nums: list[float] = []
    for c in cells:
        v = _parse_num_cell(c)
        if v is None:
            return False, f"table_check cell not numeric: {c!r}"
        nums.append(v)
    tv = _parse_num_cell(total)
    if tv is None:
        return False, f"table_check total not numeric: {total!r}"
    if corpus_blob is not None:
        corpus_figs = _corpus_figures(corpus_blob)
        for c, v in zip(cells, nums):
            if not _figure_in_corpus(c, v, corpus_figs, tol):
                return False, f"table_check cell {c!r} not found in corpus"
        if not _figure_in_corpus(total, tv, corpus_figs, tol):
            return False, f"table_check total {total!r} not found in corpus"
    if abs(sum(nums) - tv) > max(tol, 1e-9):
        return False, f"table math broken: sum({nums})={sum(nums)} != total {tv}"
    return True, ""

# ---------------------------------------------------------------------------
# L4 — Quantitative, restatement & program lock (Leg 40.2)
# ---------------------------------------------------------------------------
#
# Audits claims against multi-filing reconciled tables (``tables/reconcile.py``;
# renamed stubs already aligned by ``tables/align.py`` inside
# ``reconcile_tables(align_renamed=True)``), ``RuleProgram`` AST derivations
# (``certify/logic.evaluate_program``), and ``heal.py`` visual-crop traces.
# All inputs are opt-in or auto-derived from parsed tables; with no tables,
# no program, and no crops, L4 is inert and L1–L3 behavior is unchanged.

_L4_SCALE_RATIOS = (1e12, 1e9, 1e6, 1e3, 1e-3, 1e-6, 1e-9, 1e-12)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SCALE_WORD_RE = re.compile(r"(?i)\b(hundreds?|thousands?|millions?|billions?|trillions?)\b")
_OUTCOME_DENY_RE = re.compile(r"(?i)\b(prohibited|forbidden|not permitted|must not|shall not)\b")
_OUTCOME_ALLOW_RE = re.compile(r"(?i)\b(permitted|allowed|authorized|authorised)\b")
_OUTCOME_REQUIRE_RE = re.compile(r"(?i)\b(required|mandatory|must obtain|shall obtain)\b")


def _l4_explicit_neg(raw: Any) -> bool:
    """True when the raw figure carries an explicit leading ``-``/paren sign."""
    if isinstance(raw, bool) or raw is None:
        return False
    if isinstance(raw, (int, float)):
        return raw < 0
    s = _norm_ws(raw)
    return bool(re.match(r"^[\(\-\u2212]\s*[$\u20ac\u00a3\u00a5]?\s*\d", s)
                or re.match(r"^-\s*(?:[$\u20ac\u00a3\u00a5]\s*)?\d", s))


def _l4_num(raw: Any) -> float | None:
    """Best-effort single numeric figure from a claim/table value.

    Explicit leading ``-``/parenthesis signs are preserved (``_canon_scalar``
    money parsing drops them): ``-$18.4M`` and ``($18.4M)`` both return
    ``-18.4e6``. Unsigned prose magnitudes stay positive for ``_l4_signed``.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, dict):
        return _l4_num(raw.get("value", raw.get("amount")))
    s = _norm_ws(raw)
    if not s:
        return None
    out: float | None = None
    kind, val = _canon_scalar(s)
    if kind in ("money", "pct", "dur", "num"):
        try:
            out = float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            out = None
    if out is None:
        figs = _figures(s)
        for k in ("money", "pct", "dur"):
            if len(figs.get(k) or ()) == 1:
                out = float(next(iter(figs[k])))
                break
    if out is None:
        out = _parse_num_cell(s)
    if out is None:
        neg = s.startswith("(") and s.endswith(")")
        core = s[1:-1] if neg else s
        nums = _plain_numbers(core)
        if len(nums) == 1:
            out = float(next(iter(nums)))
    if out is not None and out > 0 and _l4_explicit_neg(s):
        return -out
    return out


def _l4_close(a: float | None, b: float | None, tol: float | None = None) -> bool:
    """Table-internal closeness (loose) or claim-precision closeness (``tol``)."""
    if a is None or b is None:
        return False
    if tol is not None:
        return abs(a - b) <= tol + 1e-9 + 1e-12 * max(abs(a), abs(b))
    return abs(a - b) <= max(0.01, 1e-4 * max(abs(a), abs(b)))


def _l4_claim_value(raw: Any) -> tuple[float | None, float]:
    """Claim figure plus its stated-precision tolerance (E6 ULP rule).

    Tolerance is half a ULP of the *stated* figure: decimals in the claim
    string times its scale word/suffix. ``$412.8M`` -> tol 5e4 (accepts
    412,814,000), ``$412.81M`` -> 5e3 (36,000 off rejects), ``2.5`` -> 0.05
    (EPS rounding 2.45 accepted). Numeric-typed claims carry no stated
    precision: tight-exact fallback (tol 0), failing toward reject.
    """
    if raw is None or isinstance(raw, bool):
        return None, 0.0
    if isinstance(raw, (int, float)):
        return float(raw), 0.0
    if isinstance(raw, dict):
        return _l4_claim_value(raw.get("value", raw.get("amount")))
    s = _norm_ws(raw)
    num = _l4_num(s)
    if num is None:
        return None, 0.0
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    if not m:
        return num, 0.0
    tok = m.group(0)
    decimals = len(tok.split(".", 1)[1]) if "." in tok else 0
    scale = 1.0
    tail = s[m.end(): m.end() + 16]
    wm = _SCALE_WORD_RE.search(tail)
    if wm:
        scale = _l4_scale_word_mult(wm.group(0)) or 1.0
    else:
        sm = re.match(r"\s*(thousand|million|billion|trillion|[KMBT])\b", tail, re.I)
        if sm:
            scale = _SCALE_MULT.get(sm.group(1).lower(), 1.0)
    return num, 0.5 * (10.0 ** -decimals) * scale


def _l4_scale_ratio(a: float, b: float, tol: float = 0.0) -> float | None:
    """Power-of-ten (10^k) scale ratio when ``a`` is a scale copy of ``b``."""
    if not b:
        return None
    for k in range(-12, 13):
        if k == 0:
            continue
        p = 10.0 ** k
        if abs(a - b * p) <= max(tol, 1e-6 * abs(a), 1e-9):
            return p
    return None


_NEG_NOUN_RE = re.compile(
    r"(?i)\b(loss|expense|cost|outflow|deficit|charge|decline|liability|shortfall|impairment)\b")
_POS_NOUN_RE = re.compile(r"(?i)\b(income|profit|gain|surplus|revenue)\b")
_NON_GAAP_RE = re.compile(r"(?i)\b(non[-\s]?gaap|adjusted|excluding|underlying|pro\s*forma)\b")
_GAAP_RE = re.compile(r"(?i)\b(gaap|in accordance with u\.?s\.? gaap)\b")
_PER_SHARE_RE = re.compile(
    r"(?i)(per\s*share|\beps\b|earnings per share|percent|percentage|\bratio\b|\bmargin\b|%|per\s*unit)")


def _l4_signed(claim_num: float | None, latest: float | None,
               claim: dict[str, Any]) -> float | None:
    """E4 sign normalization: unsigned magnitude + negative head noun
    (``Operating loss of $18.4M``) matches a parenthesized table negative.
    Explicit-sign claims are authoritative (``-$18.4M``/``($18.4M)`` already
    signed by ``_l4_num``) and are never noun-flipped. An unsigned positive
    with a positive head noun (``income of $18.4M``) stays positive so
    the caller rejects explicit flips (``REJECTED_NEGATION_FLIP``).
    """
    if claim_num is None or latest is None or claim_num == 0:
        return claim_num
    if (latest < 0) == (claim_num < 0):
        return claim_num
    if _l4_explicit_neg(claim.get("value")) or _l4_explicit_neg(claim.get("amount")):
        return claim_num
    text = " ".join(str(x or "") for x in
                    (claim.get("value"), _claim_field(claim),
                     claim.get("row_key"), claim.get("label")))
    if latest < 0 and claim_num > 0 and _NEG_NOUN_RE.search(text) \
            and not _POS_NOUN_RE.search(text):
        return -claim_num
    return claim_num


def _l4_basis(text: Any) -> str:
    s = str(text or "")
    if _NON_GAAP_RE.search(s):
        return "non_gaap"
    if _GAAP_RE.search(s):
        return "gaap"
    return "unknown"


def _l4_claim_basis(claim: dict[str, Any]) -> str:
    for k in ("basis", "accounting_basis", "basis_of_accounting"):
        v = claim.get(k)
        if isinstance(v, str) and v.strip():
            b = _l4_basis(v)
            if b != "unknown":
                return b
            low = v.strip().lower().replace("-", "_").replace(" ", "_")
            if low in ("non_gaap", "nongaap"):
                return "non_gaap"
            if low == "gaap":
                return "gaap"
    text = " ".join(str(claim.get(k) or "") for k in
                    ("value", "field", "row_key", "row", "line_item", "label"))
    return _l4_basis(text)


def _l4_item_basis(item: dict[str, Any]) -> str:
    for k in ("basis", "accounting_basis"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            b = _l4_basis(v)
            if b != "unknown":
                return b
    text = " ".join(str(item.get(k) or "") for k in
                    ("row_label", "row_key", "col_header", "verbatim"))
    return _l4_basis(text)


def _l4_scale_word_mult(text: Any) -> float | None:
    m = _SCALE_WORD_RE.search(str(text or ""))
    if not m:
        return None
    w = m.group(1).lower().rstrip("s")
    return {"hundred": 1e2, "thousand": 1e3, "million": 1e6,
            "billion": 1e9, "trillion": 1e12}.get(w)


def _l4_normalize_tables(raw: Any, corpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Normalize caller ``tables_reconciliation`` or auto-reconcile parsed tables."""
    violations: list[dict[str, Any]] = []
    src = raw
    if isinstance(src, dict) and isinstance(src.get("tables"), dict) and "items" not in src:
        violations = [v for v in (src.get("violations") or []) if isinstance(v, dict)]
        src = src["tables"]
    if src is None:
        if not any(getattr(e["doc"], "tables", None) for e in corpus):
            return None
        try:
            from .tables.reconcile import reconcile_tables
            entries = [(e["doc_id"], e["doc"], e["role"]) for e in corpus]
            src = reconcile_tables(entries, align_renamed=True)
        except Exception:
            return None
        if not isinstance(src, dict):
            return None
    if not isinstance(src, dict):
        return None
    items = [i for i in (src.get("items") or []) if isinstance(i, dict)]
    if not items and isinstance(src.get("by_key"), dict):
        items = [v for v in src["by_key"].values() if isinstance(v, dict)]
    if isinstance(src.get("violations"), list):
        violations = [v for v in src["violations"] if isinstance(v, dict)]
    by_key_str: dict[str, Any] = {}
    if isinstance(src.get("by_key"), dict):
        for k, v in src["by_key"].items():
            if isinstance(k, (list, tuple)) and len(k) == 2:
                by_key_str[f"{k[0]}|{k[1]}"] = v
            else:
                by_key_str[str(k)] = v
    for it in items:
        by_key_str.setdefault(f"{it.get('row_key')}|{it.get('period_key')}", it)
    return {"items": items, "by_key": by_key_str,
            "alias_map": dict(src.get("alias_map") or {}),
            "violations": violations,
            "decision": src.get("decision"),
            "public": {"items": items, "by_key": by_key_str,
                       "decision": src.get("decision"),
                       "alias_map": dict(src.get("alias_map") or {})}}


def _l4_canon_row(text: Any) -> str:
    try:
        from .tables.reconcile import _canon_row_key
        return _canon_row_key(str(text or ""))[0]
    except Exception:
        return " ".join(str(text or "").lower().split()).strip()


def _l4_canon_period(text: Any) -> str:
    try:
        from .tables.reconcile import _parse_col_period_and_qual
        return _parse_col_period_and_qual(str(text or ""))[0]
    except Exception:
        return " ".join(str(text or "").lower().split()).strip()


def _l4_item_evidence(item: dict[str, Any], claimed: float | None) -> dict[str, Any]:
    return {"row_key": item.get("row_key"), "period_key": item.get("period_key"),
            "status": item.get("status"), "value": item.get("value"),
            "latest_value": item.get("value"), "claimed_value": claimed,
            "raw_value": item.get("raw_value"),
            "scale_multiplier": item.get("scale_multiplier"),
            "superseded": list(item.get("superseded") or []),
            "superseded_values": list(item.get("superseded") or []),
            "doc_id": item.get("doc_id"), "page_number": item.get("page_number"),
            "verbatim": str(item.get("verbatim") or "")[:200]}


def _l4_items_for_claim(claim: dict[str, Any], ground: dict[str, Any] | None,
                       rec: dict[str, Any] | None, claim_num: float | None,
                       claim_tol: float = 0.0) -> list[dict[str, Any]]:
    """Match claim to reconciled items, including NEEDS_REVIEW drift items
    (E1: ``value is None`` items stay visible via ``alternatives``), with the
    E5 basis guard on every fallback path (explicit row matches are exempt;
    the basis-drift reject lives in ``_l4_table_check``)."""
    if not rec:
        return []
    items = [i for i in rec["items"] if isinstance(i, dict) and i.get("row_key")]
    if not items:
        return []
    alias_map = rec.get("alias_map") or {}
    row_raw = next((claim.get(k) for k in
                    ("row_key", "row", "line_item", "table_row", "label") if claim.get(k)), None)
    period_raw = next((claim.get(k) for k in
                       ("period_key", "period", "fiscal_year", "col", "column") if claim.get(k)), None)
    row_key = _l4_canon_row(row_raw) if row_raw else ""
    if row_key and row_key in alias_map:
        row_key = str(alias_map[row_key])
    period_key = _l4_canon_period(period_raw) if period_raw else ""
    if row_key:
        matched = [i for i in items
                   if str(i.get("row_key") or "") == row_key
                   or str(alias_map.get(str(i.get("row_key") or "")) or "") == row_key]
        if period_key:
            per = [i for i in matched if str(i.get("period_key") or "") == period_key]
            if per:
                matched = per
        if matched:
            return matched
    text_low = _norm_ws(" ".join(_claim_spans(claim) + [_claim_value_str(claim)])).lower()
    claim_basis = _l4_claim_basis(claim)
    out: list[dict[str, Any]] = []
    for it in items:
        it_basis = _l4_item_basis(it)
        if claim_basis != "unknown" and it_basis != "unknown" and claim_basis != it_basis:
            continue  # E5: fallback must not cross accounting bases
        verbs = [_norm_ws(it.get("verbatim") or "").lower()]
        chain_vals: list[float] = []
        for c in (it.get("chain") or []) + (it.get("alternatives") or []):
            if isinstance(c, dict):
                v = _l4_num(c.get("scaled_value", c.get("numeric_value")))
                r = _l4_num(c.get("numeric_value", c.get("raw_value")))
                chain_vals += [x for x in (v, r) if x is not None]
                cv = _norm_ws(c.get("verbatim") or "").lower()
                if cv:
                    verbs.append(cv)
        latest = _l4_num(it.get("value"))
        all_vals = chain_vals + [x for x in (latest,) if x is not None]
        hit = False
        if text_low and any(v and (v in text_low or (len(v) >= 12 and v[:60] in text_low))
                             for v in verbs):
            hit = True
        elif (ground and it.get("doc_id") == ground.get("doc_id")
              and it.get("page_number") == ground.get("page_number")
              and claim_num is not None
              and any(_l4_close(claim_num, v, claim_tol) for v in all_vals)):
            hit = True
        else:
            label = str(it.get("row_label") or it.get("row_key") or "")
            toks = _content_tokens(label)
            if (toks and toks <= _content_tokens(text_low) and claim_num is not None
                    and any(_l4_close(claim_num, v, claim_tol) for v in all_vals)):
                hit = True
        if hit and period_key and str(it.get("period_key") or "") != period_key:
            continue
        if hit:
            out.append(it)
    return out


def _l4_fail(code: str, reason: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {"status": "fail", "code": code, "reason": reason,
            "evidence": evidence, "layer": "L4"}


def _l4_table_check(claim: dict[str, Any], ground: dict[str, Any] | None,
                    rec: dict[str, Any] | None) -> tuple[dict[str, Any] | None, bool, list[dict[str, Any]]]:
    """Superseded/scale/prose-drift checks. Returns (fail, matches_latest, items).

    Rejects only on positive evidence (E4): superseded-value match, scale
    ratio vs latest, explicit sign flip, basis mismatch, drift-item cites,
    or prose drift. No matched item -> inert (L1 verdict stands). All claim
    comparisons use the E6 stated-precision ULP tolerance and E4
    sign-noun normalization (``eff``).
    """
    if not rec:
        return None, False, []
    claim_num, claim_tol = _l4_claim_value(claim.get("value"))
    if claim_num is None:
        claim_num, claim_tol = _l4_claim_value(claim.get("amount"))
    items = _l4_items_for_claim(claim, ground, rec, claim_num, claim_tol)
    matches_latest = False
    claim_basis = _l4_claim_basis(claim)
    explicit_row = any(claim.get(k) for k in
                       ("row_key", "row", "line_item", "table_row", "label"))
    explicit_basis = any(isinstance(claim.get(k), str) and claim.get(k)
                         for k in ("basis", "accounting_basis", "basis_of_accounting"))
    for it in items:
        latest = _l4_num(it.get("value"))
        ev = _l4_item_evidence(it, claim_num)
        if claim_tol:
            ev["ulp_tol"] = claim_tol
        it_basis = _l4_item_basis(it)
        if claim_basis != "unknown" and it_basis != "unknown" and claim_basis != it_basis \
                and (explicit_basis or explicit_row):
            ev["claim_basis"] = claim_basis
            ev["item_basis"] = it_basis
            return _l4_fail(REJECTED_TABLE_PROSE_DRIFT,
                            f"claim asserts {claim_basis} basis but reconciled row "
                            f"{it.get('row_key')!r} is {it_basis}", ev), False, items
        if latest is None:
            if claim_num is None:
                continue
            alts: list[float] = []
            for c in (it.get("alternatives") or []) + (it.get("chain") or []):
                if isinstance(c, dict):
                    v = _l4_num(c.get("scaled_value", c.get("numeric_value")))
                    if v is not None:
                        alts.append(v)
            if any(_l4_close(claim_num, v, claim_tol) for v in alts):
                ev["alternatives"] = alts
                return _l4_fail(REJECTED_TABLE_PROSE_DRIFT,
                                f"claim cites an unresolved figure for "
                                f"{it.get('row_key')!r} ({it.get('status')}); "
                                f"reconciliation alternatives {alts!r} are unreconciled",
                                ev), False, items
            continue
        eff = _l4_signed(claim_num, latest, claim)
        ev["claimed_value"] = eff
        _row_text0 = " ".join(str(it.get(k) or "") for k in ("row_label", "row_key"))
        _unit_kind = str(it.get("unit_kind") or "").lower()
        _is_ps = ((_l4_num(it.get("scale_multiplier")) or 1.0) != 1.0
                  and (_PER_SHARE_RE.search(_row_text0)
                       or _unit_kind in ("per_share", "percent", "ratio", "per-share")))
        if eff is not None and not _is_ps and _l4_close(eff, latest, claim_tol):
            matches_latest = True
        chain_sup: list[float] = []
        for c in (it.get("chain") or [])[:-1]:
            if isinstance(c, dict):
                v = _l4_num(c.get("scaled_value"))
                if v is not None:
                    chain_sup.append(v)
        superseded = []
        for v in (_l4_num(x) for x in
                  list(it.get("superseded") or [])
                  + list(it.get("superseded_values") or [])):
            if v is not None and v not in superseded:
                superseded.append(v)
        for v in chain_sup:
            if v not in superseded:
                superseded.append(v)
        ev["superseded"] = superseded
        ev["superseded_values"] = superseded
        if eff is None:
            continue
        scale = _l4_num(it.get("scale_multiplier")) or 1.0
        raw_latest: float | None = None
        chain = it.get("chain") or []
        if chain and isinstance(chain[-1], dict):
            raw_latest = _l4_num(chain[-1].get("numeric_value", chain[-1].get("raw_value")))
        if raw_latest is None:
            raw_latest = _l4_num(it.get("raw_value"))
        if _is_ps:
            if _l4_close(eff, raw_latest, claim_tol) or _l4_close(eff, latest, claim_tol):
                ev2 = dict(ev, unit_kind_suspected="per_share_percent_ratio",
                           expected_scale=1.0, table_scale=scale)
                return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                                f"per-share/percent/ratio row {it.get('row_key')!r} carries "
                                f"scale_multiplier={scale!r}; figure {eff!r} is unit-suspect",
                                ev2), False, items
            # Non-matching figures fall through: superseded/scale-ratio
            # checks below still apply (no silent masking on ps rows).
        if superseded and not _l4_close(eff, latest, claim_tol) \
                and any(_l4_close(eff, v, claim_tol) for v in superseded):
            return _l4_fail(REJECTED_SUPERSEDED_RESTATEMENT,
                            f"claim value {eff!r} is the superseded pre-restatement "
                            f"figure for {it.get('row_key')!r} ({it.get('period_key')}); "
                            f"latest reconciled value is {latest!r}", ev), False, items
        if claim_num is not None and latest != 0 and eff == claim_num \
                and (claim_num < 0) != (latest < 0) \
                and _l4_close(abs(eff), abs(latest), claim_tol):
            ev2 = dict(ev, sign_flip=True)
            return _l4_fail(REJECTED_NEGATION_FLIP,
                            f"claim figure {eff!r} flips the sign of reconciled "
                            f"value {latest!r} for {it.get('row_key')!r}", ev2), False, items
        explicit_scale = _l4_num(claim.get("scale_multiplier", claim.get("scale")))
        if explicit_scale is None and isinstance(claim.get("scale"), str):
            explicit_scale = _l4_scale_word_mult(claim.get("scale"))
        if explicit_scale is not None and scale and not _l4_close(explicit_scale, scale) \
                and raw_latest is not None \
                and _l4_close(eff, raw_latest * explicit_scale, claim_tol) \
                and not _l4_close(eff, latest, claim_tol):
            ev2 = dict(ev, claimed_scale=explicit_scale, table_scale=scale)
            return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                            f"claim applies scale {explicit_scale!r} but reconciled table "
                            f"{it.get('row_key')!r} is scaled by {scale!r}", ev2), False, items
        if scale != 1.0 and raw_latest is not None and _l4_close(eff, raw_latest, claim_tol) \
                and not _l4_close(raw_latest, latest, claim_tol):
            ev2 = dict(ev, claimed_scale=1.0, table_scale=scale)
            return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                            f"claim value {eff!r} is the unscaled table figure; "
                            f"table scale_multiplier={scale!r} (latest {latest!r})", ev2), False, items
        ratio = _l4_scale_ratio(eff, latest, claim_tol) \
            if not _l4_close(eff, latest, claim_tol) else None
        if ratio is not None:
            ev2 = dict(ev, scale_ratio=ratio, table_scale=scale)
            return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                            f"claim value {eff!r} differs from reconciled "
                            f"{latest!r} by scale ratio {ratio!r}", ev2), False, items
    prose_raw = next((claim.get(k) for k in
                      ("prose_value", "prose_amount", "narrative_value", "footnote_value")
                      if claim.get(k) is not None), None)
    prose_num, prose_tol = _l4_claim_value(prose_raw)
    for it in items:
        latest = _l4_num(it.get("value"))
        if latest is None:
            continue
        eff = _l4_signed(claim_num, latest, claim)
        ev = _l4_item_evidence(it, eff)
        if prose_num is not None and not _l4_close(prose_num, latest, prose_tol) \
                and (claim_num is None or _l4_close(eff, latest, claim_tol)
                     or _l4_close(eff, prose_num, claim_tol)):
            ev["prose_value"] = prose_num
            return _l4_fail(REJECTED_TABLE_PROSE_DRIFT,
                            f"prose figure {prose_num!r} drifts from reconciled table "
                            f"value {latest!r} for {it.get('row_key')!r} ({it.get('period_key')})",
                            ev), False, items
        prose_verb = str(claim.get("prose_verbatim") or claim.get("narrative_verbatim") or "")
        if prose_verb and eff is not None and not _l4_close(eff, latest, claim_tol):
            pfigs = _plain_numbers(prose_verb)
            if any(_l4_close(eff, f, claim_tol) for f in pfigs) \
                    and not any(_l4_close(latest, f, claim_tol) for f in pfigs):
                ev["prose_verbatim"] = prose_verb[:300]
                return _l4_fail(REJECTED_TABLE_PROSE_DRIFT,
                                f"claim follows prose figure {eff!r} that drifts from "
                                f"reconciled table value {latest!r}", ev), False, items
    for v in rec.get("violations") or []:
        rule = v.get("rule") if isinstance(v.get("rule"), (list, tuple)) else []
        if len(rule) < 3:
            continue
        rk = _l4_canon_row(rule[1])
        pk = _l4_canon_period(rule[2])
        for it in items:
            if str(it.get("row_key") or "") != rk or str(it.get("period_key") or "") != pk:
                continue
            latest = _l4_num(it.get("value"))
            nums = [x for x in (_l4_num(v.get("table_value")), _l4_num(v.get("prose_value")),
                                _l4_num(v.get("prose_sum")), latest) if x is not None]
            eff = _l4_signed(claim_num, latest, claim) if latest is not None else claim_num
            if claim_num is None or any(_l4_close(eff, n, claim_tol) for n in nums):
                ev = _l4_item_evidence(it, eff)
                ev["violation"] = {k: v.get(k) for k in
                                   ("rule", "table_value", "prose_value", "prose_sum", "reason")
                                   if v.get(k) is not None}
                return _l4_fail(REJECTED_TABLE_PROSE_DRIFT,
                                f"claim matches table {it.get('row_key')!r} whose prose "
                                f"reconciliation is violated: {v.get('rule')!r}", ev), False, items
    return None, matches_latest, items


def _l4_normalize_crops(raw: Any, claim: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sources: list[Any] = [raw]
    if isinstance(claim, dict):
        for k in ("heal_crop", "visual_crop", "crop", "repair_trace"):
            if claim.get(k) is not None:
                sources.append(claim[k])
    for src in sources:
        if src is None:
            continue
        if isinstance(src, dict) and isinstance(src.get("repair_trace"), list):
            out += [e for e in src["repair_trace"] if isinstance(e, dict)]
        elif isinstance(src, (list, tuple)):
            out += [e for e in src if isinstance(e, dict)]
        elif isinstance(src, dict):
            if {"crop_sha256", "field_or_cell", "after_value", "kind"} & set(src):
                out.append(src)
            else:
                out += [e for e in src.values() if isinstance(e, dict)]
    return out


def _l4_crop_check(claim: dict[str, Any], ground: dict[str, Any] | None,
                   crops: list[dict[str, Any]],
                   items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Heal-crop binding: sha integrity, scale banners, healed figures."""
    if not crops:
        return None
    claim_sha = str(claim.get("crop_sha256") or "")
    claim_crop = claim.get("crop") if isinstance(claim.get("crop"), dict) else {}
    if not claim_sha and claim_crop:
        claim_sha = str(claim_crop.get("crop_sha256") or "")
    relies = bool(claim_sha or claim.get("crop") or claim.get("heal_crop")
                  or claim.get("visual_crop") or claim.get("repair_trace"))
    field = _claim_field(claim)
    claim_num = _l4_num(claim.get("value"))
    if claim_num is None:
        claim_num = _l4_num(claim.get("amount"))
    for e in crops:
        foc = str(e.get("field_or_cell") or "")
        sha = str(e.get("crop_sha256") or "")
        doc_ok = (not e.get("doc_id") or not ground
                  or str(e.get("doc_id")) == str(ground.get("doc_id")))
        page_ok = (e.get("page_number") is None or not ground
                   or e.get("page_number") == ground.get("page_number"))
        field_ok = bool(foc) and (foc == field or foc.split("|")[0] == field
                                  or field in foc or foc in field)
        sha_ok = bool(claim_sha and sha and claim_sha == sha)
        item_ok = any(str(it.get("row_key") or "") and
                      (str(it.get("row_key")) in foc or foc in str(it.get("row_key") or ""))
                      for it in items)
        is_banner = str(e.get("kind") or "") == "scale_banner" or "scale" in foc.lower()
        banner_ok = is_banner and doc_ok and page_ok and bool(items)
        if not (sha_ok or field_ok or item_ok or banner_ok
                or (doc_ok and page_ok and relies)):
            continue
        if not (doc_ok or sha_ok or field_ok or item_ok or banner_ok):
            continue
        ev: dict[str, Any] = {"field_or_cell": foc, "crop_sha256": sha,
                              "status": e.get("status"), "kind": e.get("kind"),
                              "after_value": e.get("after_value"),
                              "before_value": e.get("before_value"),
                              "doc_id": e.get("doc_id"), "page_number": e.get("page_number")}
        if claim_sha and sha and claim_sha != sha:
            return _l4_fail(REJECTED_UNGROUNDED,
                            "claim crop_sha256 does not match the heal crop trace entry",
                            ev)
        status = str(e.get("status") or "")
        if status in ("crop_failed", "unreadable", "vlm_error") and relies:
            f = _l4_fail(UNCERTIFIED_VISUAL_GAP,
                         f"claim relies on a heal crop that failed ({status})", ev)
            f["verdict"] = NEEDS_REVIEW
            return f
        if sha and not _HEX64_RE.match(sha) and relies \
                and status in ("repaired", "confirmed_source_error", "residual_persists"):
            return _l4_fail(REJECTED_UNGROUNDED,
                            "heal crop_sha256 is not a valid 64-hex digest", ev)
        if str(e.get("kind") or "") == "scale_banner" or "scale" in foc.lower():
            banner = _l4_num(e.get("after_value"))
            if banner is None:
                try:
                    from .heal import parse_scale_multiplier
                    banner = parse_scale_multiplier(e.get("after_literal"))
                except Exception:
                    banner = _l4_scale_word_mult(e.get("after_literal"))
            for it in items:
                tscale = _l4_num(it.get("scale_multiplier")) or 1.0
                if banner is not None and not _l4_close(banner, tscale):
                    ev2 = dict(ev, banner_scale=banner, table_scale=tscale,
                               **_l4_item_evidence(it, claim_num))
                    return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                                    f"heal scale-banner crop reads multiplier {banner!r} "
                                    f"but reconciled table scale is {tscale!r}", ev2)
            continue
        after = _l4_num(e.get("after_value"))
        before = _l4_num(e.get("before_value"))
        if claim_num is not None and after is not None and before is not None \
                and _l4_close(claim_num, before) and not _l4_close(claim_num, after):
            ev["claimed_value"] = claim_num
            if _l4_scale_ratio(claim_num, after) is not None:
                return _l4_fail(REJECTED_SCALE_OR_UNIT_DRIFT,
                                "claim follows pre-heal figure that differs from healed "
                                "crop figure by a scale ratio", ev)
            return _l4_fail(REJECTED_NUMERIC_MISMATCH,
                            "claim follows pre-heal figure; heal crop repaired it", ev)
        if claim_num is not None and after is not None and status == "confirmed_source_error" \
                and not _l4_close(claim_num, after) and _l4_close(claim_num, before or -1):
            return _l4_fail(REJECTED_NUMERIC_MISMATCH,
                            "heal crop confirmed the source figure; claim diverges", ev)
    return None


_OUTCOME_MAP = {
    "ALLOW": "ALLOW", "PERMITTED": "ALLOW", "ALLOWED": "ALLOW", "AUTHORIZED": "ALLOW",
    "DENY": "DENY", "PROHIBITED": "DENY", "FORBIDDEN": "DENY", "NOT_PERMITTED": "DENY",
    "REQUIRE": "REQUIRE", "REQUIRED": "REQUIRE", "MANDATORY": "REQUIRE",
}


def _l4_claim_outcome(claim: dict[str, Any]) -> str | None:
    for k in ("effect", "outcome", "asserted_outcome", "decision", "base_rule", "verdict"):
        v = claim.get(k)
        if isinstance(v, str) and v.strip().upper().replace(" ", "_") in _OUTCOME_MAP:
            return _OUTCOME_MAP[v.strip().upper().replace(" ", "_")]
    v = claim.get("value")
    if isinstance(v, str) and v.strip().upper().replace(" ", "_") in _OUTCOME_MAP:
        return _OUTCOME_MAP[v.strip().upper().replace(" ", "_")]
    text = " ".join(str(x or "") for x in (claim.get("value"), _claim_field(claim)))
    if _OUTCOME_DENY_RE.search(text):
        return "DENY"
    if _OUTCOME_ALLOW_RE.search(text):
        return "ALLOW"
    if _OUTCOME_REQUIRE_RE.search(text):
        return "REQUIRE"
    return None


def _l4_explicit_basket_fail(claim: dict[str, Any]) -> dict[str, Any] | None:
    """Basket caps carried directly on the claim (no RuleProgram needed)."""
    outcome = _l4_claim_outcome(claim)
    basket = claim.get("basket") if isinstance(claim.get("basket"), dict) else None
    cap = None
    amounts: list[float] = []
    bid = claim.get("basket_id")
    if basket:
        bid = bid or basket.get("basket_id")
        cap = next((_l4_num(basket.get(k)) for k in
                    ("aggregate_cap", "cap", "per_item_cap", "limit") if basket.get(k) is not None), None)
        per_item = basket.get("per_item_cap") is not None and "aggregate_cap" not in basket \
            and "cap" not in basket
        raw_items = basket.get("items") or []
        for it in raw_items:
            n = _l4_num(it.get("amount", it.get("value")) if isinstance(it, dict) else it)
            if n is not None:
                amounts.append(n)
        single = _l4_num(basket.get("amount", basket.get("total")))
        if single is not None:
            amounts.append(single)
    elif claim.get("cap") is not None and claim.get("amount") is not None \
            and (bid or outcome == "ALLOW"):
        cap = _l4_num(claim.get("cap"))
        a = _l4_num(claim.get("amount"))
        per_item = True
        if a is not None:
            amounts = [a]
    else:
        return None
    if cap is None or not amounts:
        return None
    if bid is None and outcome is None and not basket:
        return None
    ev = {"basket_id": bid, "cap": cap, "cap_value": cap,
          "amounts": amounts, "total": round(sum(amounts), 6)}
    if not per_item:
        total = sum(amounts)
        ev["total"] = round(total, 6)
        if total > cap + max(0.01, 1e-9):
            return _l4_fail(REJECTED_BASKET_CAP_BREACHED,
                            f"aggregate {total!r} breaches basket cap {cap!r}", ev)
        return None
    over = [a for a in amounts if a > cap + max(0.01, 1e-9)]
    if over:
        ev["level"] = max(amounts)
        return _l4_fail(REJECTED_BASKET_CAP_BREACHED,
                        f"item amount {max(over)!r} breaches per-item basket cap {cap!r}", ev)
    return None


def _l4_program_check(claim: dict[str, Any], ground: dict[str, Any] | None,
                      fields_result: dict[str, dict[str, Any]], program: Any,
                      rec: dict[str, Any] | None,
                      envelope_items: Any, *, valid_as_of: str | None = None,
                      as_of: str | None = None,
                      filed_as_of: str | None = None) -> dict[str, Any] | None:
    """RuleProgram lock: breached winning/referenced basket, omitted carve-out."""
    explicit = _l4_explicit_basket_fail(claim)
    if explicit is not None:
        return explicit
    outcome = _l4_claim_outcome(claim)
    basket_ref = claim.get("basket_id")
    exc_ref = claim.get("exception_id")
    items_in = claim.get("items") if isinstance(claim.get("items"), (list, tuple)) else envelope_items
    has_item_amt = claim.get("amount") is not None and (basket_ref or outcome == "ALLOW")
    if outcome is None and not basket_ref and not exc_ref and not items_in and not has_item_amt:
        return None
    if program is None:
        return None
    try:
        from .certify.logic import evaluate_program
    except Exception:
        return None
    if items_in is None and has_item_amt:
        items_in = [{"item_id": claim.get("claim_id", "claim"),
                     "amount": claim.get("amount"), "basket_id": basket_ref}]
    local_fields = dict(fields_result)
    if ground is not None:
        local_fields[_claim_field(claim)] = {
            "value": claim.get("value"), "verbatim": (ground.get("spans") or [""])[0],
            "grounded": True, "doc_id": ground.get("doc_id"),
            "page_number": ground.get("page_number")}
    try:
        trace = evaluate_program(program, local_fields,
                                 tables_reconciliation=(rec or {}).get("public"),
                                 items=list(items_in) if isinstance(items_in, (list, tuple)) else None,
                                 valid_as_of=valid_as_of, as_of=as_of,
                                 filed_as_of=filed_as_of)
        payload = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
    except Exception:
        return None
    prog = payload.get("program") or {}
    base_rule = str(prog.get("base_rule") or "")
    winning = payload.get("winning_node_id")
    winning_basket = payload.get("winning_basket_id")
    # Basket breach: winning basket, or the basket this claim invokes.
    for b in payload.get("baskets") or []:
        if not isinstance(b, dict) or not b.get("breached"):
            continue
        relevant = (str(b.get("basket_id")) == str(winning_basket)) if winning_basket else False
        if basket_ref and str(b.get("basket_id")) == str(basket_ref):
            relevant = True
        if not relevant:
            continue
        if outcome == "DENY" and not basket_ref:
            continue  # breached basket falls back to DENY: claim agrees
        ev = {"program_id": payload.get("program_id"), "basket_id": b.get("basket_id"),
              "cap_value": b.get("cap_value"), "total": b.get("total"),
              "level": (b.get("per_item") or {}).get("level") if isinstance(b.get("per_item"), dict) else None,
              "utilization": b.get("utilization"), "headroom": b.get("headroom"),
              "status": b.get("status"), "cycle_mode": b.get("cycle_mode"),
              "winning_node_id": winning, "winning_basket_id": winning_basket,
              "trace_verdict": payload.get("verdict"), "claimed_outcome": outcome}
        return _l4_fail(REJECTED_BASKET_CAP_BREACHED,
                        f"basket {b.get('basket_id')!r} cap breached "
                        f"(total={b.get('total')!r} cap={b.get('cap_value')!r})",
                        ev)
    # Carve-out omitted: claim asserts the base outcome while a winning
    # exception flips it, without naming that exception.
    if winning and outcome is not None and base_rule and outcome == base_rule \
            and str(payload.get("outcome") or "") != base_rule:
        blob = " ".join(str(x or "") for x in
                        (claim.get("value"), claim.get("field"), exc_ref,
                         " ".join(_claim_spans(claim)))).lower()
        label = ""
        try:
            from .certify.logic import compile_rule_program
            exc = compile_rule_program(program).find_exception(str(winning))
            label = (exc.label if exc else "") or ""
        except Exception:
            label = ""
        if str(winning).lower() not in blob and (not label or label.lower() not in blob):
            ev = {"program_id": payload.get("program_id"), "exception_id": winning,
                  "effect": payload.get("outcome"), "expected_effect": payload.get("outcome"),
                  "base_rule": base_rule, "claimed_outcome": outcome,
                  "winning_basket_id": winning_basket,
                  "trace_verdict": payload.get("verdict")}
            return _l4_fail(REJECTED_CARVE_OUT_OMITTED,
                            f"claim asserts base rule {base_rule} but winning carve-out "
                            f"{winning!r} changes the outcome to {payload.get('outcome')!r}",
                            ev)
    # Claim invokes a carve-out whose guards/window/basket do not hold.
    if exc_ref and outcome is not None and str(payload.get("outcome") or "") != outcome:
        for br in payload.get("branches") or []:
            if isinstance(br, dict) and str(br.get("node_id") or "") == str(exc_ref) \
                    and str(br.get("effect") or "") == outcome:
                ev = {"program_id": payload.get("program_id"), "exception_id": exc_ref,
                      "expected_effect": exc_ref, "base_rule": base_rule,
                      "outcome": payload.get("outcome"), "claimed_outcome": outcome}
                return _l4_fail(REJECTED_CARVE_OUT_OMITTED,
                                f"claimed carve-out {exc_ref!r} does not apply "
                                f"(conditions/window/basket unsatisfied); outcome is "
                                f"{payload.get('outcome')!r}", ev)
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _envelope_error(code: str, reason: str, spec: PredicateSpec | None = None) -> dict[str, Any]:
    return {"ok": False, "code": code, "reason": reason,
            "predicate": spec.to_dict() if spec else None,
            "corpus": [], "results": [],
            "summary": {"total": 0, "verified": 0, "rejected": 0, "repaired": 0,
                        "absent_certified": 0, "uncertified": 0, "needs_review": 0},
            "holes": {"low_quality_scan": [], "visual": [], "external_gaps": []},
            "l4": {}, "tables_reconciliation": None, "rule_program": None,
            "cost_usd": 0.0, "wall_ms": 0.0, "firewall_version": FIREWALL_VERSION}


def certify_external(docs: Any, claims: Any, *, predicate: Any = None,
                     schema: Any = None,
                     absence_evidence: Any = None,
                     tables_reconciliation: Any = None,
                     rule_program: Any = None,
                     program: Any = None,
                     basket_items: Any = None,
                     items: Any = None,
                     heal_crops: Any = None,
                     valid_as_of: str | None = None,
                     as_of: str | None = None,
                     filed_as_of: str | None = None) -> dict[str, Any]:
    """Verify external-agent claims against docs at $0 across L1-L4.

    ``docs``: a ``Document`` or a ``(doc_id, Document, role)`` corpus (also
    accepts ``{doc_id: Document}``, ``CorpusGraph``, or a list of ``Document``).
    ``claims``: external claim dicts (positive extractions and/or negative
    null/absent assertions). ``predicate``/``schema``: optional
    ``PredicateSpec``/``SchemaSpec`` (compiled or raw dict).

    L4 (Leg 40.2): parsed tables are auto-reconciled across filings
    (``tables/reconcile.py`` with ``align_renamed=True``) unless
    ``tables_reconciliation`` (a ``reconcile_tables``/``reconcile_table_prose``
    result) is supplied; ``rule_program`` (alias ``program``) or
    ``predicate.rule_program`` locks covenant claims to ``RuleProgram``
    derivations, with ``basket_items``/``items`` as basket item evidence;
    ``heal_crops`` (heal repair-trace entries) binds visual-crop evidence.
    Per-claim ``row_key``/``period_key``, ``prose_value``,
    ``basket_id``/``exception_id``/``amount``/``items``, ``crop_sha256``, and
    ``rule_program`` are honoured. Malformed programs fail closed
    (``RULE_UNDERSPECIFIED``) before any certification compute.
    """
    t0 = time.perf_counter()
    try:
        corpus = _normalize_corpus(docs)
    except ValueError as e:
        return _envelope_error("INVALID_CORPUS", str(e))
    try:
        claim_list = _normalize_claims(claims)
    except ValueError as e:
        return _envelope_error("INVALID_CLAIMS", str(e))

    # Predicate gate FIRST: no certification compute on vague predicates.
    spec: PredicateSpec | None = None
    if predicate is not None:
        try:
            spec = compile_predicate(predicate)
        except PredicateError as e:
            out = _envelope_error(PREDICATE_UNDERSPECIFIED, str(e))
            out["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out

    cschema = None
    if schema is not None:
        try:
            from .schema import CompiledSchema, compile_schema
        except Exception as e:  # pragma: no cover - import failure
            return _envelope_error("SCHEMA_INVALID", f"schema module unavailable: {e}")
        if isinstance(schema, CompiledSchema):
            cschema = schema
        else:
            try:
                cschema = compile_schema(schema)
            except Exception as e:
                out = _envelope_error("SCHEMA_INVALID", str(e), spec)
                out["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

    # -- L4 setup: RuleProgram gate, reconciled tables, heal crops --------
    raw_program = rule_program if rule_program is not None else program
    if raw_program is None and spec is not None and spec.rule_program:
        raw_program = spec.rule_program
    prog_obj: Any = None
    if raw_program is not None:
        try:
            from .certify.logic import RULE_UNDERSPECIFIED as _RULE_UNDERSPECIFIED
            from .certify.logic import compile_rule_program
            prog_obj = compile_rule_program(raw_program)
        except Exception as e:
            out = _envelope_error(_RULE_UNDERSPECIFIED, str(e), spec)
            out["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out
    tables_rec = _l4_normalize_tables(tables_reconciliation, corpus)
    env_crops = _l4_normalize_crops(heal_crops)
    envelope_items = basket_items if basket_items is not None else items

    full_texts = {e["doc_id"]: "\n".join(p.text or "" for p in e["doc"].pages or []) for e in corpus}
    corpus_blob = "\n".join(full_texts.values())

    graphs: dict[str, Any] = {}
    for e in corpus:
        try:
            graphs[e["doc_id"]] = build_graph(e["doc"])
        except Exception:
            graphs[e["doc_id"]] = None
    corpus_graph = None
    if len(corpus) > 1:
        try:
            from .corpus import build_corpus_graph
            corpus_graph = build_corpus_graph(
                [(e["doc_id"], e["doc"], e["role"]) for e in corpus])
        except Exception:
            corpus_graph = None
    order_ids = [e["doc_id"] for e in corpus]
    if corpus_graph is not None:
        try:
            order_ids = list(corpus_graph.ordered_doc_ids) or order_ids
        except Exception:
            pass
    holes = _compute_holes(corpus, graphs, corpus_graph)

    # -- Phase A: L1 + L2 per claim --------------------------------------
    interim: list[dict[str, Any]] = []
    for claim in claim_list:
        c0 = time.perf_counter()
        item: dict[str, Any] = {"claim": claim, "claim_id": claim["claim_id"],
                                "field": _claim_field(claim), "t0": c0}
        if _is_absence_claim(claim):
            item["absence"] = True
            interim.append(item)
            continue
        # Grounded "No" answers (answer label + cited quote) verify as positives.
        l1 = _l1_verify(claim, corpus, full_texts, corpus_blob)
        if l1.get("status") in ("fail", "absence"):
            # L4 pre-empts/rescues L1 numeric fails tied to a reconciled
            # table: superseded & scale-drifted values get typed codes, and
            # a value equal to the latest *scaled* figure repairs (the raw
            # table text carries no scale word for _figures to canonicalize).
            l4f, matches_latest, l4items = _l4_table_check(claim, None, tables_rec)
            if l4f is None:
                l4f = _l4_crop_check(claim, None,
                                     env_crops + _l4_normalize_crops(None, claim), l4items)
            if l4f is not None:
                item["fail"] = l4f
                interim.append(item)
                continue
            claim_num, claim_tol = _l4_claim_value(claim.get("value"))
            if claim_num is None:
                claim_num, claim_tol = _l4_claim_value(claim.get("amount"))
            rescued = None
            if matches_latest and l1.get("code") == REJECTED_NUMERIC_MISMATCH:
                for it in l4items:
                    latest_v = _l4_num(it.get("value"))
                    eff_v = _l4_signed(claim_num, latest_v, claim)
                    if _l4_close(eff_v, latest_v, claim_tol):
                        doc = next((e["doc"] for e in corpus
                                    if e["doc_id"] == it.get("doc_id")), None)
                        spans = _claim_spans(claim)
                        window = (_window_for(doc, int(it.get("page_number") or 1),
                                              spans[0] if spans else str(it.get("verbatim") or ""))
                                  if doc is not None else str(it.get("verbatim") or ""))
                        rescued = {"status": "repaired",
                                   "repair": "table_scale_canonicalization",
                                   "doc_id": it.get("doc_id"),
                                   "page_number": it.get("page_number"),
                                   "snippet": str(it.get("verbatim") or "")[:300],
                                   "window": window, "spans": spans,
                                   "hits": [{"doc_id": it.get("doc_id"),
                                             "page_number": it.get("page_number"),
                                             "span": spans[0][:200] if spans else "",
                                             "mode": "exact"}] if spans else []}
                        break
            if rescued is None:
                item["fail"] = l1
                interim.append(item)
                continue
            l1 = rescued
        item["ground"] = l1
        l2 = _l2_verify(claim, l1, corpus, graphs, corpus_graph, full_texts, order_ids, spec)
        if l2 is not None and l2.get("code") in (REJECTED_STALE_OVERRIDE,
                                                REJECTED_SUPERSEDED_BY_AMENDMENT):
            # L4 seam (40.1R): a claim citing the amendment's restated line
            # verbatim can trip L2 stale-override because L1 located the
            # identical label line in the original filing first. When the
            # reconciled table proves the claim equals the LATEST value
            # with amendment provenance, typed L4 evidence beats stale;
            # a typed L4 fail (superseded/scale) likewise preempts stale.
            l4f, _ml, l4items = _l4_table_check(claim, l1, tables_rec)
            claim_num, claim_tol = _l4_claim_value(claim.get("value"))
            if claim_num is None:
                claim_num, claim_tol = _l4_claim_value(claim.get("amount"))
            rescued_l2 = None
            if l4f is None and _ml:
                for it in l4items:
                    latest_v = _l4_num(it.get("value"))
                    eff_v = _l4_signed(claim_num, latest_v, claim)
                    chain = it.get("chain") or []
                    amd_doc = str(it.get("doc_id") or "")
                    if chain and isinstance(chain[-1], dict) and chain[-1].get("doc_id"):
                        amd_doc = str(chain[-1]["doc_id"])
                    if _l4_close(eff_v, latest_v, claim_tol) and amd_doc \
                            and amd_doc != str(l1.get("doc_id") or ""):
                        rescued_l2 = {"status": "repaired",
                                      "repair": "l4_latest_preempts_stale_override",
                                      "doc_id": amd_doc,
                                      "page_number": it.get("page_number"),
                                      "snippet": str(it.get("verbatim") or "")[:300],
                                      "window": l1.get("window", ""),
                                      "spans": l1.get("spans") or _claim_spans(claim),
                                      "hits": l1.get("hits") or []}
                        break
            if rescued_l2 is not None:
                item["ground"] = rescued_l2
            elif l4f is not None:
                item["fail"] = l4f
            else:
                item["fail"] = l2
        elif l2 is not None:
            item["fail"] = l2
        interim.append(item)

    # -- Phase B: global arithmetic (invariants + derived + threshold) ----
    fields_result: dict[str, dict[str, Any]] = {}
    for item in interim:
        if item.get("absence") or item.get("fail"):
            continue
        claim = item["claim"]
        g = item["ground"]
        if _is_answer_label(claim.get("value", None)):
            continue
        fields_result.setdefault(item["field"], {
            "value": claim.get("value"), "verbatim": (g.get("spans") or [""])[0],
            "grounded": True, "page_number": g.get("page_number"),
            "doc_id": g.get("doc_id")})
    arith_fail: dict[str, dict[str, Any]] = {}
    if cschema is not None:
        try:
            from .verify.invariants import check_invariants
            invs = list(getattr(cschema, "invariants", None) or [])
        except Exception:
            invs = []
            check_invariants = None  # type: ignore
        if invs and check_invariants is not None:
            try:
                violations = check_invariants(fields_result, invs)
            except Exception:
                violations = []
            for v in violations:
                if not isinstance(v, dict):
                    continue
                for f in v.get("fields", []) or []:
                    arith_fail.setdefault(str(f), {
                        "reason": f"schema invariant violated: {v.get('message', v.get('rule'))!r}",
                        "evidence": {"rule": v.get("rule"), "values": v.get("values", {})}})
        try:
            derived_specs = list(getattr(cschema, "derived_fields", None) or [])
        except Exception:
            derived_specs = []
        if derived_specs:
            try:
                from .algebra import evaluate_derived_fields
                derived = evaluate_derived_fields(derived_specs, fields_result)
            except Exception:
                derived = {}
            for name, rec in (derived or {}).items():
                if not isinstance(rec, dict) or name not in fields_result:
                    continue
                claimed = fields_result[name].get("value")
                if rec.get("grounded") and claimed is not None:
                    if not _values_equal(rec.get("value"), claimed):
                        arith_fail.setdefault(str(name), {
                            "reason": f"derived value {rec.get('value')!r} != claimed {claimed!r}",
                            "evidence": {"derived": rec.get("value"), "claimed": claimed}})
                elif not rec.get("grounded") and claimed is not None:
                    deps = rec.get("depends_on") or []
                    if deps and all((fields_result.get(d) or {}).get("grounded") for d in deps):
                        arith_fail.setdefault(str(name), {
                            "reason": f"derived field {name!r} fails closed ({rec.get('note', rec.get('abstain_kind'))}) "
                                      f"but claim asserts {claimed!r}",
                            "evidence": {"claimed": claimed, "note": rec.get("note", "")[:200]}})

    # -- Phase C: finalize ------------------------------------------------
    results: list[dict[str, Any]] = []
    for item in interim:
        claim = item["claim"]
        cid = item["claim_id"]
        c_ms = round((time.perf_counter() - item["t0"]) * 1000.0, 2)
        if item.get("absence"):
            ev = claim.get("absence_evidence", absence_evidence)
            ok, why = _absence_evidence_ok(ev)
            if ok and _holes_empty(holes):
                results.append({"claim_id": cid, "field": item["field"],
                                "verdict": ABSENT_CERTIFIED, "code": ABSENT_CERTIFIED,
                                "reason": "absence backed by full coverage + cleared residual audit",
                                "evidence": {"coverage": "full", "holes": []},
                                "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            elif holes["low_quality_scan"]:
                results.append({"claim_id": cid, "field": item["field"],
                                "verdict": NEEDS_REVIEW, "code": UNCERTIFIED_LOW_QUALITY_SCAN,
                                "reason": f"bare absence claim over {len(holes['low_quality_scan'])} "
                                          f"low-quality scan page(s); escalated to surface accounting",
                                "evidence": {"holes": holes["low_quality_scan"][:8]},
                                "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            elif holes["visual"]:
                results.append({"claim_id": cid, "field": item["field"],
                                "verdict": NEEDS_REVIEW, "code": UNCERTIFIED_VISUAL_GAP,
                                "reason": f"bare absence claim over {len(holes['visual'])} "
                                          "uninspected visual region(s); escalated to surface accounting",
                                "evidence": {"holes": holes["visual"][:8]},
                                "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            elif holes["external_gaps"]:
                results.append({"claim_id": cid, "field": item["field"],
                                "verdict": NEEDS_REVIEW, "code": UNCERTIFIED_EXTERNAL_GAP,
                                "reason": f"bare absence claim with {len(holes['external_gaps'])} "
                                          "unresolved external reference(s); escalated to surface accounting",
                                "evidence": {"holes": holes["external_gaps"][:8]},
                                "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            else:
                results.append({"claim_id": cid, "field": item["field"],
                                "verdict": NEEDS_REVIEW, "code": UNCERTIFIED_ABSENCE_CLAIM,
                                "reason": f"bare external absence claim without Leg 34-36 coverage evidence "
                                          f"({why}); escalated to surface accounting",
                                "evidence": {}, "layer": "L3",
                                "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        if item.get("fail") is not None:
            f = item["fail"]
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": f.get("verdict", "REJECTED"),
                            "code": f.get("code", REJECTED_UNGROUNDED),
                            "reason": f.get("reason", ""), "evidence": f.get("evidence", {}),
                            "layer": f.get("layer", "L1"), "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        g = item["ground"]
        # -- L4: quantitative / restatement / program lock -------------------
        # Runs before L3 arithmetic payloads: a superseded, scale-drifted,
        # prose-drifted, carve-out-omitting, or basket-breaching claim is
        # rejected with its typed L4 code, not a generic arithmetic code.
        l4f, _l4_latest, l4items = _l4_table_check(claim, g, tables_rec)
        if l4f is None:
            l4f = _l4_crop_check(claim, g,
                                 env_crops + _l4_normalize_crops(None, claim), l4items)
        if l4f is None:
            claim_prog = prog_obj
            if claim_prog is None:
                claim_prog = claim.get("rule_program", claim.get("program"))
            l4f = _l4_program_check(claim, g, fields_result, claim_prog, tables_rec,
                                    envelope_items, valid_as_of=valid_as_of, as_of=as_of,
                                    filed_as_of=filed_as_of)
        if l4f is not None:
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": l4f.get("verdict", "REJECTED"),
                            "code": l4f.get("code", REJECTED_UNGROUNDED),
                            "reason": l4f.get("reason", ""),
                            "evidence": l4f.get("evidence", {}),
                            "layer": "L4", "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        # E6: verified-by-rounding (within ½-ULP of stated precision but not
        # exact) certifies with repair and carries the ULP evidence.
        _cn, _ctol = _l4_claim_value(claim.get("value"))
        if _cn is None:
            _cn, _ctol = _l4_claim_value(claim.get("amount"))
        _round_ev: dict[str, Any] | None = None
        if _cn is not None and isinstance(claim.get("value", claim.get("amount")), str):
            for _it in l4items:
                _latest = _l4_num(_it.get("value"))
                _eff = _l4_signed(_cn, _latest, claim)
                if _latest is None or _eff is None:
                    continue
                _diff = abs(_eff - _latest)
                if _diff > max(0.01, 1e-9 * max(abs(_eff), abs(_latest))) \
                        and _l4_close(_eff, _latest, _ctol):
                    _round_ev = dict(_l4_item_evidence(_it, _eff),
                                     ulp_tol=_ctol, abs_diff=_diff,
                                     rounding="claim_precision_half_ulp")
                    break
        if _round_ev is not None:
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": CERTIFIED_WITH_REPAIR, "code": CERTIFIED_WITH_REPAIR,
                            "reason": "verified by stated-precision rounding (½-ULP) "
                                      "against reconciled table value",
                            "evidence": _round_ev, "layer": "L4",
                            "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        # Claim-level arithmetic payloads (explicit math assertions).
        payload_fail: dict[str, Any] | None = None
        if claim.get("table_check") is not None:
            ok, why = _check_table_payload(claim.get("table_check"), corpus_blob)
            if not ok:
                payload_fail = {"reason": why, "evidence": {"table_check": claim.get("table_check")}}
        if payload_fail is None and claim.get("expr") is not None:
            try:
                from .algebra import evaluate
                local_fields = dict(fields_result)
                local_fields.setdefault(item["field"], {
                    "value": claim.get("value"), "verbatim": (g.get("spans") or [""])[0],
                    "grounded": True})
                er = evaluate(claim["expr"], local_fields)
                expected = claim.get("expected", claim.get("value"))
                if expected is not None and not _values_equal(er.get("value"), expected):
                    payload_fail = {"reason": f"expr evaluates to {er.get('value')!r} != expected {expected!r}",
                                    "evidence": {"evaluated": er.get("value"), "expected": expected}}
            except Exception as e:
                payload_fail = {"reason": f"expr fails closed: {e}",
                                "evidence": {"expr": str(claim.get("expr"))[:200]}}
        if payload_fail is None and spec is not None and spec.threshold_ast is not None:
            if not _is_answer_label(claim.get("value", None)) and claim.get("value") is not None:
                try:
                    from .algebra import collect_leaf_refs, evaluate
                    refs = collect_leaf_refs(spec.threshold_ast)
                    if refs and all(r.get("field") for r in refs):
                        # Per-field binding: each ref resolves to its own
                        # field's grounded record (fields_result), with the
                        # current claim overlaying its own field. Binding
                        # every ref to this claim's value breaks multi-field
                        # thresholds.
                        local_fields = dict(fields_result)
                        local_fields[item["field"]] = {
                            "value": claim.get("value"),
                            "verbatim": (g.get("spans") or [""])[0], "grounded": True}
                        missing = [str(r["field"]) for r in refs
                                   if str(r["field"]) not in local_fields]
                        if missing:
                            payload_fail = {
                                "reason": f"threshold_ast fails closed: missing field(s) {missing}",
                                "evidence": {"threshold": str(spec.threshold_ast)[:200],
                                             "value": claim.get("value"), "missing": missing}}
                        else:
                            er = evaluate(spec.threshold_ast,
                                          {str(r["field"]): local_fields[str(r["field"])] for r in refs})
                            if er.get("kind") == "bool" and er.get("value") is False:
                                payload_fail = {
                                    "reason": "claim value violates predicate threshold_ast",
                                    "evidence": {"threshold": "false", "value": claim.get("value")}}
                except Exception as e:
                    # Fail closed: currency/unit mismatches and other
                    # AlgebraErrors must reject, never silently verify.
                    payload_fail = {
                        "reason": f"threshold_ast fails closed: {e}",
                        "evidence": {"threshold": str(spec.threshold_ast)[:200],
                                     "value": claim.get("value"), "error": str(e)[:200]}}
        if payload_fail is None and item["field"] in arith_fail:
            payload_fail = arith_fail[item["field"]]
        if payload_fail is not None:
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": "REJECTED", "code": REJECTED_ARITHMETIC_VIOLATION,
                            "reason": payload_fail["reason"],
                            "evidence": payload_fail.get("evidence", {}),
                            "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        # Positive completeness for unique/enumeration modes needs hole-free rooms.
        if spec is not None and spec.polarity_mode in ("unique", "enumeration") and not _holes_empty(holes):
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": NEEDS_REVIEW, "code": UNCERTIFIED_COMPLETENESS_GAP,
                            "reason": "positive grounded but uniqueness/completeness unverifiable over holes",
                            "evidence": {"doc_id": g.get("doc_id"), "page_number": g.get("page_number"),
                                         "holes": {k: v[:4] for k, v in holes.items()}},
                            "layer": "L3", "cost_usd": 0.0, "wall_ms": c_ms})
            continue
        if g.get("status") == "repaired":
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": CERTIFIED_WITH_REPAIR, "code": CERTIFIED_WITH_REPAIR,
                            "reason": f"grounded with repair ({g.get('repair', 'location')})",
                            "evidence": {"doc_id": g.get("doc_id"), "page_number": g.get("page_number"),
                                         "snippet": (g.get("snippet") or "")[:300],
                                         "repair": g.get("repair")},
                            "layer": "L1", "cost_usd": 0.0, "wall_ms": c_ms})
        else:
            results.append({"claim_id": cid, "field": item["field"],
                            "verdict": VERIFIED, "code": VERIFIED,
                            "reason": "grounded, parity-checked, composition-clean",
                            "evidence": {"doc_id": g.get("doc_id"), "page_number": g.get("page_number"),
                                         "snippet": (g.get("snippet") or "")[:300]},
                            "layer": "L1", "cost_usd": 0.0, "wall_ms": c_ms})

    summary = {"total": len(results), "verified": 0, "repaired": 0,
               "absent_certified": 0, "rejected": 0, "uncertified": 0, "needs_review": 0}
    for r in results:
        if r["verdict"] == VERIFIED:
            summary["verified"] += 1
        elif r["verdict"] == CERTIFIED_WITH_REPAIR:
            summary["repaired"] += 1
        elif r["verdict"] == ABSENT_CERTIFIED:
            summary["absent_certified"] += 1
        elif r["verdict"] == "REJECTED":
            summary["rejected"] += 1
            if str(r["code"]).startswith("UNCERTIFIED"):
                summary["uncertified"] += 1
        else:
            summary["needs_review"] += 1
            if str(r["code"]).startswith("UNCERTIFIED"):
                summary["uncertified"] += 1
    ok = all(r["verdict"] in _PASS_VERDICTS for r in results)
    code = "ALL_CERTIFIED" if ok else (
        "HAS_REJECTIONS" if summary["rejected"] else "HAS_UNCERTIFIED")
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"ok": ok, "code": code,
            "predicate": spec.to_dict() if spec else None,
            "corpus": [{"doc_id": e["doc_id"], "role": e["role"],
                        "pages": len(e["doc"].pages or [])} for e in corpus],
            "results": results, "summary": summary, "holes": holes,
            "l4": {"tables_reconciled": bool(tables_rec),
                   "table_items": len(tables_rec["items"]) if tables_rec else 0,
                   "tables_decision": tables_rec.get("decision") if tables_rec else None,
                   "rule_program": getattr(prog_obj, "program_id", None),
                   "heal_crops": len(env_crops),
                   "rejected": sum(1 for r in results
                                   if r.get("layer") == "L4" and r.get("verdict") == "REJECTED")},
            "tables_reconciliation": (
                {"decision": tables_rec.get("decision"),
                 "items": len(tables_rec["items"]),
                 "violations": len(tables_rec.get("violations") or [])}
                if tables_rec else None),
            "rule_program": ({"program_id": getattr(prog_obj, "program_id", None)}
                             if prog_obj is not None else None),
            "cost_usd": 0.0, "wall_ms": wall_ms, "firewall_version": FIREWALL_VERSION}

# ---------------------------------------------------------------------------
# Leg 40.3: replay-verified ``firewall_verdicts`` cert-bundle block
# ---------------------------------------------------------------------------

FIREWALL_BLOCK_VERSION = "1.0"

_FW_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FW_VERDICTS = frozenset(
    {VERIFIED, CERTIFIED_WITH_REPAIR, ABSENT_CERTIFIED, "REJECTED", NEEDS_REVIEW})
_FW_PASS_CODES = frozenset({VERIFIED, CERTIFIED_WITH_REPAIR, ABSENT_CERTIFIED})


def _fw_safe(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def _fw_strip_wall(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _fw_strip_wall(v) for k, v in obj.items() if k != "wall_ms"}
    if isinstance(obj, (list, tuple)):
        return [_fw_strip_wall(v) for v in obj]
    return obj


def firewall_verdicts_sha256(payload: Mapping[str, Any]) -> str:
    """Canonical payload digest (everything except ``firewall_sha256``)."""
    body = {k: v for k, v in payload.items() if k != "firewall_sha256"}
    blob = json.dumps(body, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _fw_summary(results: Sequence[Any]) -> dict[str, Any]:
    summary = {"total": len(results), "verified": 0, "repaired": 0,
               "absent_certified": 0, "rejected": 0, "uncertified": 0, "needs_review": 0}
    for r in results:
        if not isinstance(r, Mapping):
            continue
        verdict, code = str(r.get("verdict") or ""), str(r.get("code") or "")
        if verdict == VERIFIED:
            summary["verified"] += 1
        elif verdict == CERTIFIED_WITH_REPAIR:
            summary["repaired"] += 1
        elif verdict == ABSENT_CERTIFIED:
            summary["absent_certified"] += 1
        elif verdict == "REJECTED":
            summary["rejected"] += 1
            if code.startswith("UNCERTIFIED"):
                summary["uncertified"] += 1
        else:
            summary["needs_review"] += 1
            if code.startswith("UNCERTIFIED"):
                summary["uncertified"] += 1
    return summary


def _fw_store_spec(spec: Any) -> Any:
    if spec is None:
        return None
    if hasattr(spec, "to_dict") and not isinstance(spec, Mapping):
        spec = spec.to_dict()
    out = _fw_safe(spec)
    if isinstance(out, dict):
        out.pop("schema_sha256", None)
    return out


def _fw_safe_input(obj: Any) -> Any:
    """JSON-safe copy of a stored L4 input (tuples→lists, objects→dicts).

    ``by_key`` mappings are dropped at every level: ``reconcile_tables``
    keys them by ``(row_key, period_key)`` tuples (not JSON-portable) and
    ``_l4_normalize_tables`` rebuilds them from ``items`` on replay.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if hasattr(obj, "to_dict") and not isinstance(obj, Mapping):
        obj = obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _fw_safe_input(v) for k, v in obj.items() if k != "by_key"}
    if isinstance(obj, (list, tuple)):
        return [_fw_safe_input(v) for v in obj]
    return _fw_safe(obj)


def build_firewall_verdicts_block(
    result: Mapping[str, Any], claims: Any, *, predicate: Any = None,
    schema: Any = None, absence_evidence: Any = None,
    tables_reconciliation: Any = None, rule_program: Any = None,
    program: Any = None, basket_items: Any = None, items: Any = None,
    heal_crops: Any = None, valid_as_of: str | None = None,
    as_of: str | None = None, filed_as_of: str | None = None,
) -> dict[str, Any]:
    """Freeze a ``certify_external`` result as a hash-locked bundle block.

    Claims are stored normalized (``claim_id`` assigned) so replay can
    re-execute ``certify_external`` from the documents alone. ``wall_ms``
    fields are stripped (non-deterministic, never part of the lock). L4
    inputs (``tables_reconciliation``, ``rule_program``/``program``,
    ``basket_items``/``items``, ``heal_crops``, ``valid_as_of``/``as_of``,
    ``filed_as_of``) are persisted JSON-safe so L4 runs replay identically;
    absent inputs stay ``None`` (pre-L4 blocks replay via auto-reconcile).
    """
    res = _fw_strip_wall(_fw_safe(dict(result)))
    _eff_program = rule_program if rule_program is not None else program
    _eff_items = basket_items if basket_items is not None else items
    block: dict[str, Any] = {
        "block_version": FIREWALL_BLOCK_VERSION,
        "firewall_version": res.get("firewall_version") or FIREWALL_VERSION,
        "ok": bool(res.get("ok")),
        "code": res.get("code"),
        "corpus": res.get("corpus") or [],
        "claims": _fw_safe(_normalize_claims(claims)),
        "predicate": _fw_store_spec(predicate),
        "schema": _fw_store_spec(schema),
        "absence_evidence": _fw_store_spec(absence_evidence),
        "tables_reconciliation": _fw_safe_input(tables_reconciliation),
        "rule_program": _fw_safe_input(_eff_program),
        "basket_items": _fw_safe_input(_eff_items),
        "heal_crops": _fw_safe_input(heal_crops),
        "valid_as_of": valid_as_of,
        "as_of": as_of,
        "filed_as_of": filed_as_of,
        "results": res.get("results") or [],
        "summary": res.get("summary") or {},
        "holes": res.get("holes") or {},
    }
    block["firewall_sha256"] = firewall_verdicts_sha256(block)
    return block


def validate_firewall_verdicts(block: Any) -> list[str]:
    """Fail-closed block schema + internal-consistency validation."""
    errs: list[str] = []
    if not isinstance(block, Mapping):
        return ["firewall_verdicts must be a JSON object"]
    if block.get("block_version") != FIREWALL_BLOCK_VERSION:
        errs.append(f"block_version must be {FIREWALL_BLOCK_VERSION!r}")
    sha = str(block.get("firewall_sha256") or "")
    if not _FW_HEX64_RE.match(sha):
        errs.append("firewall_sha256 must be 64-hex")
    elif sha != firewall_verdicts_sha256(block):
        errs.append("firewall_sha256 mismatch (tamper lock)")
    if str(block.get("code") or "") not in ("ALL_CERTIFIED", "HAS_REJECTIONS", "HAS_UNCERTIFIED"):
        errs.append(f"code {block.get('code')!r} invalid")
    claims = block.get("claims")
    if not isinstance(claims, list):
        errs.append("claims must be a list (required for replay)")
    for _key in ("tables_reconciliation", "rule_program"):
        _v = block.get(_key)
        if _v is not None and not isinstance(_v, Mapping):
            errs.append(f"{_key} must be an object or null")
    for _key in ("basket_items", "heal_crops"):
        _v = block.get(_key)
        if _v is not None and not isinstance(_v, list):
            errs.append(f"{_key} must be a list or null")
    for _key in ("valid_as_of", "as_of", "filed_as_of"):
        _v = block.get(_key)
        if _v is not None and not isinstance(_v, str):
            errs.append(f"{_key} must be a string or null")
    corpus = block.get("corpus")
    if not isinstance(corpus, list) or any(
            not isinstance(c, Mapping) or "doc_id" not in c for c in (corpus or [])):
        errs.append("corpus must be a list of {doc_id, role, pages} rows")
        corpus = []
    results = block.get("results")
    if not isinstance(results, list):
        errs.append("results must be a list")
        results = []
    for i, r in enumerate(results):
        if not isinstance(r, Mapping):
            errs.append(f"results[{i}] must be an object")
            continue
        if not r.get("claim_id"):
            errs.append(f"results[{i}] missing claim_id")
        verdict = str(r.get("verdict") or "")
        if verdict not in _FW_VERDICTS:
            errs.append(f"results[{i}] unknown verdict {verdict!r}")
        code = str(r.get("code") or "")
        if code not in _FW_PASS_CODES and not code.startswith(("REJECTED_", "UNCERTIFIED_")):
            errs.append(f"results[{i}] unknown code {code!r}")
        if str(r.get("layer") or "") not in ("L1", "L2", "L3", "L4"):
            errs.append(f"results[{i}] unknown layer {r.get('layer')!r}")
    want_summary = _fw_summary(results)
    if _fw_safe(block.get("summary") or {}) != want_summary:
        errs.append(f"summary != recomputed {want_summary!r} from results")
    want_ok = all(str(r.get("verdict") or "") in _PASS_VERDICTS
                  for r in results if isinstance(r, Mapping))
    if bool(block.get("ok")) != want_ok:
        errs.append(f"ok {block.get('ok')!r} != recomputed {want_ok!r} from results")
    want_code = "ALL_CERTIFIED" if want_ok else (
        "HAS_REJECTIONS" if want_summary["rejected"] else "HAS_UNCERTIFIED")
    if str(block.get("code") or "") in ("ALL_CERTIFIED", "HAS_REJECTIONS", "HAS_UNCERTIFIED") \
            and str(block.get("code") or "") != want_code:
        errs.append(f"code {block.get('code')!r} != recomputed {want_code!r}")
    return errs


def replay_firewall_verdicts(
    block: Any, docs: Any, *, claims: Any = None, predicate: Any = None,
    schema: Any = None, absence_evidence: Any = None,
    tables_reconciliation: Any = None, rule_program: Any = None,
    basket_items: Any = None, heal_crops: Any = None,
    valid_as_of: str | None = None, as_of: str | None = None,
    filed_as_of: str | None = None,
) -> dict[str, Any]:
    """Re-run ``certify_external`` from stored inputs and compare sections.

    Stored L4 inputs (``tables_reconciliation``, ``rule_program``,
    ``basket_items``, ``heal_crops``, ``valid_as_of``/``as_of``,
    ``filed_as_of``) are forwarded unless overridden; pre-L4 blocks store
    ``None`` and replay via the auto-reconcile defaults.
    """
    t0 = time.perf_counter()
    checks: dict[str, Any] = {}
    errors: list[str] = []
    if not isinstance(block, Mapping):
        return {"ok": False, "errors": ["firewall_verdicts must be an object"],
                "checks": {"schema": False},
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    schema_errs = validate_firewall_verdicts(block)
    checks["schema"] = not schema_errs
    checks["firewall_sha"] = not any("firewall_sha256" in e for e in schema_errs)
    errors.extend(schema_errs)
    if schema_errs:
        return {"ok": False, "errors": errors, "checks": checks,
                "stored_code": block.get("code"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    try:
        norm = _normalize_corpus(docs)
    except Exception as e:
        return {"ok": False, "errors": [f"docs normalization failed: {e!r}"],
                "checks": checks, "stored_code": block.get("code"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    by_id = {e["doc_id"]: e for e in norm}
    ordered: list[tuple[str, Any, str]] = []
    for row in block.get("corpus") or []:
        did = str(row.get("doc_id") or "")
        entry = by_id.get(did)
        if entry is None:
            errors.append(f"corpus doc_id {did!r} not present in supplied docs")
            continue
        ordered.append((did, entry["doc"], str(row.get("role") or entry["role"])))
    if errors or not ordered:
        return {"ok": False, "errors": errors or ["no corpus docs matched stored block"],
                "checks": checks, "stored_code": block.get("code"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    eff_claims = claims if claims is not None else (block.get("claims") or [])
    eff_pred = predicate if predicate is not None else block.get("predicate")
    eff_schema = schema if schema is not None else block.get("schema")
    eff_abs = absence_evidence if absence_evidence is not None else block.get("absence_evidence")
    eff_tables = tables_reconciliation if tables_reconciliation is not None \
        else block.get("tables_reconciliation")
    eff_program = rule_program if rule_program is not None else block.get("rule_program")
    eff_items = basket_items if basket_items is not None else block.get("basket_items")
    eff_crops = heal_crops if heal_crops is not None else block.get("heal_crops")
    eff_valid = valid_as_of if valid_as_of is not None else block.get("valid_as_of")
    eff_as_of = as_of if as_of is not None else block.get("as_of")
    eff_filed = filed_as_of if filed_as_of is not None else block.get("filed_as_of")
    try:
        recomputed = certify_external(
            ordered, eff_claims, predicate=eff_pred, schema=eff_schema,
            absence_evidence=eff_abs, tables_reconciliation=eff_tables,
            rule_program=eff_program, basket_items=eff_items,
            heal_crops=eff_crops, valid_as_of=eff_valid, as_of=eff_as_of,
            filed_as_of=eff_filed)
    except Exception as e:
        return {"ok": False, "errors": [f"firewall replay raised {e!r}"],
                "checks": checks, "stored_code": block.get("code"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    rec = _fw_strip_wall(_fw_safe(recomputed))
    section_ok: dict[str, bool] = {}
    for key in ("ok", "code", "corpus", "results", "summary", "holes"):
        same = _fw_safe(block.get(key)) == rec.get(key)
        section_ok[key] = same
        if not same:
            errors.append(f"{key} mismatch: stored={_fw_safe(block.get(key))!r:.200} "
                          f"replayed={rec.get(key)!r:.200}")
    checks["replay"] = all(section_ok.values())
    checks.update({f"section:{k}": v for k, v in section_ok.items()})
    return {"ok": not errors, "errors": errors, "checks": checks,
            "stored_code": block.get("code"), "replayed_code": rec.get("code"),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
