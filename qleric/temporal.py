"""Bitemporal deal-room state machine and grounded semantic impact diff.

Stdlib + internal ingest/layout/corpus modules only. Zero model calls,
zero mandatory ML deps, zero packs/primitives imports. Every returned
value, window bound, numeric delta, and polarity flip cites a verbatim
span verified against source pages (``$0``, ``0.00`` false grounds).

Two time axes per rule:

* **valid time** (``valid_from``/``valid_to``, ISO ``YYYY-MM-DD``): when a
  clause holds force. A temporary waiver holds during ``[t1, t2]`` and the
  room automatically snaps back to the underlying rule after ``t2``.
* **filed time** (``filed_at``): when the instrument entered the room.
  Optional ``filed_as_of`` replays the room with only what was filed by
  that date (late-filed backdated instruments stay invisible).

Validity bounds come from explicit dated language (``as of``/``dated``/
``from``/``through``/``until`` cues plus month-name and ISO dates) with
``CorpusDoc.date_iso`` fallback. Operative ranking is latest
``(valid_from, filed_at, order_index)`` wins among rules active on the
``as_of`` date, so waiver snap-back falls out with no special cases.
"""

from __future__ import annotations

import copy as _copy
from dataclasses import dataclass, replace
import datetime as _dt
import re
from typing import Any, Mapping, Sequence

from . import grounding
from .corpus.types import CorpusGraph
from .ingest.types import Document
from .layout.graph import _DEF_STOPLIST, _canon_bare, _canon_nid, _extract_typed_refs, build_graph
from .layout.tree import build_tree, find_node_for_span, iter_nodes
from .resolve.patches import _canon_sec_id, _extract_section_patches

TEMPORAL_VERSION = "1.0"

__all__ = [
    "TEMPORAL_VERSION",
    "TemporalRule",
    "normalize_as_of",
    "extract_validity",
    "build_temporal_index",
    "resolve_as_of",
    "diff_corpus_versions",
    "diff_defined_terms",
    "locate_covenant_deltas",
]

# ---------------------------------------------------------------------------
# Date scanning (month names + ISO + numeric). No packs-owned tokens here.
# ---------------------------------------------------------------------------

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_ALT = (
    r"jan(?:uary)?\.?|feb(?:ruary)?\.?|mar(?:ch)?\.?|apr(?:il)?\.?|may\.?|"
    r"jun(?:e)?\.?|jul(?:y)?\.?|aug(?:ust)?\.?|sep(?:t(?:ember)?)?\.?|"
    r"oct(?:ober)?\.?|nov(?:ember)?\.?|dec(?:ember)?\.?"
)
_ISO_DATE = r"(\d{4})-(\d{1,2})-(\d{1,2})"
_MDY_TXT_DATE = rf"({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})"
_DMY_TXT_DATE = rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+|of\s+)?({_MONTH_ALT})\s*,?\s*(\d{{4}})"
_MDY_NUM_DATE = r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b"

_ISO_RE = re.compile(_ISO_DATE)
_MDY_TXT_RE = re.compile(_MDY_TXT_DATE, re.I)
_DMY_TXT_RE = re.compile(_DMY_TXT_DATE, re.I)
_MDY_NUM_RE = re.compile(_MDY_NUM_DATE)
_DATE_ANY_RE = re.compile(
    rf"{_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE}", re.I
)

_FROM_DATED = r"dated?|date\s*:?"
_FROM_REST = (
    r"as\s+of|from|beginning|starting|commenc\w*|"
    r"entered\s+into\s+(?:on|as\s+of)?|"
    r"takes?\s+effect\s+on|in\s+effect\s+from|comes?\s+into\s+force\s+"
    r"(?:on|as\s+of|from)?"
)
_TO_CUES = (
    r"through|until|up\s+to(?:\s+and\s+including)?|"
    r"valid\s+(?:through|until|to)|"
    r"remain\w*\s+[^.\n]{0,40}?(?:through|until)|"
    r"(?:ceas|laps|end)\w*\s+(?:on|as\s+of)?"
)
_FILED_EXPLICIT = r"filed|recorded|lodged|submitted"

_FROM_DATED_RE = re.compile(rf"(?i)\b(?:{_FROM_DATED})\b")
_FROM_REST_RE = re.compile(rf"(?i)\b(?:{_FROM_REST})\b")
_TO_CUE_RE = re.compile(rf"(?i)\b(?:{_TO_CUES})\b")
_FILED_EXPLICIT_RE = re.compile(rf"(?i)\b(?:{_FILED_EXPLICIT})\b\s*(?:on|as\s+of)?")
_FILED_DATED_RE = re.compile(r"(?i)\bdated?\b\s*(?:on|as\s+of)?")
_CUE_CACHE: dict[str, re.Pattern] = {}


def _compile_cues(patterns: Sequence[str]) -> tuple[re.Pattern, ...]:
    """Compile caller-supplied cue patterns (case-insensitive, cached)."""
    out: list[re.Pattern] = []
    for pat in patterns or ():
        if not pat:
            continue
        try:
            key = f"i:{pat}"
            compiled = _CUE_CACHE.get(key)
            if compiled is None:
                compiled = re.compile(pat, re.I)
                if len(_CUE_CACHE) < 64:
                    _CUE_CACHE[key] = compiled
            out.append(compiled)
        except re.error:
            continue
    return tuple(out)


_FROM_TO_PAIR_RE = re.compile(
    rf"(?i)\bfrom\b\s*(?:{_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE})"
    rf"\s*(?:to|through|until)\s*"
    rf"({_ISO_DATE}|{_MDY_TXT_DATE}|{_DMY_TXT_DATE}|{_MDY_NUM_DATE})"
)
_TEMP_CUE_RE = re.compile(
    r"(?i)\b(?:waiv|suspend|temporar|forbear|moratorium|relief\s+period)\w*\b"
)
_SEC_ID_TOK = r"(?:[IVXLC]+|\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?(?:\([a-z0-9]+\))*|[A-Z](?:\.\d+)+)"
_SEC_KIND = r"(?:Section|Sec\.|Clause|Article|Art\.|Item|Part|Paragraph|Para\.|Rule|§+)"
# Affirmative operative suspension syntax only: bare "waiver" mentions and
# negated boilerplate ("Nothing ... shall be deemed a waiver") must never
# suspend a live clause.
_SUSPEND_SHAPE_A_RE = re.compile(
    rf"(?i)\b{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})\s+"
    r"(?:is|are|shall\s+be|will\s+be)\s+(?:hereby\s+)?(?:suspended|waived|forborne)\b"
)
_SUSPEND_SHAPE_B_RE = re.compile(
    r"(?i)\b(?:suspend(?:s|ed|ing)?|waiv(?:es?|ed|ing)|forbear(?:s|d|ing)?|forbore)\s+"
    r"(?:the\s+)?(?:(?:operation|application|requirements?|provisions?|terms|compliance)\s+(?:of|with)\s+)?"
    rf"{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})"
)
_SUSPEND_SHAPE_C_RE = re.compile(
    r"(?i)\b(?:suspension|waiver|forbearance)\s+of\s+"
    rf"{_SEC_KIND}\s*(?:No\.?\s*)?({_SEC_ID_TOK})"
)
_SUSPEND_NEG_RE = re.compile(
    r"(?i)(?:\bno\b(?!\.)|\bnot\b|\bnothing\b|\bnor\b|\bnever\b|\bwithout\b|\bcannot\b|\bcan\'t\b)"
    r"[^.\n;]{0,40}\b(?:waiv|suspend|temporar|forbear)"
    r"|\bdeem\w*\b[^.\n;]{0,20}\b(?:waiv|suspend)"
    r"|\bnon-?\s*waiver\b"
)

_MONEY_RE = re.compile(
    r"(?:\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b)\s*\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?\s*(?:million|billion|thousand|m\b|k\b)?"
    r"|\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?\s*(?:USD|EUR|GBP)\b", re.I
)
_CUR_RE = re.compile(r"\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b", re.I)
_CUR_CODE = {"$": "USD", "€": "EUR", "£": "GBP", "USD": "USD", "EUR": "EUR", "GBP": "GBP"}
_PCT_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*%", re.I)
_COUNT_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:days?|months?|years?|dollars?|units?|shares?)\b", re.I
)
_SCALE_WORD = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
    "billion": 1e9, "trillion": 1e12,
}
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[\"“])")

_NEG_DEONTIC_RE = re.compile(
    r"(?i)\b(?:shall\s+not|must\s+not|may\s+not|will\s+not|cannot|can\s+not|"
    r"shall\s+never|must\s+never|is\s+prohibited|are\s+prohibited|"
    r"no\s+party\s+shall|not\s+be\s+permitted)\b"
)
_POS_DEONTIC_RE = re.compile(
    r"(?i)\b(?:shall|must|will|may|is\s+required\s+to|are\s+required\s+to|"
    r"is\s+permitted\s+to)\b"
)

_MIN_ISO = "0000-00-00"
_MAX_ISO = "9999-99-99"


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def _month_num(raw: str) -> int | None:
    return _MONTH_MAP.get((raw or "").strip().lower().rstrip("."))


def _iso_or_none(year: int, month: int, day: int) -> str | None:
    if not (1900 <= year <= 2100):
        return None
    try:
        _dt.date(year, month, day)
    except ValueError:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _match_to_iso(m: re.Match) -> str | None:
    txt = m.group(0)
    mi = _ISO_RE.search(txt)
    if mi:
        return _iso_or_none(int(mi.group(1)), int(mi.group(2)), int(mi.group(3)))
    mi = _MDY_TXT_RE.search(txt)
    if mi:
        mo = _month_num(mi.group(1))
        if mo:
            return _iso_or_none(int(mi.group(3)), mo, int(mi.group(2)))
        return None
    mi = _DMY_TXT_RE.search(txt)
    if mi:
        mo = _month_num(mi.group(2))
        if mo:
            return _iso_or_none(int(mi.group(3)), mo, int(mi.group(1)))
        return None
    mi = _MDY_NUM_RE.search(txt)
    if mi:
        yr = int(mi.group(3))
        if yr < 100:
            yr += 2000 if yr < 70 else 1900
        return _iso_or_none(yr, int(mi.group(1)), int(mi.group(2)))
    return None


def _scan_dates(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for m in _DATE_ANY_RE.finditer(text or ""):
        iso = _match_to_iso(m)
        if iso:
            out.append((iso, m.start(), m.end()))
    return out


def normalize_as_of(raw: str) -> str:
    """Normalize an ``as_of`` stamp (ISO or month-name/numeric) to ISO."""
    s = (raw or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        y, mo, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        iso = _iso_or_none(y, mo, d)
        if iso:
            return iso
        raise ValueError(f"unparseable as_of date: {raw!r}")
    for m in _DATE_ANY_RE.finditer(s):
        if m.group(0).strip(" ,.;:") and len(m.group(0)) >= len(s.strip()) - 2:
            iso = _match_to_iso(m)
            if iso:
                return iso
    hits = _scan_dates(s)
    if hits:
        return hits[0][0]
    raise ValueError(f"unparseable as_of date: {raw!r}")


# ---------------------------------------------------------------------------
# Validity windows
# ---------------------------------------------------------------------------


def _is_recital_cue(text: str, cue_start: int) -> bool:
    """True when a cue dates a cited instrument rather than this one."""
    seg_start = max(
        text.rfind(".", 0, cue_start), text.rfind(";", 0, cue_start),
        text.rfind("\n", 0, cue_start),
    ) + 1
    left = text[seg_start:cue_start]
    if re.search(r"(?i)\bthat\s+certain\b", left):
        return True
    if re.search(r"\bwith\s+an?\s+[A-Z][A-Za-z]*\s*$", left):
        return True
    if "this" in left.lower().split():
        return False
    return bool(re.search(
        r"(?i)\b[A-Za-z]+\s+(?:Agreement|Amendment|Schedule|Exhibit|Addendum)\s*,?\s*$", left
    ))


def _cue_date(
    text: str,
    cue_res: Sequence[re.Pattern],
    *,
    max_gap: int = 40,
    recital_guard: bool = False,
) -> tuple[str | None, str | None]:
    """First ISO date closely following any cue pattern, plus citing window."""
    if not text:
        return None, None
    dates = _scan_dates(text)
    if not dates:
        return None, None
    for cue_re in cue_res:
        for cm in cue_re.finditer(text):
            if recital_guard and _is_recital_cue(text, cm.start()):
                continue
            for iso, ds, de in dates:
                if ds < cm.end():
                    continue
                gap = text[cm.end():ds]
                if len(gap) > max_gap or "\n\n" in gap:
                    break
                window = text[max(0, cm.start() - 20):min(len(text), de + 4)].strip()
                return iso, " ".join(window.split())
    return None, None


def _header_text(doc: Document, limit: int = 1400) -> str:
    if not doc.pages:
        return ""
    return (doc.pages[0].text or "")[:limit]


def _context_around(text: str, needle: str, radius: int = 700) -> str:
    if not text or not needle:
        return (text or "")[:radius]
    low, low_n = text.lower(), needle.lower().strip()
    idx = low.find(low_n[:60]) if len(low_n) > 60 else low.find(low_n)
    if idx < 0:
        words = low_n.split()
        for w in words:
            if len(w) > 5:
                idx = low.find(w)
                if idx >= 0:
                    break
    if idx < 0:
        return text[:radius]
    return text[max(0, idx - radius):idx + len(needle) + radius]


@dataclass(frozen=True)
class TemporalRule:
    """One dated operative rule: value + valid window + filed stamp."""

    doc_id: str
    section_id: str
    value: str | None
    verbatim: str
    page_number: int
    valid_from: str | None
    valid_to: str | None
    filed_at: str | None
    supersedes: tuple[str, ...] = ()
    kind: str = "amend"
    order_index: int = 0
    window_verbatim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "section_id": self.section_id,
            "value": self.value,
            "verbatim": self.verbatim,
            "page_number": self.page_number,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "filed_at": self.filed_at,
            "supersedes": list(self.supersedes),
            "kind": self.kind,
            "order_index": self.order_index,
            "window_verbatim": self.window_verbatim,
        }


def extract_validity(
    doc: Document,
    doc_id: str,
    *,
    section_text: str = "",
    filed_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract ``(valid_from, valid_to, filed_at, is_temp)`` for one instrument.

    Section-local dated language wins over header language; header wins over
    the corpus ``date_iso`` fallback. All bounds cite a grounded window.
    Only domain-neutral cues live in this module; packs/callers pass extra
    deal-room vocabulary (e.g. ``qleric.packs.temporal_cues``) via
    ``from_cues``/``to_cues``/``filed_cues`` (regex strings, tried first).
    """
    header = _header_text(doc)
    full_head = "\n".join([(p.text or "")[:900] for p in doc.pages[:2]])
    section = section_text or ""

    from_res = (*_compile_cues(from_cues), _FROM_DATED_RE, _FROM_REST_RE)
    to_res = (*_compile_cues(to_cues), _TO_CUE_RE)
    filed_res = (*_compile_cues(filed_cues), _FILED_EXPLICIT_RE)

    sec_from, sec_from_win = _cue_date(section, from_res, recital_guard=True)
    sec_to, sec_to_win = _cue_date(section, to_res)
    head_from, head_from_win = _cue_date(header, from_res, recital_guard=True)
    head_to, head_to_win = _cue_date(header, to_res)
    full_from, full_from_win = _cue_date(full_head, from_res, recital_guard=True)
    full_to, full_to_win = _cue_date(full_head, to_res)

    # Explicit from..to pairs pin both bounds at once.
    pair_from: str | None = None
    pair_to: str | None = None
    pair_win = ""
    for blob in (section, header):
        pm = _FROM_TO_PAIR_RE.search(blob)
        if pm:
            d_all = _scan_dates(pm.group(0))
            if len(d_all) >= 2:
                pair_from, pair_to = d_all[0][0], d_all[-1][0]
                pair_win = " ".join(pm.group(0).split())
                break

    valid_from = sec_from or pair_from or head_from or full_from
    from_win = (
        sec_from_win if sec_from else (pair_win if pair_from else (head_from_win or full_from_win or ""))
    )
    valid_to = sec_to or pair_to or head_to or full_to
    to_win = (
        sec_to_win if sec_to else (pair_win if pair_to else (head_to_win or full_to_win or ""))
    )

    filed_at, filed_win = _cue_date(header, filed_res, recital_guard=True)
    if filed_at is None:
        filed_at, filed_win = _cue_date(full_head, filed_res, recital_guard=True)
    if filed_at is None:
        # No explicit filing stamp: a bare Dated line doubles as filed_at.
        filed_at, filed_win = _cue_date(header, (_FILED_DATED_RE,), recital_guard=True)
    if filed_at is None:
        filed_at, filed_win = _cue_date(full_head, (_FILED_DATED_RE,), recital_guard=True)
    if filed_at is None:
        filed_at = filed_fallback
        filed_win = ""
    if valid_from is None:
        valid_from = filed_at
        from_win = filed_win
    if filed_at is None:
        filed_at = valid_from

    # Guard against inverted windows (stray header dates): drop the bound.
    if valid_from and valid_to and valid_to < valid_from:
        valid_to, to_win = None, ""

    # Temporary intent needs affirmative (non-negated) phrasing paired with a
    # bounded window, a title cue, or an operative suspension shape — a bare
    # "waiver" mention in a permanent instrument is not a waiver.
    sec_temp, sec_op = _affirm_temp_flags(section)
    head_temp, head_op = _affirm_temp_flags(header)
    title_line = next((ln.strip() for ln in header.splitlines() if ln.strip()), "")
    title_temp, _ = _affirm_temp_flags(title_line[:160]) if len(title_line) <= 160 else (False, False)
    is_temp = (sec_temp or head_temp) and (
        valid_to is not None or title_temp or sec_op or head_op
    )

    return {
        "valid_from": valid_from,
        "valid_to": valid_to,
        "filed_at": filed_at,
        "is_temp": is_temp,
        "from_verbatim": from_win or "",
        "to_verbatim": to_win or "",
        "filed_verbatim": filed_win or "",
    }


def _coerce_corpus(
    corpus: Any,
) -> CorpusGraph:
    if isinstance(corpus, CorpusGraph):
        return corpus
    from .corpus import build_corpus_graph

    if isinstance(corpus, dict):
        return build_corpus_graph(corpus)
    if isinstance(corpus, (list, tuple)):
        return build_corpus_graph(list(corpus))
    raise TypeError(f"expected CorpusGraph/dict/sequence, got {type(corpus).__name__}")


def _grounded_hit(doc: Document, field: dict) -> dict[str, Any] | None:
    from .core import query

    res = query(doc, [field], None, deep=False)
    ent = (res.get("fields") or {}).get(field.get("name") or "") or {}
    if ent.get("value") is None or not ent.get("grounded"):
        return None
    verb = ent.get("verbatim") or ""
    loc = grounding.locate(verb, doc.pages, exact=True) if verb else None
    if not loc:
        return None
    return {"value": ent.get("value"), "verbatim": verb, "page_number": int(loc["page_number"])}


def _rule_section_id(doc: Document, verbatim: str) -> str:
    try:
        nodes = find_node_for_span(build_tree(doc), verbatim)
    except Exception:
        return ""
    return nodes[0].id if nodes else ""


def _affirm_temp_flags(text: str) -> tuple[bool, bool]:
    """Non-negated temp phrasing / operative suspension shape per clause."""
    has_temp = has_op = False
    for clause in _sentences(text or ""):
        if _SUSPEND_NEG_RE.search(clause):
            continue
        if _TEMP_CUE_RE.search(clause):
            has_temp = True
        if (_SUSPEND_SHAPE_A_RE.search(clause) or _SUSPEND_SHAPE_B_RE.search(clause)
                or _SUSPEND_SHAPE_C_RE.search(clause)):
            has_op = True
            has_temp = True
    return has_temp, has_op


def _suspension_targets(doc: Document) -> list[dict[str, Any]]:
    """Section ids this instrument suspends/waives without restating a value."""
    text = "\n".join(p.text or "" for p in doc.pages)
    targets: list[dict[str, Any]] = []
    for p in _extract_section_patches(text):
        if p.get("op") == "delete":
            targets.append({"canon_id": p.get("canon_id") or "", "verbatim": p.get("verbatim") or ""})
    shapes = (_SUSPEND_SHAPE_A_RE, _SUSPEND_SHAPE_B_RE, _SUSPEND_SHAPE_C_RE)
    for clause in _sentences(text):
        if _SUSPEND_NEG_RE.search(clause):
            continue
        for shape in shapes:
            for sm in shape.finditer(clause):
                verb = " ".join(clause.strip().split())
                if verb and grounding.locate(verb[:300], doc.pages, exact=True):
                    targets.append({"canon_id": _canon_sec_id(sm.group(1)), "verbatim": verb[:300]})
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for t in targets:
        if t["canon_id"] and t["canon_id"] not in seen:
            seen.add(t["canon_id"])
            uniq.append(t)
    return uniq

def _patch_fallback(
    doc: Document,
    full_text: str,
    live_sections: set[str],
    field: dict,
    order_pos: int,
) -> dict[str, Any] | None:
    """Section-patch value for docs whose operative line sits in patch prose."""
    from .resolve.patches import _apply_section_patch

    hit = _apply_section_patch(doc, full_text, live_sections, "", [field], field, i=order_pos)
    if hit is None:
        return None
    verb = (hit.get("verbatim") or "").strip()
    loc = grounding.locate(verb, doc.pages, exact=True) if verb else None
    if not loc:
        return None
    return {
        "value": hit.get("value"),
        "verbatim": verb,
        "page_number": int(loc["page_number"]),
        "target": hit.get("target", ""),
    }


def build_temporal_index(
    corpus: Any,
    field: dict,
    *,
    include_suspensions: bool = True,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> list[TemporalRule]:
    """Index every dated operative rule for ``field`` across the room.

    The index is ordered by ``(valid_from, filed_at, order_index)``. Docs
    with no grounded hit contribute suspension rules only when they name a
    live section alongside suspend/waive language; otherwise they are
    skipped (no value, no claim). Packs/callers may extend the neutral cue
    set via ``from_cues``/``to_cues``/``filed_cues``.
    """
    cg = _coerce_corpus(corpus)
    rules: list[TemporalRule] = []
    live_sections: set[str] = set()

    for order_pos, doc_id in enumerate(cg.ordered_doc_ids):
        cdoc = cg.docs[doc_id]
        doc = cdoc.doc
        full_text = "\n".join(p.text or "" for p in doc.pages)
        hit = _grounded_hit(doc, field)
        if hit is not None:
            sec_id = _rule_section_id(doc, hit["verbatim"])
            if sec_id:
                live_sections.add(_canon_nid(sec_id))
                live_sections.add(_canon_sec_id(sec_id))
            section_ctx = _context_around(full_text, hit["verbatim"])
            vw = extract_validity(doc, doc_id, section_text=section_ctx, filed_fallback=cdoc.date_iso,
                                  from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
            sup = tuple(
                sorted({(p.get("canon_id") or "") for p in _extract_section_patches(full_text) if p.get("canon_id")})
            )
            kind = "waiver" if vw["is_temp"] else ("base" if cdoc.role == "base" and order_pos == 0 else "amend")
            if vw["valid_to"] is not None and vw["is_temp"]:
                kind = "waiver"
            rules.append(TemporalRule(
                doc_id=doc_id,
                section_id=sec_id,
                value=str(hit["value"]),
                verbatim=hit["verbatim"],
                page_number=hit["page_number"],
                valid_from=vw["valid_from"],
                valid_to=vw["valid_to"],
                filed_at=vw["filed_at"],
                supersedes=sup,
                kind=kind,
                order_index=order_pos,
                window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
            ))
            continue
        # No direct hit: section-addressed replace/delete patches targeting
        # live sections still move the operative rule (mirrors resolve()).
        if live_sections:
            patch_hit = _patch_fallback(doc, full_text, live_sections, field, order_pos)
            if patch_hit is not None:
                sec_id = _rule_section_id(doc, patch_hit["verbatim"]) or patch_hit.get("target", "")
                vw = extract_validity(
                    doc, doc_id,
                    section_text=_context_around(full_text, patch_hit["verbatim"]),
                    filed_fallback=cdoc.date_iso,
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                kind = "waiver" if vw["is_temp"] else "amend"
                if patch_hit["value"] is None:
                    kind = "suspension"
                rules.append(TemporalRule(
                    doc_id=doc_id,
                    section_id=sec_id,
                    value=str(patch_hit["value"]) if patch_hit["value"] is not None else None,
                    verbatim=patch_hit["verbatim"],
                    page_number=patch_hit.get("page_number") or 1,
                    valid_from=vw["valid_from"],
                    valid_to=vw["valid_to"],
                    filed_at=vw["filed_at"],
                    supersedes=(patch_hit.get("target", ""),) if patch_hit.get("target") else (),
                    kind=kind,
                    order_index=order_pos,
                    window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
                ))
                continue
        if not include_suspensions:
            continue
        for tgt in _suspension_targets(doc):
            if tgt["canon_id"] not in live_sections:
                continue
            vw = extract_validity(doc, doc_id, section_text=tgt["verbatim"], filed_fallback=cdoc.date_iso,
                                  from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
            loc = grounding.locate(tgt["verbatim"][:200], doc.pages, exact=True)
            rules.append(TemporalRule(
                doc_id=doc_id,
                section_id=tgt["canon_id"],
                value=None,
                verbatim=tgt["verbatim"][:200],
                page_number=int(loc["page_number"]) if loc else 1,
                valid_from=vw["valid_from"],
                valid_to=vw["valid_to"],
                filed_at=vw["filed_at"],
                supersedes=(tgt["canon_id"],),
                kind="suspension",
                order_index=order_pos,
                window_verbatim=vw["from_verbatim"] or vw["to_verbatim"],
            ))
            break

    # Forward-fill: undated instruments inherit the nearest earlier dated
    # bound, so mixed dated/undated rooms keep corpus order instead of
    # collapsing dateless later instruments to the start of time.
    raw_from = [r.valid_from or r.filed_at for r in rules]
    last_seen: str | None = None
    shaped: list[TemporalRule] = []
    for pos, r in enumerate(rules):
        vf, fa, vt = r.valid_from, r.filed_at, r.valid_to
        if vf is None and fa is None:
            vf = last_seen
            if r.kind == "suspension" and vt is None:
                # Dateless suspensions are interim: hold only until the next
                # dated instrument speaks (clean handoff on shared bound).
                nxt = next((d for d in raw_from[pos + 1:] if d is not None), None)
                vt = nxt
        if vf is None:
            vf = fa
        if fa is None:
            fa = vf
        if vf is not None:
            last_seen = vf
        shaped.append(replace(r, valid_from=vf, valid_to=vt, filed_at=fa))
    shaped.sort(key=lambda r: (r.valid_from or _MIN_ISO, r.filed_at or _MIN_ISO, r.order_index))
    return shaped


def _active_on(rule: TemporalRule, as_of: str, filed_as_of: str | None) -> bool:
    if (rule.valid_from or _MIN_ISO) > as_of:
        return False
    if rule.valid_to is not None and rule.valid_to < as_of:
        return False
    if filed_as_of is not None and (rule.filed_at or _MAX_ISO) > filed_as_of:
        return False
    return True


def resolve_as_of(
    corpus: Any,
    field: dict,
    as_of: str,
    *,
    filed_as_of: str | None = None,
    include_suspensions: bool = True,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the operative rule for ``field`` on historical date ``as_of``.

    ``corpus`` is a :class:`CorpusGraph`, a ``{doc_id: Document}`` map, or a
    sequence of ``(doc_id, Document[, role])`` tuples. Temporary waivers
    hold only inside ``[valid_from, valid_to]``; after ``valid_to`` the
    room snaps back to the underlying rule automatically. ``$0`` keyless.
    Packs/callers may extend the neutral cue set via ``from_cues``/
    ``to_cues``/``filed_cues`` (see ``qleric.packs.temporal_cues``).
    """
    as_iso = normalize_as_of(as_of)
    filed_iso = normalize_as_of(filed_as_of) if filed_as_of is not None else None
    rules = build_temporal_index(corpus, field, include_suspensions=include_suspensions,
                                 from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
    cg = _coerce_corpus(corpus)

    active = [r for r in rules if _active_on(r, as_iso, filed_iso)]
    chain = [
        {**r.to_dict(), "active": _active_on(r, as_iso, filed_iso)}
        for r in rules
    ]
    # filed_as_of replays historical knowledge: outcome fields must not leak
    # instruments filed after the replay date.
    visible = [r for r in rules if filed_iso is None or (r.filed_at or _MAX_ISO) <= filed_iso]
    if not active:
        return {
            "value": None,
            "grounded": False,
            "verbatim": None,
            "doc_id": None,
            "section_id": None,
            "valid_from": None,
            "valid_to": None,
            "filed_at": None,
            "kind": None,
            "as_of": as_iso,
            "filed_as_of": filed_iso,
            "chain": chain,
            "superseded": [r.value for r in visible if r.value is not None],
            "snapped_back": False,
            "suspended": False,
            "note": "no operative rule on as_of date",
            "mechanisms": ["bitemporal-no-operative"],
            "cost_usd": 0.0,
        }

    winner = active[-1]
    snapped_back = any(
        (r.valid_from or _MIN_ISO, r.filed_at or _MIN_ISO, r.order_index)
        > (winner.valid_from or _MIN_ISO, winner.filed_at or _MIN_ISO, winner.order_index)
        and r.valid_to is not None
        and r.valid_to < as_iso
        for r in visible
    )

    wdoc = cg.docs[winner.doc_id].doc if winner.doc_id in cg.docs else None
    loc_ok = bool(
        wdoc is not None
        and winner.verbatim
        and grounding.locate(winner.verbatim, wdoc.pages, exact=True)
    )
    if winner.value is None or winner.kind == "suspension":
        return {
            "value": None,
            "grounded": False,
            "suspended": True,
            "verbatim": winner.verbatim,
            "doc_id": winner.doc_id,
            "section_id": winner.section_id,
            "valid_from": winner.valid_from,
            "valid_to": winner.valid_to,
            "filed_at": winner.filed_at,
            "kind": winner.kind,
            "as_of": as_iso,
            "filed_as_of": filed_iso,
            "chain": chain,
            "superseded": [r.value for r in visible if r is not winner and r.value is not None],
            "snapped_back": snapped_back,
            "note": "live suspension covers as_of date",
            "mechanisms": ["bitemporal-suspended"],
            "cost_usd": 0.0,
        }

    return {
        "value": winner.value,
        "grounded": loc_ok,
        "verbatim": winner.verbatim,
        "doc_id": winner.doc_id,
        "section_id": winner.section_id,
        "valid_from": winner.valid_from,
        "valid_to": winner.valid_to,
        "filed_at": winner.filed_at,
        "kind": winner.kind,
        "as_of": as_iso,
        "filed_as_of": filed_iso,
        "chain": chain,
        "superseded": [r.value for r in visible if r is not winner and r.value is not None],
        "snapped_back": snapped_back,
        "suspended": False,
        "note": "operative rule on as_of date",
        "mechanisms": ["bitemporal-point-in-time"],
        "cost_usd": 0.0,
    }


# ---------------------------------------------------------------------------
# Grounded semantic impact diff
# ---------------------------------------------------------------------------


def _norm_text(s: str) -> str:
    return grounding.normalize_text_for_matching(s or "")


def _sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s.strip()]
    if not parts and (text or "").strip():
        return [(text or "").strip()]
    return parts


def _head_verbatim(doc: Document, node: Any) -> tuple[str, int]:
    body = ((node.title or "") + "\n" + (node.full_body() or "")).strip()
    for sent in _sentences(body):
        if len(sent) < 8:
            continue
        loc = grounding.locate(sent, doc.pages, exact=True)
        if loc:
            return sent, int(loc["page_number"])
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if len(ln) < 8:
            continue
        loc = grounding.locate(ln, doc.pages, exact=True)
        if loc:
            return ln, int(loc["page_number"])
    return "", 1


def _section_map(doc: Document) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    try:
        root = build_tree(doc)
    except Exception:
        return out
    for node in iter_nodes(root):
        if getattr(node, "level", 0) == 0:
            continue
        cn = _canon_nid(node.id or "")
        if not cn or cn in out:
            continue
        text = f"{node.title or ''}\n{node.full_body() or ''}".strip()
        if len(_norm_text(text)) < 4:
            continue
        verb, pno = _head_verbatim(doc, node)
        out[cn] = {
            "section_id": node.id,
            "text": text,
            "norm": _norm_text(text),
            "verbatim": verb,
            "page_number": pno,
        }
    return out


def _num_norm(raw: str, kind: str) -> tuple[float | None, str, str | None]:
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", raw.replace(",", "")).strip()
    m = re.search(r"[\d]+(?:\.\d+)?", s)
    if not m:
        return None, kind, None
    val = float(m.group(0))
    low = s.lower()
    for word, scale in _SCALE_WORD.items():
        if re.search(rf"\b{re.escape(word)}\b\.?", low):
            val *= scale
            break
    cur = None
    if kind == "money":
        unit = "money"
        cm = _CUR_RE.search(s)
        if cm:
            tok = cm.group(0)
            cur = _CUR_CODE.get(tok, _CUR_CODE.get(tok.upper(), None))
    elif kind == "percent":
        unit = "percent"
    else:
        um = re.search(r"(days?|months?|years?|dollars?|units?|shares?)", low)
        unit = f"count:{um.group(1).rstrip('s')}" if um else "count"
    return val, unit, cur


def _extract_numerics(text: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for kind, rx in (("money", _MONEY_RE), ("percent", _PCT_RE), ("count", _COUNT_RE)):
        for m in rx.finditer(text or ""):
            val, unit, cur = _num_norm(m.group(0), kind)
            if val is None:
                continue
            found.append({
                "raw": m.group(0).strip(),
                "value": val,
                "unit": unit,
                "currency": cur,
                "start": m.start(),
                "end": m.end(),
            })
    # Drop count hits overlapping any money/percent span (same figure, two grammars).
    keep: list[dict[str, Any]] = []
    spans = [(f["start"], f["end"]) for f in found if f["unit"] in ("money", "percent")]
    for f in found:
        if f["unit"] not in ("money", "percent") and any(
            f["start"] < b and a < f["end"] for a, b in spans
        ):
            continue
        keep.append(f)
    keep.sort(key=lambda f: f["start"])
    return keep


def _sentence_for_span(text: str, start: int, end: int) -> str:
    for sent in _sentences(text or ""):
        idx = (text or "").find(sent)
        if idx <= start < idx + len(sent):
            return sent
    return (text or "")[max(0, start - 60):end + 60].strip()


def polarity(text: str) -> str:
    """Deontic polarity of a clause: ``negative``/``positive``/``neutral``."""
    if _NEG_DEONTIC_RE.search(text or ""):
        return "negative"
    if _POS_DEONTIC_RE.search(text or ""):
        return "positive"
    return "neutral"


def _coerce_doc_map(docs: Any) -> dict[str, Document]:
    if isinstance(docs, CorpusGraph):
        return {did: cdoc.doc for did, cdoc in docs.docs.items()}
    if isinstance(docs, dict):
        return dict(docs)
    out: dict[str, Document] = {}
    for entry in docs:
        if len(entry) < 2:
            raise ValueError(f"expected (doc_id, Document[, ...]) tuple, got len={len(entry)}")
        out[str(entry[0])] = entry[1]
    return out


def _operative_latest(
    doc_map: dict[str, Document],
    field: dict,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Latest operative rule per version (open-ended rules outlive lapsed windows)."""
    rules = build_temporal_index(doc_map, field, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
    if not rules:
        return None
    open_rules = [r for r in rules if r.valid_to is None]
    if open_rules:
        w = open_rules[-1]
    else:
        w = max(rules, key=lambda r: (r.valid_to or _MIN_ISO, r.valid_from or _MIN_ISO, r.order_index))
    return {"value": w.value, "verbatim": w.verbatim, "doc_id": w.doc_id}


def diff_corpus_versions(
    v1_docs: Any,
    v2_docs: Any,
    fields: Sequence[dict] = (),
    *,
    max_impacted: int = 100,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministic section-level diff between two room revisions at ``$0``.

    Emits added/deleted/modified sections, numeric threshold deltas,
    deontic polarity flips (``shall`` <-> ``shall not`` ...), downstream
    DAG-impacted sections, and per-field value transitions. Every entry
    cites page-verified verbatims; unverifiable candidates are dropped
    (``false_grounds`` stays ``0.00``). ``from_cues``/``to_cues`` extend
    the neutral cue set for per-field operative transitions.
    """
    m1 = _coerce_doc_map(v1_docs)
    m2 = _coerce_doc_map(v2_docs)

    sec1: dict[str, dict[str, dict[str, Any]]] = {did: _section_map(m1[did]) for did in m1}
    sec2: dict[str, dict[str, dict[str, Any]]] = {did: _section_map(m2[did]) for did in m2}

    added: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    dropped_ug = 0

    def _verified(doc: Document, verb: str) -> bool:
        return bool(verb) and grounding.locate(verb, doc.pages, exact=True) is not None

    for did in sorted(set(m1) | set(m2)):
        s1 = sec1.get(did, {})
        s2 = sec2.get(did, {})
        for cn in sorted(set(s1) - set(s2)):
            e = s1[cn]
            if did in m1 and _verified(m1[did], e["verbatim"]):
                deleted.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
            else:
                dropped_ug += 1
        for cn in sorted(set(s2) - set(s1)):
            e = s2[cn]
            if did in m2 and _verified(m2[did], e["verbatim"]):
                added.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
            else:
                dropped_ug += 1
        for cn in sorted(set(s1) & set(s2)):
            a, b = s1[cn], s2[cn]
            if a["norm"] == b["norm"]:
                continue
            if not (_verified(m1[did], a["verbatim"]) and _verified(m2[did], b["verbatim"])):
                dropped_ug += 1
                continue
            modified.append({
                "doc_id": did, "section_id": b["section_id"],
                "old_page_number": a["page_number"], "new_page_number": b["page_number"],
                "old_verbatim": a["verbatim"], "new_verbatim": b["verbatim"],
                "old_polarity": polarity(a["text"]), "new_polarity": polarity(b["text"]),
            })

    # Cross-instrument patch mapping: v2-only instruments amending v1 sections.
    patch_modified, patch_deleted = _patch_mapped_diffs(m1, m2, sec1)
    for pm in patch_modified:
        if not any(
            m["doc_id"] == pm["doc_id"] and _canon_nid(m["section_id"]) == _canon_nid(pm["section_id"])
            for m in modified
        ):
            modified.append(pm)
    for pd in patch_deleted:
        if not any(
            d["doc_id"] == pd["doc_id"] and _canon_nid(d["section_id"]) == _canon_nid(pd["section_id"])
            for d in deleted
        ):
            deleted.append(pd)

    numeric_changes: list[dict[str, Any]] = []
    polarity_flips: list[dict[str, Any]] = []
    for m in modified:
        did = m["doc_id"]
        old_text = (sec1.get(did, {}).get(_canon_nid(m["section_id"]), {}) or {}).get("text", "")
        new_text = (sec2.get(did, {}).get(_canon_nid(m["section_id"]), {}) or {}).get("text", "")
        if m.get("via_doc_id") and m.get("new_text"):
            new_text = m["new_text"]
        if not old_text and m.get("old_verbatim"):
            old_text = m["old_verbatim"]
        if not new_text and m.get("new_verbatim"):
            new_text = m["new_verbatim"]
        numeric_changes.extend(_numeric_diff(
            did, m["section_id"], old_text, new_text,
            m1.get(did), m2.get(did),
            patch_doc=m2.get(m.get("via_doc_id", "")) if m.get("via_doc_id") else None,
        ))
        sent_flips = _sentence_flips(
            did, m["section_id"], old_text, new_text,
            m1.get(did), m2.get(did),
            m2.get(m.get("via_doc_id", "")) if m.get("via_doc_id") else None,
        )
        polarity_flips.extend(sent_flips)
        if not sent_flips:
            old_pol = m.get("old_polarity") or polarity(old_text)
            new_pol = m.get("new_polarity") or polarity(new_text)
            if old_pol != new_pol and (old_pol != "neutral" or new_pol != "neutral"):
                polarity_flips.append({
                    "doc_id": did, "section_id": m["section_id"],
                    "old_polarity": old_pol, "new_polarity": new_pol,
                    "old_verbatim": m.get("old_verbatim") or "",
                    "new_verbatim": m.get("new_verbatim") or "",
                })

    impacted = _downstream_impacted(m2, sec2, modified, max_impacted=max_impacted)

    field_changes: list[dict[str, Any]] = []
    for f in fields or ():
        h1 = _operative_latest(m1, f, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
        h2 = _operative_latest(m2, f, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues)
        v1 = h1["value"] if h1 else None
        v2 = h2["value"] if h2 else None
        if v1 == v2:
            continue
        field_changes.append({
            "field": f.get("name"),
            "old_value": v1, "new_value": v2,
            "old_doc_id": h1["doc_id"] if h1 else None,
            "new_doc_id": h2["doc_id"] if h2 else None,
            "old_verbatim": h1["verbatim"] if h1 else "",
            "new_verbatim": h2["verbatim"] if h2 else "",
        })

    return {
        "added": added,
        "deleted": deleted,
        "modified": modified,
        "numeric_changes": numeric_changes,
        "polarity_flips": polarity_flips,
        "impacted": impacted,
        "field_changes": field_changes,
        "docs_added": sorted(set(m2) - set(m1)),
        "docs_removed": sorted(set(m1) - set(m2)),
        "grounded": True,
        "false_grounds": 0,
        "ungrounded_dropped": dropped_ug,
        "cost_usd": 0.0,
        "counts": {
            "added": len(added), "deleted": len(deleted), "modified": len(modified),
            "numeric_changes": len(numeric_changes), "polarity_flips": len(polarity_flips),
            "impacted": len(impacted), "field_changes": len(field_changes),
        },
    }


def _patch_mapped_diffs(
    m1: dict[str, Document],
    m2: dict[str, Document],
    sec1: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map v2-only patch instruments onto v1 sections; deletes route to deleted."""
    out: list[dict[str, Any]] = []
    gone: list[dict[str, Any]] = []
    new_docs = [did for did in m2 if did not in m1]
    if not new_docs:
        return out, gone
    for did in sorted(new_docs):
        doc = m2[did]
        full = "\n".join(p.text or "" for p in doc.pages)
        patches = _extract_section_patches(full)
        if not patches:
            continue
        for p in patches:
            canon = p.get("canon_id") or ""
            if not canon:
                continue
            for tgt_did in sorted(m1):
                for cn, entry in sec1.get(tgt_did, {}).items():
                    if _canon_sec_id(entry["section_id"]) != canon and cn != canon:
                        continue
                    loc_old = grounding.locate(entry["verbatim"], m1[tgt_did].pages, exact=True)
                    if not loc_old:
                        continue
                    if p.get("op") == "delete":
                        del_verb = (p.get("verbatim") or "").strip()
                        loc_del = grounding.locate(del_verb, doc.pages, exact=True) if del_verb else None
                        if not loc_del:
                            continue
                        gone.append({
                            "doc_id": tgt_did, "section_id": entry["section_id"],
                            "page_number": entry["page_number"],
                            "verbatim": entry["verbatim"],
                            "via_doc_id": did, "via_op": "delete",
                            "deletion_verbatim": del_verb,
                            "deletion_page_number": int(loc_del["page_number"]),
                        })
                        continue
                    new_verb = (p.get("body") or p.get("verbatim") or "").strip()
                    if len(new_verb) > 400:
                        new_verb = new_verb[:400].rsplit(" ", 1)[0]
                    loc_new = grounding.locate(new_verb, doc.pages, exact=True) if new_verb else None
                    if not loc_new:
                        continue
                    new_text = p.get("body") or p.get("verbatim") or ""
                    old_entry_text = entry["text"]
                    if _norm_text(new_text) == _norm_text(old_entry_text):
                        continue
                    out.append({
                        "doc_id": tgt_did, "section_id": entry["section_id"],
                        "old_page_number": entry["page_number"],
                        "new_page_number": int(loc_new["page_number"]),
                        "old_verbatim": entry["verbatim"], "new_verbatim": new_verb,
                        "old_polarity": polarity(old_entry_text),
                        "new_polarity": polarity(new_text),
                        "new_text": new_text,
                        "via_doc_id": did,
                        "via_op": p.get("op"),
                    })
    # Dedupe: one row per (doc, section).
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for e in out:
        dedup.setdefault((e["doc_id"], _canon_nid(e["section_id"])), e)
    dedup_gone: dict[tuple[str, str], dict[str, Any]] = {}
    for e in gone:
        dedup_gone.setdefault((e["doc_id"], _canon_nid(e["section_id"])), e)
    return list(dedup.values()), list(dedup_gone.values())


_WORD3_RE = re.compile(r"[a-z0-9]{3,}")


def _tok_set(s: str) -> set[str]:
    return {t for t in _WORD3_RE.findall((s or "").lower()) if not t.isdigit()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _num_close(o: dict[str, Any], n: dict[str, Any]) -> bool:
    if abs(o["value"] - n["value"]) > max(1e-9, 1e-6 * max(abs(o["value"]), abs(n["value"]))):
        return False
    co, cn = o.get("currency"), n.get("currency")
    return co == cn or co is None or cn is None


def _num_context(text: str, start: int, end: int, radius: int = 40) -> set[str]:
    window = (text or "")[max(0, start - radius):end + radius]
    return _tok_set(window)


def _align_sentence_pairs(old_text: str, new_text: str) -> list[tuple[str, str]]:
    """Greedy token-Jaccard sentence alignment across a changed section."""
    olds = [s for s in _sentences(old_text) if len(s) >= 8]
    news = [s for s in _sentences(new_text) if len(s) >= 8]
    # Exact matches carry no flip; cancel them first (multiset, in order).
    rem_o = list(olds)
    avail_n = list(news)
    for o in olds:
        if o in avail_n:
            rem_o.remove(o)
            avail_n.remove(o)
    pairs: list[tuple[str, str]] = []
    still_n = list(avail_n)
    for o in rem_o:
        o_tok = _tok_set(o)
        best: str | None = None
        best_sim = 0.3
        for n in still_n:
            sim = _jaccard(o_tok, _tok_set(n))
            if sim > best_sim:
                best, best_sim = n, sim
        if best is not None:
            pairs.append((o, best))
            still_n.remove(best)
    return pairs


def _sentence_flips(
    doc_id: str,
    section_id: str,
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    patch_doc: Document | None,
) -> list[dict[str, Any]]:
    """Deontic flips per aligned sentence pair (both sides page-verified)."""
    out: list[dict[str, Any]] = []
    for o_sent, n_sent in _align_sentence_pairs(old_text, new_text):
        old_pol, new_pol = polarity(o_sent), polarity(n_sent)
        if old_pol == new_pol or (old_pol == "neutral" and new_pol == "neutral"):
            continue
        if old_doc is None or not grounding.locate(o_sent, old_doc.pages, exact=True):
            continue
        located_new = (
            (new_doc is not None and grounding.locate(n_sent, new_doc.pages, exact=True))
            or (patch_doc is not None and grounding.locate(n_sent, patch_doc.pages, exact=True))
        )
        if not located_new:
            continue
        out.append({
            "doc_id": doc_id, "section_id": section_id,
            "old_polarity": old_pol, "new_polarity": new_pol,
            "old_verbatim": o_sent, "new_verbatim": n_sent,
        })
    return out


def _numeric_diff(
    doc_id: str,
    section_id: str,
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    patch_doc: Document | None = None,
) -> list[dict[str, Any]]:
    old_nums = _extract_numerics(old_text)
    new_nums = _extract_numerics(new_text)
    out: list[dict[str, Any]] = []

    def _cite(doc: Document | None, text: str, start: int, end: int) -> str:
        sent = _sentence_for_span(text, start, end)
        if doc is not None and sent and grounding.locate(sent, doc.pages, exact=True):
            return sent
        return ""

    # Align per unit class: cancel value-exact figures first (insertion-safe),
    # then pair leftovers by surrounding-context similarity.
    by_unit_old: dict[str, list[dict[str, Any]]] = {}
    by_unit_new: dict[str, list[dict[str, Any]]] = {}
    for n in old_nums:
        by_unit_old.setdefault(n["unit"], []).append(n)
    for n in new_nums:
        by_unit_new.setdefault(n["unit"], []).append(n)

    def _cite_new(n: dict[str, Any]) -> str:
        return _cite(new_doc, new_text, n["start"], n["end"]) or (
            _cite(patch_doc, new_text, n["start"], n["end"]) if patch_doc is not None else ""
        )

    for unit in sorted(set(by_unit_old) | set(by_unit_new)):
        olds = list(by_unit_old.get(unit, []))
        news = list(by_unit_new.get(unit, []))
        # Pass 1: cancel exact (value + currency) figures in order.
        rem_o: list[dict[str, Any]] = []
        avail_n: list[dict[str, Any]] = list(news)
        for o in olds:
            hit = next((n for n in avail_n if _num_close(o, n)), None)
            if hit is None:
                rem_o.append(o)
            else:
                avail_n.remove(hit)
        # Pass 2: pair leftovers by context similarity (greedy, deterministic).
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(old_text, o["start"], o["end"])
            best: dict[str, Any] | None = None
            best_sim = 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(new_text, n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            o_cite = _cite(old_doc, old_text, o["start"], o["end"])
            n_cite = _cite_new(n)
            if not o_cite or not n_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "modified",
                "old_raw": o["raw"], "new_raw": n["raw"],
                "old_value": o["value"], "new_value": n["value"],
                "old_verbatim": o_cite, "new_verbatim": n_cite,
            })
        for o in rem_o:
            if id(o) in paired_o:
                continue
            o_cite = _cite(old_doc, old_text, o["start"], o["end"])
            if not o_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "removed",
                "old_raw": o["raw"], "new_raw": None,
                "old_value": o["value"], "new_value": None,
                "old_verbatim": o_cite, "new_verbatim": "",
            })
        for n in still_n:
            n_cite = _cite_new(n)
            if not n_cite:
                continue
            out.append({
                "doc_id": doc_id, "section_id": section_id, "unit": unit,
                "change": "added",
                "old_raw": None, "new_raw": n["raw"],
                "old_value": None, "new_value": n["value"],
                "old_verbatim": "", "new_verbatim": n_cite,
            })
    return out


def _downstream_impacted(
    m2: dict[str, Document],
    sec2: dict[str, dict[str, dict[str, Any]]],
    modified: list[dict[str, Any]],
    *,
    max_impacted: int,
) -> list[dict[str, Any]]:
    """Sections in v2 citing or overridden by changed sections (DAG follow)."""
    if not modified or max_impacted <= 0:
        return []
    by_doc: dict[str, set[str]] = {}
    for m in modified:
        by_doc.setdefault(m["doc_id"], set()).add(_canon_nid(m["section_id"]))
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _emit(peer_did: str, label: str, page: int, verb: str, via: str) -> None:
        peer = m2.get(peer_did)
        if peer is None or len(out) >= max_impacted:
            return
        key = (peer_did, _canon_nid(label))
        if key in seen or not verb or not grounding.locate(verb, peer.pages, exact=True):
            return
        seen.add(key)
        out.append({
            "doc_id": peer_did, "section_id": label,
            "page_number": page, "verbatim": verb, "via": [via],
        })
    for did in sorted(by_doc):
        doc = m2.get(did)
        if doc is None:
            continue
        try:
            graph = build_graph(doc)
        except Exception:
            continue
        changed = by_doc[did]
        neighbor_canons: set[str] = set()
        for cn in changed:
            for edge in graph.outgoing.get(cn, ()):
                neighbor_canons.add(_canon_nid(edge.target_id))
            for edge in graph.incoming_overrides.get(cn, ()):
                neighbor_canons.add(_canon_nid(edge.source_id))
            # Reverse xref scan: sections pointing at a changed section.
            for src_c, edges in graph.outgoing.items():
                for edge in edges:
                    if _canon_nid(edge.target_id) == cn:
                        neighbor_canons.add(src_c)
        neighbor_canons -= changed
        for cn in sorted(neighbor_canons):
            node = graph.nodes_by_canon.get(cn)
            entry = sec2.get(did, {}).get(cn)
            label = node.id if node is not None else (entry["section_id"] if entry else cn)
            key = (did, _canon_nid(label))
            if key in seen or len(out) >= max_impacted:
                continue
            verb = entry["verbatim"] if entry else ""
            if not verb and node is not None:
                verb, _ = _head_verbatim(doc, node)
            if not verb or not grounding.locate(verb, doc.pages, exact=True):
                continue
            seen.add(key)
            out.append({
                "doc_id": did, "section_id": label,
                "page_number": entry["page_number"] if entry else 1,
                "verbatim": verb,
                "via": sorted(changed),
            })
    # Cross-file pass: overrides and attachment references propagate across files.
    try:
        from .corpus import build_corpus_graph
        from .corpus.closure import _node_key_variants
    except Exception:
        return out
    try:
        cg = build_corpus_graph(m2)
    except Exception:
        return out
    variant_by_doc = {
        did: {v for cn in changed for v in _node_key_variants(cn)}
        for did, changed in by_doc.items()
    }
    for ov in cg.cross_doc_overrides:
        if ov.target_doc_id not in variant_by_doc or ov.source_doc_id == ov.target_doc_id:
            continue
        tv = _node_key_variants(ov.target_section_id or "")
        if not (tv & variant_by_doc[ov.target_doc_id]):
            continue
        src_doc = m2.get(ov.source_doc_id)
        if src_doc is None:
            continue
        try:
            nodes = find_node_for_span(build_tree(src_doc), ov.source_verbatim)
        except Exception:
            nodes = []
        label = nodes[0].id if nodes else f"patch:{ov.target_section_id}"
        loc = grounding.locate(ov.source_verbatim, src_doc.pages, exact=True)
        _emit(ov.source_doc_id, label, int(loc["page_number"]) if loc else 1,
              ov.source_verbatim, f"{ov.target_doc_id}#{ov.target_section_id}")
    for e in cg.resolved_gaps:
        # Outward: a changed section cites a peer attachment section.
        if (e.citing_doc_id in by_doc
                and _canon_nid(e.source_node_id) in by_doc[e.citing_doc_id]
                and e.target_doc_id != e.citing_doc_id):
            tgt = m2.get(e.target_doc_id)
            loc = grounding.locate(e.target_verbatim, tgt.pages, exact=True) if tgt else None
            _emit(e.target_doc_id, e.target_node_id,
                  int(loc["page_number"]) if loc else e.target_page,
                  e.target_verbatim, f"{e.citing_doc_id}#{e.source_node_id}")
        # Inward: a peer section cites into a changed section.
        if (e.target_doc_id in by_doc
                and _canon_nid(e.target_node_id) in by_doc[e.target_doc_id]
                and e.citing_doc_id != e.target_doc_id):
            _emit(e.citing_doc_id, e.source_node_id, e.citing_page,
                  e.citing_verbatim, f"{e.target_doc_id}#{e.target_node_id}")
    return out


# ---------------------------------------------------------------------------
# Defined-term structural diff
# ---------------------------------------------------------------------------
#
# Compares normalized structural atoms only: numeric bounds (value, unit,
# scale-folded, currency), comparison/formula operators, exclusion counts,
# enumerated-item counts, and cross-ref sets canonicalized through a
# section-title renumber map. Raw prose, numbering style, punctuation, and
# term casing never reach the comparison, so formatting-only churn yields
# zero structural drift by construction.

_DT_TERM_WORD = r"[A-Za-z][A-Za-z0-9/\-]*(?:\s+(?:[A-Za-z0-9][A-Za-z0-9/\-]*|of|for|the|and|to|in)){0,5}"
_DT_MEANS_RE = re.compile(
    r'["“‘](' + _DT_TERM_WORD + r')["”’]\s+'
    r'(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to|is\s+defined\s+as)\b', re.I)
_DT_PAREN_RE = re.compile(
    r'\(\s*(?:the\s+)?["“‘](' + _DT_TERM_WORD + r')["”’]\s*\)', re.I)
_DT_ROMAN_RE = re.compile(r"^[IVXLC]+$")
_DT_SENT_BOUND_RE = re.compile(r"(?<=[.!?])\s+(?=\S)")
_DT_FORMULA_RE = re.compile(r"\b(greater|lesser|higher|lower)\s+of\b", re.I)
_DT_EXCL_RE = re.compile(
    r"\b(?:excluding|exclusions?|except(?:ing|ed)?|exclusive\s+of|other\s+than|carve[-\s]?out)\b", re.I)
_DT_ENUM_RE = re.compile(
    r"(?:^|[;:\n]\s*|\.\s+|\bmeans\s*:?\s+)\((?:[A-Za-z]{1,3}|\d{1,2})\)\s+")
_DT_RATIO_X_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(?:x|×|times)\b", re.I)
_DT_RATIO_COLON_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\b")
_DT_WORD_RE = re.compile(r"[A-Za-z]+|%")
_DT_SYM_OP = {">=": ">=", "<=": "<=", ">": ">", "<": "<", "≥": ">=", "≤": "<="}
_DT_OP_PATTERNS = (
    (">=", re.compile(r"\b(?:at\s+least|no\s+less\s+than|not\s+less\s+than|minimum\s+of)\b", re.I)),
    ("<=", re.compile(r"\b(?:not\s+to\s+exceed\w*|not\s+exceed\w*|no\s+more\s+than|not\s+greater\s+than|up\s+to|at\s+most)\b", re.I)),
    (">", re.compile(r"\b(?:greater\s+than|more\s+than|exceed\w*|over)\b", re.I)),
    ("<", re.compile(r"\b(?:less\s+than|fewer\s+than|below)\b", re.I)),
    ("==", re.compile(r"\b(?:equal\s+to|equals)\b", re.I)),
    ("greater_of", re.compile(r"\b(?:greater|higher)\s+of\b", re.I)),
    ("lesser_of", re.compile(r"\b(?:lesser|lower)\s+of\b", re.I)),
)
_DT_NUMWORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_DT_SCALES = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9}
_DT_UNITWORDS = {
    "dollar": ("money", None), "dollars": ("money", None),
    "percent": ("percent", None), "%": ("percent", None),
    "day": ("count:day", None), "days": ("count:day", None),
    "month": ("count:month", None), "months": ("count:month", None),
    "year": ("count:year", None), "years": ("count:year", None),
    "unit": ("count:unit", None), "units": ("count:unit", None),
    "share": ("count:share", None), "shares": ("count:share", None),
}


def _dt_operator_at(text: str, start: int) -> str | None:
    """Normalized comparison/formula operator nearest before offset ``start``."""
    lo = max(0, start - 64)
    window = (text or "")[lo:start]
    low = window.lower()
    best: tuple[int, int, str] | None = None

    def _consider(end: int, prio: int, op: str) -> None:
        nonlocal best
        if re.search(r"[.;\n]", window[end:]):
            return
        cand = (end, -prio, op)
        if best is None or cand[:2] > best[:2]:
            best = cand

    for prio, (op, rx) in enumerate(_DT_OP_PATTERNS):
        for m in rx.finditer(low):
            _consider(m.end(), prio, op)
    for m in re.finditer(r"(>=|<=|≥|≤|>|<)\s*$", window):
        _consider(m.end(), 0, _DT_SYM_OP[m.group(1)])
    return best[2] if best else None


def _dt_word_value(words: Sequence[str]) -> float:
    total = 0.0
    current = 0.0
    for w in words:
        if w in _DT_NUMWORDS:
            current += _DT_NUMWORDS[w]
        elif w == "hundred":
            current = (current or 1.0) * 100.0
        elif w in _DT_SCALES:
            total += (current or 1.0) * _DT_SCALES[w]
            current = 0.0
        elif w == "and":
            continue
        else:
            return 0.0
    return total + current


def _dt_spelled_bounds(text: str, taken: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Word-number bounds ("fifteen percent", "twenty-five million dollars")."""
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in _DT_WORD_RE.finditer(text or "")]
    out: list[dict[str, Any]] = []

    def _gap_ok(a_end: int, b_start: int) -> bool:
        return not (text or "")[a_end:b_start].strip(" \t\r\n-")

    def _free(s: int, e: int) -> bool:
        return not any(s < b and a < e for a, b in taken)

    i = 0
    while i < len(toks):
        word = toks[i][0]
        if word not in _DT_NUMWORDS and word not in _DT_SCALES:
            i += 1
            continue
        j = i
        words: list[str] = []
        while j < len(toks):
            w = toks[j][0]
            if w in _DT_NUMWORDS or w in _DT_SCALES:
                if words and not _gap_ok(toks[j - 1][2], toks[j][1]):
                    break
                words.append(w)
                j += 1
                continue
            if w == "and" and words and j + 1 < len(toks) and (
                toks[j + 1][0] in _DT_NUMWORDS or toks[j + 1][0] in _DT_SCALES
            ) and _gap_ok(toks[j - 1][2], toks[j][1]):
                words.append(w)
                j += 1
                continue
            break
        if j < len(toks) and toks[j][0] in _DT_UNITWORDS and _gap_ok(toks[j - 1][2], toks[j][1]):
            unit, cur = _DT_UNITWORDS[toks[j][0]]
            s, e = toks[i][1], toks[j][2]
            twin = re.search(r"\s*\(\s*[\d,]", (text or "")[e:e + 16])
            if _free(s, e) and not twin:
                out.append({
                    "raw": (text or "")[s:e].strip(), "value": _dt_word_value(words),
                    "unit": unit, "currency": cur, "start": s, "end": e,
                })
                taken = list(taken) + [(s, e)]
            i = j + 1
            continue
        i = max(j, i + 1)
    return out


def _dt_bounds(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in _extract_numerics(text):
        value = n["value"]
        if n["unit"] == "money":
            # Attached scale suffixes ("$25m", "2.5k") miss the word-boundary
            # scale fold in _num_norm; fold them here so "$25m" == "$25,000,000".
            sm = re.search(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|[bmk])\b",
                           n["raw"] or "", re.I)
            if sm:
                _scale = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
                          "b": 1e9, "billion": 1e9}[sm.group(2).lower()]
                value = float(sm.group(1).replace(",", "")) * _scale
        out.append({
            "raw": n["raw"], "value": value, "unit": n["unit"],
            "currency": n["currency"], "start": n["start"], "end": n["end"],
        })
    spans = [(b["start"], b["end"]) for b in out]

    def _free(s: int, e: int) -> bool:
        return not any(s < b and a < e for a, b in spans)

    for m in _DT_RATIO_X_RE.finditer(text or ""):
        if _free(m.start(), m.end()):
            out.append({
                "raw": m.group(0).strip(), "value": float(m.group(1).replace(",", "")),
                "unit": "ratio", "currency": None, "start": m.start(), "end": m.end(),
            })
            spans.append((m.start(), m.end()))
    for m in _DT_RATIO_COLON_RE.finditer(text or ""):
        if _free(m.start(), m.end()):
            a, b = float(m.group(1)), float(m.group(2))
            out.append({
                "raw": m.group(0).strip(), "value": (a / b if b else a),
                "unit": "ratio", "currency": None, "start": m.start(), "end": m.end(),
            })
            spans.append((m.start(), m.end()))
    out.extend(_dt_spelled_bounds(text or "", spans))
    for b in out:
        b["operator"] = _dt_operator_at(text or "", b["start"])
    out.sort(key=lambda b: b["start"])
    return out


def _dt_formulas(text: str, bounds: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    sigs: list[dict[str, Any]] = []
    for m in _DT_FORMULA_RE.finditer(text or ""):
        op = "greater_of" if m.group(1).lower() in ("greater", "higher") else "lesser_of"
        bm = _DT_SENT_BOUND_RE.search(text or "", m.end())
        scope_end = bm.start() if bm else len(text or "")
        vals = [round(float(b["value"]), 6) for b in bounds if m.start() <= b["start"] < scope_end]
        sigs.append({"operator": op, "values": vals, "start": m.start(), "end": scope_end})
    return sigs


def _dt_exclusions(text: str) -> tuple[int, list[str]]:
    """Count excluded items: each trigger scopes an item list (commas/ands)."""
    text = text or ""
    hits = list(_DT_EXCL_RE.finditer(text))
    ctxs: list[str] = []
    total = 0
    for m in hits:
        scope = text[m.end():m.end() + 220]
        stop = len(scope)
        for pat in (r";", r"\.\s", r"\bprovided\b", r"\bwhich\b", r"\bthat\b"):
            sm = re.search(pat, scope, re.I)
            if sm:
                stop = min(stop, sm.start())
        piece = re.sub(r"\d[\d,]*", "0", scope[:stop])
        total += 1 + piece.count(",") + len(re.findall(r"\band\b", piece, re.I))
        ctxs.append(" ".join(text[max(0, m.start() - 30):m.end() + 40].split()))
    return total, ctxs[:12]


def _dt_enum_count(text: str) -> int:
    n = 0
    for m in _DT_ENUM_RE.finditer(text or ""):
        seg = (text or "")[m.end():m.end() + 160]
        cut = re.search(r";|\.\s", seg)
        piece = seg[:cut.start()] if cut else seg
        if len(piece.strip()) >= 10:
            n += 1
    return n


def _dt_atoms(text: str) -> dict[str, Any]:
    bounds = _dt_bounds(text or "")
    formulas = _dt_formulas(text or "", bounds)
    operators = sorted(
        {b["operator"] for b in bounds if b["operator"]}
        | {f["operator"] for f in formulas}
    )
    crossrefs = sorted({f"{k} {t}" for k, t in _extract_typed_refs(text or "")})
    excl_count, triggers = _dt_exclusions(text or "")
    return {
        "bounds": bounds,
        "operators": operators,
        "crossrefs": crossrefs,
        "exclusion_count": excl_count,
        "exclusion_triggers": triggers,
        "enum_count": _dt_enum_count(text or ""),
        "formulas": formulas,
    }


def _dt_atoms_public(atoms: dict[str, Any]) -> dict[str, Any]:
    return {
        "bounds": [
            {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
             "raw": b["raw"], "operator": b.get("operator")}
            for b in atoms["bounds"]
        ],
        "operators": list(atoms["operators"]),
        "crossrefs": list(atoms["crossrefs"]),
    }


def _dt_empty_atoms_public() -> dict[str, Any]:
    return {"bounds": [], "operators": [], "crossrefs": []}


def _dt_bound_key(b: dict[str, Any], *, with_operator: bool = True) -> tuple[Any, ...]:
    cur = b.get("currency") or ("USD" if b.get("unit") == "money" else "")
    key: tuple[Any, ...] = (b.get("unit") or "", round(float(b["value"]), 6), cur)
    return key + (((b.get("operator") or ""),) if with_operator else ())


_DT_BOILERPLATE_MIN_DOCS = 3


def _dt_boilerplate_refs(
    atoms_o: dict[str, dict[str, Any]], atoms_n: dict[str, dict[str, Any]],
) -> frozenset[str]:
    """Refs cited by >=3 distinct definitions in either version.

    Incorporation-by-reference boilerplate (exhibit/schedule attachments
    named from definition after definition) repeats across definitions;
    identity-bearing refs are term-specific. Frequency, not kind, is the
    predicate: a section cited by many definitions is boilerplate too.
    """
    out: set[str] = set()
    for atoms in (atoms_o, atoms_n):
        counts: dict[str, int] = {}
        for a in atoms.values():
            for ref in a["crossrefs"]:
                counts[ref] = counts.get(ref, 0) + 1
        out.update(r for r, c in counts.items() if c >= _DT_BOILERPLATE_MIN_DOCS)
    return frozenset(out)


def _dt_substantive(atoms: dict[str, Any], boilerplate: frozenset[str] = frozenset()) -> bool:
    """True when atoms carry matched-able substance: a numeric bound, a
    formula (operator + operand scope), or a non-boilerplate cross-ref.
    Operators/counts alone never count -- empty fingerprints are trivially
    equal and must not certify a rename."""
    return bool(
        atoms["bounds"] or atoms["formulas"]
        or [r for r in atoms["crossrefs"] if r not in boilerplate]
    )


def _dt_fingerprint(atoms: dict[str, Any], crossrefs: Sequence[str]) -> tuple[Any, ...]:
    return (
        tuple(sorted(_dt_bound_key(b) for b in atoms["bounds"])),
        tuple(atoms["operators"]),
        tuple(sorted(crossrefs)),
        atoms["exclusion_count"],
        atoms["enum_count"],
        tuple(sorted((f["operator"], tuple(f["values"])) for f in atoms["formulas"])),
    )


def _dt_is_continuation(seg: str) -> bool:
    head = (seg or "")[:48]
    if re.match(r"(?:\([A-Za-z]{1,3}\)|[A-Za-z]\)|\d{1,2}\))\s", head):
        return True
    if re.match(r"(?:and|or)\s+\(", head):
        return True
    return bool(head[:1].islower())


def _dt_means_span_end(text: str, start: int, hard_end: int) -> int:
    end = hard_end
    pos = start
    while True:
        m = _DT_SENT_BOUND_RE.search(text, pos, hard_end)
        if not m:
            break
        nxt = text[m.end():hard_end].lstrip()
        if _dt_is_continuation(nxt):
            pos = m.end()
            continue
        end = m.start()
        break
    return end


def _dt_sentence_at(text: str, pos: int, hard_end: int | None = None) -> str:
    text = text or ""
    hard_end = len(text) if hard_end is None else min(hard_end, len(text))
    lo = 0
    for m in _DT_SENT_BOUND_RE.finditer(text, 0, hard_end):
        if m.end() <= pos:
            lo = m.end()
        elif m.start() >= pos:
            return text[lo:m.start()].strip()
    return text[lo:hard_end].strip()


def _dt_first_sentence(span: str) -> str:
    text = " ".join((span or "").split())
    m = _DT_SENT_BOUND_RE.search(text, 8)
    head = text[:m.end()].strip() if m else text
    if len(head) > 400:
        head = head[:400].rsplit(" ", 1)[0]
    return head


def _dt_definitions(doc: Document) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    graph = None
    try:
        graph = build_graph(doc)
    except Exception:
        graph = None
    chunks: list[tuple[str, str, int]] = []
    if graph is not None:
        for node in iter_nodes(graph.tree):
            if node.level == 0:
                continue
            text = "\n".join(x for x in (node.title, node.body) if x and x.strip()).strip()
            if text:
                chunks.append((node.id, text, int(node.page_start or 1)))
    if not chunks and doc is not None:
        for p in doc.pages:
            if (p.text or "").strip():
                chunks.append((f"Page {p.number}", p.text or "", int(p.number)))
    for node_id, text, pg0 in chunks:
        matches: list[tuple[int, int, str, str]] = []
        for m in _DT_MEANS_RE.finditer(text):
            matches.append((m.start(), m.end(), m.group(1), "means"))
        for m in _DT_PAREN_RE.finditer(text):
            matches.append((m.start(), m.end(), m.group(1), "paren"))
        matches.sort()
        starts = [mm[0] for mm in matches]
        for idx, (s, e, raw_term, kind) in enumerate(matches):
            term = " ".join((raw_term or "").split()).strip(" ,;:")
            tnorm = term.lower()
            if (len(term) < 4 or len(term) > 60 or tnorm in _DEF_STOPLIST
                    or _DT_ROMAN_RE.match(term) or tnorm in recs):
                continue
            hard_end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
            if kind == "means":
                span = text[s:_dt_means_span_end(text, e, hard_end)]
            else:
                span = _dt_sentence_at(text, s, hard_end)
            recs[tnorm] = {
                "term": term, "term_norm": tnorm, "node_id": node_id,
                "page_number": pg0, "verbatim": _dt_first_sentence(span),
                "span": span.strip(), "match_kind": kind,
            }
    if graph is not None:
        for tnorm, dt in graph.definitions.items():
            if tnorm not in recs:
                recs[tnorm] = {
                    "term": dt.term, "term_norm": tnorm, "node_id": dt.node_id,
                    "page_number": int(dt.page_number or 1), "verbatim": dt.verbatim,
                    "span": (dt.verbatim or "").strip(), "match_kind": "graph",
                }
    return recs


def _dt_cite(doc: Document | None, rec: dict[str, Any] | None,
             span_pos: int | None = None) -> tuple[str, int]:
    if doc is None or rec is None:
        return "", int((rec or {}).get("page_number") or 1)
    cands: list[str] = []
    if span_pos is not None:
        cands.append(_dt_sentence_at(rec.get("span") or "", span_pos))
    cands.append(rec.get("verbatim") or "")
    for cand in cands:
        clean = " ".join((cand or "").split())
        if len(clean) > 400:
            clean = clean[:400].rsplit(" ", 1)[0]
        if len(clean) < 6:
            continue
        loc = grounding.locate(clean, doc.pages, exact=True)
        if loc is not None:
            return clean, int(loc["page_number"])
    return "", int(rec.get("page_number") or 1)


def _dt_title_key(title: str, canon: str) -> str:
    toks = _norm_text(title or "").split()
    id_toks = {t for t in re.split(r"[^a-z0-9]+", canon or "") if t}
    kind_toks = {"section", "sec", "clause", "article", "art", "item", "part",
                 "chapter", "paragraph", "para", "rule", "schedule", "exhibit",
                 "appendix", "appendices", "annex", "addendum", "attachment", "§"}
    while toks and (toks[0] in kind_toks or toks[0] in id_toks
                    or all(p in id_toks for p in re.split(r"[^a-z0-9]+", toks[0]) if p)
                    or re.fullmatch(r"\d+", toks[0]) or re.fullmatch(r"[ivxlc]+", toks[0])
                    or toks[0] in ("no", "number")):
        toks.pop(0)
    return " ".join(toks)


def _dt_renumber_map(old_doc: Document, new_doc: Document) -> dict[str, str]:
    """Old section ref -> new ref for title-identical sections (renumber only)."""

    def _cmap(doc: Document) -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
        by_key: dict[str, tuple[str, str]] = {}
        counts: dict[str, int] = {}
        try:
            tree = build_tree(doc)
        except Exception:
            return by_key, counts
        for node in iter_nodes(tree):
            if node.level == 0:
                continue
            canon = _canon_nid(node.id or "")
            if not canon:
                continue
            key = _dt_title_key(node.title or node.id or "", canon)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            by_key.setdefault(key, (canon, _canon_bare(node.id or "")))
        return by_key, counts

    old_map, old_counts = _cmap(old_doc)
    new_map, new_counts = _cmap(new_doc)
    out: dict[str, str] = {}
    for key, (co, bo) in old_map.items():
        if old_counts.get(key, 0) != 1 or new_counts.get(key, 0) != 1 or key not in new_map:
            continue
        cn, bn = new_map[key]
        if co == cn and bo == bn:
            continue
        out[co] = cn
        if bo:
            out[bo] = bn
    return out


def _dt_remap_ref(ref: str, renumber: dict[str, str]) -> str:
    if ref in renumber:
        return renumber[ref]
    parts = (ref or "").split(None, 1)
    if len(parts) == 2 and parts[1] in renumber:
        mapped = renumber[parts[1]]
        return mapped if " " in mapped else f"{parts[0]} {mapped}"
    return ref


def _dt_common_term_mutations(
    rec_o: dict[str, Any], rec_n: dict[str, Any],
    atoms_o: dict[str, Any], atoms_n: dict[str, Any],
    old_doc: Document, new_doc: Document,
    old_id: str, new_id: str, renumber: dict[str, str],
    dropped: list[int],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    span_o = rec_o.get("span") or ""
    span_n = rec_n.get("span") or ""

    def _mk(kind: str, **extra: Any) -> dict[str, Any]:
        return {
            "kind": kind,
            "term": rec_n.get("term") or rec_o.get("term"),
            "term_norm": rec_n.get("term_norm") or rec_o.get("term_norm"),
            "old_term": rec_o.get("term"), "new_term": rec_n.get("term"),
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": rec_o.get("node_id"), "new_section_id": rec_n.get("node_id"),
            "atoms_old": _dt_atoms_public(atoms_o),
            "atoms_new": _dt_atoms_public(atoms_n),
            **extra,
        }

    def _finish(f: dict[str, Any], pos_o: int | None, pos_n: int | None) -> None:
        verb_o, page_o = _dt_cite(old_doc, rec_o, pos_o)
        verb_n, page_n = _dt_cite(new_doc, rec_n, pos_n)
        if not verb_o or not verb_n:
            dropped[0] += 1
            return
        f["old_verbatim"], f["old_page_number"] = verb_o, page_o
        f["new_verbatim"], f["new_page_number"] = verb_n, page_n
        out.append(f)

    # --- numeric bounds: cancel exact, flag operator-only moves, pair rest
    by_unit_o: dict[str, list[dict[str, Any]]] = {}
    by_unit_n: dict[str, list[dict[str, Any]]] = {}
    for b in atoms_o["bounds"]:
        by_unit_o.setdefault(b["unit"], []).append(b)
    for b in atoms_n["bounds"]:
        by_unit_n.setdefault(b["unit"], []).append(b)
    for unit in sorted(set(by_unit_o) | set(by_unit_n)):
        olds = list(by_unit_o.get(unit, []))
        news = list(by_unit_n.get(unit, []))
        rem_o: list[dict[str, Any]] = []
        avail_n: list[dict[str, Any]] = list(news)
        for o in olds:
            hit = next((n for n in avail_n if _num_close(o, n)), None)
            if hit is None:
                rem_o.append(o)
                continue
            avail_n.remove(hit)
            op_o, op_n = o.get("operator"), hit.get("operator")
            if op_o == op_n or op_o in ("greater_of", "lesser_of") or op_n in ("greater_of", "lesser_of"):
                continue
            _finish(_mk(
                "OPERATOR_CHANGED", unit=unit,
                old_raw=o["raw"], new_raw=hit["raw"],
                old_value=o["value"], new_value=hit["value"],
                old_operator=op_o, new_operator=op_n,
                delta=0.0, rel_delta=0.0,
                impact_usd=(0.0 if unit == "money" else None),
            ), o["start"], hit["start"])
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(span_o, o["start"], o["end"])
            best = None
            best_sim = 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(span_n, n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            delta = float(n["value"]) - float(o["value"])
            rel = (delta / abs(float(o["value"]))) if float(o["value"]) else None
            _finish(_mk(
                "NUMERIC_CHANGED", unit=unit,
                old_raw=o["raw"], new_raw=n["raw"],
                old_value=o["value"], new_value=n["value"],
                old_operator=o.get("operator"), new_operator=n.get("operator"),
                delta=delta, rel_delta=rel,
                impact_usd=(abs(delta) if unit == "money" else None),
            ), o["start"], n["start"])
        for o in rem_o:
            if id(o) in paired_o:
                continue
            verb_o, page_o = _dt_cite(old_doc, rec_o, o["start"])
            if not verb_o:
                dropped[0] += 1
                continue
            out.append(_mk(
                "NUMERIC_REMOVED", unit=unit,
                old_raw=o["raw"], new_raw=None,
                old_value=o["value"], new_value=None,
                old_operator=o.get("operator"), new_operator=None,
                delta=None, rel_delta=None, impact_usd=None,
                old_verbatim=verb_o, old_page_number=page_o,
                new_verbatim="", new_page_number=None,
            ))
        for n in still_n:
            verb_n, page_n = _dt_cite(new_doc, rec_n, n["start"])
            if not verb_n:
                dropped[0] += 1
                continue
            out.append(_mk(
                "NUMERIC_ADDED", unit=unit,
                old_raw=None, new_raw=n["raw"],
                old_value=None, new_value=n["value"],
                old_operator=None, new_operator=n.get("operator"),
                delta=None, rel_delta=None, impact_usd=None,
                old_verbatim="", old_page_number=None,
                new_verbatim=verb_n, new_page_number=page_n,
            ))

    # --- greater_of / lesser_of formula structure
    def _fsigs(atoms: dict[str, Any]) -> list[tuple[str, tuple[float, ...]]]:
        return [(f["operator"], tuple(f["values"])) for f in atoms["formulas"]]

    sigs_o, sigs_n = _fsigs(atoms_o), _fsigs(atoms_n)
    if sorted(sigs_o) != sorted(sigs_n):
        rem_o_f = list(sigs_o)
        rem_n_f = list(sigs_n)
        for sig in list(rem_o_f):
            if sig in rem_n_f:
                rem_o_f.remove(sig)
                rem_n_f.remove(sig)
        flips: list[tuple[tuple[str, tuple[float, ...]], tuple[str, tuple[float, ...]]]] = []
        used_n: set[int] = set()
        for sig_o in rem_o_f:
            for j, sig_n in enumerate(rem_n_f):
                if j in used_n:
                    continue
                if sig_o[1] == sig_n[1] and sig_o[0] != sig_n[0]:
                    flips.append((sig_o, sig_n))
                    used_n.add(j)
                    break
        for sig_o, sig_n in flips:
            _finish(_mk(
                "FORMULA_OPERATOR_FLIPPED",
                old_formula={"operator": sig_o[0], "values": list(sig_o[1])},
                new_formula={"operator": sig_n[0], "values": list(sig_n[1])},
                old_operator=sig_o[0], new_operator=sig_n[0],
            ), None, None)
        leftover_o = list(rem_o_f)
        for sig_o, _sig_n in flips:
            if sig_o in leftover_o:
                leftover_o.remove(sig_o)
        leftover_n = [s for j, s in enumerate(rem_n_f) if j not in used_n]
        _pure_value_change = (
            bool(leftover_o) and bool(leftover_n)
            and sorted(s[0] for s in leftover_o) == sorted(s[0] for s in leftover_n)
            and len(leftover_o) == len(leftover_n)
        )
        if (leftover_o or leftover_n) and not _pure_value_change:
            _finish(_mk(
                "FORMULA_CHANGED",
                old_formulas=[{"operator": s[0], "values": list(s[1])} for s in leftover_o],
                new_formulas=[{"operator": s[0], "values": list(s[1])} for s in leftover_n],
            ), None, None)

    # --- exclusion counts
    if atoms_o["exclusion_count"] != atoms_n["exclusion_count"]:
        _finish(_mk(
            "EXCLUSION_COUNT_CHANGED",
            old_count=atoms_o["exclusion_count"], new_count=atoms_n["exclusion_count"],
            direction=("increased" if atoms_n["exclusion_count"] > atoms_o["exclusion_count"] else "decreased"),
            old_triggers=atoms_o["exclusion_triggers"],
            new_triggers=atoms_n["exclusion_triggers"],
        ), None, None)

    # --- enumerated item counts (renumbering keeps the count: no drift)
    if atoms_o["enum_count"] != atoms_n["enum_count"]:
        _finish(_mk(
            "ENUMERATED_ITEM_COUNT_CHANGED",
            old_count=atoms_o["enum_count"], new_count=atoms_n["enum_count"],
            direction=("increased" if atoms_n["enum_count"] > atoms_o["enum_count"] else "decreased"),
        ), None, None)

    # --- cross-ref sets (old side remapped through the renumber map)
    refs_o = [_dt_remap_ref(r, renumber) for r in atoms_o["crossrefs"]]
    orig_by_remapped: dict[str, str] = {}
    for orig, remapped in zip(atoms_o["crossrefs"], refs_o):
        orig_by_remapped.setdefault(remapped, orig)
    set_o, set_n = set(refs_o), set(atoms_n["crossrefs"])
    for ref in sorted(set_n - set_o):
        kind, _, tok = ref.partition(" ")
        verb_n, page_n = _dt_cite(new_doc, rec_n)
        if not verb_n:
            dropped[0] += 1
            continue
        out.append(_mk(
            "XREF_ADDED", ref=ref, ref_kind=kind, ref_token=tok,
            old_verbatim="", old_page_number=None,
            new_verbatim=verb_n, new_page_number=page_n,
        ))
    for ref in sorted(set_o - set_n):
        kind, _, tok = ref.partition(" ")
        verb_o, page_o = _dt_cite(old_doc, rec_o)
        if not verb_o:
            dropped[0] += 1
            continue
        out.append(_mk(
            "XREF_REMOVED", ref=orig_by_remapped.get(ref, ref),
            ref_canonical=ref, ref_kind=kind, ref_token=tok,
            old_verbatim=verb_o, old_page_number=page_o,
            new_verbatim="", new_page_number=None,
        ))
    return out


def _dt_diff_pair(
    old_entry: tuple[str, Document] | None,
    new_entry: tuple[str, Document] | None,
    dropped: list[int],
) -> dict[str, Any]:
    old_id = old_entry[0] if old_entry else None
    new_id = new_entry[0] if new_entry else None
    old_doc = old_entry[1] if old_entry else None
    new_doc = new_entry[1] if new_entry else None
    recs_o = _dt_definitions(old_doc) if old_doc is not None else {}
    recs_n = _dt_definitions(new_doc) if new_doc is not None else {}
    atoms_o = {tn: _dt_atoms(r.get("span") or "") for tn, r in recs_o.items()}
    atoms_n = {tn: _dt_atoms(r.get("span") or "") for tn, r in recs_n.items()}
    renumber = _dt_renumber_map(old_doc, new_doc) if (old_doc is not None and new_doc is not None) else {}

    def _remapped_refs(tn: str) -> list[str]:
        return [_dt_remap_ref(r, renumber) for r in atoms_o[tn]["crossrefs"]]

    fp_o = {tn: _dt_fingerprint(atoms_o[tn], _remapped_refs(tn)) for tn in recs_o}
    fp_n = {tn: _dt_fingerprint(atoms_n[tn], atoms_n[tn]["crossrefs"]) for tn in recs_n}

    only_o = sorted(set(recs_o) - set(recs_n))
    only_n = sorted(set(recs_n) - set(recs_o))
    mutations: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    cosmetic: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    unchanged: list[str] = []

    # Cosmetic renames first: added/removed pairs with identical atoms are a
    # single rename record, never a dropped-plus-added pair. A rename claim
    # needs positive matched identity: fingerprint equality already forces
    # both sides to carry the same atoms, so requiring one substantive atom
    # (bound, formula, or non-boilerplate cross-ref) on either side
    # certifies both. Vacuous empty-equal fingerprints and boilerplate-only
    # matches collide unrelated definitions; those stay REMOVED+ADDED as
    # AMBIGUOUS_RENAME candidates for the gate to escalate.
    boilerplate_refs = _dt_boilerplate_refs(atoms_o, atoms_n)
    used_n: set[str] = set()
    still_o: list[str] = []
    for tn_o in only_o:
        if not _dt_substantive(atoms_o[tn_o], boilerplate_refs):
            still_o.append(tn_o)
            continue
        match = next((tn_n for tn_n in only_n if tn_n not in used_n and fp_n[tn_n] == fp_o[tn_o]), None)
        if match is None:
            still_o.append(tn_o)
            continue
        verb_o, page_o = _dt_cite(old_doc, recs_o[tn_o])
        verb_n, page_n = _dt_cite(new_doc, recs_n[match])
        if not verb_o or not verb_n:
            dropped[0] += 1
            still_o.append(tn_o)
            continue
        used_n.add(match)
        shared = [
            {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
             "raw": b["raw"], "operator": b.get("operator")}
            for b in atoms_o[tn_o]["bounds"]
        ]
        cand = {
            "old_term": recs_o[tn_o]["term"], "new_term": recs_n[match]["term"],
            "old_term_norm": tn_o, "new_term_norm": match,
            "classification": "COSMETIC_RENAME", "shared_bounds": shared,
            "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
            "atoms_new": _dt_atoms_public(atoms_n[match]),
        }
        candidates.append(cand)
        cosmetic.append({
            "kind": "COSMETIC_RENAME",
            "suggested_gate_outcome": "SUPPRESS_COSMETIC", "gate_confirmed": False,
            "old_term": recs_o[tn_o]["term"], "new_term": recs_n[match]["term"],
            "old_term_norm": tn_o, "new_term_norm": match,
            "term": recs_n[match]["term"], "term_norm": match,
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": recs_o[tn_o].get("node_id"),
            "new_section_id": recs_n[match].get("node_id"),
            "old_page_number": page_o, "new_page_number": page_n,
            "old_verbatim": verb_o, "new_verbatim": verb_n,
            "shared_bounds": shared,
            "atoms_old": cand["atoms_old"], "atoms_new": cand["atoms_new"],
        })
    only_o = still_o
    only_n = [tn for tn in only_n if tn not in used_n]

    # Partial-overlap rename candidates: evidence for the confirmation gate,
    # never suppression on their own.
    for tn_o in only_o:
        keys_o = {_dt_bound_key(b, with_operator=False) for b in atoms_o[tn_o]["bounds"]}
        for tn_n in only_n:
            keys_n = {_dt_bound_key(b, with_operator=False) for b in atoms_n[tn_n]["bounds"]}
            shared_keys = keys_o & keys_n
            insufficient = not shared_keys and fp_o[tn_o] == fp_n[tn_n]
            if not shared_keys and not insufficient:
                continue
            shared = [
                {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
                 "raw": b["raw"], "operator": b.get("operator")}
                for b in atoms_o[tn_o]["bounds"]
                if _dt_bound_key(b, with_operator=False) in shared_keys
            ]
            candidates.append({
                "old_term": recs_o[tn_o]["term"], "new_term": recs_n[tn_n]["term"],
                "old_term_norm": tn_o, "new_term_norm": tn_n,
                "classification": "AMBIGUOUS_RENAME", "shared_bounds": shared,
                "reason": "insufficient_atoms" if insufficient else "shared_bounds",
                "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
                "atoms_new": _dt_atoms_public(atoms_n[tn_n]),
            })

    for tn_o in only_o:
        verb_o, page_o = _dt_cite(old_doc, recs_o[tn_o])
        if not verb_o:
            dropped[0] += 1
            continue
        mutations.append({
            "kind": "DEFINITION_REMOVED",
            "term": recs_o[tn_o]["term"], "term_norm": tn_o,
            "old_term": recs_o[tn_o]["term"], "new_term": None,
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": recs_o[tn_o].get("node_id"), "new_section_id": None,
            "old_page_number": page_o, "new_page_number": None,
            "old_verbatim": verb_o, "new_verbatim": "",
            "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
            "atoms_new": _dt_empty_atoms_public(),
        })
    for tn_n in only_n:
        verb_n, page_n = _dt_cite(new_doc, recs_n[tn_n])
        if not verb_n:
            dropped[0] += 1
            continue
        mutations.append({
            "kind": "DEFINITION_ADDED",
            "term": recs_n[tn_n]["term"], "term_norm": tn_n,
            "old_term": None, "new_term": recs_n[tn_n]["term"],
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": None, "new_section_id": recs_n[tn_n].get("node_id"),
            "old_page_number": None, "new_page_number": page_n,
            "old_verbatim": "", "new_verbatim": verb_n,
            "atoms_old": _dt_empty_atoms_public(),
            "atoms_new": _dt_atoms_public(atoms_n[tn_n]),
        })

    for tn in sorted(set(recs_o) & set(recs_n)):
        found = _dt_common_term_mutations(
            recs_o[tn], recs_n[tn], atoms_o[tn], atoms_n[tn],
            old_doc, new_doc, old_id, new_id, renumber, dropped,
        )
        if found:
            mutations.extend(found)
            continue
        if _norm_text(recs_o[tn].get("span") or "") != _norm_text(recs_n[tn].get("span") or ""):
            verb_o, page_o = _dt_cite(old_doc, recs_o[tn])
            verb_n, page_n = _dt_cite(new_doc, recs_n[tn])
            if verb_o and verb_n:
                suppressed.append({
                    "kind": "SUPPRESS_FORMATTING",
                    "gate_outcome": "SUPPRESS_FORMATTING",
                    "term": recs_n[tn]["term"], "term_norm": tn,
                    "old_term": recs_o[tn]["term"], "new_term": recs_n[tn]["term"],
                    "old_doc_id": old_id, "new_doc_id": new_id,
                    "old_section_id": recs_o[tn].get("node_id"),
                    "new_section_id": recs_n[tn].get("node_id"),
                    "old_page_number": page_o, "new_page_number": page_n,
                    "old_verbatim": verb_o, "new_verbatim": verb_n,
                    "atoms_old": _dt_atoms_public(atoms_o[tn]),
                    "atoms_new": _dt_atoms_public(atoms_n[tn]),
                })
            else:
                dropped[0] += 1
                unchanged.append(tn)
        else:
            unchanged.append(tn)

    checked = len(set(recs_o) & set(recs_n)) + len(only_o) + len(only_n) + len(cosmetic)
    return {
        "mutations": mutations, "suppressed": suppressed,
        "cosmetic_renames": cosmetic, "rename_candidates": candidates,
        "unchanged_terms": unchanged, "definitions_checked": checked,
    }


def _dt_coerce_side(obj: Any, default_id: str) -> list[tuple[str, Document]]:
    if isinstance(obj, Document):
        return [(default_id, obj)]
    if isinstance(obj, CorpusGraph):
        entries = sorted(obj.docs.items(), key=lambda kv: (kv[1].order_index, kv[0]))
        return [(str(did), cdoc.doc) for did, cdoc in entries]
    if isinstance(obj, dict):
        out: list[tuple[str, Document]] = []
        for did, val in obj.items():
            doc = val.doc if hasattr(val, "doc") and hasattr(val, "doc_id") else val
            out.append((str(did), doc))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for i, entry in enumerate(obj):
            if isinstance(entry, Document):
                out.append((f"doc{i}", entry))
            elif hasattr(entry, "doc") and hasattr(entry, "doc_id"):
                out.append((str(entry.doc_id), entry.doc))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                doc = entry[1].doc if hasattr(entry[1], "doc") and hasattr(entry[1], "doc_id") else entry[1]
                out.append((str(entry[0]), doc))
            else:
                raise ValueError(f"expected Document/(doc_id, Document) entry, got {type(entry).__name__}")
        return out
    raise TypeError(f"expected Document/dict/sequence/CorpusGraph, got {type(obj).__name__}")


def diff_defined_terms(
    old_docs: Any = None,
    new_docs: Any = None,
    *,
    docs: Any = None,
    sequence: Any = None,
) -> dict[str, Any]:
    """Structural diff of defined terms across sequential document versions.

    ``diff_defined_terms(old, new)`` pairs two versions (single documents
    pair with each other; larger rooms match by ``doc_id``, rooms shaped
    like :func:`diff_corpus_versions`). ``diff_defined_terms(docs)`` /
    ``diff_defined_terms(sequence=docs)`` diffs one ordered sequence
    consecutively; ordering follows temporal filed dates when every
    version carries one (``order_corrected`` reports the reorder).

    Only normalized atoms are compared -- numeric bounds (value, unit,
    scale, currency), operators (``>=``/``>``/``at least``/``greater of``
    ...), exclusion counts, enumerated-item counts, and cross-ref sets
    canonicalized through a section-title renumber map. Formatting-only
    churn (numbering style, punctuation, casing, typo fixes) yields zero
    drift and is recorded as ``SUPPRESS_FORMATTING`` evidence. A renamed
    term with identical atoms (at least one matched substantive atom --
    bound, formula, or non-boilerplate cross-ref; vacuous empty-equal and
    boilerplate-only pairs never certify a rename) yields one
    ``COSMETIC_RENAME`` producer record (``gate_confirmed`` is always
    ``False``; confirmation belongs to the downstream gate). Every mutation carries ``atoms_old`` /
    ``atoms_new`` as ``{bounds, operators, crossrefs}``, page-verified
    verbatims, and -- for money bounds -- ``impact_usd``. Definitions
    carry no headline denominator or period lengths, so
    ``headline_value`` / ``period_duration_*`` are not emitted; use
    ``rel_delta`` against the bound itself for materiality.
    """
    seq_obj = sequence if sequence is not None else docs
    if seq_obj is not None and old_docs is not None and new_docs is not None:
        raise ValueError("pass either (old_docs, new_docs) or one ordered sequence (docs=/sequence=)")
    if seq_obj is not None or new_docs is None:
        # One ordered sequence argument: sequential versions of one instrument.
        sequence_mode = True
        seq_source: Any = seq_obj if seq_obj is not None else old_docs
        if seq_source is None:
            raise ValueError("diff_defined_terms requires old_docs (and new_docs, or one ordered sequence)")
    else:
        sequence_mode = False
        seq_source = None

    date_cache: dict[tuple[str, int], str | None] = {}

    def _doc_date(doc_id: str, doc: Document) -> str | None:
        key = (doc_id, id(doc))
        if key not in date_cache:
            try:
                v = extract_validity(doc, doc_id)
                date_cache[key] = v.get("filed_at") or v.get("valid_from")
            except Exception:
                date_cache[key] = None
        return date_cache[key]

    order_corrected = False
    transitions: list[tuple[tuple[str, Document] | None, tuple[str, Document] | None]] = []
    if sequence_mode:
        entries = _dt_coerce_side(seq_source, "v1")
        if isinstance(seq_source, CorpusGraph):
            pass  # order_index order from coercion is authoritative
        else:
            dates = [_doc_date(did, doc) for did, doc in entries]
            if entries and all(dates):
                ordered = [e for _, e in sorted(zip(dates, entries), key=lambda p: p[0])]
                if [d for d, _ in ordered] != [d for d, _ in entries]:
                    entries = ordered
                    order_corrected = True
        transitions = [(entries[i], entries[i + 1]) for i in range(len(entries) - 1)]
    else:
        old_entries = _dt_coerce_side(old_docs, "v1")
        new_entries = _dt_coerce_side(new_docs, "v2")
        if len(old_entries) == 1 and len(new_entries) == 1:
            transitions = [(old_entries[0], new_entries[0])]
        else:
            omap = dict(old_entries)
            nmap = dict(new_entries)
            for did in sorted(set(omap) & set(nmap)):
                transitions.append(((did, omap[did]), (did, nmap[did])))
            for did in sorted(set(omap) - set(nmap)):
                transitions.append(((did, omap[did]), None))
            for did in sorted(set(nmap) - set(omap)):
                transitions.append((None, (did, nmap[did])))

    dropped = [0]
    mutations: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    cosmetic: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    unchanged: list[str] = []
    trans_summaries: list[dict[str, Any]] = []
    checked_total = 0
    for old_entry, new_entry in transitions:
        part = _dt_diff_pair(old_entry, new_entry, dropped)
        mutations.extend(part["mutations"])
        suppressed.extend(part["suppressed"])
        cosmetic.extend(part["cosmetic_renames"])
        candidates.extend(part["rename_candidates"])
        for tn in part["unchanged_terms"]:
            if tn not in unchanged:
                unchanged.append(tn)
        checked_total += part["definitions_checked"]
        by_kind: dict[str, int] = {}
        for m in part["mutations"]:
            by_kind[m["kind"]] = by_kind.get(m["kind"], 0) + 1
        trans_summaries.append({
            "old_doc_id": old_entry[0] if old_entry else None,
            "new_doc_id": new_entry[0] if new_entry else None,
            "old_date": _doc_date(*old_entry) if old_entry else None,
            "new_date": _doc_date(*new_entry) if new_entry else None,
            "mutations": len(part["mutations"]),
            "by_kind": by_kind,
            "definitions_checked": part["definitions_checked"],
        })

    by_kind_all: dict[str, int] = {}
    for m in mutations:
        by_kind_all[m["kind"]] = by_kind_all.get(m["kind"], 0) + 1
    return {
        "mutations": mutations,
        "suppressed": suppressed,
        "cosmetic_renames": cosmetic,
        "rename_candidates": candidates,
        "unchanged_terms": unchanged,
        "transitions": trans_summaries,
        "order_corrected": order_corrected,
        "definitions_checked": checked_total,
        "decision": "NEEDS_REVIEW" if mutations else "VERIFIED",
        "grounded": True,
        "false_grounds": 0,
        "ungrounded_dropped": dropped[0],
        "cost_usd": 0.0,
        "counts": {
            "mutations": len(mutations),
            "by_kind": by_kind_all,
            "suppressed": len(suppressed),
            "cosmetic_renames": len(cosmetic),
            "rename_candidates": len(candidates),
            "unchanged_terms": len(unchanged),
            "transitions": len(trans_summaries),
        },
    }


# ---------------------------------------------------------------------------
# Covenant-delta locator (Leg 46.1, $0)
# ---------------------------------------------------------------------------
#
# Walks one instrument chain (base -> amendment -> ... -> amendment) and
# isolates only the clauses whose operative content changed: numeric caps,
# ratio thresholds, basket structures (operators / exclusions / enumerated
# items / formulas / cross-refs), temporal windows, or deontic polarity.
# Everything is deterministic text/atom comparison over the helpers above
# plus exact-locate grounding -- no model calls, no query input.

_COV_ENUM_RE = re.compile(r"\(([A-Za-z]{1,3}|\d{1,2})\)\s")
_COV_CATEGORY_ORDER = (
    "numeric_cap", "ratio_threshold", "basket_structure",
    "temporal_window", "polarity_flip",
)


def _cov_enum_count(text: str) -> int:
    """Distinct enumerated-item markers ``(a)``/``(1)``/... in clause text."""
    return len({m.group(1).lower() for m in _COV_ENUM_RE.finditer(text or "")})


_COV_SPLIT_RE = re.compile(
    r"(?m)^[ \t]*(?:"
    r"[“\"'](?P<defname>[A-Z][A-Za-z0-9 /&\-]{2,60}?)[”\"']\s+"
    r"(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to)\b"
    r"|(?P<item>Item\s+\d+\.\d+)\b[^\n]{0,80}"
    r"|(?P<art>(?:ARTICLE|Article|Section|Sec\.)\s+[\dIVXLC]+\b[^\n]{0,80})"
    r")"
)


def _cov_split_long_text(text: str) -> list[tuple[str | None, str]]:
    """Split a giant container text at definition/item/section headings.

    Returns ``[(None, preamble), (sub_id, chunk), ...]`` where sub_id is
    the definition term or Item/Section heading (stable across docs).
    Only fires on texts over 3000 chars with at least one interior
    heading; otherwise returns the whole text as the preamble chunk.
    """
    body = text or ""
    if len(body) <= 3000:
        return [(None, body)]
    heads: list[tuple[int, str]] = []
    for m in _COV_SPLIT_RE.finditer(body):
        if m.start() <= 10:
            continue
        lab = (m.group("defname") or m.group("item") or m.group("art") or "").strip()
        lab = " ".join(lab.split()).rstrip(" .:")
        if lab:
            heads.append((m.start(), lab))
    if not heads:
        return [(None, body)]
    out: list[tuple[str | None, str]] = [(None, body[:heads[0][0]])]
    for i, (pos, lab) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(body)
        out.append((lab, body[pos:end]))
    return out


def _cov_body_norm(text: str) -> str:
    """Normalized body under the heading line (heading carries the number)."""
    lines = (text or "").splitlines()
    if len(lines) > 1:
        body = _norm_text("\n".join(lines[1:]))
        if body:
            return body
    return _norm_text(text or "")


def _cov_located(doc: Document | None, verbatim: str) -> bool:
    return bool(
        doc is not None and verbatim
        and grounding.locate(verbatim, doc.pages, exact=True) is not None
    )


def _cov_cite(doc: Document | None, text: str, start: int, end: int) -> str:
    sent = _sentence_for_span(text or "", start, end)
    return sent if _cov_located(doc, sent) else ""


def _cov_bound_deltas(
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    patch_doc: Document | None = None,
) -> list[dict[str, Any]]:
    """Aligned bound changes (money/percent/count/ratio/spelled) w/ cites.

    Bounds come from :func:`_dt_bounds` (superset of ``_extract_numerics``:
    ratio ``4.00x``/``4:1`` and spelled-out figures included, scale-folded).
    Entries whose sentence citation does not locate exactly are dropped,
    mirroring :func:`_numeric_diff`.
    """
    olds = _dt_bounds(old_text or "")
    news = _dt_bounds(new_text or "")
    out: list[dict[str, Any]] = []

    def _cite_fallback(doc: Document | None, b: dict[str, Any]) -> str:
        """Sentence containing the bound value in the ORIGINAL doc text.

        Struck-redline clauses: the stripped-text sentence does not
        locate in the page (struck run interspersed), but the original
        sentence containing the inserted amount does.
        """
        if doc is None or not b:
            return ""
        needles: list[str] = []
        val = b.get("value")
        if isinstance(val, (int, float)):
            needles.append(f"{float(val):,.0f}" if float(val).is_integer() else str(val))
        raw = re.sub(r"[$\s]", "", str(b.get("raw") or ""))
        if raw and raw not in needles:
            needles.append(raw)
        full = "\n".join(p.text or "" for p in doc.pages)
        for sent in _sentences(full):
            if any(n and n in sent for n in needles) \
                    and grounding.locate(sent, doc.pages, exact=True):
                return sent
        return ""

    def _cite_new(n: dict[str, Any]) -> str:
        return _cov_cite(new_doc, new_text, n["start"], n["end"]) or (
            _cov_cite(patch_doc, new_text, n["start"], n["end"])
            if patch_doc is not None else ""
        ) or _cite_fallback(new_doc, n) or _cite_fallback(patch_doc, n)

    def _emit(change, o, n, o_cite, n_cite):
        delta = rel = None
        if o is not None and n is not None:
            delta = float(n["value"]) - float(o["value"])
            rel = delta / abs(float(o["value"])) if float(o["value"]) else None
        out.append({
            "unit": (n or o).get("unit") or "",
            "change": change,
            "old_raw": o.get("raw") if o else None,
            "new_raw": n.get("raw") if n else None,
            "old_value": float(o["value"]) if o else None,
            "new_value": float(n["value"]) if n else None,
            "delta": delta,
            "rel_delta": rel,
            "currency": (n or o).get("currency") or (o or n).get("currency"),
            "operator_old": o.get("operator") if o else None,
            "operator_new": n.get("operator") if n else None,
            "old_verbatim": o_cite,
            "new_verbatim": n_cite,
        })

    by_unit_old: dict[str, list[dict[str, Any]]] = {}
    by_unit_new: dict[str, list[dict[str, Any]]] = {}
    for b in olds:
        by_unit_old.setdefault(b["unit"], []).append(b)
    for b in news:
        by_unit_new.setdefault(b["unit"], []).append(b)
    for unit in sorted(set(by_unit_old) | set(by_unit_new)):
        rem_o: list[dict[str, Any]] = []
        avail_n = list(by_unit_new.get(unit, []))
        for o in by_unit_old.get(unit, []):
            hit = next(
                (n for n in avail_n
                 if _num_close(o, n) and (o.get("operator") or "") == (n.get("operator") or "")),
                None,
            )
            if hit is None:
                rem_o.append(o)
            else:
                avail_n.remove(hit)
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(old_text or "", o["start"], o["end"])
            best, best_sim = None, 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(new_text or "", n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            o_cite = _cov_cite(old_doc, old_text, o["start"], o["end"]) \
                or _cite_fallback(old_doc, o)
            n_cite = _cite_new(n)
            if o_cite and n_cite:
                _emit("modified", o, n, o_cite, n_cite)
        for o in rem_o:
            if id(o) in paired_o:
                continue
            o_cite = _cov_cite(old_doc, old_text, o["start"], o["end"]) \
                or _cite_fallback(old_doc, o)
            if o_cite:
                _emit("removed", o, None, o_cite, "")
        for n in still_n:
            n_cite = _cite_new(n)
            if n_cite:
                _emit("added", None, n, "", n_cite)
    return out


def _cov_strip_patch_preamble(text: str) -> str:
    """Operative replacement body after ``... replaced to read as follows:``.

    The preamble itself (target label + delete/replace verbs) is addressing
    machinery, not operative text: counting its self-reference or suspension
    shape as a clause change would flag every patch.
    """
    m = re.search(r"\bas follows:?\s*", text or "", re.I)
    if m and m.start() < 240:
        return (text or "")[m.end():].strip() or (text or "")
    return text or ""


def _cov_structure(
    old_text: str, new_text: str, renumber: dict[str, str],
    self_tokens: Sequence[str] = (),
) -> tuple[bool, dict[str, Any]]:
    ao, an = _dt_atoms(old_text or ""), _dt_atoms(new_text or "")
    self_set = (
        {t.lower().rstrip(".") for t in self_tokens if t}
        | {_canon_nid(t).lower() for t in self_tokens if t}
        | {_canon_bare(t).lower() for t in self_tokens if t}
    )

    def _keep(ref: str) -> bool:
        return ref.rsplit(" ", 1)[-1].lower().rstrip(".") not in self_set

    cross_o = (
        {_dt_remap_ref(r, renumber) for r in ao["crossrefs"]}
        if renumber else set(ao["crossrefs"])
    )
    cross_n = set(an["crossrefs"])
    cross_o = {r for r in cross_o if _keep(r)}
    cross_n = {r for r in cross_n if _keep(r)}
    forms_o = [{"operator": f["operator"], "values": list(f["values"])} for f in ao["formulas"]]
    forms_n = [{"operator": f["operator"], "values": list(f["values"])} for f in an["formulas"]]
    enum_o, enum_n = _cov_enum_count(old_text or ""), _cov_enum_count(new_text or "")
    changed = bool(
        ao["operators"] != an["operators"]
        or ao["exclusion_count"] != an["exclusion_count"]
        or enum_o != enum_n
        or forms_o != forms_n
        or cross_o != cross_n
    )
    return changed, {
        "operators_old": list(ao["operators"]),
        "operators_new": list(an["operators"]),
        "exclusion_count_old": ao["exclusion_count"],
        "exclusion_count_new": an["exclusion_count"],
        "enum_count_old": enum_o,
        "enum_count_new": enum_n,
        "formulas_old": forms_o,
        "formulas_new": forms_n,
        "crossrefs_added": sorted(cross_n - cross_o),
        "crossrefs_removed": sorted(cross_o - cross_n),
    }


def _cov_section_validity(
    doc_id: str, text: str, fallback: str | None,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Clause-local validity: section text only, no instrument-header bleed.

    ``extract_validity`` on the real doc lets header cues (``through`` dates
    or suspension shapes anywhere on page 1) leak into every clause of a
    short patch instrument. A pageless surrogate doc makes the section text
    the only cue source; ``valid_from`` still falls back to the instrument
    date but callers never compare it.
    """
    return extract_validity(
        Document(format="TXT", pages=[]), doc_id,
        section_text=text or "", filed_fallback=fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )


def _cov_temporal(
    old_doc: Document | None, old_id: str, old_text: str,
    new_doc: Document | None, new_id: str, new_text: str,
    *,
    old_fallback: str | None = None,
    new_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> tuple[bool, dict[str, Any]]:
    empty = {"valid_from": None, "valid_to": None, "is_temp": False}

    def _side(doc, did, text, fb):
        dates = sorted({d for d, _, _ in _scan_dates(text or "")})
        if doc is None:
            return {**empty, "dates": dates}
        vw = _cov_section_validity(
            did, text or "", fb,
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )
        return {
            "valid_from": vw["valid_from"], "valid_to": vw["valid_to"],
            "is_temp": bool(vw["is_temp"]), "dates": dates,
        }

    wo = _side(old_doc, old_id, old_text, old_fallback)
    wn = _side(new_doc, new_id, new_text, new_fallback)
    changed = bool(
        wo["dates"] != wn["dates"]
        or wo["valid_to"] != wn["valid_to"]
        or wo["is_temp"] != wn["is_temp"]
    )
    return changed, {"old": wo, "new": wn}


def _cov_redline_convert(
    bound_entries: list[dict[str, Any]],
    old_text: str,
    new_text: str,
    new_doc: Document | None,
    new_id: str,
) -> list[dict[str, Any]]:
    """Redline pairs by adjacency in the after-doc page text (pkg02).

    Amendment redlines strike the old figure in place and insert the new
    one immediately after it (``$ 175,000,000 200,000,000`` -- struck run
    delimited, inserted sibling next). Pair each struck occurrence with
    the nearest following inserted amount in the same sentence; amounts
    without a struck sibling (pure insertions, e.g. JV $250M caps) stay
    ordinary added bounds. If the struck value also exists in the prior
    clause, the docA diff provenance wins and no redline entry is made.
    """
    if new_doc is None or not bound_entries:
        return bound_entries
    spans = _dc_struck_texts(new_doc)
    if not spans:
        return bound_entries
    full = "\n".join(p.text or "" for p in new_doc.pages)
    if not full:
        return bound_entries
    old_money = {
        round(float(n["value"]), 6)
        for n in _extract_numerics(old_text or "") if n["unit"] == "money"
    }

    def _span_value(span: str) -> tuple[float, str] | None:
        for n in _extract_numerics(span):
            if n["unit"] == "money":
                return float(n["value"]), n["raw"]
        m = re.search(r"\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?", span)
        if m:
            v, _u, _c = _num_norm(m.group(0), "money")
            if v is not None:
                return float(v), m.group(0).strip()
        return None

    occs: list[tuple[int, int, float, str, str]] = []
    for span in spans:
        parsed = _span_value(span)
        if parsed is None:
            continue
        val, raw = parsed
        for (s, e) in _dc_struck_ranges(full, [span]):
            occs.append((s, e, val, raw, span.strip()))
    if not occs:
        return bound_entries
    occs = sorted(set(occs))
    struck_ranges = [(s, e) for s, e, _v, _r, _sp in occs]

    def _overlaps_struk(s: int, e: int) -> bool:
        return any(s < re_ and rs < e for rs, re_ in struck_ranges)

    # Scan a struck-masked copy so greedy space-group matching cannot eat
    # the inserted amount's first digit group into the struck match
    # ("175,000,000 200" read as one space-grouped number).
    _masked = list(full)
    for _rs, _re in struck_ranges:
        for _i in range(_rs, _re):
            _masked[_i] = " "
    _masked_text = "".join(_masked)
    inserted: list[tuple[int, int, float, str]] = []
    for m in re.finditer(r"\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?", _masked_text):
        if _overlaps_struk(m.start(), m.end()):
            continue
        # Require a currency marker nearby before the digits (the "$" of
        # "$ 175,000,000 200,000,000" serves the inserted sibling too) or
        # an explicit scale word after, to avoid section numbers/dates.
        window_before = full[max(0, m.start() - 20):m.start()]
        window_after = full[m.end():m.end() + 12]
        if "$" not in window_before and "€" not in window_before \
                and not re.match(r"\s*(million|billion|thousand)\b", window_after, re.I):
            continue
        v, _u, _c = _num_norm(m.group(0), "money")
        if v is not None:
            inserted.append((m.start(), m.end(), float(v), m.group(0).strip()))
    inserted.sort()

    def _sentence_with(raw: str) -> str:
        if not raw:
            return ""
        needles = [raw]
        digits = re.sub(r"[$\s]", "", raw)
        if digits and digits != raw:
            needles.append(digits)
        for sent in _sentences(full):
            if any(n in sent for n in needles) \
                    and grounding.locate(sent, new_doc.pages, exact=True):
                return sent
        return ""

    pairs: list[tuple[float, str, str, float, str]] = []
    used_ins: set[int] = set()
    for (s, e, val, raw, span) in occs:
        if round(val, 6) in old_money:
            continue
        best = None
        for j, (is_, _ie, ival, iraw) in enumerate(inserted):
            if j in used_ins or is_ < e:
                continue
            gap_text = full[e:is_]
            if len(gap_text) > 120 or "." in gap_text:
                break
            best = j
            break
        if best is None:
            continue
        used_ins.add(best)
        _is, _ie2, ival, iraw = inserted[best]
        if abs(ival - val) <= 1e-9 * max(1.0, abs(val)):
            continue
        pairs.append((val, raw, span, ival, iraw))
    if not pairs:
        return bound_entries

    used_entries: set[int] = set()
    appended: list[dict[str, Any]] = []
    for val, raw, span, ival, iraw in pairs:
        hit = None
        for idx, e in enumerate(bound_entries):
            if idx in used_entries or e.get("change") != "added" \
                    or e.get("unit") != "money" or e.get("new_value") is None:
                continue
            if abs(float(e["new_value"]) - ival) <= 1e-9 * max(1.0, abs(ival)):
                hit = idx
                break
        sent = _sentence_with(iraw)
        if hit is not None:
            used_entries.add(hit)
            e = bound_entries[hit]
            e["change"] = "modified"
            e["old_value"] = val
            e["old_raw"] = raw
            e["delta"] = float(e["new_value"]) - val
            e["rel_delta"] = e["delta"] / abs(val) if val else None
            e["old_verbatim"] = span
            if sent:
                e["new_verbatim"] = sent
            e["provenance"] = "redline"
            e["struck_old_verbatim"] = e["old_verbatim"]
            e["inserted_new_verbatim"] = re.sub(r"[$\s]", "", e["new_raw"] or "") \
                or e["new_verbatim"]
            e["old_doc_id"] = new_id
        else:
            appended.append({
                "unit": "money", "change": "modified",
                "old_raw": raw, "new_raw": iraw,
                "old_value": val, "new_value": ival,
                "delta": ival - val,
                "rel_delta": (ival - val) / abs(val) if val else None,
                "currency": "USD",
                "operator_old": None, "operator_new": None,
                "old_verbatim": span, "new_verbatim": sent,
                "provenance": "redline",
                "struck_old_verbatim": span,
                "inserted_new_verbatim": re.sub(r"[$\s]", "", iraw),
                "old_doc_id": new_id,
            })
    bound_entries.extend(appended)
    return bound_entries


def _cov_compare(
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    old_id: str = "",
    new_id: str = "",
    patch_doc: Document | None = None,
    renumber: dict[str, str] | None = None,
    self_tokens: Sequence[str] = (),
    old_fallback: str | None = None,
    new_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Operative-change bundle for one aligned clause pair."""
    bound_entries = _cov_redline_convert(
        _cov_bound_deltas(old_text, new_text, old_doc, new_doc, patch_doc=patch_doc),
        old_text, new_text, new_doc, new_id,
    )
    struct_changed, structure = _cov_structure(old_text, new_text, renumber or {}, self_tokens)
    temp_changed, window = _cov_temporal(
        old_doc, old_id, old_text, new_doc, new_id, new_text,
        old_fallback=old_fallback, new_fallback=new_fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )
    pol_o, pol_n = polarity(old_text or ""), polarity(new_text or "")
    found = set()
    for b in bound_entries:
        found.add("ratio_threshold" if b["unit"] == "ratio" else "numeric_cap")
    if struct_changed:
        found.add("basket_structure")
    if temp_changed:
        found.add("temporal_window")
    if pol_o != pol_n:
        found.add("polarity_flip")
    return {
        "categories": [c for c in _COV_CATEGORY_ORDER if c in found],
        "numeric_deltas": bound_entries,
        "structure_changes": structure,
        "temporal_window": window if temp_changed else None,
        "old_polarity": pol_o,
        "new_polarity": pol_n,
    }


def _cov_single_categories(
    text: str, doc: Document, doc_id: str, fallback: str | None,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> list[str]:
    """Categories present in a one-sided (added/deleted) clause."""
    found = set()
    bounds = _dt_bounds(text or "")
    for b in bounds:
        found.add("ratio_threshold" if b["unit"] == "ratio" else "numeric_cap")
    atoms = _dt_atoms(text or "")
    if (atoms["exclusion_count"] or _cov_enum_count(text or "") >= 2
            or atoms["formulas"] or (atoms["operators"] and bounds)):
        found.add("basket_structure")
    dates = _scan_dates(text or "")
    vw = _cov_section_validity(
        doc_id, text or "", fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )
    if dates or vw["valid_to"] is not None or vw["is_temp"]:
        found.add("temporal_window")
    return [c for c in _COV_CATEGORY_ORDER if c in found]


def _cov_match_sections(
    sec_old: dict[str, dict[str, Any]],
    sec_new: dict[str, dict[str, Any]],
    old_doc: Document,
    new_doc: Document,
) -> tuple[dict[str, str], dict[str, str]]:
    """Align old->new section canons by content, then id, renumber, title."""
    renumber = _dt_renumber_map(old_doc, new_doc)
    pairs: dict[str, str] = {}
    used: set[str] = set()

    def _take(oc: str, nc: str) -> None:
        pairs[oc] = nc
        used.add(nc)

    # 1. Body-normalized identity (unique both sides): renumber-proof. The
    # heading line carries the section number, so identity compares the
    # normalized body under it, not the full section text.
    from collections import Counter as _Counter

    def _identity(e: dict[str, Any]) -> str:
        return _cov_body_norm(e["text"] or "") or e["norm"]

    old_norm_counts = _Counter(_identity(e) for e in sec_old.values())
    new_norm_counts = _Counter(_identity(e) for e in sec_new.values())
    norm_new: dict[str, str] = {}
    for nc, ne in sec_new.items():
        if new_norm_counts[_identity(ne)] == 1:
            norm_new[_identity(ne)] = nc
    for oc, oe in sec_old.items():
        if oc in pairs:
            continue
        if old_norm_counts[_identity(oe)] != 1:
            continue
        nc = norm_new.get(_identity(oe))
        if nc is not None and nc not in used:
            _take(oc, nc)
    # 2. Renumber map (title-identical renumbering) BEFORE canon identity:
    # a shifted number must not steal the section now holding its old number.
    for oc in sec_old:
        if oc in pairs:
            continue
        nc = renumber.get(oc)
        if nc is not None and nc in sec_new and nc not in used:
            _take(oc, nc)
    # 3. Canon identity.
    for oc in sec_old:
        if oc not in pairs and oc in sec_new and oc not in used:
            _take(oc, oc)
    # 4. Unique title key.
    def _titles(sec: dict[str, dict[str, Any]]) -> dict[str, str]:
        by_key: dict[str, str] = {}
        counts: dict[str, int] = {}
        for cn, e in sec.items():
            key = _dt_title_key((e["text"] or "").splitlines()[0] if e["text"] else "", cn)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            by_key.setdefault(key, cn)
        return {k: v for k, v in by_key.items() if counts.get(k) == 1}

    new_titles = _titles({k: v for k, v in sec_new.items() if k not in used})
    old_titles = _titles({k: v for k, v in sec_old.items() if k not in pairs})
    for key in sorted(set(old_titles) & set(new_titles)):
        oc, nc = old_titles[key], new_titles[key]
        if oc not in pairs and nc not in used:
            _take(oc, nc)
    # 5. Fuzzy mutual-best body match for still-unmatched sections
    # (e.g. Exhibit 10.1 -> Exhibit 10.2 restatements whose headings,
    # numbers, and redlined amounts all shifted). Conservative: unique
    # greedy assignment at token-Jaccard >= 0.75 only.
    _fuzzy: list[tuple[float, str, str]] = []
    for oc, oe in sec_old.items():
        if oc in pairs:
            continue
        otoks = _tok_set(oe["text"] or "")
        if not otoks:
            continue
        for nc, ne in sec_new.items():
            if nc in used:
                continue
            ntoks = _tok_set(ne["text"] or "")
            if not ntoks:
                continue
            jac = _jaccard(otoks, ntoks)
            if jac >= 0.75:
                _fuzzy.append((jac, oc, nc))
    _fuzzy.sort(key=lambda t: (-t[0], t[1], t[2]))
    for _jac, oc, nc in _fuzzy:
        if oc not in pairs and nc not in used:
            _take(oc, nc)
    # 6. Container-kind pairing: a lone unmatched Exhibit/Schedule/Annex/
    # Appendix section per side restates wholesale across instruments
    # (number shifts 10.1 -> 10.2, body grows) -- pair them so clause
    # deltas inside compare as modified instead of delete+add.
    def _kind_of(sec: dict[str, dict[str, dict[str, Any]]], cn: str) -> str:
        head = (sec[cn].get("text") or "").splitlines()[0] if sec[cn].get("text") else ""
        m = re.match(r"(?i)\s*(exhibit|schedule|annex|appendix|attachment)\b", head) \
            or re.match(r"(?i)\s*(exhibit|schedule|annex|appendix|attachment)\b",
                        sec[cn].get("section_id") or "")
        return m.group(1).lower() if m else ""

    for _kind in ("exhibit", "schedule", "annex", "appendix", "attachment"):
        _olds = [oc for oc in sec_old
                 if oc not in pairs and _kind_of(sec_old, oc) == _kind]
        _news = [nc for nc in sec_new
                 if nc not in used and _kind_of(sec_new, nc) == _kind]
        if len(_olds) == 1 and len(_news) == 1:
            _take(_olds[0], _news[0])
    return pairs, renumber


def locate_covenant_deltas(
    corpus: Any = None,
    *,
    docs: Any = None,
    sequence: Any = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Locate operative covenant deltas across one instrument chain at ``$0``.

    ``corpus`` is a :class:`CorpusGraph`, ``{doc_id: Document}`` map, or
    ``(doc_id, Document[, role])`` sequence (``docs=``/``sequence=`` also
    accepted); a bare :class:`Document` yields an empty result. No user
    query is taken and no model is called.

    Walk: transitions are the CorpusGraph incoming-override pairs
    (target = earlier instrument, source = later amendment), grouped per
    pair. ``section_patch`` pairs diff patch-mapped replacements (plus
    suspension targets); ``doc_supersession``/``attachment_override``
    pairs whole-doc section walk; an amendment/supplement doc with no
    override edge (restated form -- CorpusGraph emits no edge for a plain
    "Amended and Restated" title) falls back to its immediate ordered
    predecessor, as does a section-sharing, content-matching, or temporary
    instrument. Fallback direction follows filed dates when both are known
    (CorpusGraph ordering is role-first and can sort a later amendment
    before an attachment-classified agreement). The
    input is expected to be a single chain (one base + its amendments);
    ``transitions[].sections_checked`` proves walk breadth vs edge count.

    Alignment is by content identity first (unique exact normalized text),
    then canon id, renumber map, unique title -- pure renumbering with
    identical normalized text is unchanged, never delete+add. A modified
    clause emits only when an operative category changed: ``numeric_cap``
    / ``ratio_threshold`` (aligned scale-folded bounds incl. spelled
    figures), ``basket_structure`` (operators, exclusion/enumerated-item
    counts, formulas, renumber-canonicalized cross-refs), ``temporal_window``
    (clause dates, ``valid_to``/``is_temp``), or ``polarity_flip``. Suppression
    is by operative-delta absence, never keywords: a cosmetic-looking edit
    coinciding with a numeric change emits. Truly added/deleted sections
    always emit (kind ``added``/``deleted``); categories may be empty for
    prose-only add/delete. Norm-different sections with no operative change
    are cosmetic-suppressed (counted, and in the unchanged partition --
    unchanged means verified-no-operative-change).

    Per-delta join keys: ``kind`` in {modified, added, deleted};
    ``old_section_id``/``new_section_id`` (None on the absent side);
    ``section_id`` = new side for modified/added, old side for deleted;
    ``doc_id`` = that same side's doc. ``partition_id`` is the lineage id
    (``"<birth_doc>#<birth_section>"``): unchanged/modified/deleted use the
    initial doc#section, added uses the birth doc#section. Top-level
    ``partition``/``deltas`` composition is cumulative lineage folding over
    hops: status precedence deleted > added(born) > modified > unchanged,
    modified-then-reverted stays modified (per-hop ``transitions`` are the
    audit log), added-then-deleted ends deleted. Accounting identity:
    ``checked_section_ids`` == disjoint union of ``partition`` lists and
    ``dropped_section_ids`` (sections whose present-side verbatim failed
    exact grounding; ``dropped_ungrounded`` counts those lineage ids,
    alias ``ungrounded_dropped`` is equal by construction).
    ``grounded`` is True iff every emitted delta verbatim located exactly
    on its doc(s); absent sides carry ``""`` verbatim / ``None`` page.
    ``cosmetic_suppressed`` sums per-hop cosmetic candidates.
    """
    seq_obj = sequence if sequence is not None else docs
    if seq_obj is not None and corpus is not None:
        raise ValueError("pass either corpus positional or docs=/sequence=, not both")
    if corpus is None:
        corpus = seq_obj
    if corpus is None:
        raise ValueError("locate_covenant_deltas requires a corpus")
    if isinstance(corpus, Document):
        corpus = {"document": corpus}
    cg = _coerce_corpus(corpus)

    sec_cache: dict[str, dict[str, Any]] = {}
    agg_cache: dict[str, set[str]] = {}

    def _sec(did: str) -> dict[str, dict[str, Any]]:
        if did not in sec_cache:
            if did not in cg.docs:
                sec_cache[did] = {}
                agg_cache[did] = set()
                return sec_cache[did]
            # Same pass as _section_map, plus pure-aggregate detection: a
            # parent node with children and no own body (e.g. "Article 7")
            # only re-states its descendants, so the whole-doc walk must not
            # emit it alongside them. Patch steps may still target it.
            doc = cg.docs[did].doc
            out: dict[str, dict[str, Any]] = {}
            agg: set[str] = set()
            try:
                root = build_tree(doc)
            except Exception:
                root = None
            if root is not None:
                _base_out: dict[str, dict[str, Any]] = {}
                _base_agg: set[str] = set()
                for node in iter_nodes(root):
                    if getattr(node, "level", 0) == 0:
                        continue
                    cn = _canon_nid(node.id or "")
                    if not cn or cn in _base_out:
                        continue
                    text0 = f"{node.title or ''}\n{node.full_body() or ''}".strip()
                    text0 = _dc_strip_struck(text0, doc)
                    if len(_norm_text(text0)) < 4:
                        continue
                    verb0, pno0 = _head_verbatim(doc, node)
                    _base_out[cn] = {
                        "section_id": node.id, "text": text0,
                        "norm": _norm_text(text0), "verbatim": verb0,
                        "page_number": pno0,
                    }
                    if getattr(node, "children", None) \
                            and not (node.body or "").strip():
                        _base_agg.add(cn)
                # Pass 2 -- sub-segment giant containers (>3000 chars):
                # preamble keeps parent id only when operative (amounts/
                # dates); sub-chunks already covered by their own tree
                # node in this doc are suppressed (amounts emitted once,
                # under their own section -- pkg03 h_5/Item 1.01 shape).
                _base_canons = set(_base_out)
                _base_labels = {
                    str(e.get("section_id") or "").strip().lower()
                    for e in _base_out.values()}
                for cn, entry in list(_base_out.items()):
                    _txt = entry["text"]
                    if len(_txt) <= 3000:
                        out[cn] = entry
                        if cn in _base_agg:
                            agg.add(cn)
                        continue
                    _parts = _cov_split_long_text(_txt)
                    if len(_parts) <= 1:
                        out[cn] = entry
                        if cn in _base_agg:
                            agg.add(cn)
                        continue
                    for _idx, (_sub_id, _sub_text) in enumerate(_parts):
                        if _idx == 0:
                            if not _extract_numerics(_sub_text) \
                                    and not _scan_dates(_sub_text):
                                continue
                            out[cn] = {
                                "section_id": entry["section_id"],
                                "text": _sub_text,
                                "norm": _norm_text(_sub_text),
                                "verbatim": entry["verbatim"],
                                "page_number": entry["page_number"],
                            }
                            if cn in _base_agg:
                                agg.add(cn)
                            continue
                        _sid = _sub_id or f"{entry['section_id']}#{_idx}"
                        _scn = _canon_nid(str(_sid))
                        if not _scn or _scn in out or _scn in _base_canons \
                                or str(_sid).strip().lower() in _base_labels:
                            continue
                        _verb, _pno = "", entry["page_number"]
                        for _sent in _sentences(_sub_text):
                            if len(_sent) < 8:
                                continue
                            _loc = grounding.locate(
                                _sent, doc.pages, exact=True)
                            if _loc:
                                _verb = _sent
                                _pno = int(_loc["page_number"])
                                break
                        if not _verb:
                            _verb = entry["verbatim"]
                        out[_scn] = {
                            "section_id": _sid, "text": _sub_text,
                            "norm": _norm_text(_sub_text), "verbatim": _verb,
                            "page_number": _pno,
                        }
            sec_cache[did] = out
            agg_cache[did] = agg
        return sec_cache[did]

    def _agg(did: str) -> set[str]:
        _sec(did)
        return agg_cache.get(did, set())

    def _fb(did: str) -> str | None:
        return cg.docs[did].date_iso if did in cg.docs else None

    # --- transition discovery -------------------------------------------
    edges_by_pair: dict[tuple[str, str], list[str]] = {}
    for e in cg.cross_doc_overrides:
        if e.target_doc_id in cg.docs and e.source_doc_id in cg.docs:
            edges_by_pair.setdefault((e.target_doc_id, e.source_doc_id), []).append(e.kind)
    specs: list[tuple[str, str, frozenset[str]]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pos, src in enumerate(cg.ordered_doc_ids):
        if pos == 0:
            continue
        src_pairs = [(t, ks) for (t, s), ks in edges_by_pair.items() if s == src]
        src_pairs.sort(key=lambda p: cg.docs[p[0]].order_index)
        if src_pairs:
            for tgt, kinds in src_pairs:
                if (tgt, src) not in seen_pairs:
                    seen_pairs.add((tgt, src))
                    specs.append((tgt, src, frozenset(kinds)))
            continue
        pred = cg.ordered_doc_ids[pos - 1]
        # CorpusGraph ordering is role-first and can sort a later amendment
        # before an attachment-classified agreement; filed dates, when both
        # are known, are the direction authority for fallback pairs.
        pair_old, pair_new = pred, src
        pred_date = cg.docs[pred].date_iso
        src_date = cg.docs[src].date_iso
        if pred_date and src_date and pred_date > src_date:
            pair_old, pair_new = pair_new, pair_old
        cdoc = cg.docs[pair_new]
        new_doc = cdoc.doc
        full = "\n".join(p.text or "" for p in new_doc.pages)
        shares = bool(set(_sec(pair_old)) & set(_sec(pair_new)))
        has_patches = bool(_extract_section_patches(full))
        is_temp = bool(extract_validity(
            new_doc, pair_new, filed_fallback=cdoc.date_iso,
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )["is_temp"])
        matched = 0
        if shares or has_patches or is_temp or cdoc.role in ("amendment", "supplement"):
            matched = 1
        else:
            matched_pairs, _rn = _cov_match_sections(
                _sec(pair_old), _sec(pair_new),
                cg.docs[pair_old].doc, new_doc,
            )
            matched = len(matched_pairs)
        if matched:
            if (pair_old, pair_new) not in seen_pairs:
                seen_pairs.add((pair_old, pair_new))
                specs.append((pair_old, pair_new, frozenset({"ordered_predecessor"})))

    # --- lineage bookkeeping --------------------------------------------
    lineages: dict[str, dict[str, Any]] = {}
    current_index: dict[str, str] = {}
    checked_ids: list[str] = []
    dropped_set: set[str] = set()

    def _lineage_old(key: str) -> str:
        lid = current_index.get(key)
        if lid is None:
            lid = key
            lineages[lid] = {"status": "unchanged", "born_added": False, "current_id": key}
            current_index[key] = lid
            checked_ids.append(lid)
        return lid

    def _lineage_added(key: str) -> str:
        lid = current_index.get(key)
        if lid is not None:
            return lid
        lid = key
        lineages[lid] = {"status": "added", "born_added": True, "current_id": key}
        current_index[key] = lid
        checked_ids.append(lid)
        return lid

    def _reindex(lid: str, new_key: str) -> None:
        cur = lineages[lid]["current_id"]
        if current_index.get(cur) == lid and new_key != cur:
            del current_index[cur]
        lineages[lid]["current_id"] = new_key
        current_index[new_key] = lid

    def _set_status(lid: str, status: str) -> None:
        cur = lineages[lid]["status"]
        if cur == "deleted":
            return
        if status == "deleted":
            lineages[lid]["status"] = "deleted"
        elif status == "modified" and cur != "added":
            lineages[lid]["status"] = "modified"

    deltas: list[dict[str, Any]] = []
    trans_summaries: list[dict[str, Any]] = []
    chain_docs: set[str] = set()
    # Operative text/doc/verbatim/page/label per lineage as of the last hop
    # that touched it. Patch hops compare against this current state, not
    # the base text, so a revert-to-base patch still emits in its hop.
    current_state: dict[str, tuple[str, str, str, Any, str]] = {}

    def _make_delta(
        kind: str, lid: str,
        old_id: str | None, new_id: str | None,
        old_label: str | None, new_label: str | None,
        old_verb: str, new_verb: str,
        old_page: int | None, new_page: int | None,
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        section_id = new_label if kind in ("modified", "added") else old_label
        doc_id = new_id if kind in ("modified", "added") else old_id
        nums = bundle["numeric_deltas"]
        for b in nums:
            b["doc_id"] = old_id or new_id
            b["section_id"] = old_label or new_label
        d: dict[str, Any] = {
            "kind": kind,
            "categories": list(bundle["categories"]),
            "doc_id": doc_id,
            "section_id": section_id,
            "old_section_id": old_label,
            "new_section_id": new_label,
            "old_doc_id": old_id,
            "new_doc_id": new_id,
            "via_doc_id": new_id,
            "partition_id": lid,
            "old_verbatim": old_verb if kind in ("modified", "deleted") else "",
            "new_verbatim": new_verb if kind in ("modified", "added") else "",
            "old_page_number": old_page if kind in ("modified", "deleted") else None,
            "new_page_number": new_page if kind in ("modified", "added") else None,
            "old_polarity": bundle["old_polarity"],
            "new_polarity": bundle["new_polarity"],
            "numeric_deltas": nums,
            "structure_changes": bundle["structure_changes"],
        }
        if bundle.get("temporal_window") is not None:
            d["temporal_window"] = bundle["temporal_window"]
        for _e in nums:
            if _e.get("provenance") == "redline":
                d["struck_old_verbatim"] = _e.get("struck_old_verbatim") or _e.get("old_verbatim") or ""
                d["inserted_new_verbatim"] = _e.get("inserted_new_verbatim") or _e.get("new_verbatim") or ""
                break
        return d

    # --- per-transition processing --------------------------------------
    for old_id, new_id, kinds in specs:
        chain_docs.add(old_id)
        chain_docs.add(new_id)
        old_doc = cg.docs[old_id].doc
        new_doc = cg.docs[new_id].doc
        sec_old, sec_new = _sec(old_id), _sec(new_id)
        patch_only = kinds == {"section_patch"}
        allow_empty = bool(kinds & {"doc_supersession", "attachment_override"})
        tally = {"deltas": 0, "unchanged": 0, "cosmetic_suppressed": 0,
                 "dropped_ungrounded": 0, "sections_checked": 0}
        bare_old = {_canon_bare(cn): cn for cn in sec_old}

        def _find_old(canon: str) -> str | None:
            if canon in sec_old:
                return canon
            cn = _canon_nid(canon or "")
            if cn in sec_old:
                return cn
            return bare_old.get(_canon_bare(canon or ""))

        whole_pairs: dict[str, str] = {}
        renumber: dict[str, str] = {}
        if not patch_only:
            whole_pairs, renumber = _cov_match_sections(sec_old, sec_new, old_doc, new_doc)

        patch_mod, patch_del = _patch_mapped_diffs(
            {old_id: old_doc}, {old_id: old_doc, new_id: new_doc}, {old_id: sec_old},
        )
        covered: set[str] = set()
        used_new: set[str] = set()

        def _pair_outcome(
            lid: str,
            old_text: str, new_text: str,
            old_verb: str, new_verb: str,
            old_page, new_page,
            old_label, new_label,
            *, patch_doc=None, identity_equal: bool = False,
        ) -> str:
            """Returns delta|unchanged|cosmetic|dropped; emits when operative."""
            st = current_state.get(lid)
            if st is not None:
                cmp_old_text, cmp_old_doc_id, cmp_old_verb, _cmp_page, cmp_old_label = st
                cmp_old_doc = cg.docs[cmp_old_doc_id].doc if cmp_old_doc_id in cg.docs else old_doc
                identity_equal = (
                    _cov_body_norm(cmp_old_text) == _cov_body_norm(new_text)
                )
            else:
                cmp_old_text, cmp_old_doc_id, cmp_old_verb = old_text, old_id, old_verb
                cmp_old_doc, cmp_old_label = old_doc, old_label
            old_ok = _cov_located(cmp_old_doc, cmp_old_verb)
            new_ok = _cov_located(patch_doc or new_doc, new_verb)
            tally["sections_checked"] += 1
            if not (old_ok and new_ok):
                tally["dropped_ungrounded"] += 1
                dropped_set.add(lid)
                return "dropped"
            if identity_equal or _norm_text(cmp_old_text) == _norm_text(new_text):
                tally["unchanged"] += 1
                current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
                return "unchanged"
            bundle = _cov_compare(
                cmp_old_text, new_text, cmp_old_doc, new_doc,
                old_id=cmp_old_doc_id, new_id=new_id, patch_doc=patch_doc,
                renumber=renumber,
                self_tokens=[t for t in (cmp_old_label, new_label) if t],
                old_fallback=_fb(cmp_old_doc_id), new_fallback=_fb(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            if not bundle["categories"]:
                tally["cosmetic_suppressed"] += 1
                tally["unchanged"] += 1
                current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
                return "cosmetic"
            deltas.append(_make_delta(
                "modified", lid, cmp_old_doc_id, new_id, cmp_old_label, new_label,
                cmp_old_verb, new_verb, old_page, new_page, bundle,
            ))
            tally["deltas"] += 1
            _set_status(lid, "modified")
            current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
            return "delta"

        def _whole_new_key(oc: str, fallback_key: str) -> str:
            nc = whole_pairs.get(oc)
            if nc is not None and nc in sec_new:
                used_new.add(nc)
                return f"{new_id}#{sec_new[nc]['section_id']}"
            return fallback_key

        # 1. Patch-mapped replacements.
        for e in patch_mod:
            oc = _find_old(e.get("section_id") or "")
            if oc is None or oc in covered:
                continue
            covered.add(oc)
            oentry = sec_old[oc]
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            new_key = old_key if patch_only else _whole_new_key(oc, old_key)
            outcome = _pair_outcome(
                lid, oentry["text"],
                _cov_strip_patch_preamble(e.get("new_text") or e.get("new_verbatim") or ""),
                e.get("old_verbatim") or "", e.get("new_verbatim") or "",
                e.get("old_page_number"), e.get("new_page_number"),
                oentry["section_id"],
                (sec_new[whole_pairs[oc]]["section_id"] if oc in whole_pairs else oentry["section_id"]),
                patch_doc=new_doc,
            )
            if outcome in ("delta", "unchanged", "cosmetic", "dropped"):
                _reindex(lid, new_key)

        # 2. Suspension targets (waiver windows without restated values).
        # Delete-patch targets belong to step 3 (kind=deleted), not here.
        _delete_canons = {
            p.get("canon_id") or ""
            for p in _extract_section_patches("\n".join(pg.text or "" for pg in new_doc.pages))
            if p.get("op") == "delete" and (p.get("canon_id") or "")
        }
        susp_hits = 0
        for tgt in _suspension_targets(new_doc):
            if (tgt.get("canon_id") or "") in _delete_canons:
                continue
            oc = _find_old(tgt.get("canon_id") or "")
            if oc is None or oc in covered:
                continue
            covered.add(oc)
            susp_hits += 1
            oentry = sec_old[oc]
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            verb = tgt.get("verbatim") or ""
            loc = grounding.locate(verb, new_doc.pages, exact=True) if verb else None
            new_label = sec_new[whole_pairs[oc]]["section_id"] if oc in whole_pairs else oentry["section_id"]
            new_key = old_key if patch_only else _whole_new_key(oc, old_key)
            _pair_outcome(
                lid, oentry["text"], verb, oentry["verbatim"], verb,
                oentry["page_number"], int(loc["page_number"]) if loc else 1,
                oentry["section_id"], new_label,
            )
            _reindex(lid, new_key)

        # 3. Patch deletions.
        for e in patch_del:
            oc = _find_old(e.get("section_id") or "")
            if oc is None or oc in covered:
                continue
            covered.add(oc)
            oentry = sec_old[oc]
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            tally["sections_checked"] += 1
            if not _cov_located(old_doc, e.get("verbatim") or oentry["verbatim"]):
                tally["dropped_ungrounded"] += 1
                dropped_set.add(lid)
                _reindex(lid, old_key)
                continue
            _set_status(lid, "deleted")
            cats = _cov_single_categories(
                oentry["text"], old_doc, old_id, _fb(old_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _touched, window = _cov_temporal(
                old_doc, old_id, oentry["text"], None, new_id, "",
                old_fallback=_fb(old_id), new_fallback=_fb(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _changed, structure = _cov_structure(oentry["text"], "", {})
            deltas.append(_make_delta(
                "deleted", lid, old_id, new_id, oentry["section_id"], None,
                e.get("verbatim") or oentry["verbatim"], "",
                e.get("page_number") or oentry["page_number"], None,
                {
                    "categories": cats,
                    "numeric_deltas": _cov_bound_deltas(oentry["text"], "", old_doc, None),
                    "structure_changes": structure,
                    "temporal_window": window if "temporal_window" in cats else None,
                    "old_polarity": polarity(oentry["text"]),
                    "new_polarity": None,
                },
            ))
            tally["deltas"] += 1
            current_state.pop(lid, None)
            current_index.pop(lineages[lid]["current_id"], None)

        # 4. Whole-doc walk / patch-only remainder.
        if patch_only:
            for oc, oentry in sec_old.items():
                if oc in covered or oc in _agg(old_id):
                    continue
                covered.add(oc)
                old_key = f"{old_id}#{oentry['section_id']}"
                lid = _lineage_old(old_key)
                tally["sections_checked"] += 1
                if _cov_located(old_doc, oentry["verbatim"]):
                    tally["unchanged"] += 1
                    if lid not in current_state:
                        current_state[lid] = (
                            oentry["text"], old_id, oentry["verbatim"],
                            oentry["page_number"], oentry["section_id"],
                        )
                else:
                    tally["dropped_ungrounded"] += 1
                    dropped_set.add(lid)
                _reindex(lid, old_key)
        elif sec_new or patch_mod or susp_hits or allow_empty:
            for oc, nc in whole_pairs.items():
                if oc in _agg(old_id) or nc in _agg(new_id):
                    continue
                used_new.add(nc)
                if oc in covered:
                    continue
                covered.add(oc)
                oentry, nentry = sec_old[oc], sec_new[nc]
                old_key = f"{old_id}#{oentry['section_id']}"
                lid = _lineage_old(old_key)
                _pair_outcome(
                    lid, oentry["text"], nentry["text"],
                    oentry["verbatim"], nentry["verbatim"],
                    oentry["page_number"], nentry["page_number"],
                    oentry["section_id"], nentry["section_id"],
                    identity_equal=(
                        _cov_body_norm(oentry["text"]) == _cov_body_norm(nentry["text"])
                    ),
                )
                _reindex(lid, f"{new_id}#{nentry['section_id']}")
            for oc, oentry in sec_old.items():
                if oc in covered or oc in _agg(old_id):
                    continue
                covered.add(oc)
                old_key = f"{old_id}#{oentry['section_id']}"
                lid = _lineage_old(old_key)
                tally["sections_checked"] += 1
                if not _cov_located(old_doc, oentry["verbatim"]):
                    tally["dropped_ungrounded"] += 1
                    dropped_set.add(lid)
                    _reindex(lid, old_key)
                    continue
                _set_status(lid, "deleted")
                cats = _cov_single_categories(
                    oentry["text"], old_doc, old_id, _fb(old_id),
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                _touched, window = _cov_temporal(
                    old_doc, old_id, oentry["text"], None, new_id, "",
                    old_fallback=_fb(old_id), new_fallback=_fb(new_id),
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                _changed, structure = _cov_structure(oentry["text"], "", {})
                deltas.append(_make_delta(
                    "deleted", lid, old_id, new_id, oentry["section_id"], None,
                    oentry["verbatim"], "", oentry["page_number"], None,
                    {
                        "categories": cats,
                        "numeric_deltas": _cov_bound_deltas(oentry["text"], "", old_doc, None),
                        "structure_changes": structure,
                        "temporal_window": window if "temporal_window" in cats else None,
                        "old_polarity": polarity(oentry["text"]),
                        "new_polarity": None,
                    },
                ))
                tally["deltas"] += 1
                current_state.pop(lid, None)
                current_index.pop(lineages[lid]["current_id"], None)
            for nc, nentry in sec_new.items():
                if nc in used_new or nc in _agg(new_id):
                    continue
                new_key = f"{new_id}#{nentry['section_id']}"
                lid = _lineage_added(new_key)
                tally["sections_checked"] += 1
                if not _cov_located(new_doc, nentry["verbatim"]):
                    tally["dropped_ungrounded"] += 1
                    dropped_set.add(lid)
                    continue
                cats = _cov_single_categories(
                    nentry["text"], new_doc, new_id, _fb(new_id),
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                _touched, window = _cov_temporal(
                    None, old_id, "", new_doc, new_id, nentry["text"],
                    old_fallback=_fb(old_id), new_fallback=_fb(new_id),
                    from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
                )
                _changed, structure = _cov_structure("", nentry["text"], {})
                deltas.append(_make_delta(
                    "added", lid, old_id, new_id, None, nentry["section_id"],
                    "", nentry["verbatim"], None, nentry["page_number"],
                    {
                        "categories": cats,
                        "numeric_deltas": _cov_bound_deltas("", nentry["text"], None, new_doc),
                        "structure_changes": structure,
                        "temporal_window": window if "temporal_window" in cats else None,
                        "old_polarity": None,
                        "new_polarity": polarity(nentry["text"]),
                    },
                ))
                tally["deltas"] += 1
                current_state[lid] = (
                    nentry["text"], new_id, nentry["verbatim"],
                    nentry["page_number"], nentry["section_id"],
                )

        trans_summaries.append({
            "old_doc_id": old_id,
            "new_doc_id": new_id,
            "target_doc_id": old_id,
            "source_doc_id": new_id,
            "kind": "+".join(sorted(kinds)),
            "deltas": tally["deltas"],
            "unchanged": tally["unchanged"],
            "cosmetic_suppressed": tally["cosmetic_suppressed"],
            "dropped_ungrounded": tally["dropped_ungrounded"],
            "sections_checked": tally["sections_checked"],
        })

    # --- composition + accounting ---------------------------------------
    partition: dict[str, list[str]] = {
        "modified": [], "added": [], "deleted": [], "unchanged": [],
    }
    dropped_ids: list[str] = []
    for lid in checked_ids:
        if lid in dropped_set:
            dropped_ids.append(lid)
        else:
            partition[lineages[lid]["status"]].append(lid)
    unchanged_sections = [
        {"doc_id": lid.rsplit("#", 1)[0], "section_id": lid.rsplit("#", 1)[1]}
        for lid in partition["unchanged"]
    ]
    inventory: list[dict[str, Any]] = []
    for did in cg.ordered_doc_ids:
        if did not in chain_docs:
            continue
        for cn, e in _sec(did).items():
            if cn in _agg(did):
                continue
            if _cov_located(cg.docs[did].doc, e["verbatim"]):
                inventory.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
    by_kind: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for d in deltas:
        by_kind[d["kind"]] = by_kind.get(d["kind"], 0) + 1
        for c in d["categories"]:
            by_cat[c] = by_cat.get(c, 0) + 1
    total_cosmetic = sum(t["cosmetic_suppressed"] for t in trans_summaries)
    return {
        "deltas": deltas,
        "unchanged_section_ids": list(partition["unchanged"]),
        "unchanged_sections": unchanged_sections,
        "partition": partition,
        "checked_section_ids": list(checked_ids),
        "dropped_section_ids": dropped_ids,
        "inventory": inventory,
        "chain": list(cg.ordered_doc_ids),
        "transitions": trans_summaries,
        "cosmetic_suppressed": total_cosmetic,
        "dropped_ungrounded": len(dropped_ids),
        "ungrounded_dropped": len(dropped_ids),
        "grounded": True,
        "false_grounds": 0,
        "cost_usd": 0.0,
        "llm_calls": 0,
        "counts": {
            "deltas": len(deltas),
            "by_kind": by_kind,
            "by_category": by_cat,
            "unchanged": len(partition["unchanged"]),
            "cosmetic_suppressed": total_cosmetic,
            "dropped_ungrounded": len(dropped_ids),
            "sections_checked": len(checked_ids),
            "transitions": len(trans_summaries),
        },
    }

# ---------------------------------------------------------------------------
# Leg 46.2: before/after compilation & solver economic diff.
#
# Shared-AST lock: the pre-amendment program is compiled ONCE. The post
# program is that same RuleProgram with only locator-flagged mutated
# components replaced (dataclasses.replace); unchanged BasketSpec /
# ExceptionSpec objects are shared by identity and are never
# re-proposed. Post-side compilation sees mutated clause texts only.
# Join route: per-clause compiles return partial programs; their
# component ids are registered in ``section_components`` keyed by
# locator section key ("doc#sec" and bare section id), which is how
# clause-level locator verdicts join to component-level programs.
# ---------------------------------------------------------------------------

DIFF_COVENANT_VERSION = "1.0"

__all__ += ["DIFF_COVENANT_VERSION", "diff_covenant_capacity"]

_DC_SIGN = "delta = after - before (post minus pre)"
_DC_DEFAULT_QUERY = ("Maximum permitted debt capacity under all baskets "
                     "and exceptions, and the metric level at which the "
                     "stricter basket is breached")


def _dc_fail(code: str, reasons: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False, "verified": False,
        "status": "UNRESOLVED_CLAUSE_DIFF", "decision": "NEEDS_REVIEW",
        "code": code, "reasons": reasons,
        "capacity_before": None, "capacity_after": None,
        "max_capacity_before": None, "max_capacity_after": None,
        "delta_usd": None, "delta_pct": None, "capacity_delta": None,
        "delta": None,
        "tipping_point_before": None, "tipping_point_after": None,
        "tipping_delta": None, "tipping_delta_pct": None,
        "direction": None,
        "new_unbounded_loopholes": [], "closed_unbounded_loopholes": [],
        "new_temporal_arbitrage": [], "closed_temporal_arbitrage": [],
        "per_basket": [], "basket_diffs": [],
        "mutated_clauses": 0, "mutated_clause_ids": [],
        "llm_calls": 0, "proposer_calls_before": 0, "proposer_calls_after": 0,
        "pre_compilations": 0, "post_compilations": 0,
        "sign_convention": _DC_SIGN, "cost_usd": 0.0,
        "diff_covenant_version": DIFF_COVENANT_VERSION,
    }
    out.update(extra)
    return out


def _dc_is_program_like(obj: Any) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "program") and hasattr(obj, "status"):
        return True
    if isinstance(obj, Mapping):
        return any(k in obj for k in ("program_id", "baskets", "exceptions",
                                      "predicate")) and "pages" not in obj
    return type(obj).__name__ == "RuleProgram"


def _dc_unwrap_program(obj: Any) -> tuple[Any, dict[str, Any]]:
    prog = getattr(obj, "program", None)
    if prog is not None and hasattr(obj, "status"):
        facts = getattr(obj, "facts", None) or {}
        return prog, dict(facts) if isinstance(facts, Mapping) else {}
    if isinstance(obj, Mapping) and "program" in obj and "program_id" not in obj:
        facts = obj.get("facts") or {}
        return obj.get("program"), dict(facts) if isinstance(facts, Mapping) else {}
    return obj, {}


def _dc_locator_records(locator_res: Any) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """(records, dropped_ungrounded, raw) from a locator-shaped value."""
    dropped = 0
    if isinstance(locator_res, Mapping):
        dropped = int(locator_res.get("dropped_ungrounded")
                      or locator_res.get("ungrounded_dropped") or 0)
        for key in ("deltas", "records", "mutations", "clauses"):
            vals = locator_res.get(key)
            if isinstance(vals, (list, tuple)):
                return [dict(r) if isinstance(r, Mapping) else {"raw": r}
                        for r in vals], dropped, dict(locator_res)
        part = locator_res.get("partition")
        if isinstance(part, Mapping):
            recs: list[dict[str, Any]] = []
            for key in ("modified", "added", "deleted"):
                for entry in part.get(key) or []:
                    if isinstance(entry, Mapping):
                        recs.append(dict(entry))
                    elif isinstance(entry, str):
                        doc, _, sec = entry.partition("#")
                        recs.append({"kind": key, "doc_id": doc or None,
                                     "section_id": sec or entry})
            return recs, dropped, dict(locator_res)
        return [], dropped, dict(locator_res)
    if isinstance(locator_res, (list, tuple)):
        return [dict(r) if isinstance(r, Mapping) else {"raw": r}
                for r in locator_res], 0, {}
    return [], 0, {}


def _dc_fallback_records(old_docs: Any, new_docs: Any) -> tuple[list[dict[str, Any]], int]:
    res = diff_corpus_versions(old_docs, new_docs)
    recs: list[dict[str, Any]] = []
    for entry in res.get("modified") or []:
        recs.append({"kind": "modified", "doc_id": entry.get("doc_id"),
                     "section_id": entry.get("section_id"),
                     "old_verbatim": entry.get("old_verbatim", ""),
                     "new_verbatim": entry.get("new_verbatim", ""),
                     "new_text": entry.get("new_text", "")})
    for entry in res.get("added") or []:
        recs.append({"kind": "added", "doc_id": entry.get("doc_id"),
                     "section_id": entry.get("section_id"),
                     "new_verbatim": entry.get("verbatim", "")})
    for entry in res.get("deleted") or []:
        recs.append({"kind": "deleted", "doc_id": entry.get("doc_id"),
                     "section_id": entry.get("section_id"),
                     "old_verbatim": entry.get("verbatim", "")})
    return recs, int(res.get("ungrounded_dropped") or 0)


def _dc_doc_map(side: Any, default_id: str) -> dict[str, Document]:
    return {did: doc for did, doc in _dt_coerce_side(side, default_id)}


def _dc_section_text(side_map: Mapping[str, Document], doc_id: Any,
                     section_id: Any) -> str | None:
    if not section_id:
        return None
    cn = _canon_nid(str(section_id))
    candidates: list[Document] = []
    if doc_id and str(doc_id) in side_map:
        candidates.append(side_map[str(doc_id)])
    for doc in side_map.values():
        if doc not in candidates:
            candidates.append(doc)
    cache: dict[int, dict[str, dict[str, Any]]] = {}
    for doc in candidates:
        sm = cache.setdefault(id(doc), _section_map(doc))
        entry = sm.get(cn)
        if entry:
            _txt = entry.get("text") or entry.get("verbatim") or ""
            if len(_txt) > 3000:
                _parts = _cov_split_long_text(_txt)
                if len(_parts) > 1:
                    return _parts[0][1]
            return _txt or None
    # Sub-segmented pseudo-sections (definition/item headings inside a
    # giant container node): scan split chunks of every section text.
    want = str(section_id).strip().lower()
    for doc in candidates:
        sm = cache.setdefault(id(doc), _section_map(doc))
        for entry in sm.values():
            for sub_id, sub_text in _cov_split_long_text(entry.get("text") or ""):
                if sub_id and (sub_id.strip().lower() == want
                               or _canon_nid(sub_id) == cn):
                    return sub_text
    return None


def _dc_resolve_text(rec: Mapping[str, Any], side_map: Mapping[str, Document],
                     *, new_side: bool) -> str | None:
    sec_text = _dc_section_text(
        side_map,
        rec.get("doc_id") or (rec.get("new_doc_id") if new_side
                              else rec.get("old_doc_id")),
        rec.get("section_id") or (rec.get("new_section_id") if new_side
                                  else rec.get("old_section_id")))
    if sec_text:
        return sec_text
    for key in (("new_text", "text_new", "new_verbatim", "verbatim_new")
                if new_side else
                ("old_text", "text_old", "old_verbatim", "verbatim_old")):
        v = rec.get(key)
        if isinstance(v, str) and v.strip():
            return v
    v = rec.get("text") or rec.get("verbatim")
    return v if isinstance(v, str) and v.strip() else None


def _dc_align_doc_ids(facts: Any, docs_arg: Any) -> dict[str, Any]:
    """Rewrite fact ``doc_id``s to the keys guard/solve will use for
    ``docs_arg``, by locating each verbatim (never inventing text)."""
    if not isinstance(facts, Mapping) or not facts:
        return dict(facts) if isinstance(facts, Mapping) else {}
    if isinstance(docs_arg, Mapping) and docs_arg:
        eff = dict(docs_arg)
    else:
        try:
            from .program import _doc_map as _prog_doc_map
            eff = _prog_doc_map(docs_arg) or {}
        except Exception:
            eff = {}
    if not eff:
        return dict(facts)
    out: dict[str, Any] = {}
    for fn, rec in facts.items():
        if isinstance(rec, Mapping) and isinstance(rec.get("verbatim"), str):
            rec = dict(rec)
            _hit_did = None
            for did, doc in eff.items():
                if grounding.locate(str(rec["verbatim"]), doc.pages, exact=True):
                    _hit_did = did
                    break
            if _hit_did is None:
                _relocated = _dc_relocate_verbatim(str(rec["verbatim"]), eff)
                if _relocated != rec["verbatim"]:
                    for did, doc in eff.items():
                        if grounding.locate(_relocated, doc.pages, exact=True):
                            rec["verbatim"] = _relocated
                            _hit_did = did
                            break
            if _hit_did is not None:
                rec["doc_id"] = _hit_did
        out[fn] = rec
    return out


def _dc_relocate_verbatim(verb: str, side_map: Mapping[str, Document]) -> str:
    """Exact page substring for a whitespace-normalized verbatim.

    Partial-compile facts cite section texts whose internal joins can
    differ from page text; relocate by word-sequence regex and return
    the exact page span so side-doc grounding locates it verbatim.
    """
    if not verb:
        return verb
    for doc in side_map.values():
        if grounding.locate(verb, doc.pages, exact=True) is not None:
            return verb
    words = [re.escape(w) for w in str(verb).split() if w]
    if words:
        pat = re.compile(r"\s+".join(words))
        for doc in side_map.values():
            full = "\n".join(p.text or "" for p in doc.pages)
            m = pat.search(full)
            if m:
                return m.group(0)
    # Struck-stripped verbatims (batch compile sees clean text) do not
    # word-match the original page sentence (struck run interspersed):
    # relocate by the sentence carrying the same amount digits. The
    # full sentence contains the struck span, so the guard's unstuck
    # check rejects it; return a window around the inserted amount
    # that excludes the struck amount (pkg02 "$ 175,000,000
    # 200,000,000" redlines ground only as unstruck windows).
    _amounts = _DC_DET_AMOUNT_RE.findall(str(verb))
    if _amounts:
        _last = _amounts[-1]
        _comma_digits = _last[1] if len(_last) > 1 else ""
        _digits = re.sub(r"[$\s,]", "", _comma_digits)
        if _digits:
            for doc in side_map.values():
                full = "\n".join(p.text or "" for p in doc.pages)
                for sent in _sentences(full):
                    if _digits not in re.sub(r"[$\s,]", "", sent) \
                            or not grounding.locate(sent, doc.pages, exact=True):
                        continue
                    _win = _dc_unstuck_window(sent, _comma_digits, _digits)
                    if _win and grounding.locate(_win, doc.pages, exact=True):
                        try:
                            from .struck import _span_is_struck
                            if _span_is_struck(doc, _win):
                                continue
                        except Exception:
                            pass
                        return _win
                    return sent
    return verb


def _dc_unstuck_window(sent: str, comma_digits: str, digits: str) -> str:
    """Window around the inserted amount in a redline sentence,
    excluding any struck amount digits before it."""
    pos = sent.find(comma_digits) if comma_digits else -1
    if pos < 0:
        pos = sent.find(digits)
    if pos < 0:
        return ""
    end = pos + (len(comma_digits) if comma_digits and sent.find(comma_digits) >= 0
                 else len(digits))
    start = max(0, pos - 60)
    # Exclude struck amounts: skip past any other comma-digit amount
    # before the inserted amount inside the window. (The amount regex
    # itself eats " 200" as a thousands group of the struck amount,
    # so match digit strings directly.)
    for _m in re.finditer(r"[\d][\d,]*(?:\.\d+)?", sent[:pos]):
        _md = re.sub(r"[$\s,]", "", _m.group(0))
        if _md and _md != digits and _m.end() > start:
            start = max(start, _m.end())
    while start < pos and not sent[start].isspace():
        start += 1
    while start < pos and sent[start].isspace():
        start += 1
    e = min(len(sent), end + 30)
    while e > end and not sent[e - 1].isspace():
        e -= 1
    out = sent[start:e].strip()
    return out if comma_digits in out or digits in out else ""


def _dc_verbatim_of(text: str, side_map: Mapping[str, Document]) -> str:
    """First $-bearing line of ``text`` that locates exactly, else first line."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    ordered = [ln for ln in lines if "$" in ln] + lines
    docs = list(side_map.values())
    for cand in ordered:
        if any(grounding.locate(cand, d.pages, exact=True) is not None for d in docs):
            return cand
    return ordered[0] if ordered else ""


_DC_DET_CUES = ("borrowing base", "total commitment", "revolving credit",
                "aggregate principal", "not to exceed", "commitment",
                "aggregate amount", "aggregate", "exceeding", "exceed",
                "amount equal", "principal amount", "tranche")
_DC_DET_AMOUNT_RE = re.compile(
    r"([$€])\s*([\d][\d,]*(?:[ ]\d{3})*(?:\.\d+)?)\s*(billion|million|thousand)?", re.I)
_DC_DET_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3}
# "from $A ... to $B" restatement: B is the operative endpoint, A the
# predecessor. Non-greedy bridge allows intervening words only.
_DC_DET_FROMTO_RE = re.compile(
    r"(?i)\bfrom\s+([$€][\d][\d,]*(?:\.\d+)?"
    r"(?:\s*(?:billion|million|thousand))?)\b[\s\S]{0,120}?"
    r"\bto\s+([$€][\d][\d,]*(?:\.\d+)?"
    r"(?:\s*(?:billion|million|thousand))?)\b")
# Enumeration boundaries inside giant sentences: ", (ii) ..." or
# " and (ii) ..." etc. (preamble sentences merge on the marker).
_DC_DET_ENUM_SPLIT_RE = re.compile(
    r"(?:\s*,\s*|\s+)\((?:[ivx]{1,4}|[a-z]{1,3}|\d{1,2})\)\s+")


def _dc_slugify(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")
    return slug[:64].strip("-") or ""


def _dc_label_slug(sent: str, pos: int | None = None) -> str | None:
    """Facility/defined-term label slug near an amount in ``sent``.

    With ``pos`` (amount offset), only text before the amount is
    considered and the LAST tranche/term mention before it wins (the
    label for that amount). Quoted defined term first, then
    tranche/base/commitment patterns, then the facility phrase ending
    at the amount cue. Returns None when unlabeled (never inherits a
    pre id by position/amount proximity alone).
    """
    # Eligible ONLY from a quoted defined-term heading pattern
    # ("X" means ...): sentence-fragment slugs are ineligible signals.
    body = (sent or "")[:pos] if pos is not None else (sent or "")
    qms = list(re.finditer(
        r"[“\"']([A-Z][A-Za-z0-9 /&\-]{2,60}?)[”\"']\s+"
        r"(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to)\b", body))
    if qms:
        slug = _dc_slugify(qms[-1].group(1))
        if slug:
            return slug
    return None


def _dc_det_proposer(docs_arg: Any = None, *, presence_exceptions: bool = False) -> Any:
    """Stateful deterministic proposer over captured document texts.

    Extraction runs on the full texts of ``docs_arg`` (not the ranked
    dossier excerpt, which can bury operative sentences on large
    packages); bindings cite per-doc ids. Repair rounds re-emit the
    same candidate (the synth loop aborts on fingerprint repeat rather
    than fabricating a variation).
    """
    cache: dict[str, Any] = {}

    def _candidate() -> dict[str, Any]:
        if "cand" in cache:
            return _copy.deepcopy(cache["cand"])
        texts: dict[str, str] = {}
        struck_by_doc: dict[str, list[tuple[int, int]]] = {}
        if docs_arg is not None:
            try:
                for did, doc in _dc_doc_map(docs_arg, "doc_0").items():
                    # Join wrapped lines 1:1 (offsets preserved for
                    # struck ranges): extraction sentences must not
                    # split at arbitrary line wraps, or a "from $A to"
                    # fragment severs from its "$B" endpoint on the
                    # next line (pkg01 Total Commitment $965M/$925M).
                    _full = "\n".join(
                        p.text or "" for p in (getattr(doc, "pages", None) or [])
                        ).replace("\n", " ")
                    texts[str(did)] = _full
                    _ranges = _dc_struck_ranges(_full, _dc_struck_texts(doc))
                    if _ranges:
                        struck_by_doc[str(did)] = _ranges
            except Exception:
                texts = {}
                struck_by_doc = {}
        baskets: list[dict[str, Any]] = []
        bindings: dict[str, Any] = {}
        exceptions: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        seen: set[tuple[str, float, str]] = set()
        presence: list[str] = []
        n = 0
        for doc_id, text in texts.items():
            _parts: list[tuple[int, int]] = []
            _start = 0
            for _sm in re.finditer(r"(?<=[.!?])\s+|\n+", text):
                _parts.append((_start, _sm.start()))
                _start = _sm.end()
            _parts.append((_start, len(text)))
            sent_items: list[tuple[int, str, str]] = []
            for _s0, _e0 in _parts:
                _raw = text[_s0:_e0]
                _sent = _raw.strip()
                if not _sent:
                    continue
                _off = _s0 + (len(_raw) - len(_raw.lstrip()))
                if len(_sent) > 600:
                    # Split giant sentences on ";" and on enumeration
                    # boundaries (", (ii) ..."): a 600+ char summary
                    # sentence otherwise hides every amount after the
                    # first clause (pkg03 Item 1.01 Euro tranche).
                    _subs: list[str] = []
                    for _piece in (_sent.split(";") if ";" in _sent
                                   else [_sent]):
                        _piece = _piece.strip()
                        if not _piece:
                            continue
                        if len(_piece) > 600:
                            _subs.extend(
                                s.strip() for s in
                                _DC_DET_ENUM_SPLIT_RE.split(_piece)
                                if s.strip())
                        else:
                            _subs.append(_piece)
                    _pos = 0
                    for _sub in _subs:
                        _idx = _sent.find(_sub, _pos)
                        sent_items.append(
                            (_off + (_idx if _idx >= 0 else 0), _sub, _sent))
                        if _idx >= 0:
                            _pos = _idx + len(_sub)
                else:
                    sent_items.append((_off, _sent, _sent))
            sentences = [s for _o, _x, s in sent_items]
            for sent in sentences:
                low0 = sent.lower()
                if len(sent) >= 40 and len(presence) < 6 and any(
                        c in low0 for c in ("supersedes", "set forth on schedule",
                                            "amended and restated", "hereby amended",
                                            "amended by amending", "shall apply",
                                            "notwithstanding")):
                    if sent not in presence:
                        presence.append(sent)
            for sent_off, sent, _full_sent in sent_items:
                if len(sent) > 600 or sent.count("|") >= 2 or "latest_value=" in sent:
                    continue
                low = sent.lower()
                cue = next((c for c in _DC_DET_CUES if c in low), None)
                if cue is None:
                    continue
                amounts = list(_DC_DET_AMOUNT_RE.finditer(sent))
                _ranges = struck_by_doc.get(doc_id) or []
                if _ranges:
                    amounts = [am for am in amounts
                               if not any(sent_off + am.start() < re_
                                          and rs < sent_off + am.end()
                                          for rs, re_ in _ranges)]
                if not amounts:
                    continue
                _parsed: list[tuple[Any, str, float]] = []
                for m in amounts:
                    _rawv = float(m.group(2).replace(",", "").replace(" ", ""))
                    _scale = _DC_DET_SCALE.get((m.group(3) or "").lower(), 1.0)
                    _parsed.append((m, m.group(1), _rawv * _scale))
                _ft = list(_DC_DET_FROMTO_RE.finditer(sent))
                if _ft:
                    # Endpoint-only: keep each "to" amount, drop the
                    # "from" predecessor and any other amount in the
                    # sub-clause (e.g. a concurrent prepayment leg in
                    # the same sentence is not a facility cap).
                    _to_starts = {mm.start(2) for mm in _ft}
                    _filtered = [p for p in _parsed
                                 if p[0].start() in _to_starts]
                    if _filtered:
                        _parsed = _filtered
                elif any(v == 0.0 for _m, _s, v in _parsed):
                    # "$0" trigger mechanics ("exceeds $0, ... shall not
                    # exceed $50M"): the sub-clause states a deduction
                    # condition, not a facility cap.
                    continue
                _seen_mv: set[tuple[str, float]] = set()
                for m, sym, value in _parsed:
                    _slug = _dc_label_slug(sent, m.start()) \
                        or _dc_label_slug(sent)
                    _mk = (_slug or "", sym, round(value, 6))
                    if _mk in _seen_mv:
                        continue
                    _seen_mv.add(_mk)
                    # Dedup by (label slug, value, currency): labeled
                    # facilities stay distinct even at equal amounts
                    # (pkg02 three $200M defined-term thresholds);
                    # unlabeled restatements of one facility merge
                    # (pkg01 $925M x3 under different cue words,
                    # pkg03 $2.65B x2). Cue keys let duplicates
                    # through whenever the restating sentence used
                    # different cue words.
                    key = (_slug or "", value, sym)
                    if key in seen or n >= 12:
                        continue
                    seen.add(key)
                    n += 1
                    # Sequential identity (pre-slug baseline): slug is a
                    # pairing signal only, never the basket id -- cached
                    # amendment-side sentences often carry no label near
                    # amounts, and slug identity destroyed det pairing.
                    bid = f"B{n}"
                    fname = f"cap{n}"
                    # Raw amount substring as the binding value: the guard
                    # requires the value to appear verbatim in its sentence
                    # ("$750 million" grounds; "$750,000,000" does not).
                    # Binding verbatim is the extraction sub-clause: a split
                    # sub-clause substring-locates exact and stays clean of
                    # struck sibling runs elsewhere in the full sentence
                    # (guard unstuck check); unsplit sentences are whole.
                    bindings[fname] = {
                        "value": m.group(0).strip(),
                        "verbatim": sent, "doc_id": doc_id}
                    # Basket label = binding sentence: pairing/attribution
                    # evidence must tie the basket to its facility sentence,
                    # not an index-assigned presence sentence.
                    _bentry = {"basket_id": bid, "cycle_mode": "pre_cap",
                               "aggregate_cap": {"field": fname},
                               "label": sent[:200]}
                    baskets.append(_bentry)
                    # label = binding verbatim: presence evidence tying the
                    # exception to its source clause for the synth verifier
                    exceptions.append({"exception_id": f"E{n}", "effect": "ALLOW",
                                       "conditions": ["C1"], "basket_id": bid,
                                       "label": sent[:200]})
                    items.append({"item_id": f"i{n}",
                                  "amount": f"{sym}1", "basket_id": bid})
        # Presence sentences beyond basket count ride as extra ALLOW
        # exceptions on the first basket -- PRE compile only: the post
        # program inherits them by splice carry-over, so they never
        # appear as mutations in the component partition.
        if presence_exceptions:
            for j, psent in enumerate(presence):
                if j < len(baskets):
                    continue
                exceptions.append({"exception_id": f"E{90 + j}", "effect": "ALLOW",
                                   "conditions": ["C1"],
                                   "basket_id": baskets[0]["basket_id"] if baskets else None,
                                   "label": psent[:200]})
        prog = {
            "program_id": "det1",
            "predicate": {"predicate_id": "det1",
                          "statement": "Maximum permitted debt capacity under extracted baskets"},
            "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": baskets,
            "exceptions": exceptions,
        }
        cache["cand"] = {"rule_program": prog, "bindings": bindings,
                         "items": items}
        return _copy.deepcopy(cache["cand"])

    def _propose(*args: Any, **kw: Any) -> dict[str, Any]:
        return _candidate()

    return _propose


def _dc_mini_doc(text: str) -> Document:
    from .ingest.types import Page
    return Document(format="text", pages=[Page(number=1, text=text)])


def _dc_component_ids(prog: Any) -> dict[str, list[str]]:
    def _ids(specs: Any, attr: str) -> list[str]:
        return sorted(str(getattr(s, attr)) for s in specs or ()
                      if getattr(s, attr, None) is not None)

    exc_ids: list[str] = []

    def _walk_exc(specs: Any) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                exc_ids.append(str(e.exception_id))
            _walk_exc(getattr(e, "exceptions", ()) or ())

    _walk_exc(getattr(prog, "exceptions", ()) or ())
    return {
        "baskets": _ids(getattr(prog, "baskets", ()), "basket_id"),
        "exceptions": sorted(exc_ids),
        "conditions": _ids(getattr(prog, "conditions", ()), "condition_id"),
        "windows": _ids(getattr(prog, "temporal_windows", ()), "window_id"),
    }


def _dc_fact_num(rec: Any) -> float | None:
    v = rec.get("value") if isinstance(rec, Mapping) else rec
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = _DC_DET_AMOUNT_RE.search(v)
        if m:
            raw = float(m.group(2).replace(",", "").replace(" ", ""))
            return raw * _DC_DET_SCALE.get((m.group(3) or "").lower(), 1.0)
        try:
            return float(v.replace(",", "").replace("$", "").replace("€", ""))
        except ValueError:
            return None
    return None


def _dc_changed_ids(partial: Any, pre: Any,
                    partial_facts: Any = None, pre_facts: Any = None) -> list[str]:
    """Component ids the partial adds or changes vs the pre program.

    Identical components are excluded: the guard partition must only
    claim genuinely added/mutated components for a locator section.
    """
    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    groups = []
    for attr, idattr in (("baskets", "basket_id"), ("conditions", "condition_id"),
                         ("temporal_windows", "window_id")):
        groups.append((_by_id(getattr(partial, attr, ()), idattr),
                       _by_id(getattr(pre, attr, ()), idattr)))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    groups.append((p_exc, b_exc))
    changed: list[str] = []
    for p_map, b_map in groups:
        for cid, spec in p_map.items():
            prev = b_map.get(cid)
            if prev is None:
                changed.append(cid)
            else:
                try:
                    same = spec.to_dict() == prev.to_dict()
                except Exception:
                    same = spec is prev
                if not same:
                    changed.append(cid)
    # Binding-driven baskets: spec identical ({"field": name}) but the
    # bound cap value moved -- still a mutated component.
    if isinstance(partial_facts, Mapping) and isinstance(pre_facts, Mapping):
        for b in getattr(partial, "baskets", ()) or ():
            bid = str(getattr(b, "basket_id", "") or "")
            if not bid or bid in changed:
                continue
            for expr in (getattr(b, "aggregate_cap", None),
                         getattr(b, "per_item_cap", None)):
                if isinstance(expr, Mapping) and isinstance(expr.get("field"), str):
                    fname = expr["field"]
                    pv = _dc_fact_num(partial_facts.get(fname))
                    bv = _dc_fact_num(pre_facts.get(fname))
                    if pv is not None and bv is not None and pv != bv:
                        changed.append(bid)
                        break
    return sorted(set(changed))


def _dc_spec_equal(a: Any, b: Any) -> bool:
    try:
        return a.to_dict() == b.to_dict()
    except Exception:
        return a is b


def _dc_substantive_span(span: str) -> bool:
    """True when a struck span carries operative substance.

    Punctuation-only or very short spans (pkg02 meta carries "," and
    "or" fragments) must never be global-subbed: they would strip every
    comma / "or" substring in the document ("Borrower" -> "B rower").
    Substantive = digit-bearing or at least 4 alphanumeric chars.
    """
    s = span or ""
    return any(ch.isdigit() for ch in s) or sum(ch.isalnum() for ch in s) >= 4


def _dc_struck_texts(doc: Any) -> list[str]:
    """Substantive struck span texts on ``doc.meta['struck_spans']``.

    Non-substantive fragments (","/"or") are filtered at the source:
    every consumer (strip/ranges/redline pairing and the mini-doc meta
    copy feeding ``compile_from_docs``) must never see them, since a
    bbox=None copy poisons downstream struck-verbatim checks.
    """
    meta = getattr(doc, "meta", None) or {}
    spans = meta.get("struck_spans") if isinstance(meta, Mapping) else None
    out: list[str] = []
    for s in spans or ():
        if isinstance(s, Mapping) and isinstance(s.get("text"), str) and s["text"].strip():
            if _dc_substantive_span(s["text"]):
                out.append(s["text"])
        elif isinstance(s, str) and s.strip():
            if _dc_substantive_span(s):
                out.append(s)
    return out


def _dc_struck_pattern(span: str) -> str:
    return r"(?<!\w)" + r"\s+".join(re.escape(t) for t in span.split()) + r"(?!\w)"


def _dc_struck_ranges(text: str, spans: Sequence[str]) -> list[tuple[int, int]]:
    """Char ranges of substantive struck spans (whitespace-tolerant,
    word-boundary matched)."""
    ranges: list[tuple[int, int]] = []
    body = text or ""
    for span in spans or ():
        if not _dc_substantive_span(span):
            continue
        pat = _dc_struck_pattern(span)
        if pat:
            ranges.extend(m.span() for m in re.finditer(pat, body))
    return ranges


def _dc_strip_struck(text: str, doc: Any) -> str:
    """``text`` minus substantive struck spans (operative-text view)."""
    out = text or ""
    for span in _dc_struck_texts(doc):
        if not _dc_substantive_span(span):
            continue
        pat = _dc_struck_pattern(span)
        if pat:
            out = re.sub(pat, " ", out)
    return re.sub(r"\s+", " ", out).strip() if out != (text or "") else out


def _dc_field_refs(node: Any) -> set[str]:
    """Fact field names referenced anywhere in a spec/expr mapping."""
    out: set[str] = set()
    if isinstance(node, Mapping):
        for k, v in node.items():
            if k == "field" and isinstance(v, str):
                out.add(v)
            else:
                out |= _dc_field_refs(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            out |= _dc_field_refs(v)
    return out


def _dc_fact_currency(rec: Any) -> str:
    v = rec.get("value") if isinstance(rec, Mapping) else rec
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("€"):
            return "EUR"
        if s.startswith("$"):
            return "USD"
    return ""


def _dc_basket_amount(spec: Any, facts: Mapping[str, Any]) -> tuple[float | None, str]:
    """Cap amount evidence for a basket spec: (value, currency)."""
    for expr in (getattr(spec, "aggregate_cap", None),
                 getattr(spec, "per_item_cap", None)):
        if expr is None:
            continue
        if isinstance(expr, (int, float)):
            return float(expr), ""
        refs = _dc_field_refs(expr)
        for fname in sorted(refs):
            rec = facts.get(fname) if isinstance(facts, Mapping) else None
            val = _dc_fact_num(rec)
            if val is not None:
                return val, _dc_fact_currency(rec)
        val = _dc_fact_num(expr.get("const")) if isinstance(expr, Mapping) else None
        if val is not None:
            return val, ""
    return None, ""


def _dc_component_evidence(
    kind: str, spec: Any, facts: Mapping[str, Any],
    basket_evidence: Mapping[str, list[str]] | None = None,
) -> list[str]:
    """Verbatim/label texts tying a component to its source clause."""
    texts: list[str] = []
    label = str(getattr(spec, "label", "") or "")
    if label:
        texts.append(label)
    refs: set[str] = set()
    if kind == "basket":
        for expr in (getattr(spec, "aggregate_cap", None),
                     getattr(spec, "per_item_cap", None)):
            refs |= _dc_field_refs(expr)
    elif kind == "condition":
        refs |= _dc_field_refs(getattr(spec, "expr", None))
    elif kind == "window":
        for attr in ("valid_from", "valid_to", "as_of", "filed_as_of"):
            v = getattr(spec, attr, None)
            if v:
                texts.append(str(v))
    for fname in sorted(refs):
        rec = facts.get(fname) if isinstance(facts, Mapping) else None
        if isinstance(rec, Mapping) and isinstance(rec.get("verbatim"), str):
            texts.append(rec["verbatim"])
    if kind == "exception" and basket_evidence:
        texts.extend(basket_evidence.get(str(getattr(spec, "basket_id", "") or ""), []))
    return texts


def _dc_rename_ids(prog: Any, renames: Mapping[str, str]) -> Any:
    """Copy of ``prog`` with component ids (and every reference) renamed."""
    if not renames:
        return prog
    import copy as _cp2

    raw = _cp2.deepcopy(prog.to_dict())

    def _ren_id(v: Any) -> Any:
        return renames.get(str(v), v) if isinstance(v, str) else v

    for b in raw.get("baskets") or []:
        b["basket_id"] = _ren_id(b.get("basket_id"))
        if b.get("sublimit_of"):
            b["sublimit_of"] = _ren_id(b["sublimit_of"])
        if b.get("temporal_window_id"):
            b["temporal_window_id"] = _ren_id(b["temporal_window_id"])
        if isinstance(b.get("conditions"), list):
            b["conditions"] = [_ren_id(c) for c in b["conditions"]]
    for c in raw.get("conditions") or []:
        c["condition_id"] = _ren_id(c.get("condition_id"))
        if c.get("temporal_window_id"):
            c["temporal_window_id"] = _ren_id(c["temporal_window_id"])
    for w in raw.get("temporal_windows") or []:
        w["window_id"] = _ren_id(w.get("window_id"))

    def _ren_exc(excs: Any) -> None:
        for e in excs or ():
            e["exception_id"] = _ren_id(e.get("exception_id"))
            if e.get("basket_id"):
                e["basket_id"] = _ren_id(e["basket_id"])
            if e.get("temporal_window_id"):
                e["temporal_window_id"] = _ren_id(e["temporal_window_id"])
            if isinstance(e.get("conditions"), list):
                e["conditions"] = [_ren_id(c) for c in e["conditions"]]
            _ren_exc(e.get("exceptions"))

    _ren_exc(raw.get("exceptions"))
    from .program import compile_rule_program
    return compile_rule_program(raw)


def _dc_rename_fields(prog: Any, renames: Mapping[str, str]) -> Any:
    """Copy of ``prog`` with fact field references renamed everywhere.

    Added-renamed baskets keep their partial cap field name (``cap4``),
    which collides with the reused pre basket's field of the same name:
    ``facts_after`` is keyed by field name, so the partial value would
    silently overwrite the pre basket's cap (pkg01 B4 925M -> $0).
    Renaming the added component's fields keeps both values resolvable.
    """
    if not renames:
        return prog
    import copy as _cp4

    raw = _cp4.deepcopy(prog.to_dict())

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            v = node.get("field")
            if isinstance(v, str) and v in renames:
                node["field"] = renames[v]
            for c in node.values():
                _walk(c)
        elif isinstance(node, (list, tuple)):
            for c in node:
                _walk(c)

    _walk(raw)
    from .program import compile_rule_program
    return compile_rule_program(raw)


def _dc_has_table_cap(prog: Any) -> bool:
    """True when any basket cap is a table-reconciliation reference.

    Table caps evaluate NEEDS_REVIEW without a reconciliation payload,
    which fails the guard solve witness; the deterministic field-cap
    proposer is the $0 fallback for such programs.
    """
    if prog is None:
        return False

    def _walk(node: Any) -> bool:
        if isinstance(node, dict):
            if "table" in node:
                return True
            return any(_walk(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(_walk(v) for v in node)
        return False

    try:
        raw = prog.to_dict()
    except Exception:
        return False
    for b in raw.get("baskets") or []:
        for k in ("aggregate_cap", "per_item_cap"):
            if _walk(b.get(k)):
                return True
    return False


def _dc_program_amounts(prog: Any, facts: Any) -> set[tuple[float, str]]:
    out: set[tuple[float, str]] = set()
    _f = facts if isinstance(facts, Mapping) else {}
    for b in getattr(prog, "baskets", ()) or ():
        v, c = _dc_basket_amount(b, _f)
        if v is not None:
            out.add((round(float(v), 6), c or ""))
    return out


def _dc_scaffold_program() -> Any:
    """Empty pre program used when doc-A compilation fails outright.

    Delta-first augmentation may still synthesize the before-state
    baskets from locator deltas (old amounts that live only in the
    new side's redline/from-to text); with none synthesized the
    caller fails COMPILE_NOT_CLEAN exactly as before.
    """
    from .program import compile_rule_program
    return compile_rule_program({
        "program_id": "det1",
        "predicate": {"predicate_id": "det1",
                      "statement": "Maximum permitted debt capacity under extracted baskets"},
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [], "exceptions": []})


def _dc_delta_sentences(records: Any, clause_ids: Any,
                        old_map: Mapping[str, Any],
                        new_map: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Money deltas whose old amount is absent from the before docs.

    The operative before-value lives only in the new side's text:
    redline struck amounts (pkg02 $175M thresholds: doc A is itself
    Amendment #N with no such definitions) or from/to predecessors
    restated in doc B. Returns one entry per distinct new-side
    sentence carrying both old and new digit strings.
    """
    def _num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) else None

    def _digits(v: float) -> str:
        return f"{v:,.0f}"

    old_texts = [" ".join(p.text or "" for p in (getattr(d, "pages", None) or [])
                          ).replace("\xa0", " ")
                 for d in old_map.values()]

    def _in_old(v: float) -> bool:
        return any(_digits(v) in t or f"{v:.0f}" in t for t in old_texts)

    cands: list[tuple[float, float, str, str]] = []
    for rec, cid in zip(records or (), clause_ids or ()):
        if not isinstance(rec, Mapping):
            continue
        if str(rec.get("kind") or "").lower() != "modified":
            continue
        for nd in rec.get("numeric_deltas") or ():
            if not isinstance(nd, Mapping) or nd.get("unit") != "money":
                continue
            ov, nv = _num(nd.get("old_value")), _num(nd.get("new_value"))
            if ov is None or nv is None or _in_old(ov):
                continue
            cands.append((ov, nv,
                          str(nd.get("currency") or "USD").upper(),
                          str(cid)))
    if not cands:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc_id, doc in new_map.items():
        full = "\n".join(p.text or "" for p in (getattr(doc, "pages", None) or []))
        for sent in _sentences(full):
            if not sent.strip():
                continue
            ns = _norm_text(sent)
            if ns in seen:
                continue
            for ov, nv, cur, cid in cands:
                if _digits(ov) in sent and _digits(nv) in sent:
                    seen.add(ns)
                    out.append({"old": ov, "new": nv, "currency": cur,
                                "sentence": sent.strip(),
                                "doc_id": str(doc_id), "clause_id": cid})
                    break
    return out


def _dc_pair_baskets(
    partial: Any, pre: Any,
    partial_facts: Mapping[str, Any] | None = None,
    pre_facts: Mapping[str, Any] | None = None,
    only_ids: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Content pairing of partial baskets to pre baskets (F3).

    Score: exact cap amount + currency match primary (2.0), else
    binding-verbatim token Jaccard (accept >= 0.45). Greedy unique
    assignment; the partial is renamed to pre ids where paired so the
    splice merges by facility, never by positional B1..Bn order.
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    bf = pre_facts if isinstance(pre_facts, Mapping) else {}

    def _evidence(specs: Any, facts: Mapping[str, Any]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for s in specs or ():
            toks: set[str] = set()
            for t in _dc_component_evidence("basket", s, facts):
                toks |= _tok_set(t)
            out[str(getattr(s, "basket_id", "") or "")] = toks
        return out

    part_ev = _evidence(getattr(partial, "baskets", ()), pf)
    pre_ev = _evidence(getattr(pre, "baskets", ()), bf)

    def _slug_of(spec: Any, facts: Mapping[str, Any]) -> str | None:
        for _t in _dc_component_evidence("basket", spec, facts):
            _s = _dc_label_slug(_t)
            if _s:
                return _s
        return None

    cand: list[tuple[float, str, str]] = []
    _only = {str(x) for x in only_ids} if only_ids is not None else None
    for pb in getattr(partial, "baskets", ()) or ():
        pid = str(getattr(pb, "basket_id", "") or "")
        if _only is not None and pid not in _only:
            continue
        pa, pc = _dc_basket_amount(pb, pf)
        _pslug = _slug_of(pb, pf)
        for bb in getattr(pre, "baskets", ()) or ():
            bid = str(getattr(bb, "basket_id", "") or "")
            ba, bc = _dc_basket_amount(bb, bf)
            if pc and bc and pc != bc:
                continue
            ptoks, btoks = part_ev.get(pid, set()), pre_ev.get(bid, set())
            _bslug = _slug_of(bb, bf)
            # Slug is a tie-breaker ONLY: sequential amount/Jaccard
            # pairing stays primary; slug equality adds a small bonus
            # and, for partials with no base candidate, a low-score
            # slug-only candidate (restated-amount joins).
            _slug_bonus = 0.5 if (_pslug is not None and _pslug == _bslug) else 0.0
            if pa is not None and ba is not None \
                    and abs(pa - ba) <= 1e-9 * max(1.0, abs(pa), abs(ba)):
                _generic = {"aggregate", "principal", "amount", "total",
                            "not", "exceed", "exceeding", "shall", "may",
                            "incur", "indebtedness", "borrower", "company"}
                if ptoks and btoks and not ((ptoks & btoks) - _generic):
                    continue
                cand.append((2.0 + _slug_bonus, pid, bid))
                continue
            if ptoks and btoks:
                jac = _jaccard(ptoks, btoks)
                if jac >= 0.45:
                    cand.append((jac + _slug_bonus, pid, bid))
                    continue
                # Proximity pairing: same currency, amounts within 10%,
                # at least one non-generic shared token (restated
                # facility totals in summary sentences, pkg03 shape).
                _generic2 = {"aggregate", "principal", "amount", "total",
                             "not", "exceed", "exceeding", "shall", "may",
                             "incur", "indebtedness", "borrower", "company",
                             "commitments", "commitment", "facility"}
                if pa is not None and ba is not None and pa and ba \
                        and abs(pa - ba) <= 0.10 * max(abs(pa), abs(ba)) \
                        and ((ptoks & btoks) - _generic2):
                    cand.append((1.5 + _slug_bonus, pid, bid))
                    continue
                # Nearest same-currency facility: restated tranche
                # totals can move far beyond the 10% proximity band
                # (EUR 800M -> 596M) with only facility tokens in
                # common. Ratio guard keeps tiny legs ($50M deduction
                # sublimit vs $800M facility) from pairing.
                if pc and bc and pc == bc and pa is not None \
                        and ba is not None and pa > 0 and ba > 0 \
                        and min(pa, ba) / max(pa, ba) >= 0.5 \
                        and ((ptoks & btoks) - _generic2):
                    cand.append((0.35 + 0.1 * _jaccard(ptoks, btoks)
                                 + _slug_bonus, pid, bid))
                    continue
            if _slug_bonus:
                cand.append((0.4, pid, bid))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[str] = set()
    used_b: set[str] = set()
    paired: dict[str, str] = {}
    for _score, pid, bid in cand:
        if pid in used_p or bid in used_b:
            continue
        used_p.add(pid)
        used_b.add(bid)
        paired[pid] = bid
    renames = {p: b for p, b in paired.items() if p != b}
    # Paired baskets carry their exception with them: when exactly one
    # partial exception routes to the partial basket and exactly one
    # pre exception routes to the pre basket, rename it too -- otherwise
    # the guard sees a mutated-but-one-sided exception (pkg02 E2).
    _pre_exc_by_basket: dict[str, list[str]] = {}
    for _e in getattr(pre, "exceptions", ()) or ():
        _eb = str(getattr(_e, "basket_id", "") or "")
        if _eb:
            _pre_exc_by_basket.setdefault(_eb, []).append(
                str(getattr(_e, "exception_id", "") or ""))
    _part_exc_by_basket: dict[str, list[str]] = {}
    for _e in getattr(partial, "exceptions", ()) or ():
        _eb = str(getattr(_e, "basket_id", "") or "")
        if _eb:
            _part_exc_by_basket.setdefault(_eb, []).append(
                str(getattr(_e, "exception_id", "") or ""))
    _exc_renames: dict[str, str] = {}
    _part_exc_ids = {str(getattr(e, "exception_id", "") or "")
                     for e in getattr(partial, "exceptions", ()) or ()}
    for _pid2, _bid2 in sorted(paired.items()):
        if _pid2 == _bid2:
            continue
        _pe = _part_exc_by_basket.get(_pid2) or []
        _be = _pre_exc_by_basket.get(_bid2) or []
        # Skip when the target exception id is still held by a different
        # partial exception (renaming would duplicate ids at recompile).
        if len(_pe) == 1 and len(_be) == 1 and _pe[0] and _be[0] \
                and _pe[0] != _be[0] and _be[0] not in _part_exc_ids:
            _exc_renames[_pe[0]] = _be[0]
    renames = {**renames, **_exc_renames}
    # Collision safety: a rename target still held by an UNPAIRED partial
    # basket would duplicate ids at recompile (pkg01 B1 crash). Two-phase
    # via temp ids handles swaps; instead of silently skipping the pair
    # (splice then merges by the partial's own positional id -- the
    # pkg01 B4/B5 stealth replacements), stage the unpaired blocker
    # aside under "<id>__unpaired" so the paired rename can land. The
    # caller remaps attribution through ``blocked`` and then drops or
    # keeps the blocker under its staged id by the usual rules.
    _partial_ids = {str(getattr(b, "basket_id", "") or "")
                    for b in getattr(partial, "baskets", ()) or ()}
    _blocked: dict[str, str] = {}
    _taken_ids = set(_partial_ids) | set(renames.values())
    for _p, _b in sorted(renames.items()):
        if _b in _partial_ids and _b not in renames:
            _fresh = f"{_b}__unpaired"
            while _fresh in _taken_ids:
                _fresh += "_"
            _blocked[_b] = _fresh
            _taken_ids.add(_fresh)
    renames = {**renames, **_blocked}
    if renames:
        _tmp = {p: f"{p}__pairtmp{i}" for i, p in enumerate(sorted(renames))}
        try:
            staged = _dc_rename_ids(partial, _tmp)
            renamed = _dc_rename_ids(
                staged, {_tmp[p]: b for p, b in renames.items()})
        except Exception:
            renamed = partial
    else:
        renamed = partial
    info = {
        "paired": paired,
        "exc_renames": _exc_renames,
        "blocked": _blocked,
        "unpaired_partial": sorted(
            {str(getattr(b, "basket_id", "")) for b in getattr(partial, "baskets", ()) or ()}
            - used_p),
        "unpaired_pre": sorted(
            {str(getattr(b, "basket_id", "")) for b in getattr(pre, "baskets", ()) or ()}
            - used_b),
    }
    return renamed, info


def _dc_drop_baskets(prog: Any, drop_ids: Any) -> Any:
    """Copy of ``prog`` without ``drop_ids`` baskets (and their exceptions)."""
    drop = {str(x) for x in drop_ids or () if x is not None}
    if not drop:
        return prog
    import copy as _cp3

    raw = _cp3.deepcopy(prog.to_dict())
    changed = True
    while changed:
        changed = False
        kept = []
        for b in raw.get("baskets") or []:
            if str(b.get("basket_id")) in drop or str(b.get("sublimit_of") or "") in drop:
                drop.add(str(b.get("basket_id")))
                changed = True
            else:
                kept.append(b)
        raw["baskets"] = kept

    def _filt(excs: Any) -> list[Any]:
        out = []
        for e in excs or ():
            if str(e.get("basket_id") or "") in drop:
                continue
            e["exceptions"] = _filt(e.get("exceptions"))
            out.append(e)
        return out

    raw["exceptions"] = _filt(raw.get("exceptions"))
    from .program import compile_rule_program
    return compile_rule_program(raw)


def _dc_attribution(
    partial: Any, partial_facts: Mapping[str, Any],
    clause_texts: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map partial components to source clauses by verbatim evidence.

    Returns (attribution {component_id: clause_id}, provenance
    {component_id: how}). Unmapped components are provenance
    ``unmapped`` (guard fails closed unless a single compiled clause
    makes assignment unambiguous, recorded as such).
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    norm_clauses = {cid: _norm_text(t or "") for cid, t in clause_texts.items()}
    attr: dict[str, str] = {}
    prov: dict[str, str] = {}

    basket_ev: dict[str, list[str]] = {}
    for b in getattr(partial, "baskets", ()) or ():
        basket_ev[str(getattr(b, "basket_id", "") or "")] = \
            _dc_component_evidence("basket", b, pf)

    def _assign(cid: str, evidence: Sequence[str]) -> None:
        hits: list[str] = []
        for ev in evidence:
            nev = _norm_text(ev or "")
            if len(nev) < 10:
                continue
            for clause_id, nct in norm_clauses.items():
                if clause_id not in hits and nev in nct:
                    hits.append(clause_id)
        if hits:
            # Superset elimination: a giant container clause (cover/
            # exhibit full_body) textually contains its child clauses;
            # drop any hit whose text strictly contains another hit's
            # text, then first-hit among the survivors.
            _survivors = [
                c for c in hits
                if not any(o != c and norm_clauses.get(o, "")
                           and norm_clauses.get(o, "") in norm_clauses.get(c, "")
                           and len(norm_clauses.get(o, "")) < len(norm_clauses.get(c, ""))
                           for o in hits)
            ]
            chosen = _survivors[0] if _survivors else hits[0]
            attr[cid] = chosen
            prov[cid] = (f"evidence_ambiguous:{chosen}"
                         if len(hits) > 1 else f"evidence:{chosen}")
        elif len(clause_texts) == 1:
            only = next(iter(clause_texts))
            attr[cid] = only
            prov[cid] = "single_clause_fallback"
        else:
            prov[cid] = "unmapped"

    for b in getattr(partial, "baskets", ()) or ():
        _assign(str(getattr(b, "basket_id", "") or ""),
                basket_ev.get(str(getattr(b, "basket_id", "") or ""), []))

    def _walk_exc(excs: Any) -> None:
        for e in excs or ():
            _assign(str(getattr(e, "exception_id", "") or ""),
                    _dc_component_evidence("exception", e, pf, basket_ev))
            _walk_exc(getattr(e, "exceptions", ()) or ())

    _walk_exc(getattr(partial, "exceptions", ()) or ())
    for c in getattr(partial, "conditions", ()) or ():
        _assign(str(getattr(c, "condition_id", "") or ""),
                _dc_component_evidence("condition", c, pf))
    for w in getattr(partial, "temporal_windows", ()) or ():
        _assign(str(getattr(w, "window_id", "") or ""),
                _dc_component_evidence("window", w, pf))
    return attr, prov


def _dc_added_renames(
    partial: Any, pre: Any,
    partial_facts: Mapping[str, Any] | None = None,
    pre_facts: Mapping[str, Any] | None = None,
    added_comp_ids: Any = (),
) -> dict[str, str]:
    """Fresh-id renames for added-attributed components colliding with pre.

    Mirrors ``_dc_remap_added`` planning restricted to components
    attributed to locator-added clauses: colliding id + differing spec
    (or moved binding cap) -> ``<id>__added`` (uniquified).
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    bf = pre_facts if isinstance(pre_facts, Mapping) else {}
    wanted = {str(x) for x in added_comp_ids or ()}
    if not wanted:
        return {}

    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    renames: dict[str, str] = {}
    taken: set[str] = set()
    for specs, attr in ((getattr(partial, "baskets", ()), "basket_id"),
                        (getattr(pre, "baskets", ()), "basket_id"),
                        (getattr(partial, "conditions", ()), "condition_id"),
                        (getattr(pre, "conditions", ()), "condition_id"),
                        (getattr(partial, "temporal_windows", ()), "window_id"),
                        (getattr(pre, "temporal_windows", ()), "window_id")):
        taken.update(_by_id(specs, attr))

    def _plan(p_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> None:
        for cid, spec in p_map.items():
            if cid not in wanted or cid in renames:
                continue
            prev = b_map.get(cid)
            if prev is None:
                continue
            # Added verdict means after-only: ANY collision with a pre id
            # renames, even when the spec is byte-identical (identical-keep
            # applies only to reused/unchanged attribution).
            fresh = f"{cid}__added"
            while fresh in taken:
                fresh += "_"
            renames[cid] = fresh
            taken.add(fresh)

    _plan(_by_id(getattr(partial, "baskets", ()), "basket_id"),
          _by_id(getattr(pre, "baskets", ()), "basket_id"))
    for b in getattr(partial, "baskets", ()) or ():
        bid = str(getattr(b, "basket_id", "") or "")
        if bid not in wanted or bid in renames:
            continue
        if bid not in _by_id(getattr(pre, "baskets", ()), "basket_id"):
            continue
        for expr in (getattr(b, "aggregate_cap", None),
                     getattr(b, "per_item_cap", None)):
            for fname in _dc_field_refs(expr):
                pv = _dc_fact_num(pf.get(fname))
                bv = _dc_fact_num(bf.get(fname))
                if pv is not None and bv is not None and pv != bv:
                    fresh = f"{bid}__added"
                    while fresh in taken:
                        fresh += "_"
                    renames[bid] = fresh
                    taken.add(fresh)
                    break
            if bid in renames:
                break
    _plan(_by_id(getattr(partial, "conditions", ()), "condition_id"),
          _by_id(getattr(pre, "conditions", ()), "condition_id"))
    _plan(_by_id(getattr(partial, "temporal_windows", ()), "window_id"),
          _by_id(getattr(pre, "temporal_windows", ()), "window_id"))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    _plan(p_exc, b_exc)
    return renames


def _dc_remap_added(partial: Any, pre: Any,
                    partial_facts: Any = None, pre_facts: Any = None) -> Any:
    """Fresh ids for added-clause components colliding with pre ids.

    A locator-added section's components must be after-only (guard
    partition). When the partial reuses a pre id for a *different*
    definition, mint a fresh id (and rewrite every reference) so the
    splice adds it instead of silently replacing the pre component.
    Identical definitions keep their id (diff-aware registration then
    excludes them only when truly unchanged; spec-differs are remapped).
    """
    import copy as _cp

    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    renames: dict[str, str] = {}

    def _plan(p_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> None:
        for cid, spec in p_map.items():
            prev = b_map.get(cid)
            if prev is None:
                continue
            try:
                same = spec.to_dict() == prev.to_dict()
            except Exception:
                same = spec is prev
            if not same:
                renames[cid] = f"{cid}__added"

    _plan(_by_id(getattr(partial, "baskets", ()), "basket_id"),
          _by_id(getattr(pre, "baskets", ()), "basket_id"))
    # Binding-driven baskets: identical spec, moved cap value -> the
    # partial basket is a different economic component under an
    # added-clause verdict, so it still needs a fresh id.
    if isinstance(partial_facts, Mapping) and isinstance(pre_facts, Mapping):
        for b in getattr(partial, "baskets", ()) or ():
            bid = str(getattr(b, "basket_id", "") or "")
            if not bid or bid in renames:
                continue
            for expr in (getattr(b, "aggregate_cap", None),
                         getattr(b, "per_item_cap", None)):
                if isinstance(expr, Mapping) and isinstance(expr.get("field"), str):
                    pv = _dc_fact_num(partial_facts.get(expr["field"]))
                    bv = _dc_fact_num(pre_facts.get(expr["field"]))
                    if pv is not None and bv is not None and pv != bv:
                        renames[bid] = f"{bid}__added"
                        break
    _plan(_by_id(getattr(partial, "conditions", ()), "condition_id"),
          _by_id(getattr(pre, "conditions", ()), "condition_id"))
    _plan(_by_id(getattr(partial, "temporal_windows", ()), "window_id"),
          _by_id(getattr(pre, "temporal_windows", ()), "window_id"))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    _plan(p_exc, b_exc)
    if not renames:
        return partial
    raw = _cp.deepcopy(partial.to_dict())

    def _ren_id(v: Any) -> Any:
        return renames.get(str(v), v) if isinstance(v, str) else v

    for b in raw.get("baskets") or []:
        b["basket_id"] = _ren_id(b.get("basket_id"))
        if b.get("sublimit_of"):
            b["sublimit_of"] = _ren_id(b["sublimit_of"])
        if b.get("temporal_window_id"):
            b["temporal_window_id"] = _ren_id(b["temporal_window_id"])
        if isinstance(b.get("conditions"), list):
            b["conditions"] = [_ren_id(c) for c in b["conditions"]]
    for c in raw.get("conditions") or []:
        c["condition_id"] = _ren_id(c.get("condition_id"))
        if c.get("temporal_window_id"):
            c["temporal_window_id"] = _ren_id(c["temporal_window_id"])
    for w in raw.get("temporal_windows") or []:
        w["window_id"] = _ren_id(w.get("window_id"))

    def _ren_exc(excs: Any) -> None:
        for e in excs or ():
            e["exception_id"] = _ren_id(e.get("exception_id"))
            if e.get("basket_id"):
                e["basket_id"] = _ren_id(e["basket_id"])
            if e.get("temporal_window_id"):
                e["temporal_window_id"] = _ren_id(e["temporal_window_id"])
            if isinstance(e.get("conditions"), list):
                e["conditions"] = [_ren_id(c) for c in e["conditions"]]
            _ren_exc(e.get("exceptions"))

    _ren_exc(raw.get("exceptions"))
    from .program import compile_rule_program
    return compile_rule_program(raw)


def _dc_splice(pre_prog: Any, partials: Sequence[Any],
               deleted_records: Sequence[Mapping[str, Any]],
               old_texts: Sequence[str],
               pre_facts: Any = None) -> tuple[Any, dict[str, Any]]:
    """Post = pre with mutated-clause components replaced; rest shared."""
    from .program import ExceptionSpec

    info: dict[str, Any] = {
        "reused_baskets": [], "replaced_baskets": [], "added_baskets": [],
        "removed_baskets": [], "reused_exceptions": [],
        "replaced_exceptions": [], "added_exceptions": [],
        "removed_exceptions": [], "reused_conditions": [],
        "replaced_conditions": [], "added_conditions": [],
        "removed_conditions": [], "reused_windows": [],
        "replaced_windows": [], "added_windows": [],
        "removed_windows": [], "shared_ast": "identity",
    }

    def _merge_group(pre_specs, post_by_id, id_attr, kind):
        pre_by_id = {str(getattr(s, id_attr)): s for s in pre_specs or ()}
        merged = []
        for pid in [str(getattr(s, id_attr)) for s in pre_specs or ()]:
            pre_spec = pre_by_id[pid]
            post_spec = post_by_id.get(pid)
            if post_spec is None:
                merged.append(pre_spec)
                info[f"reused_{kind}"].append(pid)
            elif _dc_spec_equal(pre_spec, post_spec):
                merged.append(pre_spec)
                info[f"reused_{kind}"].append(pid)
            else:
                merged.append(post_spec)
                info[f"replaced_{kind}"].append(pid)
        for pid, post_spec in post_by_id.items():
            if pid not in pre_by_id:
                merged.append(post_spec)
                info[f"added_{kind}"].append(pid)
        return merged

    def _merge_exceptions(pre_specs, post_specs, deleted_ids):
        post_by_id = {str(e.exception_id): e for e in post_specs or ()}
        merged = []
        for pre_e in pre_specs or ():
            eid = str(pre_e.exception_id)
            if eid in deleted_ids:
                info["removed_exceptions"].append(eid)
                continue
            post_e = post_by_id.pop(eid, None)
            if post_e is None:
                merged.append(pre_e)
                info["reused_exceptions"].append(eid)
                continue
            children = _merge_exceptions(pre_e.exceptions, post_e.exceptions,
                                         deleted_ids)
            same_fields = (
                pre_e.effect == post_e.effect
                and tuple(pre_e.condition_ids) == tuple(post_e.condition_ids)
                and pre_e.basket_id == post_e.basket_id
                and pre_e.temporal_window_id == post_e.temporal_window_id
                and (pre_e.label or "") == (post_e.label or ""))
            if same_fields and len(children) == len(pre_e.exceptions) and \
                    all(c is p for c, p in zip(children, pre_e.exceptions)):
                merged.append(pre_e)
                info["reused_exceptions"].append(eid)
            else:
                merged.append(ExceptionSpec(
                    exception_id=pre_e.exception_id,
                    effect=post_e.effect,
                    condition_ids=tuple(post_e.condition_ids),
                    basket_id=post_e.basket_id,
                    temporal_window_id=post_e.temporal_window_id,
                    exceptions=tuple(children),
                    label=post_e.label))
                info["replaced_exceptions"].append(eid)
        for eid, post_e in post_by_id.items():
            if eid in deleted_ids:
                info["removed_exceptions"].append(eid)
                continue
            merged.append(post_e)
            info["added_exceptions"].append(eid)
        return merged

    # Deleted-component matching: explicit ids, else id/label tokens in
    # the deleted clause's old text. Unmatched deletions keep components
    # (conservative carry-over; never a fabricated tightening).
    deleted_basket_ids: set[str] = set()
    deleted_window_ids: set[str] = set()
    deleted_condition_ids: set[str] = set()
    deleted_exc_ids: set[str] = set()
    pre_baskets = {str(b.basket_id): b for b in pre_prog.baskets or ()}
    pre_windows = {str(w.window_id): w for w in pre_prog.temporal_windows or ()}
    pre_conds = {str(c.condition_id): c for c in pre_prog.conditions or ()}
    pre_exc_ids = set(_dc_component_ids(pre_prog)["exceptions"])

    def _token_hits(text: str, by_id: Mapping[str, Any]) -> list[str]:
        # Whitespace-normalized matching: labels extracted from
        # line-joined texts carry spaces where the deleted clause
        # text carries line wraps; exact substring misses them.
        hits = []
        _ntext = _norm_text(text)
        for cid, spec in by_id.items():
            label = str(getattr(spec, "label", "") or "")
            id_hit = bool(cid and re.search(rf"\b{re.escape(cid)}\b", text))
            if id_hit or (len(label) >= 4 and _norm_text(label) in _ntext):
                hits.append(cid)
        return hits

    for rec, old_text in zip(deleted_records, old_texts):
        for key, sink in (("basket_id", deleted_basket_ids),
                          ("basket_ids", deleted_basket_ids),
                          ("condition_id", deleted_condition_ids),
                          ("window_id", deleted_window_ids),
                          ("exception_id", deleted_exc_ids)):
            v = rec.get(key)
            if isinstance(v, str) and v:
                sink.add(v)
            elif isinstance(v, (list, tuple)):
                sink.update(str(x) for x in v if isinstance(x, str))
        if old_text:
            deleted_basket_ids.update(_token_hits(old_text, pre_baskets))
            deleted_window_ids.update(_token_hits(old_text, pre_windows))
            deleted_condition_ids.update(_token_hits(old_text, pre_conds))
            if isinstance(pre_facts, Mapping):
                # Evidence matching: a basket whose binding verbatim
                # sits in the deleted clause text is deleted with it.
                # Presence labels alone are index-assigned noise and
                # flip between runs (pkg03 EUR basket reused vs
                # removed); the binding sentence is the facility's own.
                _nev = _norm_text(old_text)
                for _bid, _bspec in pre_baskets.items():
                    if _bid in deleted_basket_ids:
                        continue
                    for _ev in _dc_component_evidence(
                            "basket", _bspec, pre_facts):
                        _nev_ev = _norm_text(_ev)
                        if len(_nev_ev) >= 10 and _nev_ev in _nev:
                            deleted_basket_ids.add(_bid)
                            break
            for eid in sorted(pre_exc_ids):
                if eid and eid in old_text:
                    deleted_exc_ids.add(eid)

    baskets_post: dict[str, Any] = {}
    conds_post: dict[str, Any] = {}
    wins_post: dict[str, Any] = {}
    excs_post: list[Any] = []
    for partial in partials:
        for b in partial.baskets or ():
            baskets_post[str(b.basket_id)] = b
        for c in partial.conditions or ():
            conds_post[str(c.condition_id)] = c
        for w in partial.temporal_windows or ():
            wins_post[str(w.window_id)] = w
        excs_post.extend(partial.exceptions or ())

    baskets = _merge_group(pre_prog.baskets, baskets_post, "basket_id", "baskets")
    # A deleted-clause token hit must not kill a basket the partials
    # restated (paired replacement present in baskets_post): giant
    # deleted container texts contain presence labels of facilities
    # that were in fact amended in place (pkg01 Borrowing Base).
    _post_bid_set = set(baskets_post)
    baskets = [b for b in baskets
               if str(b.basket_id) not in deleted_basket_ids
               or str(b.basket_id) in _post_bid_set]
    # Cascade: exceptions routed to a removed basket die with it.
    if deleted_basket_ids:
        excs_post = [e for e in excs_post
                     if getattr(e, "basket_id", None) not in deleted_basket_ids
                     or getattr(e, "basket_id", None) in _post_bid_set]
        deleted_exc_ids.update(
            str(e.exception_id) for e in (pre_prog.exceptions or ())
            if getattr(e, "basket_id", None) in deleted_basket_ids
            and getattr(e, "basket_id", None) not in _post_bid_set)
    info["removed_baskets"] = sorted(
        (deleted_basket_ids & set(pre_baskets)) - _post_bid_set)
    conditions = _merge_group(pre_prog.conditions, conds_post,
                              "condition_id", "conditions")
    conditions = [c for c in conditions
                  if str(c.condition_id) not in deleted_condition_ids
                  or str(c.condition_id) in conds_post]
    info["removed_conditions"] = sorted(
        (deleted_condition_ids & set(pre_conds)) - set(conds_post))
    windows = _merge_group(pre_prog.temporal_windows, wins_post,
                           "window_id", "windows")
    windows = [w for w in windows
               if str(w.window_id) not in deleted_window_ids
               or str(w.window_id) in wins_post]
    info["removed_windows"] = sorted(
        (deleted_window_ids & set(pre_windows)) - set(wins_post))
    exceptions = _merge_exceptions(pre_prog.exceptions, excs_post,
                                   deleted_exc_ids)
    for kind in ("reused_baskets", "replaced_baskets", "added_baskets",
                 "reused_conditions", "replaced_conditions", "added_conditions",
                 "reused_windows", "replaced_windows", "added_windows",
                 "reused_exceptions", "replaced_exceptions",
                 "added_exceptions", "removed_exceptions"):
        info[kind] = sorted(set(info.get(kind) or []))

    try:
        post_prog = replace(
            pre_prog,
            baskets=tuple(baskets), conditions=tuple(conditions),
            exceptions=tuple(exceptions), temporal_windows=tuple(windows))
    except Exception:
        from .program import compile_rule_program
        merged = pre_prog.to_dict()
        merged["baskets"] = [b.to_dict() for b in baskets]
        merged["conditions"] = [c.to_dict() for c in conditions]
        merged["exceptions"] = [e.to_dict() for e in exceptions]
        merged["temporal_windows"] = [w.to_dict() for w in windows]
        post_prog = compile_rule_program(merged)
        info["shared_ast"] = "equality"
    return post_prog, info


def _dc_deltas_represented(res: Mapping[str, Any], explicit_locator: Any,
                           old_docs: Any, new_docs: Any) -> bool:
    """True when every locator money delta is represented in ``res``.

    Completeness gate for the deterministic-primary route: a VERIFIED
    deterministic result that silently dropped a locator delta (e.g.
    delta_usd=0.0 vacuous verify) must fall through to the LLM path.
    Representation = per-basket delta, same-entry cap pair, endpoint
    reached (an entry whose after-cap is ``new`` from some before-cap;
    locator pairs align first amounts, so from->to chains pair
    predecessor->endpoint while the operative before-cap is the
    prior endpoint, pkg01 1075->700 vs entry 925->700), or
    REMOVED+ADDED split pair matching (old, new) amounts.
    """
    def _num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) else None

    entries = [e for e in (res.get("per_basket") or []) if isinstance(e, dict)]
    if explicit_locator is not None:
        recs = _dc_locator_records(explicit_locator)[0]
    else:
        try:
            old_map = _dc_doc_map(old_docs, "v1")
            new_map = _dc_doc_map(new_docs, "v2")
            combined: dict[str, Document] = {}
            for did, doc in old_map.items():
                combined[did if did not in new_map else f"{did}__pre"] = doc
            for did, doc in new_map.items():
                combined[did] = doc
            recs = _dc_locator_records(locate_covenant_deltas(combined))[0]
        except Exception:
            return False
    pairs: set[tuple[float, float]] = set()
    for rec in recs or ():
        if not isinstance(rec, Mapping):
            continue
        for nd in rec.get("numeric_deltas") or ():
            if isinstance(nd, Mapping) and nd.get("unit") == "money":
                ov, nv = _num(nd.get("old_value")), _num(nd.get("new_value"))
                if ov is not None and nv is not None:
                    pairs.add((ov, nv))
    for ov, nv in pairs:
        found = False
        rem = add = False
        for e in entries:
            ba = _num(e.get("before_aggregate_cap_value"))
            aa = _num(e.get("after_aggregate_cap_value"))
            dv = _num(e.get("delta_usd"))
            if dv is not None and abs(dv - (nv - ov)) <= 1.0:
                found = True
                break
            if ba is not None and aa is not None \
                    and abs(ba - ov) <= 1.0 and abs(aa - nv) <= 1.0:
                found = True
                break
            if ba is not None and aa is not None and abs(aa - nv) <= 1.0:
                found = True
                break
            if ba is not None and aa is None and abs(ba - ov) <= 1.0:
                rem = True
            if aa is not None and ba is None and abs(aa - nv) <= 1.0:
                add = True
        if not found and rem and add:
            found = True
        if not found:
            return False
    return True


def diff_covenant_capacity(
    old_docs: Any = None,
    new_docs: Any = None,
    *,
    before_program: Any = None,
    after_program: Any = None,
    deltas: Any = None,
    flagged: Any = None,
    locator: Any = None,
    deleted_component_ids: Any = None,
    facts: Any = None,
    facts_before: Any = None,
    facts_after: Any = None,
    target_field: str | None = None,
    query: str | None = None,
    proposer_fn: Any = None,
    model: str | None = None,
    escalate_model: str | None = None,
    max_cost_usd: float | None = None,
    max_rounds: int | None = None,
    dossier_before: Any = None,
    as_of: str | None = None,
    valid_as_of: str | None = None,
    filed_as_of: str | None = None,
    include_tipping: bool = True,
    include_temporal_cliffs: bool = True,
    deterministic: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    """Economic Impact Card for an amended clause set, at $0 solving.

    Entry shapes: (a) locator-flagged ``deltas=`` (records or a locator
    envelope) over a doc pair or program pair, or (b) a raw doc pair
    (``old_docs``, ``new_docs``) with the locator run internally.
    Program pairs without a locator verdict fail closed
    (LOCATOR_REQUIRED); inferred partitions are never built. The
    pre-amendment program compiles ONCE (or is supplied); the post
    program is that RuleProgram with only mutated-clause components
    replaced -- unchanged components are shared by identity and never
    re-proposed. Mutated-clause compilation receives mutated clause
    texts only. ``section_components`` (kwarg, or built here from
    per-clause partial compiles) joins locator section keys to
    component ids for the guard. Sign convention: post minus pre.
    Result fields include ``capacity_before``/``capacity_after``,
    ``delta_usd``/``delta_pct``, ``tipping_point_before`` /
    ``tipping_point_after``, ``new_unbounded_loopholes``,
    ``new_temporal_arbitrage``, ``mutated_clause_ids``,
    ``llm_calls`` / ``proposer_calls_before`` / ``proposer_calls_after``,
    ``pre_compilations`` / ``post_compilations`` and ``cost_usd``
    (synthesis spend; solving itself is $0). On UNRESOLVED_CLAUSE_DIFF
    all delta/capacity/alert fields are None/empty.
    """
    from .solve import diff_program_capacity as _diff_program

    # Proposer selection: explicit proposer_fn wins; else the offline
    # deterministic extractor when requested or when no provider key
    # is configured; else the compile loop's default LLM tier.
    _det = False
    if proposer_fn is None:
        if deterministic:
            _det = True
        else:
            try:
                from .lm import has_key as _lm_has_key
                _det = not _lm_has_key()
            except Exception:
                _det = True
    # Deterministic-primary route (implicit proposer only): doc A is
    # often Amendment #N itself, so asking an LLM to compile it as a
    # standalone agreement misreads predecessor amounts as operative
    # caps and varies run to run. The delta-first deterministic
    # extractor (endpoint/dedup/redline synthesis) verifies reliably
    # at $0; accept it when VERIFIED and every locator money delta is
    # represented, else fall through to the LLM pipeline below.
    if proposer_fn is None and not deterministic \
            and before_program is None and after_program is None \
            and old_docs is not None and new_docs is not None \
            and not _dc_is_program_like(old_docs) \
            and not _dc_is_program_like(new_docs):
        _has_key = False
        try:
            from .lm import has_key as _lm_has_key2
            _has_key = bool(_lm_has_key2())
        except Exception:
            _has_key = False
        if _has_key:
            _explicit_pre = deltas if deltas is not None else (
                flagged if flagged is not None else locator)
            _det_res = diff_covenant_capacity(
                old_docs, new_docs, before_program=None, after_program=None,
                deltas=deltas, flagged=flagged, locator=locator,
                deleted_component_ids=deleted_component_ids,
                facts=facts, facts_before=facts_before,
                facts_after=facts_after, target_field=target_field,
                query=query, proposer_fn=None, model=None,
                escalate_model=None, max_cost_usd=max_cost_usd,
                max_rounds=max_rounds, dossier_before=dossier_before,
                as_of=as_of, valid_as_of=valid_as_of,
                filed_as_of=filed_as_of, include_tipping=include_tipping,
                include_temporal_cliffs=include_temporal_cliffs,
                deterministic=True, **kw)
            if _det_res.get("status") == "VERIFIED" and \
                    _dc_deltas_represented(_det_res, _explicit_pre,
                                           old_docs, new_docs):
                _det_res["proposer_route"] = "deterministic-primary"
                _det_res["sign_convention"] = _DC_SIGN
                return _det_res
    eff_valid = valid_as_of or as_of
    shared_kw: dict[str, Any] = {
        "facts": facts, "facts_before": facts_before,
        "facts_after": facts_after, "target_field": target_field,
        "valid_as_of": eff_valid, "filed_as_of": filed_as_of,
        "include_tipping": include_tipping,
        "include_temporal_cliffs": include_temporal_cliffs,
    }
    for key in ("dates", "date_range", "temporal_rules", "max_paths",
                "items_before", "items_after", "docs",
                "tables_reconciliation", "item_expr", "derived_specs",
                "holes", "struck_spans"):
        if key in kw:
            shared_kw[key] = kw.pop(key)
    explicit_locator = deltas if deltas is not None else (
        flagged if flagged is not None else locator)

    def _enrich(res: dict[str, Any], **extra: Any) -> dict[str, Any]:
        for k, v in extra.items():
            res.setdefault(k, v)
        res["sign_convention"] = _DC_SIGN
        return res

    # ---- program-pair entry (locator required) ----
    prog_pair = (before_program is not None and after_program is not None) or \
        (_dc_is_program_like(old_docs) and _dc_is_program_like(new_docs)
         and before_program is None and after_program is None)
    if prog_pair:
        b_prog = before_program if before_program is not None else old_docs
        a_prog = after_program if after_program is not None else new_docs
        res = _diff_program(
            b_prog, a_prog, locator=explicit_locator,
            section_components=kw.pop("section_components", None),
            deleted_component_ids=deleted_component_ids,
            docs_before=old_docs if before_program is not None else None,
            docs_after=new_docs if after_program is not None else None,
            proposer_inputs=kw.pop("proposer_inputs", None),
            mutated_texts=kw.pop("mutated_texts", None),
            **{**shared_kw, **kw})
        recs = _dc_locator_records(explicit_locator)[0] \
            if explicit_locator is not None else []
        env_cost = 0.0
        env_rounds = 0
        for side in (b_prog, a_prog):
            c = getattr(side, "cost_usd", None)
            r = getattr(side, "rounds", None)
            if isinstance(c, (int, float)):
                env_cost += float(c)
            if isinstance(r, int):
                env_rounds += r
        return _enrich(
            res, source="programs",
            program_before=b_prog, program_after=a_prog,
            before_program=b_prog, after_program=a_prog,
            mutated_clauses=len(recs),
            mutated_clause_ids=[
                f"{r.get('doc_id') or ''}#{r.get('section_id') or ''}".strip("#")
                for r in recs if isinstance(r, Mapping)],
            llm_calls=env_rounds,
            proposer_calls_before=env_rounds,
            proposer_calls_after=0,
            pre_compilations=0, post_compilations=0,
            cost_usd=round(env_cost, 6) if env_cost else res.get("cost_usd", 0.0))

    if old_docs is None or new_docs is None:
        raise ValueError("diff_covenant_capacity requires old_docs and new_docs, "
                         "or before_program and after_program")
    if _dc_is_program_like(old_docs) or _dc_is_program_like(new_docs):
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": "program supplied on only one side; compile the pre program once and supply both sides or a doc pair"}],
            source="programs")

    # ---- docs entry: resolve locator records ----
    old_map = _dc_doc_map(old_docs, "v1")
    new_map = _dc_doc_map(new_docs, "v2")
    records: list[dict[str, Any]] | None = None
    dropped = 0
    _raw: dict[str, Any] = {}
    locator_source = "explicit"
    if explicit_locator is not None:
        records, dropped, _raw = _dc_locator_records(explicit_locator)
    elif "locate_covenant_deltas" in globals():
        combined: dict[str, Document] = {}
        for did, doc in old_map.items():
            combined[did if did not in new_map else f"{did}__pre"] = doc
        for did, doc in new_map.items():
            combined[did] = doc
        try:
            loc_res = locate_covenant_deltas(combined)
            records, dropped, _raw = _dc_locator_records(loc_res)
            locator_source = "locate_covenant_deltas"
        except Exception:
            records = None
    if records is None:
        records, dropped = _dc_fallback_records(old_docs, new_docs)
        locator_source = "diff_corpus_versions"

    if dropped:
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": f"locator dropped {dropped} ungrounded section(s); delta not certified"}],
            source="docs", locator_source=locator_source,
            locator_dropped_ungrounded=dropped,
            mutated_clauses=len(records))

    bad: list[dict[str, Any]] = []
    for rec in records:
        kind = str(rec.get("kind") or "").lower()
        if kind not in ("modified", "added", "deleted") \
                or not (rec.get("section_id") or rec.get("new_section_id")
                        or rec.get("old_section_id") or rec.get("text")
                        or rec.get("new_text") or rec.get("old_text")):
            bad.append(rec)
    if bad:
        return _dc_fail(
            "PARTITION_MISMATCH",
            [{"code": "PARTITION_MISMATCH", "side": "diff",
              "detail": f"{len(bad)} locator record(s) lack kind/section/text join keys; refusing to default any clause to unchanged"}],
            source="docs", locator_source=locator_source)

    clause_ids = []
    for rec in records:
        doc = rec.get("doc_id") or rec.get("new_doc_id") or rec.get("old_doc_id") or ""
        sec = rec.get("section_id") or rec.get("new_section_id") \
            or rec.get("old_section_id") or ""
        pid = rec.get("partition_id")
        clause_ids.append(str(pid) if pid else (f"{doc}#{sec}" if doc else str(sec)))

    q_pre = query or _DC_DEFAULT_QUERY
    eff_as_of = as_of or valid_as_of

    def _compile(docs_arg: Any, q: str, budget_left: float | None,
                 force_det: bool = False) -> Any:
        from .synth import compile_from_docs
        # Offline deterministic path at $0 when selected (see _det);
        # candidates still face full synth grounding/trace verification.
        # force_det retries a failed/table-capped LLM compile with the
        # deterministic proposer (recorded in det_fallbacks).
        ckw: dict[str, Any] = {"proposer_fn": proposer_fn
                               or (_dc_det_proposer(
                                   docs_arg,
                                   presence_exceptions=docs_arg is old_docs)
                                   if (_det or force_det) else None)}
        if dossier_before is not None and docs_arg is old_docs:
            ckw["dossier"] = dossier_before
        if eff_as_of is not None:
            ckw["as_of"] = eff_as_of
        if model is not None:
            ckw["model"] = model
        if escalate_model is not None:
            ckw["escalate_model"] = escalate_model
        if budget_left is not None:
            ckw["max_cost_usd"] = budget_left
        elif max_cost_usd is not None:
            ckw["max_cost_usd"] = max_cost_usd
        if max_rounds is not None:
            ckw["max_rounds"] = max_rounds
        return compile_from_docs(docs_arg, q, **ckw)

    def _budget(spent: float) -> float | None:
        if max_cost_usd is None:
            return None
        return round(max(0.0, float(max_cost_usd) - spent), 6)

    # ---- cosmetic short-circuit: zero post compilations ----
    if not records:
        if before_program is not None:
            res = _diff_program(
                before_program, before_program, locator=[],
                section_components=kw.get("section_components"),
                valid_as_of=eff_valid, filed_as_of=filed_as_of,
                facts=facts, facts_before=facts_before,
                facts_after=facts_after, target_field=target_field,
                include_tipping=include_tipping,
                include_temporal_cliffs=include_temporal_cliffs)
            if res.get("status") == "VERIFIED":
                if res.get("delta_usd") is None:
                    res["delta_usd"] = 0.0
                    res["delta_pct"] = 0.0
                    res["capacity_delta"] = 0.0
                    res["delta"] = 0.0
                res["direction"] = "UNCHANGED"
            return _enrich(res, source="docs-cosmetic",
                           program_before=before_program,
                           program_after=before_program,
                           before_program=before_program,
                           after_program=before_program,
                           mutated_clauses=0, mutated_clause_ids=[],
                           llm_calls=0, proposer_calls_before=0,
                           proposer_calls_after=0, pre_compilations=0,
                           post_compilations=0, locator_source=locator_source,
                           cost_usd=0.0)
        if proposer_fn is None:
            return {
                "ok": True, "verified": False, "status": "VERIFIED",
                "decision": "VERIFIED", "code": "OK", "reasons": [],
                "capacity_before": None, "capacity_after": None,
                "max_capacity_before": None, "max_capacity_after": None,
                "delta_usd": 0.0, "delta_pct": 0.0, "capacity_delta": 0.0,
                "delta": 0.0, "direction": "UNCHANGED",
                "tipping_point_before": None, "tipping_point_after": None,
                "tipping_delta": None, "tipping_delta_pct": None,
                "new_unbounded_loopholes": [], "closed_unbounded_loopholes": [],
                "new_temporal_arbitrage": [], "closed_temporal_arbitrage": [],
                "per_basket": [], "basket_diffs": [],
                "economic_impact_card": {
                    "capacity_before": None, "capacity_after": None,
                    "delta_usd": 0.0, "delta_pct": 0.0,
                    "tipping_point_before": None, "tipping_point_after": None,
                    "new_unbounded_loopholes": [], "new_temporal_arbitrage": [],
                    "direction": "UNCHANGED", "status": "VERIFIED"},
                "mutated_clauses": 0, "mutated_clause_ids": [],
                "llm_calls": 0, "proposer_calls_before": 0,
                "proposer_calls_after": 0, "pre_compilations": 0,
                "post_compilations": 0, "capacities_compiled": False,
                "source": "docs-cosmetic", "locator_source": locator_source,
                "sign_convention": _DC_SIGN, "cost_usd": 0.0,
                "diff_covenant_version": DIFF_COVENANT_VERSION,
                "notes": ["locator-clean: no mutated clauses; zero compilations, capacities not compiled"],
            }
        _pre_budget = round(float(max_cost_usd) * 0.5, 6) \
            if max_cost_usd is not None else None
        pre_env = _compile(old_docs, q_pre, _pre_budget)
        rounds_pre = int(getattr(pre_env, "rounds", 0) or 0)
        cost_pre = float(getattr(pre_env, "cost_usd", 0.0) or 0.0)
        if getattr(pre_env, "status", None) != "COMPILED" \
                or getattr(pre_env, "program", None) is None:
            return _dc_fail(
                "COMPILE_NOT_CLEAN",
                [{"code": "COMPILE_NOT_CLEAN", "side": "before",
                  "detail": "pre-amendment compilation failed"}],
                source="docs", locator_source=locator_source,
                llm_calls=rounds_pre, proposer_calls_before=rounds_pre,
                pre_compilations=1, cost_usd=round(cost_pre, 6))
        res = _diff_program(
            pre_env, pre_env, locator=[],
            valid_as_of=eff_valid, filed_as_of=filed_as_of,
            facts=facts, facts_before=facts_before, facts_after=facts_after,
            target_field=target_field, include_tipping=include_tipping,
            include_temporal_cliffs=include_temporal_cliffs)
        if res.get("status") == "VERIFIED":
            if res.get("delta_usd") is None:
                res["delta_usd"] = 0.0
                res["delta_pct"] = 0.0
                res["capacity_delta"] = 0.0
                res["delta"] = 0.0
            res["direction"] = "UNCHANGED"
        return _enrich(res, source="docs-cosmetic",
                       program_before=pre_env.program,
                       program_after=pre_env.program,
                       before_program=pre_env, after_program=pre_env,
                       mutated_clauses=0, mutated_clause_ids=[],
                       llm_calls=rounds_pre, proposer_calls_before=rounds_pre,
                       proposer_calls_after=0, pre_compilations=1,
                       post_compilations=0, locator_source=locator_source,
                       cost_usd=round(cost_pre, 6))

    # ---- compile pre ONCE ----
    pre_env: Any = None
    pre_prog: Any = None
    pre_facts_env: dict[str, Any] = {}
    rounds_before = 0
    cost_spent = 0.0
    pre_compilations = 0
    _det_fallbacks: list[str] = []
    _pre_failed = False
    if before_program is not None:
        if getattr(before_program, "status", None) not in (None, "COMPILED"):
            return _dc_fail(
                "COMPILE_NOT_CLEAN",
                [{"code": "COMPILE_NOT_CLEAN", "side": "before",
                  "detail": "supplied pre program envelope is not COMPILED"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids)
        pre_prog, pre_facts_env = _dc_unwrap_program(before_program)
        if not pre_facts_env and isinstance(facts_before, Mapping):
            pre_facts_env = dict(facts_before)
        pre_facts_env = _dc_align_doc_ids(pre_facts_env, old_map)
        from .program import RuleProgram as _RP
        if not isinstance(pre_prog, _RP):
            from .program import compile_rule_program as _crp
            pre_prog = _crp(pre_prog)
    else:
        _pre_budget = round(float(max_cost_usd) * 0.5, 6) \
            if max_cost_usd is not None else None
        # Endpoint-aware pre query (LLM path): doc A is often itself
        # Amendment #N whose operative cap is the "to" endpoint of its
        # internal from->to restatements, not the first amount named.
        _q_pre_eff = q_pre
        if proposer_fn is None and not _det:
            _q_pre_eff = q_pre + (
                " Operative amounts: when a facility is stated as "
                "decreased or increased from $X to $Y, the operative "
                "cap is $Y; predecessor or redlined amounts are not "
                "operative caps.")
        pre_env = _compile(old_docs, _q_pre_eff, _pre_budget)
        pre_compilations = 1
        rounds_before = int(getattr(pre_env, "rounds", 0) or 0)
        cost_spent = float(getattr(pre_env, "cost_usd", 0.0) or 0.0)
        _pre_prog0 = getattr(pre_env, "program", None)
        _pre_ok = getattr(pre_env, "status", None) == "COMPILED" \
            and _pre_prog0 is not None and not _dc_has_table_cap(_pre_prog0)
        if not _pre_ok and proposer_fn is None and not _det:
            _det_fallbacks.append("pre")
            _det_pre_env = _compile(old_docs, q_pre, _pre_budget,
                                    force_det=True)
            rounds_before += int(getattr(_det_pre_env, "rounds", 0) or 0)
            cost_spent += float(getattr(_det_pre_env, "cost_usd", 0.0) or 0.0)
            if getattr(_det_pre_env, "status", None) == "COMPILED" \
                    and getattr(_det_pre_env, "program", None) is not None \
                    and not _dc_has_table_cap(_det_pre_env.program):
                pre_env = _det_pre_env
                _pre_prog0 = pre_env.program
                _pre_ok = True
        if not _pre_ok:
            if _pre_prog0 is not None \
                    and getattr(pre_env, "status", None) == "COMPILED":
                pass  # table-capped program kept as last resort
            else:
                # Nothing compiled: proceed on an empty scaffold; the
                # delta-first augmentation below may still synthesize
                # the before-state from locator deltas. With none
                # synthesized this fails COMPILE_NOT_CLEAN as before.
                _pre_failed = True
                pre_prog = _dc_scaffold_program()
                pre_facts_env = {}
                pre_env = None
        if not _pre_failed:
            pre_prog = pre_env.program
            pf = getattr(pre_env, "facts", None) or {}
            pre_facts_env = _dc_align_doc_ids(
                dict(pf) if isinstance(pf, Mapping) else {}, old_map)
    # ---- compile mutated clauses in ONE batch (mutated texts only) ----
    partials: list[Any] = []
    partial_facts: dict[str, Any] = {}
    section_components: dict[str, list[str]] = dict(
        kw.pop("section_components", None) or {})
    mutated_texts: list[str] = []
    rounds_after = 0
    post_compilations = 0
    deleted_records: list[dict[str, Any]] = []
    deleted_old_texts: list[str] = []
    deleted_clause_ids: list[str] = []
    skipped_clauses: list[str] = []
    attribution: dict[str, str] = {}
    attribution_provenance: dict[str, str] = {}
    paired_baskets: dict[str, str] = {}
    _field_rename_map: dict[str, str] = {}
    unpaired_extracted_baskets: list[str] = []
    compile_recs: list[tuple[dict[str, Any], str, str, str, bool]] = []
    for rec, clause_id in zip(records, clause_ids):
        kind = str(rec.get("kind") or "").lower()
        if kind == "deleted":
            deleted_records.append(rec)
            deleted_clause_ids.append(clause_id)
            deleted_old_texts.append(
                _dc_resolve_text(rec, old_map, new_side=False) or "")
            continue
        text_new = _dc_resolve_text(rec, new_map, new_side=True)
        _has_money_delta = any(
            isinstance(nd, Mapping) and nd.get("unit") == "money"
            for nd in (rec.get("numeric_deltas") or []))
        if not text_new:
            return _dc_fail(
                "PARTITION_MISMATCH",
                [{"code": "PARTITION_MISMATCH", "side": "after",
                  "detail": f"mutated clause {clause_id!r} text unresolvable on the new side"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                llm_calls=rounds_before + rounds_after,
                proposer_calls_before=rounds_before,
                proposer_calls_after=rounds_after,
                pre_compilations=pre_compilations,
                post_compilations=post_compilations,
                cost_usd=round(cost_spent, 6))
        if not _DC_DET_AMOUNT_RE.search(text_new) and not _has_money_delta:
            # No money amount and no locator numeric delta: nothing can
            # be extracted or changed; carry pre over (recorded).
            skipped_clauses.append(clause_id)
            continue
        compile_recs.append((rec, clause_id, kind, text_new, _has_money_delta))
    if compile_recs:
        left = _budget(cost_spent)
        if left is not None and left <= 0:
            return _dc_fail(
                "COST_LEAK",
                [{"code": "COST_LEAK", "side": "cost",
                  "detail": "synthesis budget exhausted before mutated clause compile"}],
                source="docs", locator_source=locator_source,
                mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                llm_calls=rounds_before + rounds_after,
                proposer_calls_before=rounds_before,
                proposer_calls_after=rounds_after,
                pre_compilations=pre_compilations,
                post_compilations=post_compilations,
                cost_usd=round(cost_spent, 6))
        clause_text_map = {}
        for _r, cid, _k, _txt, _h in compile_recs:
            _clean = _txt
            for _ndoc in new_map.values():
                _clean = _dc_strip_struck(_clean, _ndoc)
            clause_text_map[cid] = _clean
        batch_text = "\n\n".join(
            f"Clause {cid}:\n{txt}" for cid, txt in clause_text_map.items())
        mini_doc = _dc_mini_doc(batch_text)
        _struck_meta = []
        for _d in new_map.values():
            for _t in _dc_struck_texts(_d):
                _struck_meta.append({"text": _t, "page_number": 1,
                                     "bbox": None, "coverage": 1.0})
        if _struck_meta:
            mini_doc.meta["struck_spans"] = _struck_meta
        _pre_bids = ", ".join(
            str(getattr(b, "basket_id", "")) for b in pre_prog.baskets or ()) or "(none)"
        q_batch = (f"{q_pre}. Compile only these amended clauses "
                   f"({', '.join(clause_text_map)}): maximum permitted debt "
                   "capacity under these clauses. "
                   f"Pre-amendment basket ids: {_pre_bids}. Reuse these basket "
                   "ids for the same facilities when a clause restates them; "
                   "mint new ids only for genuinely new baskets.")
        part_env = _compile(mini_doc, q_batch, left)
        post_compilations = 1
        rounds_after += int(getattr(part_env, "rounds", 0) or 0)
        cost_spent += float(getattr(part_env, "cost_usd", 0.0) or 0.0)
        if proposer_fn is None and not _det:
            # Deterministic completion at $0: when the LLM batch
            # compile fails/table-caps or misses amounts the mutated
            # texts state (pkg03 Euro tranche in the 8-K summary),
            # prefer the deterministic extraction of the same batch.
            _llm_ok = getattr(part_env, "status", None) == "COMPILED" \
                and getattr(part_env, "program", None) is not None \
                and not _dc_has_table_cap(part_env.program)
            _det_part_env = None
            try:
                _det_part_env = _compile(mini_doc, q_batch, left,
                                         force_det=True)
            except Exception:
                _det_part_env = None
            if _det_part_env is not None:
                rounds_after += int(getattr(_det_part_env, "rounds", 0) or 0)
                cost_spent += float(getattr(_det_part_env, "cost_usd", 0.0) or 0.0)
                _det_ok = getattr(_det_part_env, "status", None) == "COMPILED" \
                    and getattr(_det_part_env, "program", None) is not None \
                    and not _dc_has_table_cap(_det_part_env.program)
                if _det_ok:
                    _det_amounts = _dc_program_amounts(
                        _det_part_env.program,
                        getattr(_det_part_env, "facts", None) or {})
                    _llm_amounts = _dc_program_amounts(
                        part_env.program,
                        getattr(part_env, "facts", None) or {}) if _llm_ok else set()
                    if not _llm_ok or not _det_amounts <= _llm_amounts:
                        _det_fallbacks.append("post")
                        part_env = _det_part_env
        if getattr(part_env, "status", None) != "COMPILED" \
                or getattr(part_env, "program", None) is None:
            _unskippable = [
                cid for _r, cid, _k, _txt, hm in compile_recs if hm]
            if not _unskippable:
                # Ungated skip (live and deterministic alike): a clause
                # extracting to no bindings changes no component. A
                # clause with extractable bindings still fails loud.
                for _r, cid, _k, txt, _h in compile_recs:
                    if _dc_det_proposer(_dc_mini_doc(txt))().get("bindings"):
                        _unskippable.append(cid)
                        break
            if _unskippable:
                return _dc_fail(
                    "COMPILE_NOT_CLEAN",
                    [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                      "detail": f"mutated clause {_unskippable[0]!r} compilation failed"}],
                    source="docs", locator_source=locator_source,
                    mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                    llm_calls=rounds_before + rounds_after,
                    proposer_calls_before=rounds_before,
                    proposer_calls_after=rounds_after,
                    pre_compilations=pre_compilations,
                    post_compilations=post_compilations,
                    cost_usd=round(cost_spent, 6),
                    section_components=section_components)
            skipped_clauses.extend(cid for _r, cid, _k, _t, _h in compile_recs)
        else:
            pf2_raw = getattr(part_env, "facts", None) or {}
            _raw_verbatims: dict[str, str] = {}
            if isinstance(pf2_raw, Mapping):
                for _fnr, _recr in pf2_raw.items():
                    if isinstance(_recr, Mapping) \
                            and isinstance(_recr.get("verbatim"), str):
                        _raw_verbatims[str(_fnr)] = str(_recr["verbatim"])
            pf2 = {}
            _eff_new_map: dict[str, Any] = dict(new_map)
            if not _eff_new_map:
                try:
                    from .program import _doc_map as _prog_doc_map
                    _eff_new_map = _prog_doc_map(new_docs) or {}
                except Exception:
                    _eff_new_map = {}
            if isinstance(pf2_raw, Mapping):
                for _fn, _rec in pf2_raw.items():
                    if isinstance(_rec, Mapping) and isinstance(_rec.get("verbatim"), str):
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
                        from .program import compile_rule_program as _crp4
                        part_prog = _crp4(_raw_part)
                        pf2.update(_add_pf2)
                    except Exception:
                        _synth_post_ids = {}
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
                        from .program import compile_rule_program as _crp3
                        pre_prog = _crp3(_raw_pre)
                        pre_facts_env.update(_add_f)
                    except Exception:
                        pass
            if _pre_failed and not (getattr(pre_prog, "baskets", ()) or ()):
                return _dc_fail(
                    "COMPILE_NOT_CLEAN",
                    [{"code": "COMPILE_NOT_CLEAN", "side": "before",
                      "detail": "pre-amendment compilation failed"}],
                    source="docs", locator_source=locator_source,
                    mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                    llm_calls=rounds_before + rounds_after,
                    proposer_calls_before=rounds_before,
                    proposer_calls_after=rounds_after,
                    pre_compilations=pre_compilations,
                    post_compilations=post_compilations,
                    cost_usd=round(cost_spent, 6),
                    section_components=section_components,
                    det_fallbacks=_det_fallbacks)
            try:
                part_prog, _pair_info = _dc_pair_baskets(
                    part_prog, pre_prog, pf2, pre_facts_env, only_ids=_mod_bids)
            except Exception as _exc:
                return _dc_fail(
                    "COMPILE_NOT_CLEAN",
                    [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                      "detail": f"basket pairing failed: {type(_exc).__name__}: {_exc}"}],
                    source="docs", locator_source=locator_source,
                    mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                    llm_calls=rounds_before + rounds_after,
                    proposer_calls_before=rounds_before,
                    proposer_calls_after=rounds_after,
                    pre_compilations=pre_compilations,
                    post_compilations=post_compilations,
                    cost_usd=round(cost_spent, 6),
                    section_components=section_components)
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
                return _dc_fail(
                    "COMPILE_NOT_CLEAN",
                    [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                      "detail": f"added-component remap failed: {type(_exc).__name__}: {_exc}"}],
                    source="docs", locator_source=locator_source,
                    mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                    llm_calls=rounds_before + rounds_after,
                    proposer_calls_before=rounds_before,
                    proposer_calls_after=rounds_after,
                    pre_compilations=pre_compilations,
                    post_compilations=post_compilations,
                    cost_usd=round(cost_spent, 6),
                    section_components=section_components)
            if _renames:
                attribution = {_renames.get(k, k): v
                               for k, v in attribution.items()}
                attribution_provenance = {_renames.get(k, k): v
                                          for k, v in attribution_provenance.items()}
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
                    return _dc_fail(
                        "COMPILE_NOT_CLEAN",
                        [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                          "detail": f"unpaired-basket drop failed: {type(_exc).__name__}: {_exc}"}],
                        source="docs", locator_source=locator_source,
                        mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                        llm_calls=rounds_before + rounds_after,
                        proposer_calls_before=rounds_before,
                        proposer_calls_after=rounds_after,
                        pre_compilations=pre_compilations,
                        post_compilations=post_compilations,
                        cost_usd=round(cost_spent, 6),
                        section_components=section_components)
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
                        return _dc_fail(
                            "COMPILE_NOT_CLEAN",
                            [{"code": "COMPILE_NOT_CLEAN", "side": "after",
                              "detail": f"added-field remap failed: {type(_exc).__name__}: {_exc}"}],
                            source="docs", locator_source=locator_source,
                            mutated_clauses=len(records), mutated_clause_ids=clause_ids,
                            llm_calls=rounds_before + rounds_after,
                            proposer_calls_before=rounds_before,
                            proposer_calls_after=rounds_after,
                            pre_compilations=pre_compilations,
                            post_compilations=post_compilations,
                            cost_usd=round(cost_spent, 6),
                            section_components=section_components)
                    _field_rename_map.update(_field_map)
                    pf2 = {_field_map.get(k, k): v for k, v in pf2.items()}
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

    # ---- splice: post = pre with only mutated components replaced ----
    post_prog, splice_info = _dc_splice(pre_prog, partials, deleted_records,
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
    # A1 join registration: attribute PRE components over ALL locator
    # clauses (old texts) + unchanged partition ids, so every partition
    # id resolves to its program components in the guard join.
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
    # Full locator envelope into the guard so its partition accounting
    # identity (checked == partition ∪ dropped) actually fires on this
    # path; caller-supplied envelopes pass through for tamper auditing.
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
