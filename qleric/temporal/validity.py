"""Bitemporal validity windows, grounding, corpus diff (split from qleric/temporal.py; see qleric/temporal/__init__.py)."""

from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import re
from typing import Any, Sequence

from .. import grounding
from ..corpus.types import CorpusGraph
from ..ingest.types import Document
from ..layout.graph import _canon_nid, build_graph
from ..layout.tree import build_tree, find_node_for_span, iter_nodes
from ..corpus.patches import _canon_sec_id, _extract_section_patches


TEMPORAL_VERSION = "1.0"

__all__ = [
    "TEMPORAL_VERSION",
    "TemporalRule",
    "normalize_as_of",
    "extract_validity",
    "polarity",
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
    Only domain-neutral cues live in this module; callers pass extra
    deal-room vocabulary via ``from_cues``/``to_cues``/``filed_cues``
    (regex strings, tried first).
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
    from ..corpus import build_corpus_graph

    if isinstance(corpus, dict):
        return build_corpus_graph(corpus)
    if isinstance(corpus, (list, tuple)):
        return build_corpus_graph(list(corpus))
    raise TypeError(f"expected CorpusGraph/dict/sequence, got {type(corpus).__name__}")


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




