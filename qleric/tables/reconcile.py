"""Cross-document table-to-table and table-to-prose restatement reconciliation.

Pure stdlib + internal ingest/tables/verify modules only. Zero LLM calls, zero ML deps,
zero domain vocabularies. Aligns row labels + period columns across sequential filings
with unit normalization, grounded cell provenance, and fail-closed Decision Gates.
"""
from dataclasses import dataclass, replace
import copy
import functools
import hashlib
import json
import math
import time
import re
from collections.abc import Mapping
from typing import Any, Sequence

from .. import grounding
from ..documents import Document, Page
from ..normalize.canonical import _extract_numeric
from .align import (
    align_renamed_rows, basis_compatible, clean_wrapped_label, detect_basis,
    extract_fact_tags, magnitude_class, normalize_stems, token_jaccard,
)
from .hierarchy import (
    _except_scope,
    _label_substantive_tokens,
    _norm_line,
    _parse_unit_match,
    _printed_interval,
    _printed_ulp,
    _rowset_jaccard,
    _all_table_boxes_by_page,
    _SCOPE_CUE_WORDS,
    _scope_tokens,
    _table_render_lines,
    _table_scope_fingerprint,
    tables_to_json,
)

_FN_TRAIL_RE = re.compile(r"(?:\s*(?:\(\s*[1-9a-h*†‡]\d?\s*\)|\[\s*[1-9a-h*†‡]\d?\s*\]|[*†‡¹²³⁴⁵⁶⁷⁸⁹]))+$")
_QUAL_ADJ_RE = re.compile(r"(?i)\b(?:restatement\s+adjustments?|adjustments?|variance|difference|change)\b")
_QUAL_PRIOR_RE = re.compile(r"(?i)\b(?:as\s+previously\s+reported|previously\s+reported|as\s+originally\s+reported|as\s+reported)\b")
_QUAL_RESTATED_RE = re.compile(r"(?i)\b(?:as\s+restated|restated|amended\s+and\s+restated|as\s+revised|revised)\b")
_QUAL_UNAUDITED_RE = re.compile(r"(?i)\b(?:unaudited|audited)\b")

_RESTATE_CUE_RE = re.compile(
    r"(?i)\b(?:restatement\s+of(?:\s+previously\s+issued)?|as\s+restated|"
    r"restated\s+(?:consolidated|financial|balances?|statements?|results?)|"
    r"correction\s+of\s+(?:an?\s+)?errors?|prior[- ]period\s+adjustment|"
    r"revision\s+of\s+prior|"
    r"amended\s+and\s+restated\s+(?:consolidated|financial|balances?|statements?|results?))\b"
)
# Cover/title lines must never grant restatement authority (a governance-only
# amendment cover reads "AMENDMENT NO. 1 TO ANNUAL REPORT" on
# page 1 of every table in single-page HTML parses).
_COVER_CUE_RE = re.compile(
    r"(?i)\b(?:amendment\s+no\.?\s*\d+\s+to\s+(?:annual|quarterly|current)|"
    r"(?:annual|quarterly)\s+report\s+on\s+form\s+10-[kq]/a|form\s+10-[kq]/a)\b"
)
_PAGE_COL_RE = re.compile(
    r"(?i)^\s*(?:page|page\s*no\.?|page\s*number|pg\.?)\s*(?:\([^)]{0,30}\))?\s*$"
)
# Leg 44.1 disclosed-explanation cues. Header/label forms are per-cell and
# loose; page forms require disclosure context so a bare stub label such as
# "Income from discontinued operations (25)" never grants authority.
_DRIFT_SPLIT_RE = re.compile(r"(?i)\b(?:stock|share)\s+split\b|\bsplit[-\s]adjusted\b")
_DRIFT_DISCONTINUED_RE = re.compile(r"(?i)\bdiscontinued\s+operations?\b")
_DRIFT_RECLASS_RE = re.compile(r"(?i)\b(?:reclassif\w*|recast\w*)\b")
_DRIFT_DISCONTINUED_PAGE_RE = re.compile(
    r"(?i)(?:\b(?:reclassif\w*|recast\w*|present\w*|report\w*|includ\w*|exclud\w*|mov\w*|separat\w*)[^.\n]{0,80}?\bdiscontinued\s+operations?\b"
    r"|\bdiscontinued\s+operations?\b[^.\n]{0,80}?\b(?:reclassif\w*|recast\w*|present\w*|report\w*|includ\w*|exclud\w*|separat\w*))")
_DRIFT_RECLASS_PAGE_RE = re.compile(
    r"(?i)(?:\b(?:prior|previous|certain|comparative)\b[^.\n]{0,100}?\b(?:reclassif\w*|recast\w*)\b"
    r"|\b(?:reclassif\w*|recast\w*)\b[^.\n]{0,100}?\b(?:prior|previous|comparative|conform\w*|presentation|current)\b)")

_QUARTER_RE = re.compile(r"(?i)\b(Q[1-4])\s*['’]?(20\d{2}|19\d{2}|\d{2})\b")
_YEAR_END_DATE_RE = re.compile(
    r"(?i)\b(?:(?:fiscal\s+)?(?:year|period)\s+ended\s+|as\s+of\s+|at\s+)?"
    r"(?:december|dec\.?)\s+31,?\s+(19\d{2}|20\d{2})\b"
)
_FY_YEAR_RE = re.compile(r"(?i)\b(?:fy|fiscal\s+year|fiscal)\s*['’]?(\d{2,4})\b")
_MONTH_DATE_RE = re.compile(
    r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2}),?\s+(19\d{2}|20\d{2})\b"
)
_BARE_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PAREN_QUAL_RE = re.compile(r"\([^)]{1,80}\)")
_NUM_CHECK_RE = re.compile(r"^-?\s*(?:\(\s*)?[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*(?:\))?\s*%?$")
_SPACE_PUNCT_RE = re.compile(r"[^a-z0-9]+")
_PROSE_SCALE_RE = re.compile(r"(?i)\b(thousand|million|billion)\b")

_MONTH_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

@dataclass(slots=True)
class TableCellClaim:
    """Grounded table line-item value normalized across period/scale units."""

    doc_index: int
    doc_id: str
    role: str
    page_number: int
    row_key: str
    row_label: str
    row_qualifier: str
    period_key: str
    col_header: str
    col_qualifier: str
    raw_value: str
    numeric_value: float
    scale_multiplier: float
    scaled_value: float
    verbatim: str
    bbox: tuple[float, ...]
    basis: str = "unknown"
    unit_kind: str = "unknown"
    filed_as_of: str = ""
    restatement_verbatim: str = ""
    # Leg 44.1 producer-preserved precision + scope fingerprint + section sign.
    half_ulp: float = 0.0
    table_title: str = ""
    scope_row_keys: tuple[str, ...] = ()
    scope_id: str = ""
    section_path: str = ""
    section_sign: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc_index,
            "doc_id": self.doc_id,
            "role": self.role,
            "page_number": self.page_number,
            "row_key": self.row_key,
            "row_label": self.row_label,
            "row_qualifier": self.row_qualifier,
            "period_key": self.period_key,
            "col_header": self.col_header,
            "raw": self.raw_value,
            "col_qualifier": self.col_qualifier,
            "raw_value": self.raw_value,
            "numeric_value": self.numeric_value,
            "scale_multiplier": self.scale_multiplier,
            "scaled_value": self.scaled_value,
            "basis": self.basis,
            "unit_kind": self.unit_kind,
            "filed_as_of": self.filed_as_of,
            "verbatim": self.verbatim,
            "bbox": list(self.bbox),
            "restatement_verbatim": self.restatement_verbatim,
            "half_ulp": self.half_ulp,
            "ulp": 2.0 * self.half_ulp if self.half_ulp else 0.0,
            "table_title": self.table_title,
            "scope_row_keys": list(self.scope_row_keys),
            "scope_id": self.scope_id,
            "section_path": self.section_path,
            "section_sign": self.section_sign,
            "normalized_value": (-self.scaled_value if self.section_sign < 0 else self.scaled_value),
        }

@functools.lru_cache(maxsize=8192)
@functools.lru_cache(maxsize=8192)
def _canon_row_key(label: str) -> tuple[str, str]:
    s = clean_wrapped_label(label)
    s = _FN_TRAIL_RE.sub("", s).strip()
    qual = ""
    if _QUAL_PRIOR_RE.search(s):
        qual = "prior_reported"
        s = _QUAL_PRIOR_RE.sub("", s)
    elif _QUAL_RESTATED_RE.search(s):
        qual = "restated"
        s = _QUAL_RESTATED_RE.sub("", s)
    elif _QUAL_UNAUDITED_RE.search(s):
        s = _QUAL_UNAUDITED_RE.sub("", s)
    s = _PAREN_QUAL_RE.sub(lambda m: "" if not any(ch.isalnum() for ch in m.group(0)[1:-1]) else m.group(0), s)
    s = s.replace("&", " and ")
    key = _SPACE_PUNCT_RE.sub(" ", s.lower()).strip()
    return key, qual

_SLASH_JOIN_RE = re.compile(r"\s*/\s*")
_JUNK_PERIOD_TOKS = frozenset({
    "as", "of", "at", "for", "the", "a", "an", "to", "in", "on", "by",
    "from", "through", "year", "ended", "period", "december", "dec",
    "january", "jan", "february", "feb", "march", "mar", "april", "apr",
    "may", "june", "jun", "july", "jul", "august", "aug", "september",
    "sep", "sept", "october", "oct", "november", "nov",
})

@functools.lru_cache(maxsize=8192)
def _parse_col_period_and_qual(header: str) -> tuple[str, str, float | None]:
    raw = " ".join((header or "").split()).strip()
    if not raw: return "", "", None
    if _PAGE_COL_RE.match(raw):
        # TOC "Page" columns are navigation, never fiscal periods (TSLA
        # "Item 10 .. 93 -> 1" fake restatements came from these).
        return "", "", None
    # Multi-row headers arrive joined per segment ("As / Previously /
    # Reported", "December 31, / 2024"). Flatten the joins first so
    # qualifier phrases and month/day/year dates match contiguously;
    # otherwise "As / Restated" survives stripping as the junk period
    # "as" and outranks the true column downstream.
    flat = _SLASH_JOIN_RE.sub(" ", raw)
    qual = ""
    if _QUAL_ADJ_RE.search(flat):
        qual = "adjustment"
    elif _QUAL_PRIOR_RE.search(flat):
        qual = "prior_reported"
    elif _QUAL_RESTATED_RE.search(flat):
        qual = "restated"

    col_unit = _parse_unit_match(flat)
    col_mult = float(col_unit["multiplier"]) if col_unit and col_unit.get("multiplier") else None

    cleaned = _QUAL_PRIOR_RE.sub("", flat)
    cleaned = _QUAL_RESTATED_RE.sub("", cleaned)
    cleaned = _QUAL_ADJ_RE.sub("", cleaned)
    cleaned = _QUAL_UNAUDITED_RE.sub("", cleaned)
    cleaned = _PAREN_QUAL_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ,:;-")

    m_q = _QUARTER_RE.search(flat)
    if m_q:
        yr = m_q.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{m_q.group(1).lower()} {yr}", qual, col_mult

    m_ye = _YEAR_END_DATE_RE.search(flat)
    if m_ye: return m_ye.group(1), qual, col_mult

    m_fy = _FY_YEAR_RE.search(flat)
    if m_fy:
        yr = m_fy.group(1)
        if len(yr) == 2:
            yr = f"20{yr}"
        return yr, qual, col_mult

    m_mdy = _MONTH_DATE_RE.search(flat)
    if m_mdy:
        mo = _MONTH_NUM.get(m_mdy.group(1).lower().rstrip("."))
        dy, yr = int(m_mdy.group(2)), m_mdy.group(3)
        if mo == 12 and dy == 31: return yr, qual, col_mult
        if mo: return f"{yr}-{mo:02d}-{dy:02d}", qual, col_mult

    m_yr = _BARE_YEAR_RE.search(cleaned or flat)
    if m_yr: return m_yr.group(1), qual, col_mult

    # Qualifier-only headers ("As Restated", "As Previously Reported")
    # strip to nothing: no date token remains, so no period claim.
    toks = [t for t in _SPACE_PUNCT_RE.sub(" ", cleaned.lower()).split() if t]
    if not toks: return "", qual, col_mult
    alpha = [t for t in toks if t.isalpha()]
    has_year = any(_BARE_YEAR_RE.fullmatch(t) for t in toks)
    if alpha and not has_year and all(t in _JUNK_PERIOD_TOKS for t in alpha):
        return "", qual, col_mult
    if len(toks) == 1 and toks[0].isalpha() and len(toks[0]) <= 3:
        return "", qual, col_mult
    return " ".join(toks), qual, col_mult

@functools.lru_cache(maxsize=16384)
def _parse_table_number(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s or s in ("-", "—", "–", "--", "N/A", "n/a", "nil"): return None
    # Fast path for unambiguous clean numeric cells (never short parenthesized
    # footnote markers like "(8)" or scientific notation / underscores).
    _c0 = s[0]
    if ("0" <= _c0 <= "9" or _c0 in "$-") and "e" not in s and "E" not in s and "_" not in s and "(" not in s:
        _t = s.replace(",", "").replace("$", "").strip()
        if _t and _t[-1] != "%":
            try:
                _fv = float(_t)
                if math.isfinite(_fv):
                    return _fv
            except ValueError:
                pass
    s = " ".join(s.split()).strip()
    if not s or s in ("-", "—", "–", "--", "N/A", "n/a", "nil"): return None
    s = _FN_TRAIL_RE.sub("", s).strip()
    neg = False
    t = s
    # Peel outer currency/paren layers in any filing order:
    # (18,400) ($18,400) $(18,400) -$1,200 ( 18,400 )%(trailing % kept for check)
    for _ in range(3):
        t = t.strip()
        if t[:1] in "$€£¥":
            t = t[1:].strip()
            continue
        if t.startswith("(") and t.endswith(")"):
            neg = True
            t = t[1:-1].strip()
            continue
        break
    if t[:1] == "-":
        neg = True
        t = t[1:].strip()
        if t[:1] in "$€£¥":
            t = t[1:].strip()
    elif t[:1] == "+":
        t = t[1:].strip()
    if not _NUM_CHECK_RE.match(t): return None
    val = _extract_numeric(t)
    if val is None: return None
    if neg and val > 0:
        val = -val
    return float(val)


_PER_SHARE_RE = re.compile(
    r"(?i)\b(?:per\s+(?:common\s+)?share|per\s+ads|earnings\s+per\s+share|"
    r"diluted\s+per|basic\s+per)\b|\beps\b")
_SHARES_COUNT_RE = re.compile(
    r"(?i)\b(?:shares?\s+outstanding|weighted[-\s]?average\s+shares?|"
    r"number\s+of\s+shares?|shares?\s+(?:issued|used)|"
    r"common\s+shares?\s+outstanding)\b")
_SHARE_AMBIG_RE = re.compile(r"(?i)\bshares?\b|\bweighted\b")


_PCT_SIGNAL_RE = re.compile(r"(?i)\b(?:margin|rate|yield|percentage|percent|bps|basis\s+points)\b")


def _printed_half_ulp(raw_value: Any, scale_multiplier: Any) -> float:
    """Half of one unit in the last printed place, in scaled-value units.

    Delegates to hierarchy ``_printed_ulp`` (Leg 44 spine helper):
    "2.45" -> 0.005 at scale 1; "1,000" at scale 1e6 -> 500,000.
    """
    try:
        scale = abs(float(scale_multiplier or 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    return _printed_ulp(str(raw_value or ""), scale) * 0.5


def _scope_id(title: str, row_keys: Sequence[str]) -> str:
    """Deterministic fingerprint id for one subtable scope."""
    payload = f"{' '.join(str(title or '').lower().split())}|{','.join(sorted(row_keys or ()))}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _scope_decisively_differs(row_keys_a: Sequence[str], row_keys_b: Sequence[str]) -> bool:
    """True only when two subtable row-sets are mutually non-subset and dissimilar.

    Used solely to preserve a second same-label claim within one filing:
    subset reprints (summary vs full table) keep legacy dedup, while a
    disjoint-scope table (low overlap, neither side contained) survives.
    """
    a = set(row_keys_a or ())
    b = set(row_keys_b or ())
    if not a or not b or a == b:
        return False
    if a <= b or b <= a:
        return False
    return len(a & b) / len(a | b) < 0.5


_RATIO_WORD_RE = re.compile(r"(?i)\bratio\b")
_PERCENT_WORD_RE = re.compile(r"(?i)\bpercent(?:age)?\b")


@functools.lru_cache(maxsize=8192)
def _row_unit_kind(label: str, col_header: str = "", except_scope: str = "") -> str:
    """Classify one row: currency|per_share|percent|ratio|shares|unknown (E3).

    Under a percent/ratio except-caption, margin/rate/yield rows without a
    currency marker are percent rows (e.g. "Gross Margin" 38.5 under
    "(in thousands, except percentages and ratios)" stays 38.5, never x1000).
    Percent values keep their stated points (38.5 means 38.5%).
    """
    lab = label or ""
    low = lab.lower()
    col_low = (col_header or "").lower()
    if "per" in low or "eps" in low or "per" in col_low or "eps" in col_low:
        if _PER_SHARE_RE.search(f"{lab} {col_header or ''}"):
            return "per_share"
    if "ratio" in low and _RATIO_WORD_RE.search(lab):
        return "ratio"
    if "%" in lab or ("percent" in low and _PERCENT_WORD_RE.search(lab)):
        return "percent"
    if except_scope in ("percent", "ratio", "mixed") and _PCT_SIGNAL_RE.search(lab) \
            and "$" not in lab and "dollar" not in low:
        return "percent"
    if "share" in low or "stock" in low or "unit" in low or "weighted" in low:
        if _SHARES_COUNT_RE.search(lab):
            return "shares"
        if _SHARE_AMBIG_RE.search(lab):
            return "unknown"
    return "currency"


@functools.lru_cache(maxsize=8192)
def _row_multiplier(unit_kind: str, label: str, col_mult: float | None,
                    tbl_scale: float, except_scope: str) -> float:
    """Row-level unit override (E3): excepted classes never inherit tbl_scale."""
    if unit_kind == "per_share":
        parsed = _parse_unit_match(label or "")
        return float(parsed["multiplier"]) if parsed and parsed.get("multiplier") else 1.0
    if unit_kind == "percent":
        if col_mult is not None and col_mult <= 0.01:
            return float(col_mult)
        return float(tbl_scale) if tbl_scale <= 0.01 else 1.0
    if unit_kind == "ratio":
        return 1.0
    if unit_kind == "shares" and except_scope:
        parsed = _parse_unit_match(label or "")
        return float(parsed["multiplier"]) if parsed and parsed.get("multiplier") else 1.0
    return float(col_mult) if col_mult is not None else float(tbl_scale)


def _table_except_scope(tbl: dict[str, Any]) -> str:
    scale_unit = tbl.get("scale_unit") or {}
    if isinstance(scale_unit, dict) and scale_unit.get("except_scope"):
        return str(scale_unit["except_scope"])
    probes = [str(scale_unit.get("raw") or "") if isinstance(scale_unit, dict) else "",
              str(tbl.get("continued_caption") or "")]
    probes.extend(str(c or "") for c in (tbl.get("columns") or [])[:4])
    for p in probes:
        sc = _except_scope(p)
        if sc:
            return sc
        parsed = _parse_unit_match(p)
        if parsed and parsed.get("except_scope"):
            return str(parsed["except_scope"])
    return ""

@functools.lru_cache(maxsize=8192)
def _is_unit_caption_label(label: str) -> bool:
    """True when a stub is only a scale caption, e.g. HOOD-style
    ``(in millions, except share and per share data)`` leaked as a body row.
    Such rows carry year numbers as fake values and must never become claims.
    A real line item keeps alphabetic content outside the caption phrase.
    """
    parsed = _parse_unit_match(label or "")
    if not parsed:
        return False
    rest = (label or "").replace(str(parsed.get("raw") or ""), "")
    return not any(ch.isalpha() for ch in rest)

def _page_lines(pg: Any, cache: dict[int, list[str]] | None) -> list[str]:
    """Stripped page lines, optionally memoised in a caller-owned cache."""
    if cache is not None and pg.number in cache:
        return cache[pg.number]
    lines = [ln.strip() for ln in (pg.text or "").splitlines()]
    if cache is not None:
        cache[pg.number] = lines
    return lines


# Mathematically necessary lowercase substrings for cue regexes: avoids
# scanning 300KB of page text with (?i) multi-branch regexes on pages that
# contain zero matching root words (100% sound superset; zero FNs possible).
_CUE_SUBSTR_HINTS: dict[str, tuple[str, ...]] = {
    _RESTATE_CUE_RE.pattern: ("restatement", "restated", "correction", "adjustment", "revision"),
}


def _find_page_cue(doc: Document, page_numbers: Sequence[int], pattern: re.Pattern[str],
                   anchor: str = "", lines_cache: dict[int, list[str]] | None = None,
                   cue_index_cache: dict[tuple[Any, ...], Any] | None = None,
                   pages_by_num: dict[int, Any] | None = None) -> str:
    pg_map = pages_by_num if pages_by_num is not None else {p.number: p for p in doc.pages}
    _hints = _CUE_SUBSTR_HINTS.get(pattern.pattern)
    # Leg 40 E1: cue authority is statement-scoped — only pages of the
    # table being extracted count (no page-1 fallback for later tables).
    # Cover/title lines never count. On giant single-page parses (HTML
    # filings flattened to one page) the cue must also sit near the table
    # anchor, otherwise every table in the filing inherits it.
    # cue_index_cache (caller-owned) memoises per-page lowered lines and
    # cue-matching line indexes so repeated per-table window scans over a
    # shared page do not re-run regex/lower per line (identical results).
    check_nums = list(dict.fromkeys(page_numbers))
    for pn in check_nums:
        pg = pg_map.get(pn)
        if pg is None: continue
        if cue_index_cache is not None:
            _ckey = (pn, pattern.pattern)
            cand_lines = cue_index_cache.get(_ckey)
            if cand_lines is None:
                _pt = pg.text or ""
                if not _pt:
                    cue_index_cache[_ckey] = ()
                    continue
                if _hints is not None:
                    _pt_low = cue_index_cache.get((pn, "_low"))
                    if _pt_low is None:
                        _pt_low = _pt.lower()
                        cue_index_cache[(pn, "_low")] = _pt_low
                    if not any(h in _pt_low for h in _hints):
                        cue_index_cache[_ckey] = ()
                        continue
                if pattern.search(_pt) is None:
                    cue_index_cache[_ckey] = ()
                    continue
                lines = _page_lines(pg, lines_cache)
                cand_lines = [(i, ln) for i, ln in enumerate(lines)
                              if len(ln) >= 6 and pattern.search(ln)
                              and not _COVER_CUE_RE.search(ln)]
                cue_index_cache[_ckey] = cand_lines
            if not cand_lines:
                continue
            lines = _page_lines(pg, lines_cache)
            lo, hi = 0, len(lines)
            if anchor and len(lines) > 300:
                _anchor_l = anchor.lower()
                _lk = (pn, "")
                lowered = cue_index_cache.get(_lk)
                if lowered is None:
                    lowered = [ln.lower() for ln in lines]
                    cue_index_cache[_lk] = lowered
                a = next((i for i, ll in enumerate(lowered) if _anchor_l in ll), None)
                if a is None: continue
                lo, hi = max(0, a - 120), min(len(lines), a + 121)
            for idx, ln in cand_lines:
                if idx < lo or idx >= hi: continue
                if len(ln) <= 200:
                    return ln
                cand = ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand
            continue
        _pt = pg.text or ""
        if not _pt:
            continue
        if _hints is not None:
            _pt_low = _pt.lower()
            if not any(h in _pt_low for h in _hints):
                continue
        if pattern.search(_pt) is None:
            continue
        lines = _page_lines(pg, lines_cache)
        lo, hi = 0, len(lines)
        if anchor and len(lines) > 300:
            _anchor_l = anchor.lower()
            a = next((i for i, ln in enumerate(lines)
                      if _anchor_l in ln.lower()), None)
            if a is None: continue
            lo, hi = max(0, a - 120), min(len(lines), a + 121)
        for idx in range(lo, hi):
            ln = lines[idx]
            if len(ln) < 6 or not pattern.search(ln): continue
            if _COVER_CUE_RE.search(ln): continue
            # Untruncated lines are page-derived: exact locate trivially
            # succeeds, so skip the per-call haystack search (perf only).
            if len(ln) <= 200:
                return ln
            cand = ln[:200].rsplit(" ", 1)[0].strip()
            if grounding.locate(cand, [pg], exact=True): return cand
    return ""


def _find_page_restatement_cue(doc: Document, page_numbers: Sequence[int],
                               anchor: str = "",
                               lines_cache: dict[int, list[str]] | None = None,
                               cue_index_cache: dict[tuple[Any, ...], Any] | None = None,
                               pages_by_num: dict[int, Any] | None = None) -> str:
    return _find_page_cue(doc, page_numbers, _RESTATE_CUE_RE, anchor=anchor,
                          lines_cache=lines_cache, cue_index_cache=cue_index_cache,
                          pages_by_num=pages_by_num)


def _ground_cell_verbatim(doc: Document, page_num: int, label: str, raw_val: str,
                          lines_cache: dict[int, list[str]] | None = None,
                          val_index: dict[tuple[int, str], list[str]] | None = None,
                          toks_cache: dict[str, list[str]] | None = None,
                          pages_by_num: dict[int, Any] | None = None) -> str | None:
    pg = pages_by_num.get(page_num) if pages_by_num is not None else next(
        (p for p in doc.pages if p.number == page_num), None)
    search_pages = [pg] if pg is not None else doc.pages
    rv = " ".join((raw_val or "").split()).strip()
    lbl = " ".join((label or "").split()).strip()
    if not rv: return None

    # Prefer the exact rendered table line containing all significant label tokens and value
    if pg is not None and pg.text and rv in pg.text:
        if toks_cache is not None and lbl in toks_cache:
            lbl_toks = toks_cache[lbl]
        else:
            lbl_toks = [w for w in _SPACE_PUNCT_RE.sub(" ", lbl.lower()).split() if len(w) >= 3][:3]
            if toks_cache is not None:
                toks_cache[lbl] = lbl_toks
        _vkey2 = (pg.number, rv)
        if val_index is not None and _vkey2 in val_index:
            lines_with_val = val_index[_vkey2]
        else:
            lines_with_val = [ln for ln in _page_lines(pg, lines_cache) if ln and rv in ln]
            if val_index is not None:
                val_index[_vkey2] = lines_with_val
        for ln in lines_with_val:
            low_ln = ln.lower()
            if lbl_toks and all(tk in low_ln for tk in lbl_toks):
                # Page-derived untruncated lines pass exact locate trivially.
                if len(ln) <= 200:
                    return ln
                cand = ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand
        for ln in lines_with_val:
            low_ln = ln.lower()
            if not lbl_toks or any(tk in low_ln for tk in lbl_toks):
                if len(ln) <= 200:
                    return ln
                cand = ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand

    # Fallback: combined label + value or bare raw value exact on page
    for probe in (f"{lbl} {rv}", rv):
        if probe and grounding.locate(probe, search_pages, exact=True): return probe
    if pg is not None and search_pages is not doc.pages:
        if grounding.locate(rv, doc.pages, exact=True): return rv
    return None

def _extract_table_claims_report(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
    filed_as_of: str = "",
    tbls: Sequence[dict[str, Any]] | None = None,
    fast_verbatim: bool = False,
) -> tuple[list[TableCellClaim], list[dict[str, Any]], int]:
    """Extract claims plus (unit-ambiguous skips, multi-page duplicate count).

    ``tbls`` optionally supplies precomputed ``tables_to_json(doc)`` output
    (caller-owned, never module-cached); extraction reads tbl dicts only.
    """
    claims: list[TableCellClaim] = []
    ambiguous: list[dict[str, Any]] = []
    duplicates = 0
    if tbls is None:
        tbls = tables_to_json(doc)
    if not tbls: return claims, ambiguous, duplicates
    scope_buckets: dict[tuple[str, str, str], list[list[Any]]] = {}
    _lines_cache: dict[int, list[str]] = {}
    _verb_cache: dict[tuple[int, str, str], str | None] = {}
    _val_index: dict[tuple[int, str], list[str]] = {}
    _pages_by_num = {p.number: p for p in doc.pages}
    # Caller-owned memoisation of pure per-string/per-cell helpers (identical
    # outputs, no coverage change): labels/headers/values repeat across the
    # many tables of a filing, so re-deriving regex parses per cell dominates.
    _canon_cache: dict[str, tuple[str, str]] = {}
    _basis_cache: dict[str, str] = {}
    _num_cache: dict[str, float | None] = {}
    _unit_cache: dict[tuple[str, str, str], str] = {}
    _colparse_cache: dict[str, tuple[str, str, float | None]] = {}
    _cap_cache: dict[str, bool] = {}
    _toks_cache: dict[str, list[str]] = {}
    _cue_index_cache: dict[tuple[Any, ...], Any] = {}

    def _canon(lbl: str) -> tuple[str, str]:
        hit = _canon_cache.get(lbl)
        if hit is None:
            hit = _canon_row_key(lbl)
            _canon_cache[lbl] = hit
        return hit

    def _basis_of(lbl: str) -> str:
        hit = _basis_cache.get(lbl)
        if hit is None:
            hit = detect_basis(lbl)
            _basis_cache[lbl] = hit
        return hit

    def _num(raw: str) -> float | None:
        if raw in _num_cache:
            return _num_cache[raw]
        v = _parse_table_number(raw)
        _num_cache[raw] = v
        return v

    def _is_cap(lbl: str) -> bool:
        hit = _cap_cache.get(lbl)
        if hit is None:
            hit = _is_unit_caption_label(lbl)
            _cap_cache[lbl] = hit
        return hit

    for tbl in tbls:
        col_keys = list(tbl.get("columns") or [])
        parsed_cols: dict[str, tuple[str, str, float | None]] = {}
        active_col_keys: list[str] = []
        for ck in col_keys[1:]:
            _pc = _colparse_cache.get(ck)
            if _pc is None:
                _pc = _parse_col_period_and_qual(ck)
                _colparse_cache[ck] = _pc
            parsed_cols[ck] = _pc
            if _pc[0] and _pc[1] != "adjustment":
                active_col_keys.append(ck)
        if not active_col_keys:
            continue
        pages = list(tbl.get("pages") or [])
        tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
        except_scope = _table_except_scope(tbl)
        _anchor = next((str(r.get("label") or "").strip()
                        for r in (tbl.get("rows") or [])
                        if str(r.get("label") or "").strip()), "")
        cue = _find_page_restatement_cue(doc, pages, anchor=_anchor, lines_cache=_lines_cache,
                                         cue_index_cache=_cue_index_cache,
                                         pages_by_num=_pages_by_num)
        cont_cap = str(tbl.get("continued_caption") or "").strip()
        if not cue and cont_cap and _RESTATE_CUE_RE.search(cont_cap):
            if grounding.locate(cont_cap, doc.pages, exact=True):
                cue = cont_cap

        # Leg 44.1 per-subtable scope fingerprint + section sign convention,
        # computed once per table (cached on claims, never rescanned per pair).
        rows_list = list(tbl.get("rows") or [])

        def _sub_idx(r: dict[str, Any]) -> int:
            v = r.get("subtable_index")
            if isinstance(v, int):
                return v
            if not v:
                return 0
            try:
                return int(v)
            except (TypeError, ValueError):
                return 0

        _col_meta = [
            (ck, parsed_cols[ck][0], parsed_cols[ck][1], parsed_cols[ck][2],
             _basis_of(ck) == "non_gaap" and not _DRIFT_SPLIT_RE.search(ck))
            for ck in active_col_keys
        ]
        _tbl_has_scale = bool((tbl.get("scale_unit") or {}).get("multiplier"))

        _sub_title: dict[int, str] = {}
        for _st in tbl.get("subtables") or []:
            try:
                _sub_title[int(_st.get("index", 0) or 0)] = str(_st.get("title") or "").strip()
            except (TypeError, ValueError, AttributeError):
                continue
        _sub_seen: dict[int, set[str]] = {}
        _row_prep: list[tuple[str, str, str, bool, int, bool, str]] = []
        _cur_section = ""
        _cur_sub: int | None = None
        for _r in rows_list:
            _sub = _sub_idx(_r)
            if _cur_sub is None or _sub != _cur_sub:
                _cur_section = ""
                _cur_sub = _sub
            _kind = str(_r.get("kind") or "")
            _lbl = str(_r.get("label") or "").strip()
            if _kind == "section":
                _cur_section = _lbl
            _rk0, _rq0 = _canon(_lbl)
            _cap0 = _is_cap(_lbl) if _rk0 else False
            if _rk0 and not _cap0:
                _sub_seen.setdefault(_sub, set()).add(_rk0)
            _row_prep.append((_lbl, _rk0, _rq0, _cap0, _sub, _kind == "data", _cur_section))
        _scope_by_sub: dict[int, tuple[str, tuple[str, ...], frozenset[str], str]] = {}
        for _sub, _rks_set in _sub_seen.items():
            _rks = tuple(sorted(_rks_set))
            _ttl = _sub_title.get(_sub) or cont_cap
            _scope_by_sub[_sub] = (_ttl, _rks, frozenset(_rks_set), _scope_id(_ttl, _rks))
        _sec_counts: dict[tuple[int, str, str], list[int]] = {}
        for _i, _r in enumerate(rows_list):
            _lbl_i, _rk_i, _rq_i, _cap_i, _sub_i, _is_data_i, _sec = _row_prep[_i]
            if not _is_data_i or not _sec:
                continue
            _vals = _r.get("values") or {}
            for _ck in active_col_keys:
                _rv = _vals.get(_ck)
                if not _rv:
                    continue
                _n = _parse_table_number(str(_rv))
                if not _n:
                    continue
                _c = _sec_counts.setdefault((_sub_i, _sec, _ck), [0, 0])
                if _n < 0:
                    _c[1] += 1
                else:
                    _c[0] += 1

        def _section_sign(_sub: int, _sec: str, _ck: str) -> int:
            if not _sec:
                return 1
            _pos, _neg = _sec_counts.get((_sub, _sec, _ck), (0, 0))
            if _neg and not _pos:
                return -1
            if _pos and not _neg:
                return 1
            return 0

        _default_pg = pages[0] if pages else 1
        for _row_idx, row in enumerate(rows_list):
            raw_label, row_key, row_qual, _cap_row, _sub, _is_data, _sec_path = _row_prep[_row_idx]
            if not row_key or _cap_row: continue
            pg_num = int(row.get("page_number") or _default_pg)
            values = row.get("values") or {}
            bboxes = row.get("bboxes") or {}
            basis = _basis_of(raw_label)

            _ttl, _srks, _srks_fset, _sid = _scope_by_sub.get(_sub, (cont_cap, (), frozenset(), ""))
            if not _is_data:
                _sec_path = ""
            _pg_obj = _pages_by_num.get(pg_num) if fast_verbatim else None
            _pg_text = (_pg_obj.text or "") if _pg_obj is not None else ""

            for ck, p_key, col_qual, col_mult, _col_ng in _col_meta:
                raw_v = str(values.get(ck) or "").strip()
                if not raw_v: continue
                num = _parse_table_number(raw_v)
                if num is None: continue
                _ukey = (raw_label, ck, except_scope)
                unit_kind = _unit_cache.get(_ukey)
                if unit_kind is None:
                    unit_kind = _row_unit_kind(raw_label, ck, except_scope)
                    _unit_cache[_ukey] = unit_kind
                if unit_kind == "currency" and raw_v.endswith("%"):
                    # Percent signal in the cell itself (e.g. BILL margin
                    # tables "77%") when label/caption are silent (20639 seam).
                    unit_kind = "percent"
                if unit_kind == "unknown" and except_scope:
                    # Leg 40 E3 fail-closed: ambiguous row under an
                    # except-caption is skipped, never guess-scaled.
                    ambiguous.append({
                        "doc_id": doc_id, "row_label": raw_label,
                        "period_key": p_key, "col_header": ck,
                        "except_scope": except_scope,
                        "reason": "ambiguous_unit_under_except_caption",
                    })
                    continue
                mult = _row_multiplier(unit_kind, raw_label, col_mult, tbl_scale, except_scope)
                scaled = num * mult
                dedup_key = (row_key, p_key, col_qual)
                if fast_verbatim and _pg_text and raw_v in _pg_text:
                    verb = raw_v
                else:
                    _vkey = (pg_num, raw_label, raw_v)
                    if _vkey not in _verb_cache:
                        _verb_cache[_vkey] = _ground_cell_verbatim(
                            doc, pg_num, raw_label, raw_v, lines_cache=_lines_cache,
                            val_index=_val_index, toks_cache=_toks_cache,
                            pages_by_num=_pages_by_num)
                    verb = _verb_cache[_vkey]
                if not verb: continue
                _bb_raw = bboxes.get(ck)
                cb = tuple(_bb_raw) if _bb_raw else ()
                row_basis = "non_gaap" if (basis == "unknown" and _col_ng) else basis
                _sec_sign = _section_sign(_sub, _sec_path, ck) if _is_data else 1
                new_claim = TableCellClaim(
                    doc_index=doc_index,
                    doc_id=doc_id,
                    role=role,
                    page_number=pg_num,
                    row_key=row_key,
                    row_label=raw_label,
                    row_qualifier=row_qual,
                    period_key=p_key,
                    col_header=ck,
                    col_qualifier=col_qual,
                    raw_value=raw_v,
                    numeric_value=num,
                    scale_multiplier=mult,
                    scaled_value=scaled,
                    verbatim=verb,
                    bbox=cb,
                    basis=row_basis,
                    unit_kind=unit_kind,
                    filed_as_of=filed_as_of or "",
                    restatement_verbatim=cue,
                    half_ulp=_printed_ulp(raw_v, mult) * 0.5,
                    table_title=_ttl,
                    scope_row_keys=_srks,
                    scope_id=_sid,
                    section_path=_sec_path,
                    section_sign=_sec_sign,
                )
                # Within-doc duplicate (MD&A summary reprint vs the audited
                # statement): first occurrence wins, EXCEPT an explicitly
                # scaled reprint of the identical stated figure replaces an
                # unscaled capture (AXON 454,844 MD&A no-banner vs balance
                # sheet "(in thousands)" -> false 1000x restatement).
                explicit_scale = bool(col_mult is not None or _tbl_has_scale)
                # Scope-aware dedup (44.1): a second same-label claim survives
                # only when its subtable scope decisively differs; subset
                # reprints keep the legacy scaled-reprint replacement above.
                _bucket_list = scope_buckets.setdefault(dedup_key, [])
                _target = None
                for _b in _bucket_list:
                    _bset = _b[0]
                    if (not _srks_fset or not _bset or _srks_fset == _bset
                            or _srks_fset <= _bset or _bset <= _srks_fset
                            or len(_srks_fset & _bset) / len(_srks_fset | _bset) >= 0.5):
                        _target = _b
                        break
                if _target is not None:
                    duplicates += 1
                    _pe, _pidx = _target[1], _target[2]
                    if explicit_scale and not _pe and _nums_close(
                            num, claims[_pidx].numeric_value, 0.01, 1e-9):
                        claims[_pidx] = new_claim
                        _target[1] = True
                    continue
                _bucket_list.append([_srks_fset, explicit_scale, len(claims)])
                claims.append(new_claim)
    return claims, ambiguous, duplicates


def extract_table_claims(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
    filed_as_of: str = "",
    tbls: Sequence[dict[str, Any]] | None = None,
) -> list[TableCellClaim]:
    """Extract normalized, grounded table line-item claims from one document at $0."""
    claims, _amb, _dup = _extract_table_claims_report(
        doc, doc_id, doc_index=doc_index, role=role, filed_as_of=filed_as_of, tbls=tbls)
    return claims

def _normalize_doc_inputs(
    docs: dict[str, Document] | Sequence[Any],
    doc_ids: Sequence[str] | None,
    roles: Sequence[str | None] | None,
) -> list[tuple[str, Document, str]]:
    out: list[tuple[str, Document, str]] = []
    if isinstance(docs, dict):
        items = list(docs.items())
        for i, (did, doc) in enumerate(items):
            rl = roles[i] if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            out.append((str(did), doc, str(rl)))
        return out

    for i, entry in enumerate(docs):
        if isinstance(entry, tuple):
            did = str(entry[0])
            doc = entry[1]
            rl = str(entry[2]) if len(entry) >= 3 and entry[2] else (
                roles[i] if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            )
            out.append((did, doc, rl))
        else:
            did = str(doc_ids[i]) if (doc_ids and i < len(doc_ids)) else f"doc_{i}"
            rl = str(roles[i]) if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            out.append((did, entry, rl))
    return out

def _nums_close(a: float, b: float, tol: float, rel_tol: float) -> bool:
    limit = max(tol, rel_tol * max(abs(a), abs(b)))
    return abs(a - b) <= limit

def _pure_scale_same(a: Any, b: Any, tol: float, rel_tol: float) -> bool:
    """Identical stated digits differing only by presentation scale.

    A filing that re-presents the same figure in thousands instead of
    dollars has not restated it (AXON 454,844 at x1 vs x1000). Economically
    unchanged; never a restatement/drift transition on its own.
    """
    am, bm = float(getattr(a, "scale_multiplier", 1.0) or 1.0), float(getattr(b, "scale_multiplier", 1.0) or 1.0)
    if am <= 0 or bm <= 0 or am == bm:
        return False
    if not _nums_close(float(a.numeric_value), float(b.numeric_value), tol, rel_tol):
        return False
    return _nums_close(float(a.scaled_value) * (bm / am), float(b.scaled_value), tol, rel_tol)

def _doc_filed_as_of(doc: Any, override: Any) -> str:
    if override:
        return str(override).strip()
    meta = getattr(doc, "meta", None)
    if isinstance(meta, dict):
        for k in ("filed_as_of", "filed_date", "filing_date"):
            if meta.get(k):
                return str(meta[k]).strip()
    return ""


def _collect_filing_claims(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
    fast_verbatim: bool = False,
) -> tuple[list[tuple[str, Document, str]], list[str], bool, list[TableCellClaim], list[dict[str, Any]], int]:
    """Normalize the filing sequence, correct order by filed date, extract claims.

    Shared by ``reconcile_tables`` and ``scan_comparative_drift`` so both see
    identical ordering (E2) and claim extraction. Returns entries in series
    order (doc_index follows this order), per-doc filed dates, the
    order-corrected flag, all claims, unit-ambiguous items, duplicate count.
    ``tbls_by_id`` optionally maps ``id(doc)`` to precomputed
    ``tables_to_json(doc)`` output (caller-owned, no module cache); scan
    code reads tbl dicts without mutating them, so reuse across scans of
    the same doc object is safe.
    """
    entries = _normalize_doc_inputs(docs, doc_ids, roles)

    def _filed_override(idx: int, did: str) -> str | None:
        # Mapping form keys by resolved doc_id; sequence form indexes input order.
        if filed_as_of is None:
            return None
        if isinstance(filed_as_of, Mapping):
            v = filed_as_of.get(did)
            return str(v) if v else None
        return filed_as_of[idx] if idx < len(filed_as_of) else None

    filed_list = [
        _doc_filed_as_of(doc, _filed_override(i, did))
        for i, (did, doc, _rl) in enumerate(entries)
    ]
    order_corrected = False
    dated = [d for d in filed_list if d]
    if len(dated) >= 2 and dated != sorted(dated):
        paired = sorted(enumerate(entries), key=lambda p: (filed_list[p[0]] or "9999", p[0]))
        entries = [e for _i, e in paired]
        filed_list = [filed_list[i] for i, _e in paired]
        order_corrected = True
    all_claims: list[TableCellClaim] = []
    unit_ambiguous_items: list[dict[str, Any]] = []
    duplicate_claim_count = 0
    for idx, (did, doc, rl) in enumerate(entries):
        _claims, _amb, _dup = _extract_table_claims_report(
            doc, did, doc_index=idx, role=rl, filed_as_of=filed_list[idx],
            tbls=(tbls_by_id.get(id(doc)) if tbls_by_id else None),
            fast_verbatim=fast_verbatim)
        all_claims.extend(_claims)
        unit_ambiguous_items.extend(_amb)
        duplicate_claim_count += int(_dup)
    return entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count


def _apply_row_aliases(
    all_claims: list[TableCellClaim],
    entries: list[tuple[str, Document, str]],
    ordered_ids: list[str],
    *,
    tol: float,
    rel_tol: float,
    semantic_matcher: Any,
    align_threshold: float,
) -> tuple[list[TableCellClaim], dict[str, str], dict[str, dict[str, Any]]]:
    """Rewrite renamed row_keys to canonical keys via align.py (fail-open to identity)."""
    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    try:
        tag_by_doc = [extract_fact_tags(doc) for _, doc, _ in entries]
    except Exception:
        tag_by_doc = [{} for _ in entries]
    try:
        alias_map, align_evidence = align_renamed_rows(
            all_claims, tol=tol, rel_tol=rel_tol, semantic_matcher=semantic_matcher,
            threshold=float(align_threshold), doc_ids=ordered_ids, fact_tags_by_doc=tag_by_doc,
        )
    except Exception:
        alias_map, align_evidence = {}, {}
    if alias_map:
        rewritten: list[TableCellClaim] = []
        for c in all_claims:
            new_keys = tuple(sorted({alias_map.get(k, k) for k in (c.scope_row_keys or ())}))
            new_row_key = alias_map.get(c.row_key, c.row_key)
            if new_row_key != c.row_key or new_keys != tuple(c.scope_row_keys or ()):
                rewritten.append(replace(
                    c, row_key=new_row_key, scope_row_keys=new_keys,
                    scope_id=_scope_id(c.table_title, new_keys) if new_keys else c.scope_id))
            else:
                rewritten.append(c)
        all_claims = rewritten
    return all_claims, alias_map, align_evidence


def reconcile_tables(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    align_renamed: bool = False,
    semantic_matcher: Any = None,
    align_threshold: float = 0.55,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Reconcile matching row-key + period-column table values across ordered filings at $0.

    Series order follows ``filed_as_of`` (param per doc, else ``doc.meta``)
    when at least two docs carry dates: caller order contradicting filed
    dates is corrected (stable) and flagged, never silently trusted (E2).
    """
    entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count = _collect_filing_claims(
        docs, doc_ids=doc_ids, roles=roles, filed_as_of=filed_as_of, tbls_by_id=tbls_by_id,
        fast_verbatim=True)
    ordered_ids = [did for did, _, _ in entries]

    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
        all_claims, alias_map, align_evidence = _apply_row_aliases(
            all_claims, entries, ordered_ids, tol=tol, rel_tol=rel_tol,
            semantic_matcher=semantic_matcher, align_threshold=align_threshold)

    by_pair: dict[tuple[str, str], list[TableCellClaim]] = {}
    for c in all_claims:
        by_pair.setdefault((c.row_key, c.period_key), []).append(c)
    items: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    restated_n = unchanged_n = drift_n = mismatch_n = 0

    for (rkey, pkey), clist in sorted(by_pair.items()):
        clist_ord = sorted(clist, key=lambda c: c.doc_index)
        prior_cols = [c for c in clist_ord if c.col_qualifier == "prior_reported"]
        primary_cols = [c for c in clist_ord if c.col_qualifier != "prior_reported"]

        # Keep latest claim per doc_index for primary series (prefer explicit "restated" col if both appear)
        by_doc_primary: dict[int, TableCellClaim] = {}
        for c in primary_cols:
            prev_c = by_doc_primary.get(c.doc_index)
            if prev_c is None or c.col_qualifier == "restated":
                by_doc_primary[c.doc_index] = c
        series = [by_doc_primary[di] for di in sorted(by_doc_primary)]
        if not series and prior_cols:
            series = [prior_cols[-1]]

        # Check whether any side-by-side "As Previously Reported" disagrees with earlier filing's reported number
        baseline_mismatch = None
        for pc in prior_cols:
            earlier = [c for c in series if c.doc_index < pc.doc_index]
            if not earlier: continue
            base_c = earlier[-1]
            if not _nums_close(base_c.scaled_value, pc.scaled_value, tol, rel_tol) \
                    and not _pure_scale_same(base_c, pc, tol, rel_tol):
                baseline_mismatch = (base_c, pc)
                break

        if baseline_mismatch is not None:
            mismatch_n += 1
            c_old, c_rep = baseline_mismatch
            item = {
                "row_key": rkey,
                "period_key": pkey,
                "status": "PRIOR_BASELINE_MISMATCH",
                "decision": "NEEDS_REVIEW",
                "contradiction": True,
                "grounded": False,
                "value": None,
                "alternatives": [c_old.to_dict(), c_rep.to_dict()],
                "superseded": [],
                "chain": [],
            }
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        prior_docs_seen = {pc.doc_index for pc in prior_cols}

        # Deduplicate unchanged consecutive scaled values across filings
        transitions_ok = True
        changed_any = False
        unmotivated_pair: tuple[TableCellClaim, TableCellClaim] | None = None
        superseded: list[float] = []
        restatement_bases: list[str] = []

        unique_series: list[TableCellClaim] = [series[0]]
        for idx_s in range(1, len(series)):
            prev_c, cur_c = unique_series[-1], series[idx_s]
            if _nums_close(prev_c.scaled_value, cur_c.scaled_value, tol, rel_tol) \
                    or _pure_scale_same(prev_c, cur_c, tol, rel_tol):
                # Keep latest occurrence so provenance tracks most recent filing
                unique_series[-1] = cur_c
                continue
            changed_any = True
            # Leg 40 E1: authority is per-line only — As-Restated column,
            # restated row qualifier, statement-scoped cue grounded on the
            # replacement's own statement pages, or a prior-reported
            # pairing for this (row, period). Filing role alone (e.g.
            # governance-only amendment) never supersedes.
            has_auth = bool(
                cur_c.col_qualifier == "restated"
                or cur_c.row_qualifier == "restated"
                or cur_c.restatement_verbatim
                or cur_c.doc_index in prior_docs_seen
            )
            if not has_auth:
                transitions_ok = False
                unmotivated_pair = (prev_c, cur_c)
                break
            superseded.append(prev_c.scaled_value)
            if cur_c.restatement_verbatim:
                restatement_bases.append(cur_c.restatement_verbatim)
            unique_series.append(cur_c)

        if not transitions_ok and unmotivated_pair is not None:
            drift_n += 1
            c_a, c_b = unmotivated_pair
            item = {
                "row_key": rkey,
                "period_key": pkey,
                "status": "UNMOTIVATED_DRIFT",
                "decision": "NEEDS_REVIEW",
                "contradiction": True,
                "grounded": False,
                "value": None,
                "alternatives": [c_a.to_dict(), c_b.to_dict()],
                "superseded": superseded,
                "chain": [],
                "superseded_values": list(superseded),
                "raw": c_b.raw_value,
                "basis": c_b.basis,
                "unit_kind": c_b.unit_kind,
                "filed_as_of": c_b.filed_as_of,
            }
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        latest = unique_series[-1]
        if changed_any:
            restated_n += 1
            status = "RESTATED"
            delta = latest.scaled_value - unique_series[0].scaled_value
        else:
            unchanged_n += 1
            status = "UNCHANGED"
            delta = 0.0

        item = {
            "row_key": rkey,
            "period_key": pkey,
            "status": status,
            "decision": "VERIFIED",
            "contradiction": False,
            "grounded": True,
            "value": latest.scaled_value,
            "raw_value": latest.raw_value,
            "scale_multiplier": latest.scale_multiplier,
            "doc": latest.doc_index,
            "doc_id": latest.doc_id,
            "role": latest.role,
            "page_number": latest.page_number,
            "verbatim": latest.verbatim,
            "bbox": list(latest.bbox),
            "basis": latest.basis,
            "unit_kind": latest.unit_kind,
            "filed_as_of": latest.filed_as_of,
            "delta": delta,
            "restatement_basis": restatement_bases,
            "superseded": superseded,
            "chain": [c.to_dict() for c in unique_series],
            "superseded_values": list(superseded),
            "raw": latest.raw_value,
        }
        items.append(item)
        by_key[(rkey, pkey)] = item

    doc_decision = "VERIFIED" if (drift_n == 0 and mismatch_n == 0 and items) else "NEEDS_REVIEW"
    if not items:
        doc_decision = "NEEDS_REVIEW"
    if align_evidence:
        by_canon: dict[str, list[dict[str, Any]]] = {}
        for ak, ev in align_evidence.items():
            by_canon.setdefault(str(ev.get("canonical_row_key") or ""), []).append(ev)
        for item in items:
            evs = by_canon.get(str(item.get("row_key") or ""))
            if evs:
                evs_sorted = sorted(evs, key=lambda e: str(e.get("alias_row_key") or ""))
                item["alignment_evidence"] = evs_sorted[0] if len(evs_sorted) == 1 else evs_sorted
                item["alias_row_keys"] = sorted(str(e.get("alias_row_key") or "") for e in evs_sorted)
    return {
        "decision": doc_decision,
        "doc_ids": ordered_ids,
        "items": items,
        "by_key": by_key,
        "restated_count": restated_n,
        "unchanged_count": unchanged_n,
        "drift_count": drift_n,
        "baseline_mismatch_count": mismatch_n,
        "alias_map": dict(alias_map),
        "filed_as_of": list(filed_list),
        "order_corrected_by_filed_as_of": bool(order_corrected),
        "unit_ambiguous_count": len(unit_ambiguous_items),
        "unit_ambiguous_items": unit_ambiguous_items,
        "duplicate_claim_count": duplicate_claim_count,
        "alignment_evidence": dict(align_evidence),
        "aligned_count": len(alias_map),
    }

# ---------------------------------------------------------------------------
# Leg 44.1: cross-filing comparative-column drift scanner.
# ---------------------------------------------------------------------------
_DRIFT_PRECEDENCE = ("EXPLAINED_SPLIT", "DISCONTINUED_OPS", "EXPLAINED_RECLASS", "EXPLAINED_RESTATEMENT")
_DRIFT_HEADER_RES = (
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_RE),
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_RE),
)
_DRIFT_PAGE_RES = (
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_PAGE_RE),
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_PAGE_RE),
)


def _claim_half_ulp(c: Any) -> float:
    """Half-ULP preserved on the claim at extraction; recomputed if absent."""
    hu = getattr(c, "half_ulp", 0.0)
    try:
        if hu and float(hu) > 0:
            return float(hu)
    except (TypeError, ValueError):
        pass
    return _printed_half_ulp(getattr(c, "raw_value", ""), getattr(c, "scale_multiplier", 1.0))


def _normalized_value(c: Any) -> float:
    """Producer sign-normalized value: unanimous-negative section rows flip sign."""
    v = float(getattr(c, "scaled_value", 0.0) or 0.0)
    try:
        return -v if int(getattr(c, "section_sign", 1) or 1) < 0 else v
    except (TypeError, ValueError):
        return v


def _scope_evidence(c: Any) -> dict[str, Any]:
    return {
        "scope_id": str(getattr(c, "scope_id", "") or ""),
        "title": str(getattr(c, "table_title", "") or ""),
        "row_keys": list(getattr(c, "scope_row_keys", ()) or ()),
        "magnitude_class": magnitude_class(getattr(c, "scaled_value", None)),
        "section_path": str(getattr(c, "section_path", "") or ""),
    }


_SUBSET_CONTAINMENT_MIN = 0.8


def _scope_containment(a: Any, b: Any) -> float | None:
    """Subset containment |A ∩ B| / min(|A|, |B|) over canonical row-key sets.

    1.0 when the smaller row-set is wholly contained in the larger — the
    partial-reprint case (amended filing reprints an excerpted statement),
    where raw Jaccard understates scope identity.
    """
    ra = set(getattr(a, "scope_row_keys", ()) or ())
    rb = set(getattr(b, "scope_row_keys", ()) or ())
    if not ra or not rb:
        return None
    return len(ra & rb) / min(len(ra), len(rb))


def _claim_scope_cues(c: Any) -> set[str]:
    toks = set(_scope_tokens(str(getattr(c, "table_title", "") or "")))
    toks |= set(_scope_tokens(str(getattr(c, "section_path", "") or "")))
    return toks & _SCOPE_CUE_WORDS


def _scope_match(a: Any, b: Any, compatible: bool, reason: str) -> bool:
    """Producer scope-match assertion for ranker consumption.

    True on equal fingerprint ids, or on any compatible pairing backed by
    fingerprint evidence (heading match / subset containment / row-set
    overlap). False when incompatible or when no fingerprint evidence
    exists at all (magnitude-only fallback).
    """
    sa = str(getattr(a, "scope_id", "") or "")
    sb = str(getattr(b, "scope_id", "") or "")
    if sa and sa == sb:
        return True
    if not compatible:
        return False
    return bool(getattr(a, "scope_row_keys", ()) or getattr(b, "scope_row_keys", ())
                or getattr(a, "table_title", "") or getattr(b, "table_title", ""))


def _scope_aux(c: Any, cache: dict[int, tuple[frozenset[str], frozenset[str]]] | None
               ) -> tuple[frozenset[str], frozenset[str]]:
    """(row-key set, cue set) for one claim, optionally memoised by id(claim)."""
    if cache is not None:
        hit = cache.get(id(c))
        if hit is not None:
            return hit
    aux = (frozenset(getattr(c, "scope_row_keys", ()) or ()),
           frozenset(_claim_scope_cues(c)))
    if cache is not None:
        cache[id(c)] = aux
    return aux


def _scope_compatible(a: Any, b: Any, min_jaccard: float,
                      aux_cache: dict[int, tuple[frozenset[str], frozenset[str]]] | None = None
                      ) -> tuple[bool, float | None, str]:
    """Fingerprint gate: cue conflict > heading match > subset containment > Jaccard.

    A heading match (both titles present, token Jaccard >= threshold) stands
    as the producer assertion even when row-set Jaccard is lower — the
    Jaccard is emitted as evidence for downstream demotion, not re-gated.
    Partial reprints (one row-set near-wholly contained in the other, e.g.
    an excerpted statement in an amended filing) pass on containment unless
    scope cues conflict (disjoint cue vocabularies on both sides), which is
    decisive: a clean subset with conflicting cues is a different scope.
    The subset fallback additionally requires magnitude continuity
    (|magnitude_class_a − magnitude_class_b| ≤ 1): a statement total vs a
    small footnote detail on shared labels is a different scope even when
    the detail row-set is contained. Without headings/row-sets, magnitude
    runs as a discontinuity gate.
    """
    ra, ca = _scope_aux(a, aux_cache)
    rb, cb = _scope_aux(b, aux_cache)
    jac = (len(ra & rb) / len(ra | rb)) if ra and rb else None
    containment = (len(ra & rb) / min(len(ra), len(rb))) if ra and rb else None
    _ma = magnitude_class(getattr(a, "scaled_value", None))
    _mb = magnitude_class(getattr(b, "scaled_value", None))
    _mag_ok = _ma is not None and _mb is not None and abs(_ma - _mb) <= 1
    if _cue_conflict({"scope_cues": ca}, {"scope_cues": cb}):
        return False, jac, "cue_conflict"
    ta = str(getattr(a, "table_title", "") or "")
    tb = str(getattr(b, "table_title", "") or "")
    tjac = token_jaccard(normalize_stems(ta), normalize_stems(tb)) if ta and tb else None
    if tjac is not None:
        if tjac >= min_jaccard:
            return True, jac, "heading_match"
        if jac is not None and jac >= 0.8:
            return True, jac, "compatible"
        if containment is not None and containment >= _SUBSET_CONTAINMENT_MIN and _mag_ok:
            return True, jac, "subset_containment"
        return False, jac, "heading_mismatch"
    if jac is not None:
        if jac >= min_jaccard:
            return True, jac, "compatible"
        if containment is not None and containment >= _SUBSET_CONTAINMENT_MIN and _mag_ok:
            return True, jac, "subset_containment"
        return False, jac, "row_set_mismatch"
    if _ma is not None and _mb is not None and abs(_ma - _mb) >= 2:
        return False, jac, "magnitude_discontinuity"
    return True, jac, "compatible"


def _drift_signals(new_c: Any, *, prior_c: Any, doc: Any,
                   cue_cache: dict[tuple[Any, ...], str]) -> list[dict[str, Any]]:
    """Disclosed explanations carried by the NEW claim's filing (fail-closed).

    Sources, strongest first per cell: column/row header text, restated
    qualifiers, extraction-time statement-page restatement cue, a
    prior-reported pairing in the same filing, then statement-page cues
    for split / discontinued operations / reclassification searched on
    the new claim's own page near its row anchor (Leg 40 E1 scoping).
    """
    signals: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, source: str, verbatim: str) -> None:
        if (kind, source) in seen or not verbatim:
            return
        seen.add((kind, source))
        signals.append({"kind": kind, "source": source, "verbatim": verbatim})

    for kind, rx in _DRIFT_HEADER_RES:
        for text, source in ((new_c.col_header, "col_header"), (new_c.row_label, "row_label")):
            if text and rx.search(str(text)):
                _add(kind, source, str(text))
                break
    if new_c.col_qualifier == "restated" or new_c.row_qualifier == "restated":
        _add("EXPLAINED_RESTATEMENT", "qualifier", str(new_c.col_header or new_c.row_label))
    if new_c.restatement_verbatim:
        _add("EXPLAINED_RESTATEMENT", "restatement_verbatim", str(new_c.restatement_verbatim))
    if prior_c is not None:
        _add("EXPLAINED_RESTATEMENT", "prior_reported_column",
             str(prior_c.col_header or prior_c.verbatim or new_c.col_header))
    if doc is not None:
        for kind, rx in _DRIFT_PAGE_RES:
            key = (new_c.doc_index, new_c.page_number, new_c.row_label, kind)
            if key not in cue_cache:
                cue_cache[key] = _find_page_cue(doc, [new_c.page_number], rx, anchor=new_c.row_label)
            if cue_cache[key]:
                _add(kind, "page_cue", cue_cache[key])
    return signals


def _classify_drift(signals: Sequence[dict[str, Any]]) -> str:
    kinds = {str(s.get("kind") or "") for s in signals}
    for kind in _DRIFT_PRECEDENCE:
        if kind in kinds:
            return kind
    return "SILENT_DRIFT"


def scan_comparative_drift(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    align_renamed: bool = False,
    semantic_matcher: Any = None,
    align_threshold: float = 0.55,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    half_ulp_tol: float | None = None,
    min_scope_jaccard: float = 0.5,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Flag silent comparative-column drift across an ordered filing sequence.

    Aligns identical ``(row_key, period_key, basis)`` cells across filings
    (optionally via ``align_renamed_rows`` for renamed stubs), gated by
    table-scope fingerprint compatibility, and emits one finding per
    consecutive transition whose producer sign-normalized printed-precision
    intervals are disjoint (gap > 0; pair tolerance is the sum of the two
    claim-preserved half-ULPs, override with ``half_ulp_tol``). Scope-
    incompatible pairings are emitted as ``unpaired`` evidence and
    sign-convention-only flips as ``sign_flip_suppressed`` — neither is
    silently dropped nor paired. Each finding is classified by disclosures
    in the NEW filing: ``EXPLAINED_SPLIT`` > ``DISCONTINUED_OPS`` >
    ``EXPLAINED_RECLASS`` > ``EXPLAINED_RESTATEMENT`` > ``SILENT_DRIFT``
    (see ``_drift_signals``). Series order follows filed dates exactly as
    ``reconcile_tables``.
    """
    if half_ulp_tol is not None and float(half_ulp_tol) < 0:
        raise ValueError("half_ulp_tol must be >= 0")
    if not (0.0 <= float(min_scope_jaccard) <= 1.0):
        raise ValueError("min_scope_jaccard must be in [0, 1]")
    entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count = _collect_filing_claims(
        docs, doc_ids=doc_ids, roles=roles, filed_as_of=filed_as_of, tbls_by_id=tbls_by_id,
        fast_verbatim=True)
    ordered_ids = [did for did, _, _ in entries]
    doc_by_index = {idx: doc for idx, (_did, doc, _rl) in enumerate(entries)}
    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
        all_claims, alias_map, align_evidence = _apply_row_aliases(
            all_claims, entries, ordered_ids, tol=tol, rel_tol=rel_tol,
            semantic_matcher=semantic_matcher, align_threshold=align_threshold)

    by_pair: dict[tuple[str, str], list[TableCellClaim]] = {}
    prior_by_doc_key: dict[tuple[int, str, str], TableCellClaim] = {}
    for c in all_claims:
        by_pair.setdefault((c.row_key, c.period_key), []).append(c)
        if c.col_qualifier == "prior_reported":
            prior_by_doc_key.setdefault((c.doc_index, c.row_key, c.period_key), c)

    findings: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    unpaired: list[dict[str, Any]] = []
    sign_flip_suppressed: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}
    compared_n = unchanged_n = 0
    cue_cache: dict[tuple[Any, ...], str] = {}
    _scope_aux_cache: dict[int, tuple[frozenset[str], frozenset[str]]] = {}

    for (rkey, pkey), clist in sorted(by_pair.items()):
        clist_ord = sorted(clist, key=lambda c: c.doc_index)
        # One primary claim per filing per scope bucket (mirror
        # reconcile_tables: explicit restated column beats plain reprint);
        # prior-reported columns are pairing evidence, never series values.
        _primary: dict[tuple[int, str], TableCellClaim] = {}
        for c in clist_ord:
            if c.col_qualifier == "prior_reported":
                continue
            _pk = (c.doc_index, str(getattr(c, "scope_id", "") or ""))
            _prev = _primary.get(_pk)
            if _prev is None or c.col_qualifier == "restated":
                _primary[_pk] = c
        series_all = sorted(_primary.values(),
                            key=lambda c: (c.doc_index, c.page_number, c.scope_id or ""))
        # Joint basis+scope clustering: explicit bases never merge
        # (basis_compatible; unknown merges only with gaap), and scope
        # fingerprints must be compatible to share a series.
        clusters: list[dict[str, Any]] = []
        for c in series_all:
            _basis_c = str(getattr(c, "basis", "") or "unknown").strip().lower() or "unknown"
            _placed: dict[str, Any] | None = None
            _best: tuple[dict[str, Any], float | None, str] | None = None
            for _cl in clusters:
                if not basis_compatible(str(_cl["basis"]), _basis_c):
                    continue
                _compat, _jac, _reason = _scope_compatible(_cl["rep"], c, float(min_scope_jaccard),
                                                           aux_cache=_scope_aux_cache)
                if _compat:
                    _placed = _cl
                    break
                if _best is None or (_jac or -1.0) > (_best[1] or -1.0):
                    _best = (_cl, _jac, _reason)
            if _placed is not None:
                _placed["claims"].append(c)
                if _placed["basis"] == "unknown" and _basis_c != "unknown":
                    _placed["basis"] = _basis_c
                continue
            if _best is not None and int(_best[0]["rep"].doc_index) < int(c.doc_index):
                _rep_c = _best[0]["rep"]
                unpaired.append({
                    "row_key": rkey, "period_key": pkey, "basis": _basis_c,
                    "reason": _best[2], "scope_jaccard": _best[1],
                    "scope_containment": _scope_containment(_rep_c, c),
                    "scope_match": False, "scope_compatible": False,
                    "scope_a": _scope_evidence(_rep_c), "scope_b": _scope_evidence(c),
                    "old": _rep_c.to_dict(), "new": c.to_dict(),
                })
            clusters.append({"basis": _basis_c, "claims": [c], "rep": c})
        for _cl in clusters:
            basis_label = str(_cl["basis"])
            series = sorted(_cl["claims"], key=lambda c: c.doc_index)
            for old_c, new_c in zip(series, series[1:]):
                if old_c.doc_id == new_c.doc_id:
                    continue  # cross-filing comparisons only (same-entry pairs never drift)
                compared_n += 1
                if half_ulp_tol is not None:
                    h_old = h_new = float(half_ulp_tol) / 2.0
                else:
                    h_old, h_new = _claim_half_ulp(old_c), _claim_half_ulp(new_c)
                norm_old, norm_new = _normalized_value(old_c), _normalized_value(new_c)
                lo_old, hi_old = norm_old - h_old, norm_old + h_old
                lo_new, hi_new = norm_new - h_new, norm_new + h_new
                gap = _interval_gap(lo_old, hi_old, lo_new, hi_new)
                unit_changed = bool(
                    old_c.unit_kind and new_c.unit_kind
                    and old_c.unit_kind != "unknown" and new_c.unit_kind != "unknown"
                    and old_c.unit_kind != new_c.unit_kind)
                if not unit_changed and gap <= 0.0:
                    unchanged_n += 1
                    if float(old_c.scaled_value) * float(new_c.scaled_value) < 0:
                        _raw_gap = _interval_gap(
                            float(old_c.scaled_value) - h_old, float(old_c.scaled_value) + h_old,
                            float(new_c.scaled_value) - h_new, float(new_c.scaled_value) + h_new)
                        if _raw_gap > 0.0:
                            _compat_s, _jac_s, _rs = _scope_compatible(
                                old_c, new_c, float(min_scope_jaccard), aux_cache=_scope_aux_cache)
                            sign_flip_suppressed.append({
                                "row_key": rkey, "period_key": pkey, "basis": basis_label,
                                "reason": "SIGN_FLIP_ONLY",
                                "old_value": float(old_c.scaled_value),
                                "new_value": float(new_c.scaled_value),
                                "normalized_old_value": norm_old,
                                "normalized_new_value": norm_new,
                                "old_interval": [lo_old, hi_old],
                                "new_interval": [lo_new, hi_new],
                                "scope_a": _scope_evidence(old_c),
                                "scope_b": _scope_evidence(new_c),
                                "scope_match": _scope_match(old_c, new_c, bool(_compat_s), _rs),
                                "scope_compatible": bool(_compat_s),
                                "scope_jaccard": _jac_s,
                                "scope_containment": _scope_containment(old_c, new_c),
                                "scope_match_kind": _rs,
                                "old": old_c.to_dict(), "new": new_c.to_dict(),
                            })
                    continue
                prior_c = prior_by_doc_key.get((new_c.doc_index, rkey, pkey))
                signals = _drift_signals(new_c, prior_c=prior_c,
                                         doc=doc_by_index.get(new_c.doc_index), cue_cache=cue_cache)
                classification = _classify_drift(signals)
                class_counts[classification] = class_counts.get(classification, 0) + 1
                silent = classification == "SILENT_DRIFT"
                explanation = next((s for s in signals if s["kind"] == classification), None)
                _compat_f, _jac_f, _rf = _scope_compatible(old_c, new_c, float(min_scope_jaccard),
                                                           aux_cache=_scope_aux_cache)
                _denom = max(abs(norm_old), abs(norm_new))
                finding = {
                    "row_key": rkey,
                    "period_key": pkey,
                    "basis": basis_label,
                    "unit_kind": new_c.unit_kind,
                    "unit_kind_changed": unit_changed,
                    "status": classification,
                    "classification": classification,
                    "decision": "NEEDS_REVIEW" if silent else "VERIFIED",
                    "contradiction": silent,
                    "explained": not silent,
                    "explanations": signals,
                    "explanation": explanation,
                    "old_value": float(old_c.scaled_value),
                    "new_value": float(new_c.scaled_value),
                    "normalized_old_value": norm_old,
                    "normalized_new_value": norm_new,
                    "delta": norm_new - norm_old,
                    "raw_delta": float(new_c.scaled_value) - float(old_c.scaled_value),
                    "abs_delta": abs(norm_new - norm_old),
                    "old_interval": [lo_old, hi_old],
                    "new_interval": [lo_new, hi_new],
                    "old_lo": lo_old, "old_hi": hi_old,
                    "new_lo": lo_new, "new_hi": hi_new,
                    "raw_old_interval": [float(old_c.scaled_value) - h_old,
                                         float(old_c.scaled_value) + h_old],
                    "raw_new_interval": [float(new_c.scaled_value) - h_new,
                                         float(new_c.scaled_value) + h_new],
                    "old_ulp": 2.0 * h_old, "new_ulp": 2.0 * h_new,
                    "old_half_ulp": h_old, "new_half_ulp": h_new,
                    "half_ulp_tol": h_old + h_new,
                    "interval_gap": gap,
                    "materiality": gap,
                    "materiality_usd": (gap if (new_c.unit_kind == "currency"
                                                and not unit_changed) else None),
                    "rel_delta": (gap / _denom if _denom else None),
                    "sign_flip_only": False,
                    "value_ratio": (norm_new / norm_old if norm_old != 0.0 else None),
                    "scope_a": _scope_evidence(old_c),
                    "scope_b": _scope_evidence(new_c),
                    "scope_match": _scope_match(old_c, new_c, bool(_compat_f), _rf),
                    "scope_compatible": bool(_compat_f),
                    "scope_jaccard": _jac_f,
                    "scope_containment": _scope_containment(old_c, new_c),
                    "scope_match_kind": _rf,
                    "old": old_c.to_dict(),
                    "new": new_c.to_dict(),
                }
                findings.append(finding)
                by_key.setdefault((rkey, pkey, basis_label), []).append(finding)

    silent_n = class_counts.get("SILENT_DRIFT", 0)
    decision = "VERIFIED" if (silent_n == 0 and compared_n > 0) else "NEEDS_REVIEW"
    return {
        "decision": decision,
        "findings": findings,
        "items": findings,
        "by_key": by_key,
        "doc_ids": ordered_ids,
        "filed_as_of": list(filed_list),
        "order_corrected_by_filed_as_of": bool(order_corrected),
        "compared_count": compared_n,
        "unchanged_count": unchanged_n,
        "unpaired": unpaired,
        "unpaired_count": len(unpaired),
        "sign_flip_suppressed": sign_flip_suppressed,
        "sign_flip_count": len(sign_flip_suppressed),
        "suppressed": unpaired + sign_flip_suppressed,
        "suppressed_count": len(unpaired) + len(sign_flip_suppressed),
        "changed_count": len(findings),
        "silent_drift_count": silent_n,
        "drift_count": silent_n,
        "explained_count": len(findings) - silent_n,
        "classification_counts": dict(class_counts),
        "alias_map": dict(alias_map),
        "alignment_evidence": dict(align_evidence),
        "aligned_count": len(alias_map),
        "unit_ambiguous_count": len(unit_ambiguous_items),
        "unit_ambiguous_items": unit_ambiguous_items,
        "duplicate_claim_count": duplicate_claim_count,
    }


def _parse_prose_number(entry: dict[str, Any] | None) -> float | None:
    if not isinstance(entry, dict) or not entry.get("grounded") or entry.get("value") is None: return None
    if entry.get("decision") == "NEEDS_REVIEW" or entry.get("contradiction"): return None
    val = entry["value"]
    if isinstance(val, (int, float)) and not isinstance(val, bool): return float(val)
    raw = str(val).strip()
    if not raw: return None
    neg = raw.startswith("(") and raw.endswith(")")
    clean_s = raw[1:-1].strip() if neg else raw
    num = _extract_numeric(clean_s)
    if num is None: return None
    if neg and num > 0:
        num = -num
    m_sc = _PROSE_SCALE_RE.search(clean_s) or _PROSE_SCALE_RE.search(str(entry.get("verbatim") or ""))
    if m_sc and abs(num) < 100_000:
        unit = m_sc.group(1).lower()
        if unit == "thousand":
            num *= 1_000.0
        elif unit == "million":
            num *= 1_000_000.0
        elif unit == "billion":
            num *= 1_000_000_000.0
    return float(num)

def reconcile_table_prose(
    docs: dict[str, Document] | Sequence[Any],
    rules: Sequence[tuple[Any, ...]],
    *,
    fields: Sequence[dict[str, Any]] = (),
    prose_results: dict[str, dict[str, Any]] | None = None,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    coverage: str = "fast",
    tol: float = 0.01,
    rel_tol: float = 0.005,
) -> dict[str, Any]:
    """Verify restated tables against narrative footnote prose & table sum invariants at $0."""
    entries = _normalize_doc_inputs(docs, doc_ids, roles)
    ordered_docs = [d for _, d, _ in entries]
    ordered_ids = [did for did, _, _ in entries]
    ordered_roles = [rl for _, _, rl in entries]

    tbl_res = reconcile_tables(ordered_docs, doc_ids=ordered_ids, roles=ordered_roles, tol=tol, filed_as_of=filed_as_of)
    by_key = tbl_res["by_key"]

    prose_map: dict[str, dict[str, Any]] = dict(prose_results or {})
    if fields and not prose_results:
        from ..resolve import resolve as _resolve_fn
        for f in fields:
            prose_map[f["name"]] = _resolve_fn(
                ordered_docs,
                f,
                roles=ordered_roles,
                doc_ids=ordered_ids,
                coverage=coverage,
                reconcile=True,
            )

    checks: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    for rule in rules:
        op = str(rule[0])
        if op in ("table_prose_eq", "table_prose_le", "table_prose_ge"):
            rkey_raw, pkey_raw, fname = str(rule[1]), str(rule[2]), str(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            rkey, _ = _canon_row_key(rkey_raw)
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            t_item = by_key.get((rkey, pkey))
            p_entry = prose_map.get(fname)
            p_val = _parse_prose_number(p_entry)

            if not t_item or t_item.get("decision") != "VERIFIED" or not t_item.get("grounded") or p_val is None:
                viol = {
                    "rule": list(rule),
                    "ok": False,
                    "reason": "missing_or_unverified_operand",
                    "table_item": t_item,
                    "prose_field": fname,
                }
                checks.append(viol)
                violations.append(viol)
                continue
            t_val = float(t_item["value"])
            lim = max(r_tol, rel_tol * max(abs(t_val), abs(p_val)))
            if op == "table_prose_eq":
                passed = abs(t_val - p_val) <= lim
            elif op == "table_prose_le":
                passed = t_val <= p_val + lim
            else:
                passed = t_val >= p_val - lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "table_value": t_val,
                "prose_value": p_val,
                "table_verbatim": t_item["verbatim"],
                "prose_verbatim": p_entry.get("verbatim") if isinstance(p_entry, dict) else "",
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)

        elif op == "table_prose_sum_eq":
            rkey_raw, pkey_raw, fnames = str(rule[1]), str(rule[2]), list(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            rkey, _ = _canon_row_key(rkey_raw)
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            t_item = by_key.get((rkey, pkey))
            p_vals = [_parse_prose_number(prose_map.get(fn)) for fn in fnames]

            if not t_item or t_item.get("decision") != "VERIFIED" or not t_item.get("grounded") or any(v is None for v in p_vals):
                viol = {
                    "rule": list(rule),
                    "ok": False,
                    "reason": "missing_or_unverified_operand",
                    "table_item": t_item,
                }
                checks.append(viol)
                violations.append(viol)
                continue
            t_val = float(t_item["value"])
            sum_p = sum(float(v) for v in p_vals if v is not None)
            lim = max(r_tol, rel_tol * max(abs(t_val), abs(sum_p)))
            passed = abs(t_val - sum_p) <= lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "table_value": t_val,
                "prose_sum": sum_p,
                "parts": [float(v) for v in p_vals if v is not None],
                "table_verbatim": t_item["verbatim"],
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)

        elif op == "table_sum_eq":
            part_rows_raw, tot_row_raw, pkey_raw = list(rule[1]), str(rule[2]), str(rule[3])
            r_tol = float(rule[4]) if len(rule) > 4 else tol
            pkey, _, _ = _parse_col_period_and_qual(pkey_raw)
            tot_key, _ = _canon_row_key(tot_row_raw)
            t_tot = by_key.get((tot_key, pkey))
            part_items = [by_key.get((_canon_row_key(str(pr))[0], pkey)) for pr in part_rows_raw]

            if (
                not t_tot or t_tot.get("decision") != "VERIFIED" or not t_tot.get("grounded")
                or any(not pi or pi.get("decision") != "VERIFIED" or not pi.get("grounded") for pi in part_items)
            ):
                viol = {"rule": list(rule), "ok": False, "reason": "missing_or_unverified_operand"}
                checks.append(viol)
                violations.append(viol)
                continue
            parts_sum = sum(float(pi["value"]) for pi in part_items if pi is not None)
            tot_val = float(t_tot["value"])
            lim = max(r_tol, rel_tol * max(abs(tot_val), abs(parts_sum)))
            passed = abs(parts_sum - tot_val) <= lim
            rec = {
                "rule": list(rule),
                "ok": passed,
                "parts_sum": parts_sum,
                "total_value": tot_val,
                "total_verbatim": t_tot["verbatim"],
            }
            checks.append(rec)
            if not passed:
                violations.append(rec)
        else:
            raise ValueError(f"unsupported table_prose rule operator {op!r}")

    overall = (
        "VERIFIED"
        if (tbl_res["decision"] == "VERIFIED" and not violations)
        else "NEEDS_REVIEW"
    )
    out = {
        "decision": overall,
        "tables": tbl_res,
        "prose": prose_map,
        "checks": checks,
        "violations": violations,
    }
    return out


# ---------------------------------------------------------------------------
# Leg 44.2: intra-filing table-prose & math-break scanner ($0, zero-query).
# Printed-precision intervals only: a break fires when half-ULP intervals
# are disjoint (strict), never on a point delta alone. Scope fingerprints
# gate prose binding and footnote matching; sign-polarity flips that leave
# magnitudes matching are presentation, not breaks.
# ---------------------------------------------------------------------------
_STRIP_LEAD_TOTAL_RE = re.compile(r"(?i)^\s*(?:grand\s+|sub-?\s*)?totals?\s*[:\-]?\s*")
_BREAK_CUE_PAGE_RES = (
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_PAGE_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_PAGE_RE),
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("EXPLAINED_RECLASS", re.compile(
        r"(?i)\bheld\s+for\s+sale\b|\bretrospectiv\w+\s+(?:applied|adjusted|recast)\b"
        r"|\bre-?presented\s+to\s+conform\w*\b")),
)
_CUE_SUBSTR_HINTS.update({
    _DRIFT_RECLASS_PAGE_RE.pattern: ("reclassif", "recast"),
    _DRIFT_DISCONTINUED_PAGE_RE.pattern: ("discontinued",),
    _DRIFT_SPLIT_RE.pattern: ("split",),
    _BREAK_CUE_PAGE_RES[3][1].pattern: ("held", "retrospectiv", "presented"),
})
_MENTION_RE = re.compile(
    r"(?P<pre>\(\s*[$€£¥]?\s*-?\s*|[$€£¥]\s*|-\s*[$€£¥]?\s*)?"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?P<post>\s*(?:thousand|million|billion|trillion)s?\b|\s*[KMB]\b|\s*%"
    r"|\s*(?:percent(?:age)?|basis\s+points|bps)\b)?", re.I)
def _has_mention_hint(s: str) -> bool:
    """C-speed superset check for _parse_mention (no regex backtracking)."""
    if "$" in s or "%" in s or "€" in s or "£" in s or "¥" in s:
        return True
    if "(" in s and ("," in s or "." in s):
        return True
    low = s.lower()
    return ("million" in low or "billion" in low or "thousand" in low
            or "trillion" in low or "percent" in low or "bps" in low
            or "basis point" in low)


_SEG_SPLIT_RE = re.compile(r"\n+|;|\.\s+")
_PERIOD_TOKEN_RES = (_QUARTER_RE, _MONTH_DATE_RE, _FY_YEAR_RE, _BARE_YEAR_RE)
_SCALE_WORD_MULT = {"hundred": 1e2, "thousand": 1e3, "million": 1e6,
                    "billion": 1e9, "trillion": 1e12}
_LETTER_MULT = {"k": 1e3, "m": 1e6, "b": 1e9}
_SIG_STOP = frozenset({"the", "and", "for", "per"})


@functools.lru_cache(maxsize=8192)
def _stripped_total_key(label: str) -> str:
    return _canon_row_key(_STRIP_LEAD_TOTAL_RE.sub("", label or ""))[0]


def _interval_gap(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> float:
    if a_hi < b_lo:
        return b_lo - a_hi
    if b_hi < a_lo:
        return a_lo - b_hi
    return 0.0


def _mag_interval(lo: float, hi: float) -> tuple[float, float]:
    if lo <= 0.0 <= hi:
        return 0.0, max(abs(lo), abs(hi))
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))


def _tol_floor(tol: float, rel_tol: float, a: float, b: float) -> float:
    mag = max(abs(a), abs(b))
    return max(float(tol), float(rel_tol) * mag, 1e-9 * max(1.0, mag))


def _intervals_agree(a_lo: float, a_hi: float, b_lo: float, b_hi: float,
                     a_val: float, b_val: float, tol: float, rel_tol: float,
                     scale_pass: bool = False) -> bool:
    floor = _tol_floor(tol, rel_tol, a_val, b_val)
    if _interval_gap(a_lo, a_hi, b_lo, b_hi) <= floor:
        return True
    ma_lo, ma_hi = _mag_interval(a_lo, a_hi)
    mb_lo, mb_hi = _mag_interval(b_lo, b_hi)
    if _interval_gap(ma_lo, ma_hi, mb_lo, mb_hi) <= floor:
        return True
    if scale_pass:
        # Presentation-scale mismatch (caption missed on one side):
        # identical figures at x1000/x1e6/x1e9 are not contradictions,
        # including when the sign convention also flips.
        for f in (1e3, 1e6, 1e9):
            if _interval_gap(a_lo, a_hi, b_lo * f, b_hi * f) <= floor:
                return True
            if _interval_gap(a_lo * f, a_hi * f, b_lo, b_hi) <= floor:
                return True
            if _interval_gap(ma_lo, ma_hi, mb_lo * f, mb_hi * f) <= floor:
                return True
            if _interval_gap(ma_lo * f, ma_hi * f, mb_lo, mb_hi) <= floor:
                return True
    return False


def _find_break_cue(doc: Document, page_numbers: Sequence[int], anchor: str = "",
                    extra_texts: Sequence[str] = (),
                    lines_cache: dict[int, list[str]] | None = None,
                    cue_index_cache: dict[tuple[Any, ...], Any] | None = None) -> tuple[str, str]:
    """(EXPLAINED_* kind, grounded verbatim) for nearby disclosure, else ("","")."""
    for txt in extra_texts:
        flat = " ".join((txt or "").split())
        for kind, rx in _BREAK_CUE_PAGE_RES:
            if rx.search(flat):
                return kind, flat[:200]
    for kind, rx in _BREAK_CUE_PAGE_RES:
        hit = _find_page_cue(doc, page_numbers, rx, anchor=anchor,
                             lines_cache=lines_cache, cue_index_cache=cue_index_cache)
        if hit:
            return kind, hit
    return "", ""


_VALID_PERIOD_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2])-\d{2})?|q[1-4] (?:19|20)\d{2}|(?:19|20)\d{2} q[1-4])")
_PERIOD_VOCAB = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "fiscal", "year",
    "years", "ended", "period", "month", "months", "quarter", "annual", "at",
    "as", "of", "the", "for", "in", "on",
})
_SHARES_WORD_RE = re.compile(r"(?i)\bshares?\b")
_SHARES_CAPTION_RE = re.compile(r"(?i)\bshares?\s+(?:authorized|issued|outstanding)\b")


@functools.lru_cache(maxsize=4096)
def _col_alpha_tokens(col_key: str) -> frozenset[str]:
    """Metric (non-period) alpha tokens of a column header, e.g. salary."""
    return frozenset(t for t in _scope_tokens(col_key)
                     if len(t) >= 3 and t.isalpha() and t not in _PERIOD_VOCAB)


_PER_END_RE = re.compile(r"(?i)\bper\s*$")
_SHARE_LEAD_RE = re.compile(r"(?i)share\b")
_AFTER_SHARES_RE = re.compile(r"(?i)\s*shares?\b")
_ALNUM_TOK_RE = re.compile(r"[a-z0-9]+")


def _eval_table_cells(tbl: dict[str, Any], doc: Document,
                      _cache: dict[Any, Any] | None = None):
    """Per-row metadata + per-column cells with printed-precision intervals.

    Only strict-period columns participate (``2024``, ``q1 2024``, ISO
    dates): measure-named headers (``salary``, ``total fair value``,
    ``adjusted ebitda``) are not periods and never become compared cells.
    ``_cache`` (scan-scoped) memoizes pure per-string parses across tables.
    """
    _c: dict[Any, Any] = _cache if _cache is not None else {}
    _c_get = _c.get
    _miss = object()

    def _subst(text: str) -> list[str]:
        v = _c_get(("subst", text), _miss)
        if v is _miss:
            v = _label_substantive_tokens(text)
            _c[("subst", text)] = v
        return v

    rows = tbl.get("rows") or ()
    cols = tbl.get("columns") or ()
    pages = tbl.get("pages") or (1,)
    default_page = int(pages[0]) if pages else 1
    tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
    except_scope = _table_except_scope(tbl)
    col_info: list[tuple[str, str, str, float | None]] = []
    col_alpha: dict[str, frozenset[str]] = {}
    for ck in cols[1:]:
        p_key, col_qual, col_mult = _parse_col_period_and_qual(ck)
        if not p_key or not _VALID_PERIOD_RE.fullmatch(p_key):
            continue
        col_info.append((ck, p_key, col_qual, col_mult))
        col_alpha[ck] = _col_alpha_tokens(ck)
    if not col_info:
        return [], {}, [], {}
    # Percent-column sniff: header path carries a % segment, or most
    # printed cells in the column carry a % suffix. Such columns are
    # percent-kind even when row labels/captions never say so.
    _col_paths = tbl.get("column_paths") or ()
    percent_cols: set[str] = set()
    for _ci, ck in enumerate(cols):
        _ptext = " ".join(str(x or "") for x in (_col_paths[_ci] if _ci < len(_col_paths) else ()))
        _comb = (_ptext + " " + ck).lower()
        if "%" in _comb or "percent" in _comb:
            percent_cols.add(ck)
    if rows and cols:
        for ck, _pk, _cq, _cm in col_info:
            if ck in percent_cols:
                continue
            _tot = _pct = 0
            for _row in rows:
                _raw = str((_row.get("values") or {}).get(ck) or "").strip()
                if _raw:
                    _tot += 1
                    if _raw[-1] == "%":
                        _pct += 1
            if _tot >= 3 and _pct / _tot >= 0.5:
                percent_cols.add(ck)
    # Precompute column-level per-share/share-lead flags once per table.
    active_cols: list[tuple[str, str, str, float | None, bool, bool, bool]] = []
    for ck, p_key, col_qual, col_mult in col_info:
        if not p_key or col_qual == "adjustment":
            continue
        _ck_ps = _c_get(("pershareck", ck), _miss)
        if _ck_ps is _miss:
            _ck_ps = _PER_SHARE_RE.search(ck) is not None
            _c[("pershareck", ck)] = _ck_ps
        _ck_share = _c_get(("ckshare", ck), _miss)
        if _ck_share is _miss:
            _ck_share = _SHARE_LEAD_RE.match(ck) is not None
            _c[("ckshare", ck)] = _ck_share
        active_cols.append((ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, ck in percent_cols))
    metas: list[dict[str, Any]] = []
    cells: dict[tuple[int, str], dict[str, Any]] = {}
    for ri, row in enumerate(rows):
        label = str(row.get("label") or "").strip()
        _rb_key = ("rowbase", label, except_scope)
        _rb = _c_get(_rb_key, _miss)
        if _rb is _miss:
            _low_lbl = label.lower()
            row_key, _rq = _canon_row_key(label)
            _scope_lbl = _scope_tokens(label)
            sig = {t for t in _scope_lbl
                   if len(t) >= 3 and t.isalpha() and t not in _SIG_STOP
                   and t not in _PERIOD_VOCAB}
            _stripped_text = _STRIP_LEAD_TOTAL_RE.sub("", label)
            _subst_list = _subst(_stripped_text)
            _hint = _row_unit_kind(label, "", except_scope)
            _row_ltoks = frozenset(_scope_lbl)
            _row_ltoks_nt = frozenset(t for t in _scope_lbl
                                       if t not in ("total", "subtotal"))
            _has_share = "share" in _low_lbl or "stock" in _low_lbl or "par" in _low_lbl
            _lbl_shares_caption = _has_share and (_SHARES_CAPTION_RE.search(label) is not None)
            _lbl_shares_word = ("share" in _low_lbl) and (_SHARES_WORD_RE.search(label) is not None)
            _lbl_ends_per = _low_lbl.endswith("per") and (_PER_END_RE.search(label) is not None)
            _is_cap = _is_unit_caption_label(label)
            _basis = detect_basis(label)
            if _hint == "per_share" and _lbl_shares_caption:
                _hint = "unknown"
            _stripped_key = _stripped_total_key(label)
            _qual_prose = len(_subst(label)) >= 1
            _rb = (row_key, sig, len(_subst_list), _hint, _row_ltoks, _row_ltoks_nt,
                   _lbl_shares_caption, _lbl_shares_word, _lbl_ends_per, _is_cap,
                   _basis, _stripped_key, _qual_prose)
            _c[_rb_key] = _rb
        (row_key, sig, _n_subst, _hint, _row_ltoks, _row_ltoks_nt,
         _lbl_shares_caption, _lbl_shares_word, _lbl_ends_per, _is_cap,
         _basis, _stripped_key, _qual_prose) = _rb
        _row_path = row.get("row_path")
        if _n_subst >= 2:
            _qual_fn = True
        elif _n_subst >= 1 and _row_path and len(_row_path) > 1:
            _qual_fn = len(_subst(" ".join(str(x or "") for x in _row_path[:-1]))) >= 1
        else:
            _qual_fn = False
        _pg_no = int(row.get("page_number") or default_page)
        metas.append({
            "label": label,
            "kind": str(row.get("kind") or "data"),
            "indent": int(row.get("indent_level") or 0),
            "subtable": int(row.get("subtable_index") or 0),
            "page": _pg_no,
            "row_key": row_key,
            "stripped_key": _stripped_key,
            "sig": sig,
            "basis": _basis,
            "caption": _is_cap,
            "unit_hint": _hint,
            "qualified_prose": _qual_prose,
            "qualified_footnote": _qual_fn,
        })
        if _is_cap:
            continue
        _vals = row.get("values") or {}
        for ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, _is_pct_col in active_cols:
            raw = str(_vals.get(ck) or "").strip()
            if _ck_ps or (_lbl_ends_per and _ck_share):
                _uk = _row_unit_kind(label, ck, except_scope)
            else:
                _uk = _hint
            if _uk == "currency" and raw and raw[-1] == "%":
                _uk = "percent"
            if _is_pct_col and _uk == "currency":
                _uk = "percent"
            if _uk == "per_share" and _lbl_shares_caption:
                _uk = "unknown"
            if _uk == "currency" and _lbl_shares_word:
                # Share-count rows are never currency evidence.
                _uk = "unknown"
            num = _parse_table_number(raw) if raw else None
            if num is not None:
                mult = _row_multiplier(_uk, label, col_mult, tbl_scale, except_scope)
                if _uk == "percent":
                    if col_mult is not None and col_mult <= 0.01 and abs(num) <= 1.5:
                        value = float(num * 100.0)
                        ulp = _printed_ulp(raw, 100.0)
                    else:
                        value = float(num)
                        ulp = _printed_ulp(raw, 1.0)
                else:
                    value = float(num * mult)
                    ulp = _printed_ulp(raw, mult)
                _half = ulp * 0.5
                cells[(ri, ck)] = {
                    "row_idx": ri, "label": label, "col_key": ck,
                    "period_key": p_key, "col_qualifier": col_qual,
                    "raw": raw, "page": _pg_no, "num": num,
                    "value": value, "lo": value - _half, "hi": value + _half, "ulp": ulp,
                    "unit_kind": _uk, "ltoks": _row_ltoks, "ltoks_nt": _row_ltoks_nt,
                    "basis": _basis,
                }
            else:
                cells[(ri, ck)] = {
                    "row_idx": ri, "label": label, "col_key": ck,
                    "period_key": p_key, "col_qualifier": col_qual,
                    "raw": raw, "page": _pg_no, "num": None,
                    "value": None, "lo": 0.0, "hi": 0.0, "ulp": 0.0,
                    "unit_kind": _uk, "ltoks": _row_ltoks, "ltoks_nt": _row_ltoks_nt,
                    "basis": _basis,
                }
    return metas, cells, col_info, col_alpha


def _total_blocks(tbl: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Block children per subtotal/total row (consumed-block aware)."""
    blocks: list[dict[str, Any]] = []
    cur: list[int] = []
    consumed: list[tuple[int, list[int], set[str]]] = []
    cur_sub: int | None = None
    totalish = [i for i, m in enumerate(metas)
                if m["kind"] in ("subtotal", "total") and m["subtable"] == metas[i]["subtable"]]
    last_totalish: dict[int, int] = {}
    for i in totalish:
        last_totalish[metas[i]["subtable"]] = i
    for i, m in enumerate(metas):
        if cur_sub is None:
            cur_sub = m["subtable"]
        if m["subtable"] != cur_sub:
            cur, consumed, cur_sub = [], [], m["subtable"]
        kind = m["kind"]
        if kind == "section" or m["caption"]:
            if kind == "section":
                # Section bounds the current block, but consumed subtotal
                # blocks survive: a later grand total (Total assets after
                # Total current assets + a new section) still covers them.
                # Inclusion there is token-gated below.
                cur = []
            continue
        if kind == "data":
            cur.append(i)
            continue
        if kind in ("subtotal", "total"):
            cand = list(cur)
            if kind == "total" and consumed:
                tot_toks = set(m["stripped_key"].split())
                # Grand total only: non-empty label tokens strictly
                # covered by every consumed block's tokens (bare panel
                # "Total" rows and same-measure totals never re-add).
                if tot_toks and all(tot_toks < sub_toks
                                    for _si, _ch, sub_toks in consumed):
                    cand = [j for _si, ch, _st in consumed for j in ch] + cand
            deeper = [j for j in cand if metas[j]["indent"] > m["indent"]]
            if len(deeper) >= 2:
                # Direct children sit at the shallowest deeper indent;
                # deeper rows belong to an intermediate data-row subtotal
                # (e.g. a "Current portion" line summing its own details).
                shallow = min(metas[j]["indent"] for j in deeper)
                cand = [j for j in deeper if metas[j]["indent"] == shallow]
            blocks.append({"total_idx": i, "children": cand, "total_kind": kind})
            # Every totalish row closes its block for a possible later
            # grand total (token-gated above); consumed survives sections
            # and intermediate totals until the subtable ends.
            consumed.append((i, list(cur), set(m["stripped_key"].split())))
            cur = []
    return blocks


def _children_sum(child_cells: list[dict[str, Any] | None],
                  total_cell: dict[str, Any]) -> dict[str, Any]:
    """Signed interval sum of same-unit children; abort on any ambiguity."""
    used: list[dict[str, Any]] = []
    abort = False
    for c in child_cells:
        if c is None or c.get("num") is None:
            abort = True
            continue
        if c["unit_kind"] == "unknown":
            abort = True
            continue
        if c["unit_kind"] != total_cell["unit_kind"]:
            continue
        tb = str(total_cell.get("basis") or "unknown")
        cob = str(c.get("basis") or "unknown")
        if tb != "unknown" and cob != "unknown" and not basis_compatible(tb, cob):
            abort = True
            continue
        used.append(c)
    if abort:
        return {"status": "abort", "used": used}
    if len(used) < 2:
        return {"status": "skip", "used": used}
    # Header-subtotal double-count guard (flat tables, no indent signal):
    # a data row whose label tokens are a subset of the following rows'
    # labels, and whose value equals their sum, is their subtotal — its
    # details already count, so drop the header row itself.
    _toks = [c.get("ltoks_nt") or set(_scope_tokens(str(c["label"])))
             for c in used]
    _drop: set[int] = set()
    for _i in range(len(used) - 1):
        if not _toks[_i]:
            continue
        _run: list[int] = []
        for _j in range(_i + 1, len(used)):
            if _toks[_i] < _toks[_j]:
                _run.append(_j)
            else:
                break
        if not _run:
            continue
        _rlo = sum(float(used[_j]["lo"]) for _j in _run)
        _rhi = sum(float(used[_j]["hi"]) for _j in _run)
        if _interval_gap(float(used[_i]["lo"]), float(used[_i]["hi"]), _rlo, _rhi) == 0.0:
            _drop.add(_i)
    if _drop:
        used = [c for _i, c in enumerate(used) if _i not in _drop]
        if len(used) < 2:
            return {"status": "skip", "used": used}
    lo = sum(float(c["lo"]) for c in used)
    hi = sum(float(c["hi"]) for c in used)
    value = sum(float(c["value"]) for c in used)
    ulp = sum(float(c["ulp"]) for c in used)
    return {"status": "ok", "used": used, "value": value, "lo": lo, "hi": hi, "ulp": ulp}


def _make_break(*, kind: str, doc_id: str, row_key: str, row_label: str,
                period_key: str, col_header: str, unit_kind: str,
                old: dict[str, Any], new: dict[str, Any],
                scope_key: str, fp_a: Any, fp_b: Any, evidence: list[str],
                explanation_kind: str = "", explanation_verbatim: str = "",
                children: list[dict[str, Any]] | None = None,
                rowset_jaccard: float | None = None,
                tol: float = 0.01, rel_tol: float = 1e-4) -> dict[str, Any]:
    gap = _interval_gap(float(old["lo"]), float(old["hi"]), float(new["lo"]), float(new["hi"]))
    half_ulp = (float(old["ulp"]) + float(new["ulp"])) / 2.0
    mag = max(abs(float(old["value"])), abs(float(new["value"])))
    explained = bool(explanation_kind)
    classification = explanation_kind if explained else kind
    rec: dict[str, Any] = {
        "kind": kind,
        "status": classification,
        "classification": classification,
        "decision": "VERIFIED" if explained else "NEEDS_REVIEW",
        "contradiction": not explained,
        "explained": explained,
        "disclosed": explained,
        "explanations": ([{"kind": explanation_kind, "source": "nearby_cue",
                           "verbatim": explanation_verbatim}] if explained else []),
        "explanation": ({"kind": explanation_kind, "source": "nearby_cue",
                         "verbatim": explanation_verbatim} if explained else None),
        "explanation_verbatim": explanation_verbatim,
        "grounded": True,
        "doc_id": doc_id,
        "row_key": row_key,
        "row_label": row_label,
        "period_key": period_key,
        "col_header": col_header,
        "unit_kind": unit_kind,
        "old_value": float(old["value"]),
        "new_value": float(new["value"]),
        "normalized_old_value": float(old["value"]),
        "normalized_new_value": float(new["value"]),
        "delta": float(new["value"]) - float(old["value"]),
        "abs_delta": abs(float(new["value"]) - float(old["value"])),
        "old_interval": [float(old["lo"]), float(old["hi"])],
        "new_interval": [float(new["lo"]), float(new["hi"])],
        "old_lo": float(old["lo"]), "old_hi": float(old["hi"]),
        "new_lo": float(new["lo"]), "new_hi": float(new["hi"]),
        "old_ulp": float(old["ulp"]), "new_ulp": float(new["ulp"]),
        "half_ulp_tol": half_ulp,
        "tolerance": max(float(tol), float(rel_tol) * mag),
        "interval_gap": gap,
        "materiality_usd": gap if unit_kind == "currency" else None,
        "rel_delta": (gap / mag) if mag > 0 else 0.0,
        "old_raw": str(old.get("raw") or ""),
        "new_raw": str(new.get("raw") or ""),
        "old_verbatim": str(old.get("verbatim") or ""),
        "new_verbatim": str(new.get("verbatim") or ""),
        "old_page_number": old.get("page"),
        "new_page_number": new.get("page"),
        "scope_a": scope_key,
        "scope_b": scope_key,
        "scope_compatible": True,
        "scope_match": True,
        "table_scope": fp_a,
        "scope_fingerprint_a": fp_a,
        "scope_fingerprint_b": fp_b,
        "scope_evidence": list(evidence),
        "sign_flip_only": False,
        "silence_score": 0.1 if explained else 1.0,
    }
    if rowset_jaccard is not None:
        rec["rowset_jaccard"] = float(rowset_jaccard)
    if children is not None:
        rec["children"] = children
    return rec


def _parse_mention(seg: str, m: re.Match[str]) -> dict[str, Any] | None:
    num_s = m.group("num")
    pre = m.group("pre") or ""
    post = (m.group("post") or "").strip().lower()
    has_cur = any(ch in pre for ch in "$€£¥")
    is_paren = pre.lstrip().startswith("(")
    if not has_cur and not post and not is_paren:
        return None
    try:
        num = float(num_s.replace(",", ""))
    except ValueError:
        return None
    dec = len(num_s.split(".", 1)[1]) if "." in num_s else 0
    step = 10.0 ** (-dec)
    kind = "currency"
    if post == "%" or post.startswith("percent"):
        value, ulp = num, step
        kind = "percent"
    elif post.startswith("basis") or post == "bps":
        value, ulp = num / 100.0, step / 100.0
        kind = "percent"
    elif post.rstrip("s") in _SCALE_WORD_MULT:
        mult = _SCALE_WORD_MULT[post.rstrip("s")]
        value, ulp = num * mult, step * mult
    elif post in _LETTER_MULT:
        if not has_cur:
            return None
        mult = _LETTER_MULT[post]
        value, ulp = num * mult, step * mult
    elif has_cur:
        value, ulp = num, step
    elif is_paren:
        # Bare "(2)" is a footnote marker, never money; accounting
        # negatives carry grouping or decimals ("(1,250)", "(42.0)").
        if "," not in num_s and "." not in num_s:
            return None
        value, ulp = num, step
    else:
        return None
    neg = False
    if is_paren:
        tail = seg[m.end():].lstrip()
        neg = tail.startswith(")")
    elif pre.strip().startswith("-"):
        neg = True
    if neg:
        value = -value
    return {"value": float(value), "lo": float(value) - ulp / 2.0,
            "hi": float(value) + ulp / 2.0, "ulp": float(ulp), "kind": kind,
            "raw": seg[m.start():m.end()], "span": m.span()}


_VETO_BEFORE_RE = re.compile(
    r"(?:\b(?:over|more\s+than|at\s+least|greater\s+than|exceed\w*|above|under|less\s+than|below)\s*[$€£¥]?\s*$"
    r"|\b(?:increased?|decreased?|grew|growth|rose|risen|fell|fallen|declined?|dropped?|change[ds]?)\b[^.;]{0,28}\b(?:by|of)\s*[$€£¥]?\s*$"
    r"|\b(?:increased?|decreased?|grew|rose|risen|fell|fallen|declined?|dropped?|up|down)\s+(?:by\s+)?[$€£¥]?\s*$"
    r"|\b(?:up|down|higher|lower)\s*[$€£¥]?\s*$"
    r"|[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*[-–—]\s*$)", re.I)
_VETO_AFTER_RE = re.compile(
    r"(?:^\s*(?:higher|lower|increase|decrease)\b|^\s*[-–—]\s*[$€£¥]?\s*\d)", re.I)


def _mention_vetoed(seg: str, m: re.Match[str]) -> bool:
    start, end = m.span()
    before = seg[max(0, start - 48):start]
    after = seg[end:end + 32]
    # Delta directly attached to the figure ("increased $205.2
    # million"), unlike level phrasing ("increased to $950...").
    return bool(_VETO_BEFORE_RE.search(before) or _VETO_AFTER_RE.search(after))


_PERIOD_ANY_RE = re.compile(
    "|".join(f"(?:{p.pattern[4:] if p.pattern.startswith('(?i)') else p.pattern})"
             for p in _PERIOD_TOKEN_RES), re.I)


def _seg_periods(seg: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for m in _PERIOD_ANY_RE.finditer(seg):
        pk, _q, _c = _parse_col_period_and_qual(m.group(0))
        if pk:
            out.append((m.start(), m.end(), pk))
    return out


def _nearest_period(periods: list[tuple[int, int, str]], span: tuple[int, int]) -> str:
    best_pk, best_key = "", None
    for ps, pe, pk in periods:
        if pe <= span[0]:
            key = (span[0] - pe, 0)
        elif ps >= span[1]:
            key = (ps - span[1], 1)
        else:
            key = (0, 0)
        if best_key is None or key < best_key:
            best_pk, best_key = pk, key
    if best_key is None or best_key[0] > 80:
        return ""
    return best_pk


def _fp_tokens(fp: dict[str, Any]) -> set[str]:
    toks = set(fp.get("heading_tokens") or []) | set(fp.get("row_tokens") or [])
    for t in fp.get("subtable_titles") or []:
        toks |= set(_scope_tokens(str(t)))
    for lab in fp.get("section_labels") or []:
        toks |= set(_scope_tokens(str(lab)))
    return toks


def _cue_conflict(fp_a: dict[str, Any], fp_b: dict[str, Any]) -> bool:
    """Scope-cue conflict: both sides cued but cue sets differ.

    Overlap alone is not compatibility: {consolidated,segment} vs
    {segment} are different scopes (subset-containment analogue), and a
    magnitude gap between the totals does not rescue the pairing.
    Cue-less breakdowns (one side empty) never conflict here.
    """
    ca = set(fp_a.get("scope_cues") or [])
    cb = set(fp_b.get("scope_cues") or [])
    return bool(ca and cb and ca != cb)


def _footnote_cue_mismatch(fp_primary: dict[str, Any],
                           fp_footnote: dict[str, Any]) -> bool:
    """No-total-path guard: footnote-only scope cues not covered by the
    primary's cues mean a different scope, even when primary cues empty.
    """
    ca = set(fp_primary.get("scope_cues") or [])
    cb = set(fp_footnote.get("scope_cues") or [])
    return bool(cb and not cb.issubset(ca))


def scan_internal_breaks(
    doc: Document,
    doc_id: str = "doc_0",
    *,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    tbls: Sequence[dict[str, Any]] | None = None,
    _eval_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Zero-query intra-filing break scan for one filing at $0.

    Three fail-closed checks, all on printed-precision intervals (a break
    fires only when half-ULP intervals are disjoint by more than the
    caller tolerance floor):

    1. ``TABLE_PROSE_CONFLICT`` — narrative dollar/percent mentions tied
       to a statement row label (scope-fingerprinted to one table when
       the same label lives in several tables) vs that table's cell.
    2. ``SUBTOTAL_MATH_BREAK`` — vertical subtotal/total rows vs the sum
       of their hierarchical block children, per period column.
    3. ``FOOTNOTE_ROLLUP_BREAK`` — breakdown-table detail sums vs the
       matching primary-statement total (same stripped label, period,
       qualifier, unit; explicit scope-cue conflicts are suppressed as
       ``SEGMENT_COLLISION`` candidates, never paired).

    Disclosed reclassification / discontinued-operation / split cues near
    a candidate keep the record but tag it ``EXPLAINED_*`` with
    ``contradiction=False``. Every break carries old/new half-ULP
    intervals, ulps, gap, rel_delta, raw evidence, and scope keys.
    """
    doc_id = str(doc_id or "doc_0")
    if tbls is None:
        tbls = tables_to_json(doc)
    _pages_by_num = {p.number: p for p in doc.pages}
    _boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for _t in tbls:
        for _pk, _bb in (_t.get("bboxes_by_page") or {}).items():
            if _bb and len(_bb) == 4:
                _boxes_by_page.setdefault(int(_pk), []).append(
                    (float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])))
    _ecache: dict[Any, Any] = _eval_cache if _eval_cache is not None else {}
    evals = [_eval_table_cells(t, doc, _ecache) for t in tbls]
    fps = [_table_scope_fingerprint(t, doc, i, boxes_by_page=_boxes_by_page,
                                    pages_by_num=_pages_by_num) if evals[i][2] else {}
           for i, t in enumerate(tbls)]
    blocks_by = [_total_blocks(t, evals[i][0]) if evals[i][2] else [] for i, t in enumerate(tbls)]
    verb_cache: dict[tuple[int, str, str], str] = {}
    _lines_cache: dict[int, list[str]] = {}
    _val_index: dict[tuple[int, str], list[str]] = {}
    _toks_cache: dict[str, list[str]] = {}

    def _cell_view(cell: dict[str, Any]) -> dict[str, Any]:
        key = (int(cell["page"]), str(cell["label"]), str(cell["raw"]))
        verb = verb_cache.get(key)
        if verb is None:
            verb = _ground_cell_verbatim(doc, int(cell["page"]), str(cell["label"]),
                                         str(cell["raw"]), lines_cache=_lines_cache,
                                         val_index=_val_index,
                                         toks_cache=_toks_cache,
                                         pages_by_num=_pages_by_num) or f"{cell['label']} {cell['raw']}".strip()
            verb_cache[key] = verb
        return {"value": float(cell["value"]), "lo": float(cell["lo"]),
                "hi": float(cell["hi"]), "ulp": float(cell["ulp"]),
                "raw": str(cell["raw"]), "verbatim": verb, "page": cell["page"]}

    def _sum_view(s: dict[str, Any], page: int) -> dict[str, Any]:
        verb = "; ".join(f"{c['label']} {c['raw']}" for c in s["used"])[:300]
        return {"value": float(s["value"]), "lo": float(s["lo"]), "hi": float(s["hi"]),
                "ulp": float(s["ulp"]), "raw": "sum(children)", "verbatim": verb,
                "page": page}

    def _child_ev(s: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"row_label": c["label"], "raw_value": c["raw"],
                 "scaled_value": float(c["value"]),
                 "interval": [float(c["lo"]), float(c["hi"])]} for c in s["used"]]

    def _fn_texts(ti: int) -> list[str]:
        fn = tbls[ti].get("footnotes") or {}
        return [str(v.get("text") or "") for v in fn.values() if isinstance(v, dict)]

    _cue_cache: dict[tuple[Any, ...], str] = {}
    _cue_index_cache: dict[tuple[Any, ...], Any] = {}

    def _cue_cached(pages: Sequence[int], anchor: str = "",
                    extra_texts: Sequence[str] = ()) -> tuple[str, str]:
        # Footnote-text cues first (extra-major order, as _find_break_cue);
        # page cues cache per (pages, anchor, kind) so varying footnote
        # texts never re-scan the page. Identical results by construction.
        for _txt in extra_texts:
            _flat = " ".join((_txt or "").split())
            for _kind, _rx in _BREAK_CUE_PAGE_RES:
                if _rx.search(_flat):
                    return _kind, _flat[:200]
        for _ki, (_kind, _rx) in enumerate(_BREAK_CUE_PAGE_RES):
            _k = (tuple(pages), anchor, _ki)
            if _k not in _cue_cache:
                _cue_cache[_k] = _find_page_cue(
                    doc, pages, _rx, anchor=anchor, lines_cache=_lines_cache,
                    cue_index_cache=_cue_index_cache, pages_by_num=_pages_by_num)
            _hit = _cue_cache[_k]
            if _hit:
                return _kind, _hit
        return "", ""

    # Primary-cell index for footnote matching: qualified rows only,
    # earliest table first per (stripped label, period, qualifier, unit).
    _prim_index: dict[tuple[str, str, str, str], list[tuple[int, dict[str, Any]]]] = {}
    for _i in range(len(tbls)):
        _metas_i, _cells_i, _col_info_i, _ca_i = evals[_i]
        for _ri, _rm in enumerate(_metas_i):
            if not _rm["qualified_footnote"] or not _rm["stripped_key"]:
                continue
            for _ck, _pk, _cq, _cm in _col_info_i:
                _cell = _cells_i.get((_ri, _ck))
                if _cell is not None and _cell.get("num") is not None:
                    _prim_index.setdefault(
                        (_rm["stripped_key"], _pk, _cq, str(_cell["unit_kind"])),
                        []).append((_i, _cell))

    def _find_primary(stripped: str, period: str, qual: str, unit: str,
                      exclude: int) -> tuple[int, dict[str, Any]] | None:
        for i, cell in _prim_index.get((stripped, period, qual, unit), ()):
            if i != exclude:
                return i, cell
        return None

    breaks: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    suppress_subtotal: set[tuple[int, int, str]] = set()
    checked = {"prose_mentions": 0, "subtotal_checks": 0, "footnote_checks": 0}

    def _emit(rec: dict[str, Any]) -> None:
        key = (rec["kind"], rec["row_key"], rec["period_key"], rec["unit_kind"],
               rec["old_value"], rec["new_value"], rec["old_page_number"])
        if key in seen:
            return
        seen.add(key)
        breaks.append(rec)

    # --- 3. Footnote rollup (first: classifies its own totals) ---
    for j, tbl in enumerate(tbls):
        metas, cells, col_info, _col_alpha_j = evals[j]
        for blk in blocks_by[j]:
            if len(blk["children"]) < 2:
                continue
            ti = int(blk["total_idx"])
            rm = metas[ti]
            if not rm["qualified_footnote"] or not rm["stripped_key"]:
                continue
            for ck, p_key, col_qual, _cm in col_info:
                tot = cells.get((ti, ck))
                if tot is None or tot.get("num") is None or tot["unit_kind"] != "currency":
                    continue
                s = _children_sum([cells.get((ci, ck)) for ci in blk["children"]], tot)
                if s["status"] != "ok":
                    continue
                _cands = [(i2, c2) for i2, c2 in _prim_index.get(
                    (rm["stripped_key"], p_key, col_qual, tot["unit_kind"]), ())
                    if i2 != j]
                if not _cands:
                    continue
                _agreeing = next(
                    ((i2, c2) for i2, c2 in _cands
                     if _intervals_agree(tot["lo"], tot["hi"], c2["lo"], c2["hi"],
                                          float(tot["value"]), float(c2["value"]),
                                          tol, rel_tol, scale_pass=True)), None)
                if _agreeing is not None:
                    pi, pcell = _agreeing
                elif len(_cands) == 1:
                    pi, pcell = _cands[0]
                else:
                    suppressed.append({
                        "kind": "FOOTNOTE_ROLLUP_BREAK", "status": "AMBIGUOUS_PRIMARY",
                        "reason": "multiple_primary_candidates_no_agreement",
                        "row_key": rm["row_key"], "period_key": p_key,
                        "unit_kind": tot["unit_kind"], "doc_id": doc_id,
                        "candidates": [{"table_index": i2, "value": float(c2["value"]),
                                        "interval": [float(c2["lo"]), float(c2["hi"])],
                                        "fingerprint": fps[i2]} for i2, c2 in _cands],
                    })
                    continue
                checked["footnote_checks"] += 1
                own_agrees = _intervals_agree(tot["lo"], tot["hi"], pcell["lo"], pcell["hi"],
                                               float(tot["value"]), float(pcell["value"]), tol, rel_tol,
                                               scale_pass=True)
                details_agree = _intervals_agree(s["lo"], s["hi"], pcell["lo"], pcell["hi"],
                                                  float(s["value"]), float(pcell["value"]), tol, rel_tol,
                                                  scale_pass=True)
                if own_agrees:
                    if details_agree:
                        continue
                    suppress_subtotal.add((j, ti, ck))
                    ek, ev = _cue_cached( [int(tot["page"])], anchor=rm["label"],
                                             extra_texts=_fn_texts(j) + _fn_texts(pi))
                    rec = _make_break(
                        kind="FOOTNOTE_ROLLUP_BREAK", doc_id=doc_id,
                        row_key=rm["row_key"], row_label=rm["label"],
                        period_key=p_key, col_header=str(pcell["col_key"]),
                        unit_kind=tot["unit_kind"],
                        old=_cell_view(pcell), new=_sum_view(s, int(tot["page"])),
                        scope_key=f"{rm['stripped_key']}|{p_key}|{tot['unit_kind']}",
                        fp_a=fps[pi], fp_b=fps[j],
                        evidence=[f"stripped_label_match:{rm['stripped_key']}",
                                  f"period_match:{p_key}", f"unit_match:{tot['unit_kind']}",
                                  "breakdown_total_agrees_with_primary"],
                        explanation_kind=ek, explanation_verbatim=ev,
                        children=_child_ev(s),
                        rowset_jaccard=_rowset_jaccard(fps[pi].get("row_labels") or [],
                                                       fps[j].get("row_labels") or []),
                        tol=tol, rel_tol=rel_tol)
                    rec["primary_interval"] = rec["old_interval"]
                    rec["breakdown_interval"] = rec["new_interval"]
                    rec["primary_verbatim"] = rec["old_verbatim"]
                    _emit(rec)
                else:
                    if _cue_conflict(fps[pi], fps[j]):
                        suppressed.append({
                            "kind": "FOOTNOTE_ROLLUP_BREAK", "status": "SEGMENT_COLLISION",
                            "reason": "scope_cue_conflict",
                            "row_key": rm["row_key"], "period_key": p_key,
                            "unit_kind": tot["unit_kind"], "doc_id": doc_id,
                            "scope_a": fps[pi].get("scope_cues"), "scope_b": fps[j].get("scope_cues"),
                            "scope_fingerprint_a": fps[pi], "scope_fingerprint_b": fps[j],
                            "old_value": float(pcell["value"]), "new_value": float(s["value"]),
                            "old_interval": [float(pcell["lo"]), float(pcell["hi"])],
                            "new_interval": [float(s["lo"]), float(s["hi"])],
                        })
                        continue
                    if details_agree:
                        continue
                    ek, ev = _cue_cached( [int(tot["page"])], anchor=rm["label"],
                                             extra_texts=_fn_texts(j) + _fn_texts(pi))
                    rec = _make_break(
                        kind="FOOTNOTE_ROLLUP_BREAK", doc_id=doc_id,
                        row_key=rm["row_key"], row_label=rm["label"],
                        period_key=p_key, col_header=str(pcell["col_key"]),
                        unit_kind=tot["unit_kind"],
                        old=_cell_view(pcell), new=_sum_view(s, int(tot["page"])),
                        scope_key=f"{rm['stripped_key']}|{p_key}|{tot['unit_kind']}",
                        fp_a=fps[pi], fp_b=fps[j],
                        evidence=[f"stripped_label_match:{rm['stripped_key']}",
                                  f"period_match:{p_key}", f"unit_match:{tot['unit_kind']}"],
                        explanation_kind=ek, explanation_verbatim=ev,
                        children=_child_ev(s),
                        rowset_jaccard=_rowset_jaccard(fps[pi].get("row_labels") or [],
                                                       fps[j].get("row_labels") or []),
                        tol=tol, rel_tol=rel_tol)
                    rec["primary_interval"] = rec["old_interval"]
                    rec["breakdown_interval"] = rec["new_interval"]
                    rec["primary_verbatim"] = rec["old_verbatim"]
                    _emit(rec)
        # Breakdown table with no total row: heading/section-matched totals.
        if blocks_by[j]:
            continue
        data_rows = [i for i, m in enumerate(metas) if m["kind"] == "data" and not m["caption"]]
        if len(data_rows) < 2:
            continue
        cand_keys: dict[str, str] = {}
        for lab in fps[j].get("section_labels") or []:
            cand_keys[_stripped_total_key(str(lab))] = f"section_match:{lab}"
        if len(fps[j].get("heading_tokens") or []) <= 8:
            htoks = set(fps[j].get("heading_tokens") or [])
            for i2 in range(len(tbls)):
                if i2 == j:
                    continue
                for m2 in evals[i2][0]:
                    k2 = m2["stripped_key"]
                    if k2 and set(k2.split()) <= htoks:
                        cand_keys.setdefault(k2, f"heading_match:{fps[j].get('heading')}")
        for stripped, ev_tag in cand_keys.items():
            if not stripped:
                continue
            # Earliest qualified primary row with this stripped label.
            prim_any = None
            for i2 in range(len(tbls)):
                if i2 == j:
                    continue
                for ri2, m2 in enumerate(evals[i2][0]):
                    if m2["stripped_key"] == stripped and m2["qualified_footnote"]:
                        prim_any = (i2, ri2)
                        break
                if prim_any:
                    break
            if prim_any is None:
                continue
            pi, pri = prim_any
            _pm, pcells, pcol_info, _ca_p = evals[pi]
            for ck_p, p_key, col_qual, _cm in pcol_info:
                pcell = pcells.get((pri, ck_p))
                if pcell is None or pcell.get("num") is None or pcell["unit_kind"] != "currency":
                    continue
                ck_j = next((c for c, pk2, q2, _c2 in col_info
                             if pk2 == p_key and q2 == col_qual), None)
                if ck_j is None:
                    continue
                child_cells = [cells.get((ci, ck_j)) for ci in data_rows]
                s = _children_sum(child_cells, pcell)
                if s["status"] != "ok":
                    continue
                if _cue_conflict(fps[pi], fps[j]) or _footnote_cue_mismatch(fps[pi], fps[j]):
                    suppressed.append({
                        "kind": "FOOTNOTE_ROLLUP_BREAK", "status": "SEGMENT_COLLISION",
                        "reason": "scope_cue_conflict", "row_key": stripped,
                        "period_key": p_key, "unit_kind": pcell["unit_kind"],
                        "doc_id": doc_id,
                        "scope_a": fps[pi].get("scope_cues"), "scope_b": fps[j].get("scope_cues"),
                        "scope_fingerprint_a": fps[pi], "scope_fingerprint_b": fps[j],
                        "old_value": float(pcell["value"]), "new_value": float(s["value"]),
                        "old_interval": [float(pcell["lo"]), float(pcell["hi"])],
                        "new_interval": [float(s["lo"]), float(s["hi"])],
                    })
                    continue
                checked["footnote_checks"] += 1
                if _intervals_agree(s["lo"], s["hi"], pcell["lo"], pcell["hi"],
                                     float(s["value"]), float(pcell["value"]), tol, rel_tol,
                                     scale_pass=True):
                    continue
                ek, ev = _cue_cached( [int(pcell["page"])],
                                         anchor=str(pcell["label"]),
                                         extra_texts=_fn_texts(j) + _fn_texts(pi))
                rec = _make_break(
                    kind="FOOTNOTE_ROLLUP_BREAK", doc_id=doc_id,
                    row_key=stripped, row_label=str(pcell["label"]),
                    period_key=p_key, col_header=str(pcell["col_key"]),
                    unit_kind=pcell["unit_kind"],
                    old=_cell_view(pcell),
                    new={"value": float(s["value"]), "lo": float(s["lo"]),
                         "hi": float(s["hi"]), "ulp": float(s["ulp"]),
                         "raw": "sum(breakdown rows)",
                         "verbatim": "; ".join(f"{c['label']} {c['raw']}" for c in s["used"])[:300],
                         "page": int(pcell["page"])},
                    scope_key=f"{stripped}|{p_key}|{pcell['unit_kind']}",
                    fp_a=fps[pi], fp_b=fps[j],
                    evidence=[ev_tag, f"period_match:{p_key}",
                              f"unit_match:{pcell['unit_kind']}"],
                    explanation_kind=ek, explanation_verbatim=ev,
                    children=_child_ev(s),
                    rowset_jaccard=_rowset_jaccard(fps[pi].get("row_labels") or [],
                                                   fps[j].get("row_labels") or []),
                    tol=tol, rel_tol=rel_tol)
                rec["primary_interval"] = rec["old_interval"]
                rec["breakdown_interval"] = rec["new_interval"]
                rec["primary_verbatim"] = rec["old_verbatim"]
                _emit(rec)

    # --- 2. Subtotal math inside each hierarchical table ---
    for j, tbl in enumerate(tbls):
        metas, cells, col_info, _col_alpha_j = evals[j]
        for blk in blocks_by[j]:
            if len(blk["children"]) < 2:
                continue
            ti = int(blk["total_idx"])
            rm = metas[ti]
            for ck, p_key, col_qual, _cm in col_info:
                if (j, ti, ck) in suppress_subtotal:
                    continue
                tot = cells.get((ti, ck))
                if tot is None or tot.get("num") is None or tot["unit_kind"] != "currency":
                    # Percent/per-share/share totals do not roll up
                    # additively across rows; currency columns only.
                    continue
                s = _children_sum([cells.get((ci, ck)) for ci in blk["children"]], tot)
                if s["status"] != "ok":
                    continue
                checked["subtotal_checks"] += 1
                if _intervals_agree(s["lo"], s["hi"], tot["lo"], tot["hi"],
                                     float(s["value"]), float(tot["value"]), tol, rel_tol):
                    continue
                ek, ev = _cue_cached( [int(tot["page"])], anchor=rm["label"],
                                         extra_texts=_fn_texts(j))
                rec = _make_break(
                    kind="SUBTOTAL_MATH_BREAK", doc_id=doc_id,
                    row_key=rm["row_key"], row_label=rm["label"],
                    period_key=p_key, col_header=ck, unit_kind=tot["unit_kind"],
                    old=_cell_view(tot), new=_sum_view(s, int(tot["page"])),
                    scope_key=f"table:{j}|{rm['stripped_key']}|{p_key}|{tot['unit_kind']}",
                    fp_a=fps[j], fp_b=fps[j],
                    evidence=[f"same_table:{j}", f"children:{len(s['used'])}"],
                    explanation_kind=ek, explanation_verbatim=ev,
                    children=_child_ev(s), tol=tol, rel_tol=rel_tol)
                rec["reported_interval"] = rec["old_interval"]
                rec["children_interval"] = rec["new_interval"]
                rec["reported_value"] = rec["old_value"]
                rec["children_sum"] = rec["new_value"]
                _emit(rec)

    # --- 1. Table vs prose ---
    render_set: set[str] | None = None

    def _get_render_set() -> set[str]:
        nonlocal render_set
        if render_set is None:
            rs: set[str] = set()
            for t in tbls:
                rs |= _table_render_lines(t)
            render_set = rs
        return render_set

    row_index: dict[str, list[tuple[int, int]]] = {}
    _n_qualified_rows = 0
    for j in range(len(tbls)):
        for ri, rm in enumerate(evals[j][0]):
            if rm["caption"] or not rm["sig"] or not rm["qualified_prose"]:
                continue
            _n_qualified_rows += 1
            for tok in rm["sig"]:
                row_index.setdefault(tok, []).append((j, ri))
    _row_index_keys = set(row_index)
    # Generic-token ceiling: a label tie made only of tokens shared by a
    # large fraction of all rows ("net", "current", "total") is noise.
    _df_thresh = max(3, int(0.04 * _n_qualified_rows))
    norm_pages_text: dict[int, str] = {}
    norm_pages_blks: dict[int, str] = {}

    def _page_contains_norm(pg_obj: Any, needle: str) -> bool:
        if not needle:
            return False
        pt = norm_pages_text.get(pg_obj.number)
        if pt is None:
            pt = grounding._norm_page_text(pg_obj)
            norm_pages_text[pg_obj.number] = pt
        if needle in pt:
            return True
        pb = norm_pages_blks.get(pg_obj.number)
        if pb is None:
            pb = grounding._norm_blocks_text(pg_obj)
            norm_pages_blks[pg_obj.number] = pb
        return bool(pb) and needle in pb

    _norm_lines_cache: dict[int, Any] = {}
    _DIGIT_RE = re.compile(r"\d")
    boxes_by_page_all: dict[int, list[tuple[float, float, float, float]]] = {}
    for t in tbls:
        for pk, bb in (t.get("bboxes_by_page") or {}).items():
            if bb and len(bb) == 4:
                boxes_by_page_all.setdefault(int(pk), []).append((
                    (float(bb[0]) - 2.0) * 2.0,
                    (float(bb[1]) - 2.0) * 2.0,
                    (float(bb[2]) + 2.0) * 2.0,
                    (float(bb[3]) + 2.0) * 2.0,
                ))

    from statistics import median as _median
    for pg in doc.pages:
        if getattr(pg, "sparse", False):
            continue
        _pg_text = pg.text or ""
        if doc.format == "HTML" and _pg_text and not _has_mention_hint(_pg_text):
            continue
        raw_lines: list[str] | None = None
        joined = ""
        if pg.blocks:
            # Block prose: table-interior blocks and large-font heading
            # blocks are not narrative. Heading tokens must not leak into
            # the segment that scope evidence is scored from.
            pboxes = boxes_by_page_all.get(pg.number)
            if pboxes:
                body_blocks = []
                for b in pg.blocks:
                    if not b.text.strip():
                        continue
                    _bb = b.bbox
                    _mx2 = _bb[0] + _bb[2]
                    _my2 = _bb[1] + _bb[3]
                    _inside = False
                    for x0, y0, x1, y1 in pboxes:
                        if x0 <= _mx2 <= x1 and y0 <= _my2 <= y1:
                            _inside = True
                            break
                    if not _inside:
                        body_blocks.append(b)
            else:
                body_blocks = [b for b in pg.blocks if b.text.strip()]
            if body_blocks:
                fss = [b.font_size for b in body_blocks if b.font_size]
                if fss:
                    _min_fs = min(fss)
                    _max_fs = max(fss)
                    if _max_fs >= _min_fs * 1.35:
                        med_fs = _median(fss) if len(fss) >= 6 else _min_fs
                        _cut_fs = med_fs * 1.35
                        prose_blocks = [b for b in body_blocks
                                        if not (b.font_size and b.font_size >= _cut_fs
                                                and len(b.text.split()) <= 14)]
                    else:
                        prose_blocks = body_blocks
                else:
                    prose_blocks = body_blocks
                prose_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
                joined = " ".join(
                    (" ".join(t.split()) if ("\n" in t or "\t" in t or "  " in t) else t.strip())
                    for b in prose_blocks for t in (b.text,)
                )
        if not joined:
            raw_lines = [ln for ln in _pg_text.splitlines() if ln.strip()]
            rs = _get_render_set()
            lines = [ln for ln in raw_lines if _norm_line(ln) not in rs]
            joined = " ".join(" ".join(lines).split())
        if not joined or not _has_mention_hint(joined):
            continue
        _segs = joined.replace(";", "\n").replace(". ", "\n").split("\n")
        for seg in _segs:
            seg = seg.strip()
            if len(seg) <= 3 or not _has_mention_hint(seg):
                continue
            _same_unit_spans: dict[str, list[tuple[int, int]]] = {}
            _parsed_mentions: list[tuple[Any, dict[str, Any], str]] = []
            for _mm in _MENTION_RE.finditer(seg):
                _pm2 = _parse_mention(seg, _mm)
                if _pm2 is None or _mention_vetoed(seg, _mm):
                    continue
                if _pm2["kind"] == "percent":
                    _u2 = "percent"
                else:
                    _afterx = seg[_mm.end():_mm.end() + 48]
                    _beforex = seg[max(0, _mm.start() - 48):_mm.start()]
                    _al = _afterx.lower()
                    _bl = _beforex.lower()
                    if (("per" in _al or "eps" in _al) and _PER_SHARE_RE.search(_afterx)) or (
                            ("per" in _bl or "eps" in _bl) and _PER_SHARE_RE.search(_beforex)):
                        _u2 = "per_share"
                    elif "share" in _al and _AFTER_SHARES_RE.match(_afterx):
                        _u2 = "shares"
                    else:
                        _u2 = "currency"
                _parsed_mentions.append((_mm, _pm2, _u2))
                _same_unit_spans.setdefault(_u2, []).append(_mm.span())
            if not _parsed_mentions:
                continue
            seg_toks = set(_scope_tokens(seg))
            if not (seg_toks & _row_index_keys):
                continue
            _seg_refs: set[tuple[int, int]] = set()
            _seg_refs_generic: set[tuple[int, int]] = set()
            for _tok in seg_toks:
                if len(_tok) >= 3:
                    _refs_tok = row_index.get(_tok, ())
                    if len(_refs_tok) <= _df_thresh:
                        _seg_refs.update(_refs_tok)
                    else:
                        _seg_refs_generic.update(_refs_tok)
            _ref_pool: dict[tuple[int, int], set[str]] = {}
            _ref_pool_generic: dict[tuple[int, int], set[str]] = {}
            for _ref in _seg_refs:
                _rm0 = evals[_ref[0]][0][_ref[1]]
                _m0 = _rm0["sig"] & seg_toks
                if _m0 and (len(_m0) * 2 >= len(_rm0["sig"])
                            or _rm0.get("unit_hint") == "per_share"):
                    _ref_pool[_ref] = _m0
            for _ref in _seg_refs_generic:
                _rm0 = evals[_ref[0]][0][_ref[1]]
                if _rm0.get("unit_hint") == "per_share":
                    _ref_pool_generic[_ref] = _rm0["sig"] & seg_toks
            _ref_pool_items = list(_ref_pool.items())
            _ref_pool_generic_items = list(_ref_pool_generic.items())
            if not _ref_pool_items and not (
                    _ref_pool_generic_items
                    and ("eps" in seg_toks or _PER_SHARE_RE.search(seg) is not None)):
                continue
            seg_grounded: bool | None = None  # lazy: only for bound mentions
            seg_low = seg.lower()
            _span_cache: dict[str, list[tuple[int, int]]] = {}

            _word_spans: dict[str, list[tuple[int, int]]] | None = None

            def _tok_spans(tok: str) -> Any:
                nonlocal _word_spans
                v = _span_cache.get(tok)
                if v is None:
                    if _word_spans is None:
                        _word_spans = {}
                        for mm in _ALNUM_TOK_RE.finditer(seg_low):
                            _word_spans.setdefault(mm.group(0), []).append(mm.span())
                    v1 = _word_spans.get(tok)
                    v2 = _word_spans.get(tok + "s")
                    v = (v1 + v2) if (v1 and v2) else (v1 or v2 or ())
                    _span_cache[tok] = v
                return v

            periods = _seg_periods(seg)
            for m, pm, unit in _parsed_mentions:
                # Label tie: best (recall, matched, label size) group wins.
                _near_cache: dict[str, bool] = {}
                _m_start = m.start()
                _m_end = m.end()

                def _tok_near(tok: str) -> bool:
                    hit = _near_cache.get(tok)
                    if hit is not None:
                        return hit
                    _ok = False
                    for _s0, _e0 in _tok_spans(tok):
                        if _e0 <= _m_start:
                            if _m_start - _e0 <= 60:
                                _ok = True
                                break
                        elif _s0 >= _m_end:
                            if _s0 - _m_end <= 15:
                                _ok = True
                                break
                        else:
                            _ok = True
                            break
                    _near_cache[tok] = _ok
                    return _ok

                cand_rows: dict[tuple[int, int], tuple[tuple[float, int, int], set[str]]] = {}
                _aug_ok = unit == "per_share" and (
                    "eps" in seg_toks or _PER_SHARE_RE.search(seg) is not None)
                # Generic-token refs can only bind via the per-share
                # phrase augmentation; otherwise the DF gate rejects
                # every tie they could produce (identical outcomes).
                _pool_iter = _ref_pool_items
                if _aug_ok and _ref_pool_generic_items:
                    _pool_iter = _ref_pool_items + _ref_pool_generic_items
                for ref, matched in _pool_iter:
                        rm = evals[ref[0]][0][ref[1]]
                        _aug = _aug_ok and rm.get("unit_hint") == "per_share"
                        if _aug:
                            matched = set(rm["sig"])
                        if not matched:
                            continue
                        recall = len(matched) / max(1, len(rm["sig"]))
                        if (len(rm["sig"]) >= 2 and recall < 1.0
                                and not any(len(t) >= 5 for t in matched)):
                            # Only short/generic label tokens matched
                            # ("note" in "Senior Notes"): not a tie.
                            continue
                        if not _aug and recall < 0.5:
                            continue
                        if not _aug:
                            # Only tokens near the figure can govern it:
                            # subject-before within 60 chars, or figure-
                            # first phrasing ("$1B of revenue") within 15.
                            matched = {t for t in matched if _tok_near(t)}
                        if not matched:
                            continue
                        recall = len(matched) / max(1, len(rm["sig"]))
                        if recall < 0.5:
                            continue
                        if min(len(row_index.get(t, ())) for t in matched) > _df_thresh:
                            # Tie made only of doc-wide generic tokens.
                            continue
                        # Matched-count first: a longer scoped label
                        # ("Total net revenues") must tie with its short
                        # form so scope evidence arbitrates, not recall.
                        score = (len(matched), recall, len(rm["sig"]))
                        cand_rows[ref] = (score, matched)
                if not cand_rows:
                    continue
                top_matched = max(v[0][0] for v in cand_rows.values())
                top_refs = [r for r, v in cand_rows.items() if v[0][0] == top_matched]
                bound_period = _nearest_period(periods, pm["span"])
                _spans_u = _same_unit_spans.get(unit, [])
                if len(periods) >= 2 and len(_spans_u) >= 2:
                    # Respectively-list sentences ("$77M, $114M and $100M
                    # during 2024, 2023 and 2022"): positional binding,
                    # never nearest-period guessing across a list.
                    _distinct_p = len({pk for _s, _e, pk in periods}) == len(periods)
                    _after_all = periods[0][0] >= _spans_u[-1][1]
                    _before_all = periods[-1][1] <= _spans_u[0][0]
                    if _distinct_p and (_after_all or _before_all):
                        if len(periods) == len(_spans_u):
                            bound_period = periods[sorted(_spans_u).index(pm["span"])][2]
                        else:
                            continue
                cand_cells: list[tuple[int, dict[str, Any]]] = []
                for (j, ri) in top_refs:
                    _metas, cells_j, col_info_j, col_alpha_j = evals[j]
                    for ck2, p_key2, _q2, _cm2 in col_info_j:
                        cell = cells_j.get((ri, ck2))
                        if cell is None or cell.get("num") is None:
                            continue
                        if cell["unit_kind"] != unit:
                            continue
                        if bound_period and cell["period_key"] != bound_period:
                            continue
                        _calpha = col_alpha_j.get(ck2) or frozenset()
                        if _calpha and not (_calpha & seg_toks):
                            # Metric-named column (salary, ebitda, ...):
                            # the mention must name that metric, not just
                            # a person/entity row stub.
                            continue
                        cand_cells.append((j, cell))
                if len(tbls) >= 2 and cand_cells:
                    # Single-token row labels (person/entity stubs) need
                    # distinctive scope evidence beyond the label itself.
                    _ev_stop = {"the", "a", "an", "was", "were", "in", "of",
                                "for", "million", "billion", "thousand", "percent"}
                    _filtered: list[tuple[int, dict[str, Any]]] = []
                    for _j2, _c2 in cand_cells:
                        _rm2 = evals[_j2][0][int(_c2["row_idx"])]
                        if len(_rm2["sig"]) != 1:
                            _filtered.append((_j2, _c2))
                            continue
                        _ev2 = {t for t in (seg_toks & _fp_tokens(fps[_j2]))
                                - _rm2["sig"] - _ev_stop
                                if len(t) >= 4 and not t.isdigit()}
                        if _ev2:
                            _filtered.append((_j2, _c2))
                    cand_cells = _filtered
                if bound_period == "":
                    if len({c["period_key"] for _j, c in cand_cells}) != 1:
                        continue
                if not cand_cells:
                    continue
                # Fast-path agreement check BEFORE expensive page grounding:
                # ~95% of bound mentions match their table cell and emit no
                # break; only conflicting mentions need full-page normalization.
                mint = {"value": pm["value"], "lo": pm["lo"], "hi": pm["hi"], "ulp": pm["ulp"]}
                if any(_intervals_agree(mint["lo"], mint["hi"], c["lo"], c["hi"],
                                         mint["value"], float(c["value"]), tol, rel_tol,
                                         scale_pass=True)
                       for _j, c in cand_cells):
                    checked["prose_mentions"] += 1
                    continue
                # Lazy grounding (perf): normalize only conflicting bound mentions.
                # Assembled segments may span removed table lines and fail
                # whole-string containment; the mention's own source line
                # is then the grounded verbatim (fail closed otherwise).
                if seg_grounded is None:
                    if _pg_text and seg in _pg_text:
                        seg_grounded = True
                    else:
                        seg_grounded = _page_contains_norm(pg, grounding.normalize_text_for_matching(seg))
                if seg_grounded:
                    seg_verbatim = seg[:240]
                else:
                    raw_norm = grounding.normalize_text_for_matching(pm["raw"])
                    if not _page_contains_norm(pg, raw_norm):
                        continue
                    if raw_lines is None:
                        raw_lines = [ln for ln in (pg.text or "").splitlines() if ln.strip()]
                    # Incremental: normalize digit-bearing lines on demand
                    # (mention raws always carry digits), stop at first hit.
                    _entry = _norm_lines_cache.get(pg.number)
                    if _entry is None:
                        _entry = [[], 0]
                        _norm_lines_cache[pg.number] = _entry
                    _pairs, _nidx = _entry
                    seg_verbatim = seg[:240]
                    for _ln2, _nln2 in _pairs:
                        if raw_norm in _nln2:
                            seg_verbatim = _ln2.strip()[:240]
                            break
                    else:
                        while _nidx < len(raw_lines):
                            _ln2 = raw_lines[_nidx]
                            _nidx += 1
                            if _DIGIT_RE.search(_ln2):
                                _nln2 = grounding.normalize_text_for_matching(_ln2)
                                _pairs.append((_ln2, _nln2))
                                if raw_norm in _nln2:
                                    seg_verbatim = _ln2.strip()[:240]
                                    break
                        _entry[1] = _nidx
                checked["prose_mentions"] += 1
                cand_tables = sorted({j for j, _c in cand_cells})
                common_overlap = (max(float(c["lo"]) for _j, c in cand_cells)
                                  <= min(float(c["hi"]) for _j, c in cand_cells))
                chosen: tuple[int, dict[str, Any]] | None = None
                scope_evidence: list[str] = []
                if len(cand_tables) == 1 or common_overlap:
                    chosen = min(cand_cells,
                                 key=lambda jc: (jc[0], int(jc[1]["row_idx"]), str(jc[1]["col_key"])))
                    scope_evidence = [f"label_match:{chosen[1]['label']}"]
                else:
                    fp_toks = {j: _fp_tokens(fps[j]) for j in cand_tables}
                    shared = set.intersection(*fp_toks.values()) if fp_toks else set()
                    label_toks = set()
                    for j0, ri0 in top_refs:
                        label_toks |= evals[j0][0][ri0]["sig"]
                    ev_scores: dict[int, set[str]] = {}
                    _ev_stop = {"the", "a", "an", "was", "were", "in", "of", "for",
                                "million", "billion", "thousand", "percent"}
                    for j0 in cand_tables:
                        ev_scores[j0] = {t for t in (seg_toks & fp_toks[j0])
                                         - shared - label_toks
                                         if len(t) >= 4 and not t.isdigit()
                                         and t not in _ev_stop}
                    best_ev = max((len(v) for v in ev_scores.values()), default=0)
                    winners = [j0 for j0, v in ev_scores.items() if len(v) == best_ev]
                    if best_ev >= 1 and len(winners) == 1:
                        wj = winners[0]
                        chosen = min((jc for jc in cand_cells if jc[0] == wj),
                                     key=lambda jc: (int(jc[1]["row_idx"]), str(jc[1]["col_key"])))
                        scope_evidence = [f"label_match:{chosen[1]['label']}",
                                          f"scope_tokens:{sorted(ev_scores[wj])}"]
                    else:
                        suppressed.append({
                            "kind": "TABLE_PROSE_CONFLICT", "status": "SEGMENT_COLLISION",
                            "reason": "ambiguous_scope",
                            "row_key": evals[top_refs[0][0]][0][top_refs[0][1]]["row_key"],
                            "period_key": str(cand_cells[0][1]["period_key"]),
                            "unit_kind": unit, "doc_id": doc_id,
                            "prose_value": mint["value"],
                            "prose_interval": [mint["lo"], mint["hi"]],
                            "prose_verbatim": seg[:240],
                            "page_number": pg.number,
                            "candidates": [{"table_index": j0,
                                            "value": float(c0["value"]),
                                            "interval": [float(c0["lo"]), float(c0["hi"])],
                                            "fingerprint": fps[j0]}
                                           for j0, c0 in cand_cells],
                        })
                        continue
                assert chosen is not None
                cj, ccell = chosen
                rm_c = evals[cj][0][int(ccell["row_idx"])]
                ek, ev = _cue_cached( [pg.number], anchor=seg[:40],
                                         extra_texts=_fn_texts(cj))
                rec = _make_break(
                    kind="TABLE_PROSE_CONFLICT", doc_id=doc_id,
                    row_key=rm_c["row_key"], row_label=str(ccell["label"]),
                    period_key=str(ccell["period_key"]), col_header=str(ccell["col_key"]),
                    unit_kind=unit, old=_cell_view(ccell),
                    new={"value": mint["value"], "lo": mint["lo"], "hi": mint["hi"],
                         "ulp": mint["ulp"], "raw": pm["raw"],
                         "verbatim": seg_verbatim, "page": pg.number},
                    scope_key=f"{rm_c['row_key']}|{ccell['period_key']}|{unit}",
                    fp_a=fps[cj],
                    fp_b={"page_number": pg.number, "segment_tokens": sorted(seg_toks)},
                    evidence=scope_evidence + [f"period:{ccell['period_key']}"],
                    explanation_kind=ek, explanation_verbatim=ev,
                    tol=tol, rel_tol=rel_tol)
                rec["table_interval"] = rec["old_interval"]
                rec["prose_interval"] = rec["new_interval"]
                rec["table_value"] = rec["old_value"]
                rec["prose_value"] = rec["new_value"]
                rec["table_verbatim"] = rec["old_verbatim"]
                rec["prose_verbatim"] = rec["new_verbatim"]
                _emit(rec)

    unexplained = [b for b in breaks if not b["explained"]]
    by_kind = {"TABLE_PROSE_CONFLICT": 0, "SUBTOTAL_MATH_BREAK": 0, "FOOTNOTE_ROLLUP_BREAK": 0}
    for b in unexplained:
        if b["kind"] in by_kind:
            by_kind[b["kind"]] += 1
    checked_total = sum(checked.values())
    return {
        "decision": "VERIFIED" if (not unexplained and checked_total > 0) else "NEEDS_REVIEW",
        "doc_id": doc_id,
        "breaks": breaks,
        "items": breaks,
        "findings": breaks,
        "table_prose_conflict_count": by_kind["TABLE_PROSE_CONFLICT"],
        "subtotal_math_break_count": by_kind["SUBTOTAL_MATH_BREAK"],
        "footnote_rollup_break_count": by_kind["FOOTNOTE_ROLLUP_BREAK"],
        "explained_count": len(breaks) - len(unexplained),
        "break_count": len(unexplained),
        "suppressed_candidates": suppressed,
        "suppressed_count": len(suppressed),
        "checked": checked,
        "table_count": len(tbls),
        "table_scopes": fps,
    }


def discover_internal_breaks(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Fan ``scan_internal_breaks`` out over filings and aggregate counts.

    Thin orchestration only (re-exported by ``qleric.discover``); all
    scanning lives in ``scan_internal_breaks`` above.
    """
    entries = _normalize_doc_inputs(docs, doc_ids, None)
    per_doc: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    counts = {"TABLE_PROSE_CONFLICT": 0, "SUBTOTAL_MATH_BREAK": 0, "FOOTNOTE_ROLLUP_BREAK": 0}
    explained_n = 0
    _shared_eval_cache: dict[Any, Any] = {}
    for did, doc, _role in entries:
        res = scan_internal_breaks(doc, did, tol=tol, rel_tol=rel_tol,
                                   tbls=(tbls_by_id.get(id(doc)) if tbls_by_id else None),
                                   _eval_cache=_shared_eval_cache)
        per_doc[did] = res
        for b in res["breaks"]:
            if b.get("kind") in counts and not b.get("explained"):
                counts[str(b["kind"])] += 1
            if b.get("explained"):
                explained_n += 1
            candidates.append(b)
        suppressed.extend(res.get("suppressed_candidates") or [])
    all_verified = bool(per_doc) and all(
        r.get("decision") == "VERIFIED" for r in per_doc.values())
    return {
        "decision": "VERIFIED" if all_verified else "NEEDS_REVIEW",
        "documents": per_doc,
        "doc_ids": [did for did, _doc, _r in entries],
        "candidates": candidates,
        "findings": candidates,
        "break_count": sum(counts.values()),
        "table_prose_conflict_count": counts["TABLE_PROSE_CONFLICT"],
        "subtotal_math_break_count": counts["SUBTOTAL_MATH_BREAK"],
        "footnote_rollup_break_count": counts["FOOTNOTE_ROLLUP_BREAK"],
        "explained_count": explained_n,
        "suppressed_candidates": suppressed,
        "suppressed_count": len(suppressed),
    }


# ---------------------------------------------------------------------------
# Leg 45.1: reconciliation-formula extraction and structural drift diff.
#
# A formula is an additive bridge verified at $0 on printed-precision
# intervals:  Base_Metric + adj_1 + ... = Headline_Metric  (signed sum of
# the component intervals agrees with the headline interval). Bridges are
# located per period column from three headline tiers: total/subtotal rows
# (hierarchical blocks), non-GAAP-basis rows, and rows closing a table
# whose heading carries a reconciliation cue (plus the last data row of a
# subtable). Fail-closed: a candidate whose signed component sum disagrees
# is listed under unverified_formulas, never diffed.
# ---------------------------------------------------------------------------

FORMULA_DRIFT_VERSION = "45.1"

_DUR_9M_RE = re.compile(r"(?i)\b(?:nine|9)\s*months?\b")
_DUR_6M_RE = re.compile(r"(?i)\b(?:six|6)\s*months?\b")
_DUR_3M_RE = re.compile(r"(?i)\b(?:three|3)\s*months?\b")
_DUR_FY_RE = re.compile(r"(?i)\b(?:twelve|12)\s*months?\b|\byears?\b|\bfiscal\b|\bfull\s+year\b|\bannual\b")
_RECON_CUE_RE = re.compile(r"(?i)\breconcil\w*\b")
_LESS_CUE_RE = re.compile(r"(?i)^\s*(?:less|deduct\w*|minus|subtract\w*)\b\s*[:\-]?\s*")
_ADD_CUE_RE = re.compile(r"(?i)^\s*add(?:back)?\b\s*[:\-]?\s*")
_CAP_CUE_RE = re.compile(
    r"(?i)\b(?:capped|cap\s+(?:of|at)|not\s+to\s+exceed|up\s+to|limited\s+to|"
    r"maximum\s+of|max\.?\s+of|ceiling\s+of|no\s+more\s+than)\b")
_CAP_NUM_RE = re.compile(
    r"([$€£¥])?\s*(\d[\d,]*(?:\.\d+)?)\s*(%|percent|percentage|million|billion|thousand)?", re.I)
_FN_MARKER_RE = re.compile(r"\((?:\d{1,2}|[a-h*])\)|\[\d{1,2}\]|\*|†|‡")
_DASH_CELL_RE = re.compile(r"(?i)^\s*(?:-|—|–|--)\s*$|^\s*nil\s*$")
_PERIOD_DURATIONS = ("3M", "6M", "9M", "FY", "UNKNOWN")


def _formula_duration(col_header: str, period_key: str) -> str:
    """Period-length enum {3M,6M,9M,FY,UNKNOWN} for one bridge column.

    Explicit length phrases in the printed header win (three/six/nine
    months, year/twelve months); fallbacks: bare year = FY, quarter
    label = 3M, point-in-time ISO date = UNKNOWN (duration unknowable).
    """
    head = col_header or ""
    if _DUR_9M_RE.search(head): return "9M"
    if _DUR_6M_RE.search(head): return "6M"
    if _DUR_3M_RE.search(head): return "3M"
    if _DUR_FY_RE.search(head): return "FY"
    pk = period_key or ""
    if re.fullmatch(r"(?:19|20)\d{2}", pk): return "FY"
    if re.match(r"(?i)q[1-4]\s", pk + " "): return "3M"
    return "UNKNOWN"


def _parse_cap_bound(label: str) -> dict[str, Any] | None:
    """Cap bound stated in a component label, else None.

    Cues: capped / cap of|at / not to exceed / up to / limited to /
    maximum|max of / ceiling of / no more than. A following number is a
    percent bound when it carries %/percent, a currency bound when it
    carries a currency symbol or scale word, else a plain bound.
    """
    s = label or ""
    m = _CAP_CUE_RE.search(s)
    if not m: return None
    tail = s[m.end():m.end() + 64]
    nm = _CAP_NUM_RE.search(tail)
    if not nm: return None
    try:
        val = float(nm.group(2).replace(",", ""))
    except ValueError:
        return None
    unit = (nm.group(3) or "").lower()
    cur = nm.group(1) or ""
    if unit in ("%", "percent", "percentage"):
        kind, scaled = "percent", val
    elif cur or unit in ("million", "billion", "thousand"):
        kind = "currency"
        scaled = val * _SCALE_WORD_MULT.get(unit, 1.0)
    else:
        after = tail[nm.end():nm.end() + 12].lower()
        kind, scaled = ("percent", val) if ("%" in after or "percent" in after) else ("plain", val)
    return {"kind": kind, "value": float(scaled), "raw": nm.group(0).strip(),
            "cue": m.group(0).strip().lower()}


def _signed_cell_view(cell: dict[str, Any]) -> dict[str, Any]:
    """Signed interval view: Less:/deduct rows subtract, Add: rows add.

    Less-cue rows print as positive magnitudes but enter the bridge
    negatively (idempotent under parentheses); Add-cue rows enter as
    positive magnitude; all other rows keep their printed sign.
    """
    view = dict(cell)
    label = str(cell.get("label") or "")
    lo, hi = float(cell["lo"]), float(cell["hi"])
    if _LESS_CUE_RE.match(label):
        m_lo, m_hi = _mag_interval(lo, hi)
        view["lo"], view["hi"] = -m_hi, -m_lo
        view["value"] = -abs(float(cell["value"]))
    elif _ADD_CUE_RE.match(label):
        m_lo, m_hi = _mag_interval(lo, hi)
        view["lo"], view["hi"] = m_lo, m_hi
        view["value"] = abs(float(cell["value"]))
    return view


def _sign_class(lo: float, hi: float) -> str:
    if lo > 0.0: return "+"
    if hi < 0.0: return "-"
    return "0"


def _formula_atoms(formula: dict[str, Any]) -> dict[str, Any]:
    """Bridge atoms for downstream gates (identity v2).

    Identity = headline key + ordered per-component (row_key, sign,
    signed value) + cap bounds (row_key, kind, value; raw excluded) +
    footnote crossrefs. Operators are the per-component sign classes,
    kept for compatibility. Any injected, dropped, renamed, sign-flipped
    or magnitude-surged component changes the identity; only a bridge
    identical in keys, signs and values reads equal. Components always
    carry >= 2 entries here, so an empty atom set is never presented as
    a positive identity match.
    """
    bounds = [{"row_key": c["row_key"], "kind": c["cap"]["kind"],
               "value": c["cap"]["value"], "raw": c["cap"]["raw"]}
              for c in formula["components"] if c.get("cap")]
    components = [{"row_key": c["row_key"],
                   "sign": _sign_class(float(c["interval"][0]), float(c["interval"][1])),
                   "value": float(c["signed_value"])}
                  for c in formula["components"]]
    operators = [c["sign"] for c in components]
    crossrefs: list[str] = []
    for lab in [formula["headline"]["row_label"]] + [c["row_label"] for c in formula["components"]]:
        for mk in _FN_MARKER_RE.findall(str(lab or "")):
            if mk not in crossrefs:
                crossrefs.append(mk)
    return {"headline_key": formula["headline_key"], "bounds": bounds,
            "operators": operators, "crossrefs": crossrefs, "components": components}


def _extract_recon_formulas(
    doc: Document, doc_id: str, doc_index: int,
    tbls: Sequence[dict[str, Any]], *,
    tol: float, rel_tol: float,
    eval_cache: dict[Any, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verified additive bridges of one filing, plus unverified candidates."""
    formulas: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []
    if not tbls: return formulas, unverified
    _pages_by_num = {p.number: p for p in doc.pages}
    _boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for _t in tbls:
        for _pk, _bb in (_t.get("bboxes_by_page") or {}).items():
            if _bb and len(_bb) == 4:
                _boxes_by_page.setdefault(int(_pk), []).append(
                    (float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])))
    evals = [_eval_table_cells(t, doc, eval_cache) for t in tbls]
    fps = [_table_scope_fingerprint(t, doc, i, boxes_by_page=_boxes_by_page,
                                    pages_by_num=_pages_by_num) if evals[i][2] else {}
           for i, t in enumerate(tbls)]
    verb_cache: dict[tuple[int, str, str], str] = {}
    _lines_cache: dict[int, list[str]] = {}
    _val_index: dict[tuple[int, str], list[str]] = {}
    _toks_cache: dict[str, list[str]] = {}

    def _verb(cell: dict[str, Any]) -> str:
        key = (int(cell["page"]), str(cell["label"]), str(cell["raw"]))
        v = verb_cache.get(key)
        if v is None:
            v = _ground_cell_verbatim(doc, int(cell["page"]), str(cell["label"]),
                                      str(cell["raw"]), lines_cache=_lines_cache,
                                      val_index=_val_index, toks_cache=_toks_cache,
                                      pages_by_num=_pages_by_num) or f"{cell['label']} {cell['raw']}".strip()
            verb_cache[key] = v
        return v

    for ti, tbl in enumerate(tbls):
        metas, cells, col_info, _ca = evals[ti]
        if not col_info or not metas: continue
        tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
        blocks = _total_blocks(tbl, metas)
        block_children = {int(b["total_idx"]): list(b["children"]) for b in blocks}
        fp = fps[ti] if ti < len(fps) else {}
        cue_text = " ".join([str(fp.get("heading") or ""),
                             " ".join(str(x or "") for x in (fp.get("subtable_titles") or [])),
                             str(tbl.get("continued_caption") or "")])
        recon_cue = bool(_RECON_CUE_RE.search(cue_text))
        last_data: dict[int, int] = {}
        for i, m in enumerate(metas):
            if m["kind"] == "data" and not m["caption"]:
                last_data[int(m["subtable"])] = i
        tier_a: list[int] = []
        tier_b: list[tuple[int, bool]] = []  # (row_idx, record_if_unverified)
        for i, m in enumerate(metas):
            if m["caption"]: continue
            if m["kind"] in ("subtotal", "total"):
                tier_a.append(i)
            elif m["kind"] == "data":
                ng = detect_basis(str(m["label"])) == "non_gaap"
                if ng:
                    tier_b.append((i, True))
                elif recon_cue or last_data.get(int(m["subtable"])) == i:
                    tier_b.append((i, False))
        seen_h: set[tuple[int, str]] = set()
        candidates: list[tuple[int, list[int], bool]] = []
        for h in tier_a:
            ch = block_children.get(h) or []
            if len(ch) >= 2: candidates.append((h, ch, True))
        for h, rec_unver in tier_b:
            if (h, "") in [(x[0], "") for x in candidates]: continue
            lst: list[int] = []
            j = h - 1
            while j >= 0 and int(metas[j]["subtable"]) == int(metas[h]["subtable"]):
                mj = metas[j]
                if mj["kind"] == "section" or mj["caption"]: break
                if mj["kind"] in ("subtotal", "total"): break
                if int(mj["indent"]) < int(metas[h]["indent"]): break
                lst.append(j); j -= 1
            lst.reverse()
            if len(lst) >= 2: candidates.append((h, lst, rec_unver))
        for h, children, rec_unver in candidates:
            hm = metas[h]
            head_key = _stripped_total_key(str(hm["label"]))
            if not head_key: continue
            for ck, p_key, col_qual, _cm in col_info:
                if col_qual == "adjustment": continue
                if (h, ck) in seen_h: continue
                seen_h.add((h, ck))
                head = cells.get((h, ck))
                # Dash substitution below is component-only: a dash or
                # blank headline is a missing headline, never a 0.0
                # target manufactured by the extractor.
                if head is None or head.get("num") is None or head["unit_kind"] == "unknown":
                    continue
                raw_children = [cells.get((ci, ck)) for ci in children]
                if any(c is None or c.get("num") is None for c in raw_children):
                    # Explicit dash cells (-, —, –, --, nil) print an exact
                    # zero. Substitute 0.0 (ULP 0.0) only when every
                    # missing component is such a dash AND at least two
                    # printed components are non-zero AND the strict
                    # signed sum gate below still passes. Truly blank or
                    # absent cells stay fail-closed as blank_component.
                    _missing = [c for c in raw_children if c is None or c.get("num") is None]
                    _nonzero = sum(1 for c in raw_children if c is not None and c.get("num"))
                    if not (all(c is not None and _DASH_CELL_RE.match(str(c["raw"]))
                                for c in _missing) and _nonzero >= 2):
                        if rec_unver:
                            unverified.append({
                                "reason": "UNVERIFIED_FORMULA", "status": "SUPPRESSED",
                                "doc_id": doc_id, "doc_index": doc_index,
                                "headline_key": head_key, "headline_label": str(hm["label"]),
                                "period_key": p_key, "col_header": str(ck),
                                "detail": "blank_component", "table_index": ti,
                                "page_number": int(hm["page"])})
                        continue
                    raw_children = [
                        ({**c, "num": 0.0, "value": 0.0, "lo": 0.0, "hi": 0.0,
                          "ulp": 0.0, "unit_kind": str(head["unit_kind"]),
                          "_dash_zero": True}
                         if (c is not None and c.get("num") is None) else c)
                        for c in raw_children]
                def _corr(c: dict[str, Any]) -> dict[str, Any]:
                    # A % inside a label cap bound ("capped at 15% ...")
                    # classifies the row percent, but the printed cell is
                    # a currency amount at table scale. Re-scale such a
                    # cell when the headline is currency and the printed
                    # cell itself carries no % suffix; the signed sum
                    # gate below still verifies the bridge.
                    if (head["unit_kind"] == "currency" and c["unit_kind"] == "percent"
                            and not str(c["raw"]).rstrip().endswith("%")):
                        mult = tbl_scale if tbl_scale > 0 else 1.0
                        v = dict(c)
                        val = float(c["num"]) * mult
                        ulp = _printed_ulp(str(c["raw"]), mult)
                        v["value"], v["ulp"] = val, ulp
                        v["lo"], v["hi"] = val - ulp * 0.5, val + ulp * 0.5
                        v["unit_kind"] = "currency"
                        return v
                    return c

                corr_children = [_corr(c) for c in raw_children if c is not None]
                signed_children = [_signed_cell_view(c) for c in corr_children]
                signed_head = _signed_cell_view(head)
                s = _children_sum(signed_children, signed_head)
                if s["status"] != "ok" or len(s["used"]) != len(children):
                    if rec_unver:
                        unverified.append({
                            "reason": "UNVERIFIED_FORMULA", "status": "SUPPRESSED",
                            "doc_id": doc_id, "doc_index": doc_index,
                            "headline_key": head_key, "headline_label": str(hm["label"]),
                            "period_key": p_key, "col_header": str(ck),
                            "detail": (f"children_sum_{s['status']}" if s["status"] != "ok"
                                       else "children_sum_incomplete"), "table_index": ti,
                            "page_number": int(hm["page"])})
                    continue
                gap = _interval_gap(float(s["lo"]), float(s["hi"]),
                                    float(head["lo"]), float(head["hi"]))
                floor = _tol_floor(tol, rel_tol, float(s["value"]), float(head["value"]))
                residual = float(head["value"]) - float(s["value"])
                if gap > floor:
                    if rec_unver:
                        unverified.append({
                            "reason": "UNVERIFIED_FORMULA", "status": "SUPPRESSED",
                            "doc_id": doc_id, "doc_index": doc_index,
                            "headline_key": head_key, "headline_label": str(hm["label"]),
                            "period_key": p_key, "col_header": str(ck),
                            "detail": "sum_disagrees", "table_index": ti,
                            "page_number": int(hm["page"]),
                            "residual": residual, "interval_gap": gap,
                            "sum_value": float(s["value"]),
                            "headline_value": float(head["value"])})
                    continue
                comps: list[dict[str, Any]] = []
                for pos, (ci, raw_c, corr_c, sign_c) in enumerate(zip(children, raw_children, corr_children, signed_children)):
                    cm = metas[ci]
                    comps.append({
                        "row_key": str(cm["row_key"]),
                        "stripped_key": str(cm["stripped_key"]),
                        "row_label": str(raw_c["label"]),
                        "role": "base" if pos == 0 else "adjustment",
                        "raw_value": str(raw_c["raw"]),
                        "scaled_value": float(corr_c["value"]),
                        "signed_value": float(sign_c["value"]),
                        "interval": [float(sign_c["lo"]), float(sign_c["hi"])],
                        "ulp": float(sign_c["ulp"]),
                        "unit_kind": str(sign_c["unit_kind"]),
                        "basis": str(cm["basis"]),
                        "page_number": int(raw_c["page"]),
                        "verbatim": _verb(raw_c),
                        "dash_zero": bool(corr_c.get("_dash_zero")),
                        "cap": _parse_cap_bound(str(raw_c["label"])),
                    })
                headline = {
                    "row_key": str(hm["row_key"]),
                    "stripped_key": head_key,
                    "row_label": str(head["label"]),
                    "kind": str(hm["kind"]),
                    "basis": str(hm["basis"]),
                    "raw_value": str(head["raw"]),
                    "scaled_value": float(head["value"]),
                    "signed_value": float(head["value"]),
                    "interval": [float(head["lo"]), float(head["hi"])],
                    "ulp": float(head["ulp"]),
                    "unit_kind": str(head["unit_kind"]),
                    "page_number": int(head["page"]),
                    "verbatim": _verb(head),
                }
                formulas.append({
                    "doc_index": doc_index, "doc_id": doc_id,
                    "headline_key": head_key,
                    "headline_row_key": str(hm["row_key"]),
                    "headline_label": str(hm["label"]),
                    "period_key": p_key, "col_header": str(ck),
                    "col_qualifier": col_qual,
                    "period_duration": _formula_duration(str(ck), p_key),
                    "unit_kind": str(head["unit_kind"]),
                    "basis": str(hm["basis"]),
                    "table_index": ti, "subtable_index": int(hm["subtable"]),
                    "page_number": int(head["page"]),
                    "headline": headline,
                    "components": comps,
                    "base_key": comps[0]["row_key"] if comps else "",
                    "sum_eq": True,
                    "residual": residual,
                    "residual_usd": (residual if head["unit_kind"] == "currency" else None),
                    "sum_value": float(s["value"]),
                    "sum_interval": [float(s["lo"]), float(s["hi"])],
                    "headline_value": float(head["value"]),
                    "interval_gap": gap,
                    "scope_fingerprint": fp,
                })
    return formulas, unverified


def _pct_points(impact: float | None, headline: float | None) -> float | None:
    """Signed impact as percent-points of the headline (0.01 = 0.01%)."""
    if impact is None or not headline:
        return None
    return 100.0 * float(impact) / float(headline)


def _stem_overlap(a: str, b: str) -> float:
    """Stem overlap coefficient |A∩B|/min(|A|,|B|) over label stems."""
    sa, sb = normalize_stems(a or ""), normalize_stems(b or "")
    if not sa or not sb: return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def _numeric_agree(o: dict[str, Any], n: dict[str, Any], tol: float, rel_tol: float) -> bool:
    """Signed printed-precision interval agreement between two components."""
    gap = _interval_gap(float(o["interval"][0]), float(o["interval"][1]),
                        float(n["interval"][0]), float(n["interval"][1]))
    return gap <= _tol_floor(tol, rel_tol, float(o["signed_value"]), float(n["signed_value"]))


def _pair_formula_transition(
    old_fs: list[dict[str, Any]], new_fs: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], str]], list[dict[str, Any]]]:
    """Pair verified bridges across one filing transition (fail-closed)."""
    pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    paired_old: set[int] = set()
    paired_new: set[int] = set()

    def _cue_ok(o: dict[str, Any], n: dict[str, Any]) -> bool:
        return not _cue_conflict(dict(o.get("scope_fingerprint") or {}),
                                 dict(n.get("scope_fingerprint") or {}))

    def _unpaired(f: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"kind": "UNPAIRED_FORMULA", "reason": reason, "status": "SUPPRESSED",
                "headline_key": f["headline_key"], "headline_label": f["headline_label"],
                "period_key": f["period_key"], "period_duration": f["period_duration"],
                "unit_kind": f["unit_kind"], "doc_id": f["doc_id"],
                "doc_index": f["doc_index"], "table_index": f["table_index"],
                "page_number": f["page_number"]}

    unpaired: list[dict[str, Any]] = []
    keys = sorted({(f["headline_key"], f["unit_kind"]) for f in old_fs}
                  | {(f["headline_key"], f["unit_kind"]) for f in new_fs})
    for hk, unit in keys:
        olds = sorted([f for f in old_fs if f["headline_key"] == hk and f["unit_kind"] == unit],
                      key=lambda f: (f["period_key"], f["table_index"], f["page_number"]))
        news = sorted([f for f in new_fs if f["headline_key"] == hk and f["unit_kind"] == unit],
                      key=lambda f: (f["period_key"], f["table_index"], f["page_number"]))
        o_by_p: dict[str, list[dict[str, Any]]] = {}
        n_by_p: dict[str, list[dict[str, Any]]] = {}
        for f in olds: o_by_p.setdefault(f["period_key"], []).append(f)
        for f in news: n_by_p.setdefault(f["period_key"], []).append(f)
        for p_key in sorted(set(o_by_p) & set(n_by_p)):
            o_p, n_p = o_by_p[p_key], n_by_p[p_key]
            if len(o_p) != len(n_p): continue
            for o, n in zip(o_p, n_p):
                if not _cue_ok(o, n):
                    unpaired.append(_unpaired(o, "scope_cue_conflict"))
                    unpaired.append(_unpaired(n, "scope_cue_conflict"))
                    paired_old.add(id(o)); paired_new.add(id(n))
                    continue
                pairs.append((o, n, "same_period"))
                paired_old.add(id(o)); paired_new.add(id(n))
        # Rolled-period pairing only for a lone bridge per side: with
        # comparative columns present, an unmatched period is not the
        # next period rolled forward, it is simply unpaired evidence.
        if len(olds) == 1 and len(news) == 1 and id(olds[0]) not in paired_old and id(news[0]) not in paired_new:
            o, n = olds[0], news[0]
            if _cue_ok(o, n):
                pairs.append((o, n, "rolled_period"))
                paired_old.add(id(o)); paired_new.add(id(n))
            else:
                unpaired.append(_unpaired(o, "scope_cue_conflict"))
                unpaired.append(_unpaired(n, "scope_cue_conflict"))
                paired_old.add(id(o)); paired_new.add(id(n))
    for f in old_fs:
        if id(f) not in paired_old:
            unpaired.append(_unpaired(f, "UNPAIRED_FORMULA"))
    for f in new_fs:
        if id(f) not in paired_new:
            unpaired.append(_unpaired(f, "UNPAIRED_FORMULA"))
    return pairs, unpaired


def _diff_formula_pair(
    old_f: dict[str, Any], new_f: dict[str, Any], match_type: str, *,
    tol: float, rel_tol: float,
    min_abs_usd: float, min_rel_impact_pct: float, surge_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Component-set diff of one paired bridge (rename -> floors -> emit)."""
    thresholds = {"min_abs_usd": float(min_abs_usd),
                  "min_rel_impact_pct": float(min_rel_impact_pct),
                  "min_rel_impact_fraction": float(min_rel_impact_pct) / 100.0,
                  "semantics": "AND", "surge_ratio": float(surge_ratio)}
    unit = str(new_f["unit_kind"])
    is_ccy = unit == "currency"
    head_old = float(old_f["headline_value"])
    head_new = float(new_f["headline_value"])
    dur_old, dur_new = str(old_f["period_duration"]), str(new_f["period_duration"])
    same_period = str(old_f["period_key"]) == str(new_f["period_key"])
    atoms_old, atoms_new = _formula_atoms(old_f), _formula_atoms(new_f)
    findings: list[dict[str, Any]] = []
    cosmetics: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []

    def _floors_failed(impact_usd: float | None, pct_pts: float | None,
                       bypass: bool = False) -> list[str]:
        if bypass: return []
        failed: list[str] = []
        if is_ccy and impact_usd is not None and abs(float(impact_usd)) < float(min_abs_usd):
            failed.append("min_abs_usd")
        if pct_pts is None or abs(float(pct_pts)) < float(min_rel_impact_pct):
            failed.append("min_rel_impact_pct")
        return failed

    def _base(kind: str, o: dict[str, Any] | None, n: dict[str, Any] | None,
              impact_signed: float | None, pct_primary: float | None,
              match_kind: str) -> dict[str, Any]:
        old_v = float(o["signed_value"]) if o else 0.0
        new_v = float(n["signed_value"]) if n else 0.0
        delta = new_v - old_v
        impact_usd = (float(impact_signed) if (is_ccy and impact_signed is not None) else None)
        pct_abs = abs(float(pct_primary)) if pct_primary is not None else None
        return {
            "kind": kind, "status": kind, "classification": kind,
            "decision": "NEEDS_REVIEW", "contradiction": True,
            "explained": False, "explanations": [], "explanation": None,
            "headline_key": new_f["headline_key"],
            "headline_label": new_f["headline_label"],
            "headline_label_old": old_f["headline_label"],
            "headline_label_new": new_f["headline_label"],
            "headline_value": head_new,
            "headline_value_old": head_old,
            "headline_value_new": head_new,
            "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"],
            "period_match": same_period,
            "overlapping_periods": ([old_f["period_key"]] if same_period else []),
            "period_duration_old": dur_old, "period_duration_new": dur_new,
            "match_type": match_type, "match_kind": match_kind,
            "unit_kind": unit,
            "row_key": (n or o or {}).get("row_key", ""),
            "component_key": (n or o or {}).get("row_key", ""),
            "row_label": (n or o or {}).get("row_label", ""),
            "component_label": (n or o or {}).get("row_label", ""),
            "row_label_old": (o or {}).get("row_label"),
            "row_label_new": (n or {}).get("row_label"),
            "component_label_old": (o or {}).get("row_label"),
            "component_label_new": (n or {}).get("row_label"),
            "role": (n or o or {}).get("role"),
            "role_old": (o or {}).get("role"), "role_new": (n or {}).get("role"),
            "old_value": old_v, "new_value": new_v,
            "prior_period_value": (float(o["signed_value"]) if o else None),
            "prior_period_values": [(float(o["signed_value"]) if o else None),
                                    (float(n["signed_value"]) if n else None)],
            "delta": delta,
            "impact_usd": impact_usd,
            "impact_usd_abs": (abs(impact_usd) if impact_usd is not None else None),
            "abs_delta_usd": (abs(impact_usd) if impact_usd is not None else None),
            "impact_units": float(impact_signed) if impact_signed is not None else None,
            "materiality_usd": (abs(impact_usd) if impact_usd is not None else None),
            "materiality": (abs(impact_usd) if impact_usd is not None else None),
            "pct_of_headline": pct_primary,
            "pct_of_headline_abs": pct_abs,
            "percent_of_headline": pct_primary,
            "pct_of_headline_new": _pct_points(
                float(impact_signed) if impact_signed is not None else None, head_new),
            "pct_of_headline_old": _pct_points(
                float(impact_signed) if impact_signed is not None else None, head_old),
            "rel_delta": (abs(float(pct_primary)) / 100.0 if pct_primary is not None else None),
            "old_interval": (list(o["interval"]) if o else None),
            "new_interval": (list(n["interval"]) if n else None),
            "old_component": o, "new_component": n,
            "atoms_old": atoms_old, "atoms_new": atoms_new,
            "doc_id_old": old_f["doc_id"], "doc_id_new": new_f["doc_id"],
            "doc_index_old": old_f["doc_index"], "doc_index_new": new_f["doc_index"],
            "scope_fingerprint_old": old_f.get("scope_fingerprint"),
            "scope_fingerprint_new": new_f.get("scope_fingerprint"),
            "thresholds": dict(thresholds), "floors_failed": [],
        }

    def _gate_ambiguous(side_comp: dict[str, Any], side: str,
                        cands: list[dict[str, Any]], reason_detail: str) -> None:
        own_f = old_f if side == "old" else new_f
        other_f = new_f if side == "old" else old_f
        rec = {
            "kind": "COSMETIC_RENAME_AMBIGUOUS", "status": "GATE",
            "reason": "AMBIGUOUS_COSMETIC_RENAME", "detail": reason_detail,
            "decision": "ESCALATE", "contradiction": False, "explained": False,
            "headline_key": new_f["headline_key"],
            "headline_label": new_f["headline_label"],
            "headline_label_old": old_f["headline_label"],
            "headline_label_new": new_f["headline_label"],
            "headline_value": head_new,
            "headline_value_old": head_old, "headline_value_new": head_new,
            "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"],
            "period_match": same_period,
            "overlapping_periods": ([old_f["period_key"]] if same_period else []),
            "period_duration_old": dur_old, "period_duration_new": dur_new,
            "unit_kind": unit,
            "side": side,
            "row_key": side_comp.get("row_key", ""),
            "component_key": side_comp.get("row_key", ""),
            "row_label": side_comp.get("row_label", ""),
            "component_label": side_comp.get("row_label", ""),
            "row_label_old": (side_comp.get("row_label") if side == "old" else None),
            "row_label_new": (side_comp.get("row_label") if side == "new" else None),
            "role": side_comp.get("role"),
            "old_value": (float(side_comp["signed_value"]) if side == "old" else None),
            "new_value": (float(side_comp["signed_value"]) if side == "new" else None),
            "prior_period_value": (float(side_comp["signed_value"]) if side == "old" else
                                   (cands[0]["value"] if len(cands) == 1 else None)),
            "rename_candidates": cands,
            "rename_candidate_count": len(cands),
            "impact_usd": None, "impact_usd_abs": None, "abs_delta_usd": None,
            "pct_of_headline": None, "pct_of_headline_abs": None,
            "atoms_old": atoms_old, "atoms_new": atoms_new,
            "doc_id_old": old_f["doc_id"], "doc_id_new": new_f["doc_id"],
            "thresholds": dict(thresholds), "floors_failed": [],
            "own_period_key": own_f["period_key"], "other_period_key": other_f["period_key"],
        }
        suppressed.append(rec)

    def _cand(comp: dict[str, Any], f: dict[str, Any], side: str,
              extra: dict[str, Any] | None = None) -> dict[str, Any]:
        c = {"label": comp.get("row_label", ""), "value": float(comp["signed_value"]),
             "period": f["period_key"], "row_key": comp.get("row_key", ""),
             "side": side, "interval": list(comp["interval"])}
        if extra: c.update(extra)
        return c

    def _emit_or_suppress(rec: dict[str, Any], failed: list[str]) -> None:
        if failed:
            rec["status"] = "SUPPRESSED"
            rec["reason"] = "IMMATERIAL"
            rec["decision"] = "SUPPRESSED"
            rec["contradiction"] = False
            rec["floors_failed"] = failed
            suppressed.append(rec)
        else:
            findings.append(rec)

    # --- matching: exact row_key, then stripped key -------------------------
    rem_old = list(old_f["components"])
    rem_new = list(new_f["components"])
    matched: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    def _exact_pass(keyfn: Any, kind: str) -> None:
        nonlocal rem_old, rem_new
        new_by: dict[str, list[dict[str, Any]]] = {}
        for c in rem_new: new_by.setdefault(str(keyfn(c)), []).append(c)
        used_o: list[dict[str, Any]] = []
        used_n: set[int] = set()
        for o in rem_old:
            bucket = new_by.get(str(keyfn(o))) or []
            pick = next((c for c in bucket if id(c) not in used_n), None)
            if pick is None: continue
            matched.append((o, pick, kind))
            used_o.append(o); used_n.add(id(pick))
        if used_o:
            rem_old = [c for c in rem_old if c not in used_o]
            rem_new = [c for c in rem_new if id(c) not in used_n]

    _exact_pass(lambda c: c.get("row_key", ""), "exact")
    _exact_pass(lambda c: c.get("stripped_key", ""), "stripped")

    # --- cosmetic rename: same-period numeric identity only -----------------
    if rem_old and rem_new:
        edges_old: dict[int, list[dict[str, Any]]] = {}
        edges_new: dict[int, list[dict[str, Any]]] = {}
        if same_period:
            for o in rem_old:
                for n in rem_new:
                    if _numeric_agree(o, n, tol, rel_tol):
                        edges_old.setdefault(id(o), []).append(n)
                        edges_new.setdefault(id(n), []).append(o)
        cos_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        amb_old: dict[int, dict[str, Any]] = {id(c): c for c in rem_old}
        amb_new: dict[int, dict[str, Any]] = {id(c): c for c in rem_new}
        if edges_old:
            for o in list(rem_old):
                partners = edges_old.get(id(o)) or []
                if len(partners) == 1 and len(edges_new.get(id(partners[0]), [])) == 1:
                    cos_pairs.append((o, partners[0]))
            cos_old_ids = {id(o) for o, _n in cos_pairs}
            cos_new_ids = {id(n) for _o, n in cos_pairs}
            for o, n in cos_pairs:
                matched.append((o, n, "cosmetic_rename_numeric"))
                cosmetics.append({
                    "kind": "COSMETIC_RENAME", "status": "COSMETIC_RENAME",
                    "classification": "COSMETIC_RENAME",
                    "decision": "VERIFIED", "contradiction": False, "explained": False,
                    "headline_key": new_f["headline_key"],
                    "headline_label": new_f["headline_label"],
                    "headline_label_old": old_f["headline_label"],
                    "headline_label_new": new_f["headline_label"],
                    "headline_value": head_new,
                    "headline_value_old": head_old, "headline_value_new": head_new,
                    "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"],
                    "period_match": same_period,
                    "overlapping_periods": [old_f["period_key"]],
                    "period_duration_old": dur_old, "period_duration_new": dur_new,
                    "unit_kind": unit,
                    "old_key": o.get("row_key", ""), "new_key": n.get("row_key", ""),
                    "row_key": n.get("row_key", ""), "component_key": n.get("row_key", ""),
                    "old_label": o.get("row_label", ""), "new_label": n.get("row_label", ""),
                    "row_label_old": o.get("row_label", ""), "row_label_new": n.get("row_label", ""),
                    "component_label_old": o.get("row_label", ""),
                    "component_label_new": n.get("row_label", ""),
                    "role": n.get("role"),
                    "old_value": float(o["signed_value"]), "new_value": float(n["signed_value"]),
                    "prior_period_value": float(o["signed_value"]),
                    "prior_period_values": [float(o["signed_value"]), float(n["signed_value"])],
                    "rename_candidates": [_cand(o, old_f, "old"), _cand(n, new_f, "new")],
                    "rename_candidate_count": 2,
                    "delta": float(n["signed_value"]) - float(o["signed_value"]),
                    "impact_usd": 0.0, "impact_usd_abs": 0.0, "abs_delta_usd": 0.0,
                    "pct_of_headline": 0.0, "pct_of_headline_abs": 0.0,
                    "old_interval": list(o["interval"]), "new_interval": list(n["interval"]),
                    "old_component": o, "new_component": n,
                    "atoms_old": atoms_old, "atoms_new": atoms_new,
                    "doc_id_old": old_f["doc_id"], "doc_id_new": new_f["doc_id"],
                    "thresholds": dict(thresholds), "floors_failed": [],
                })
            amb_old = {k: v for k, v in amb_old.items() if k in edges_old and k not in cos_old_ids}
            amb_new = {k: v for k, v in amb_new.items() if k in edges_new and k not in cos_new_ids}
            for o in amb_old.values():
                _gate_ambiguous(o, "old",
                                [_cand(n, new_f, "new") for n in edges_old.get(id(o), [])],
                                "multiple_numeric_candidates")
            for n in amb_new.values():
                _gate_ambiguous(n, "new",
                                [_cand(o, old_f, "old") for o in edges_new.get(id(n), [])],
                                "multiple_numeric_candidates")
            rem_old = [c for c in rem_old if id(c) not in cos_old_ids and id(c) not in amb_old]
            rem_new = [c for c in rem_new if id(c) not in cos_new_ids and id(c) not in amb_new]

    # --- fuzzy-only leftovers: ambiguous, never confidently paired ----------
    if rem_old and rem_new:
        f_edges_old: dict[int, list[tuple[dict[str, Any], float]]] = {}
        f_edges_new: dict[int, list[tuple[dict[str, Any], float]]] = {}
        for o in rem_old:
            for n in rem_new:
                ov = _stem_overlap(str(o.get("row_label", "")), str(n.get("row_label", "")))
                if ov >= 0.5:
                    f_edges_old.setdefault(id(o), []).append((n, ov))
                    f_edges_new.setdefault(id(n), []).append((o, ov))
        if f_edges_old or f_edges_new:
            for o in rem_old:
                lst = f_edges_old.get(id(o)) or []
                if lst:
                    _gate_ambiguous(o, "old",
                                    [_cand(n, new_f, "new", {"stem_overlap": ov}) for n, ov in lst],
                                    "fuzzy_label_only_same_period" if same_period else "fuzzy_label_only_cross_period")
            for n in rem_new:
                lst = f_edges_new.get(id(n)) or []
                if lst:
                    _gate_ambiguous(n, "new",
                                    [_cand(o, old_f, "old", {"stem_overlap": ov}) for o, ov in lst],
                                    "fuzzy_label_only_same_period" if same_period else "fuzzy_label_only_cross_period")
            gated_o = {id(c) for c in rem_old if f_edges_old.get(id(c))}
            gated_n = {id(c) for c in rem_new if f_edges_new.get(id(c))}
            rem_old = [c for c in rem_old if id(c) not in gated_o]
            rem_new = [c for c in rem_new if id(c) not in gated_n]

    # --- matched-component drifts -------------------------------------------
    dur_equal_known = (dur_old == dur_new and dur_old != "UNKNOWN")
    for o, n, mk in matched:
        old_v, new_v = float(o["signed_value"]), float(n["signed_value"])
        delta = new_v - old_v
        o_cls = _sign_class(float(o["interval"][0]), float(o["interval"][1]))
        n_cls = _sign_class(float(n["interval"][0]), float(n["interval"][1]))
        both_adj = o.get("role") == "adjustment" and n.get("role") == "adjustment"
        if both_adj and o_cls in ("+", "-") and n_cls in ("+", "-") and o_cls != n_cls:
            pct = _pct_points(delta, head_new)
            rec = _base("SIGN_FLIP", o, n, delta, pct, mk)
            rec["sign_old"], rec["sign_new"] = o_cls, n_cls
            _emit_or_suppress(rec, _floors_failed(
                delta if is_ccy else None, pct))
        if both_adj and old_v != 0.0 and abs(old_v) > 0.0:
            ratio = abs(new_v) / abs(old_v)
            if ratio >= float(surge_ratio):
                pct = _pct_points(delta, head_new)
                failed = _floors_failed(delta if is_ccy else None, pct)
                if failed:
                    rec = _base("ADJUSTMENT_MAGNITUDE_SURGE", o, n, delta, pct, mk)
                    rec["surge_ratio_actual"] = ratio
                    _emit_or_suppress(rec, failed)
                elif dur_equal_known:
                    rec = _base("ADJUSTMENT_MAGNITUDE_SURGE", o, n, delta, pct, mk)
                    rec["surge_ratio_actual"] = ratio
                    rec["surge_ratio"] = ratio
                    findings.append(rec)
                else:
                    rec = _base("ADJUSTMENT_MAGNITUDE_SURGE", o, n, delta, pct, mk)
                    rec["status"] = "SUPPRESSED"; rec["decision"] = "SUPPRESSED"
                    rec["contradiction"] = False
                    rec["reason"] = ("PERIOD_DURATION_UNKNOWN" if "UNKNOWN" in (dur_old, dur_new)
                                     else "PERIOD_DURATION_MISMATCH")
                    rec["magnitude_delta_usd"] = None
                    rec["surge_ratio"] = None
                    rec["surge_ratio_actual"] = None
                    rec["impact_usd"] = None; rec["impact_usd_abs"] = None
                    rec["abs_delta_usd"] = None; rec["materiality_usd"] = None
                    rec["pct_of_headline"] = None; rec["pct_of_headline_abs"] = None
                    rec["percent_of_headline"] = None
                    suppressed.append(rec)
        oc, nc = o.get("cap"), n.get("cap")
        if oc and (not nc or (nc and nc.get("kind") == oc.get("kind")
                              and float(nc["value"]) > float(oc["value"]))):
            cap_removed = nc is None
            cap_delta = (None if cap_removed else float(nc["value"]) - float(oc["value"]))
            impact: float | None = None
            if not cap_removed and oc.get("kind") == "percent":
                impact = (cap_delta / 100.0) * abs(head_new)
            elif not cap_removed and oc.get("kind") == "currency":
                impact = cap_delta
            pct = _pct_points(impact, head_new) if impact is not None else None
            if oc.get("kind") == "percent" and impact is not None and head_new:
                pct = 100.0 * abs(impact) / abs(head_new)
            rec = _base("CAP_WIDENED", o, n, impact, pct, mk)
            rec["cap_old"], rec["cap_new"] = oc, nc
            rec["cap_kind"] = oc.get("kind")
            rec["cap_delta"] = cap_delta
            rec["cap_removed"] = cap_removed
            if cap_removed or impact is None:
                rec["floors_failed"] = []
                findings.append(rec)
            else:
                _emit_or_suppress(rec, _floors_failed(impact, pct))

    # --- genuine additions / drops (materiality-floored) --------------------
    for n in rem_new:
        impact = float(n["signed_value"])
        pct = _pct_points(impact, head_new)
        rec = _base("ADDED_ADJUSTMENT", None, n, impact, pct, "added")
        rec["prior_period_value"] = None
        _emit_or_suppress(rec, _floors_failed(impact if is_ccy else None, pct))
    for o in rem_old:
        impact = -float(o["signed_value"])
        pct = _pct_points(impact, head_old)
        rec = _base("DROPPED_ADJUSTMENT", o, None, impact, pct, "dropped")
        rec["new_component"] = None
        _emit_or_suppress(rec, _floors_failed(impact if is_ccy else None, pct))
    return findings, cosmetics, suppressed


def diff_reconciliation_formulas(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
    min_abs_usd: float = 100_000.0,
    min_rel_impact_pct: float = 1.0,
    surge_ratio: float = 1.5,
) -> dict[str, Any]:
    """Structurally diff verified additive reconciliation bridges at $0.

    Bridges ``Base + adjustments = Headline`` are extracted per filing and
    period column, verified on signed printed-precision intervals
    (``sum_eq``), then paired across consecutive filings: same headline
    (leading Total stripped), unit, and period first; a lone bridge per
    side rolls to the next period. Component matching runs exact keys,
    then cosmetic renames (same-period numeric identity only; ambiguous
    multi-candidate or fuzzy-only leftovers route to GATE suppression,
    never a confident pair or a dropped+added double-emit), then the
    materiality floors (``min_abs_usd`` AND ``min_rel_impact_pct``
    percent-points of headline; failing either suppresses as
    IMMATERIAL with ``floors_failed`` recorded). Producer-side
    suppression uses the stamped ``min_abs_usd`` (default 100_000
    unless the caller overrides, including explicit 0.0 which disables
    only the producer-side floor). Floor value per leg:
    max(producer_stamped, cfg) — a 0.0 stamp never lowers the gate
    floor (conjunctive ∧ policy).

    Drift kinds: ADDED_ADJUSTMENT, DROPPED_ADJUSTMENT, SIGN_FLIP,
    CAP_WIDENED, ADJUSTMENT_MAGNITUDE_SURGE. Surge is duration-gated:
    only equal known durations (3M/6M/9M/FY) may surge; mismatched or
    unknown durations suppress the magnitude record with null magnitude
    fields while structural set drifts still emit. Every record carries
    impact_usd/_abs, headline_value(_old/_new), pct_of_headline
    (percent-points), prior_period_value(s), overlapping_periods,
    period_duration_old/new, atoms_old/new, and rename_candidates where
    a rename decision was made.
    """
    if float(min_abs_usd) < 0: raise ValueError("min_abs_usd must be >= 0")
    if float(min_rel_impact_pct) < 0: raise ValueError("min_rel_impact_pct must be >= 0")
    if float(surge_ratio) < 1.0: raise ValueError("surge_ratio must be >= 1")
    entries = _normalize_doc_inputs(docs, doc_ids, roles)

    def _filed_override(idx: int, did: str) -> str | None:
        if filed_as_of is None: return None
        if isinstance(filed_as_of, Mapping):
            v = filed_as_of.get(did)
            return str(v) if v else None
        return filed_as_of[idx] if idx < len(filed_as_of) else None

    filed_list = [_doc_filed_as_of(doc, _filed_override(i, did))
                  for i, (did, doc, _rl) in enumerate(entries)]
    order_corrected = False
    dated = [d for d in filed_list if d]
    if len(dated) >= 2 and dated != sorted(dated):
        paired = sorted(enumerate(entries), key=lambda p: (filed_list[p[0]] or "9999", p[0]))
        entries = [e for _i, e in paired]
        filed_list = [filed_list[i] for i, _e in paired]
        order_corrected = True

    formulas_by_doc: dict[str, list[dict[str, Any]]] = {}
    unverified_all: list[dict[str, Any]] = []
    _eval_cache: dict[Any, Any] = {}
    for idx, (did, doc, _rl) in enumerate(entries):
        tbls = tbls_by_id.get(id(doc)) if tbls_by_id else None
        if tbls is None: tbls = tables_to_json(doc)
        fs, unv = _extract_recon_formulas(doc, did, idx, list(tbls),
                                          tol=float(tol), rel_tol=float(rel_tol),
                                          eval_cache=_eval_cache)
        formulas_by_doc[did] = fs
        unverified_all.extend(unv)

    thresholds = {"min_abs_usd": float(min_abs_usd),
                  "min_rel_impact_pct": float(min_rel_impact_pct),
                  "min_rel_impact_fraction": float(min_rel_impact_pct) / 100.0,
                  "semantics": "AND", "surge_ratio": float(surge_ratio)}
    findings: list[dict[str, Any]] = []
    cosmetics: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    pairs_out: list[dict[str, Any]] = []
    unpaired_all: list[dict[str, Any]] = []
    for idx in range(len(entries) - 1):
        old_id, _od, _orl = entries[idx]
        new_id, _nd, _nrl = entries[idx + 1]
        old_fs = formulas_by_doc.get(old_id) or []
        new_fs = formulas_by_doc.get(new_id) or []
        trans_pairs, trans_unpaired = _pair_formula_transition(old_fs, new_fs)
        unpaired_all.extend(trans_unpaired)
        for o_f, n_f, mtype in trans_pairs:
            f_find, f_cos, f_sup = _diff_formula_pair(
                o_f, n_f, mtype, tol=float(tol), rel_tol=float(rel_tol),
                min_abs_usd=float(min_abs_usd),
                min_rel_impact_pct=float(min_rel_impact_pct),
                surge_ratio=float(surge_ratio))
            findings.extend(f_find); cosmetics.extend(f_cos); suppressed.extend(f_sup)
            pairs_out.append({
                "headline_key": n_f["headline_key"],
                "headline_label_old": o_f["headline_label"],
                "headline_label_new": n_f["headline_label"],
                "period_key_old": o_f["period_key"], "period_key_new": n_f["period_key"],
                "period_match": o_f["period_key"] == n_f["period_key"],
                "overlapping_periods": ([o_f["period_key"]]
                                        if o_f["period_key"] == n_f["period_key"] else []),
                "period_duration_old": o_f["period_duration"],
                "period_duration_new": n_f["period_duration"],
                "match_type": mtype,
                "unit_kind": n_f["unit_kind"],
                "headline_value": float(n_f["headline_value"]),
                "headline_value_old": float(o_f["headline_value"]),
                "headline_value_new": float(n_f["headline_value"]),
                "doc_id_old": old_id, "doc_id_new": new_id,
                "doc_index_old": idx, "doc_index_new": idx + 1,
                "atoms_old": _formula_atoms(o_f), "atoms_new": _formula_atoms(n_f),
                "old_formula": o_f, "new_formula": n_f,
                "finding_count": len(f_find), "cosmetic_count": len(f_cos),
                "suppressed_count": len(f_sup),
            })

    kind_counts: dict[str, int] = {}
    for f in findings: kind_counts[str(f["kind"])] = kind_counts.get(str(f["kind"]), 0) + 1
    total_formulas = sum(len(v) for v in formulas_by_doc.values())
    paired_n = len(pairs_out)
    gated_n = sum(1 for s in suppressed if s.get("status") == "GATE")
    decision = ("VERIFIED" if (paired_n > 0 and not findings and gated_n == 0)
                else "NEEDS_REVIEW")
    return {
        "version": FORMULA_DRIFT_VERSION,
        "decision": decision,
        "findings": findings,
        "items": findings,
        "drift_findings": findings,
        "cosmetic_renames": cosmetics,
        "cosmetic_rename_count": len(cosmetics),
        "suppressed": suppressed,
        "suppressed_immaterial": [s for s in suppressed if s.get("reason") == "IMMATERIAL"],
        "suppressed_count": len(suppressed),
        "gated_count": gated_n,
        "pairs": pairs_out,
        "paired_count": paired_n,
        "compared_count": paired_n,
        "formulas_by_doc": formulas_by_doc,
        "formulas": [f for v in formulas_by_doc.values() for f in v],
        "formula_count": total_formulas,
        "unpaired_formulas": unpaired_all,
        "unpaired_count": len(unpaired_all),
        "unverified_formulas": unverified_all,
        "unverified_count": len(unverified_all),
        "drift_count": len(findings),
        "kind_counts": dict(kind_counts),
        "classification_counts": dict(kind_counts),
        "added_count": kind_counts.get("ADDED_ADJUSTMENT", 0),
        "dropped_count": kind_counts.get("DROPPED_ADJUSTMENT", 0),
        "sign_flip_count": kind_counts.get("SIGN_FLIP", 0),
        "cap_widened_count": kind_counts.get("CAP_WIDENED", 0),
        "magnitude_surge_count": kind_counts.get("ADJUSTMENT_MAGNITUDE_SURGE", 0),
        "doc_ids": [did for did, _d, _r in entries],
        "filed_as_of": list(filed_list),
        "order_corrected_by_filed_as_of": bool(order_corrected),
        "materiality_floors": dict(thresholds),
        "thresholds": dict(thresholds),
        "checked": {"formulas_extracted": total_formulas,
                    "pairs_checked": paired_n,
                    "docs": len(entries)},
    }
TABLE_RECONCILIATION_BLOCK_VERSION = "1.0"

_RECON_ITEM_STATUSES = frozenset(
    {"RESTATED", "UNCHANGED", "UNMOTIVATED_DRIFT", "PRIOR_BASELINE_MISMATCH"})
_RECON_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _recon_safe(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))

# Leg 40.1 additive claim fields: replay ignores a key ONLY when absent in
# the STORED item/claim (pre-40.1 block). When present in stored, the value
# must match recomputed exactly — flipping basis/unit_kind/filed_as_of and
# rehashing therefore still fails replay (the block sha alone never proves
# grounding; docs re-execution does).
_RECON_ADDITIVE_CLAIM_KEYS = ("basis", "unit_kind", "filed_as_of")


def _recon_norm_pair(stored_items: Any,
                     recomputed_items: Any) -> tuple[Any, Any]:
    """Return (stored, recomputed) with additive keys dropped only where
    absent in stored at the same item/claim position."""
    stored = _recon_safe(stored_items)
    recomputed = _recon_safe(recomputed_items)
    if not isinstance(stored, list) or not isinstance(recomputed, list):
        return stored, recomputed

    def _align(s_dict: Any, r_dict: Any) -> None:
        if not isinstance(s_dict, dict) or not isinstance(r_dict, dict):
            return
        for k in _RECON_ADDITIVE_CLAIM_KEYS:
            if k not in s_dict:
                r_dict.pop(k, None)

    for s_it, r_it in zip(stored, recomputed):
        _align(s_it, r_it)
        if isinstance(s_it, dict) and isinstance(r_it, dict):
            for sub in ("chain", "alternatives"):
                for s_cl, r_cl in zip(s_it.get(sub) or [], r_it.get(sub) or []):
                    _align(s_cl, r_cl)
    return stored, recomputed


def table_reconciliation_sha256(payload: Mapping[str, Any]) -> str:
    """Canonical payload digest (everything except ``reconciliation_sha256``)."""
    body = {k: v for k, v in payload.items() if k != "reconciliation_sha256"}
    blob = json.dumps(body, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _recon_roles_for(doc_ids: Sequence[str], items: Sequence[Any]) -> list[str]:
    by_doc: dict[str, str] = {}
    for it in items:
        if not isinstance(it, Mapping):
            continue
        for claim in it.get("chain") or it.get("alternatives") or []:
            if isinstance(claim, Mapping) and claim.get("doc_id") and claim.get("role"):
                by_doc.setdefault(str(claim["doc_id"]), str(claim["role"]))
    return [by_doc.get(str(d)) or ("base" if i == 0 else "filing")
            for i, d in enumerate(doc_ids)]


def build_table_reconciliation_block(
    result: Mapping[str, Any], *, tol: float = 0.01, rel_tol: float = 1e-4,
    align_renamed: bool = False, roles: Sequence[str | None] | None = None,
    filed_as_of: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Freeze a ``reconcile_tables`` result as a hash-locked bundle block.

    ``by_key`` (tuple-keyed) is dropped; ``items`` carries the same rows.
    ``tol``/``rel_tol``/``align_renamed`` must match the producing run so
    ``replay_table_reconciliation`` can re-execute it from the documents.
    ``filed_as_of`` (aligned to the result's ``doc_ids``, i.e. post-
    correction filing order) is persisted from the result when present so
    out-of-order filing pairs replay identically; an explicit param wins.
    """
    res = _recon_safe({k: v for k, v in dict(result).items() if k != "by_key"})
    items = res.get("items") or []
    doc_ids = [str(d) for d in (res.get("doc_ids") or [])]
    if roles:
        role_list = [str(r) if r else ("base" if i == 0 else "filing")
                     for i, r in enumerate(roles)]
        if len(role_list) < len(doc_ids):
            role_list += _recon_roles_for(doc_ids[len(role_list):], items)
    else:
        role_list = _recon_roles_for(doc_ids, items)
    _filed_raw = filed_as_of if filed_as_of is not None else res.get("filed_as_of")
    if _filed_raw is None:
        _by_doc_filed: dict[str, str] = {}
        for _it in items:
            if not isinstance(_it, Mapping):
                continue
            for _cl in _it.get("chain") or _it.get("alternatives") or []:
                if isinstance(_cl, Mapping) and _cl.get("doc_id") and _cl.get("filed_as_of"):
                    _by_doc_filed.setdefault(str(_cl["doc_id"]), str(_cl["filed_as_of"]))
        _filed_list = [_by_doc_filed.get(d, "") for d in doc_ids]
    else:
        _filed_list = [str(f or "") for f in list(_filed_raw)[:len(doc_ids)]]
        _filed_list += [""] * (len(doc_ids) - len(_filed_list))
    block: dict[str, Any] = {
        "block_version": TABLE_RECONCILIATION_BLOCK_VERSION,
        "decision": res.get("decision"),
        "doc_ids": doc_ids,
        "roles": role_list,
        "tol": float(tol),
        "rel_tol": float(rel_tol),
        "align_renamed": bool(align_renamed),
        "filed_as_of": _filed_list,
        "items": items,
        "restated_count": int(res.get("restated_count") or 0),
        "unchanged_count": int(res.get("unchanged_count") or 0),
        "drift_count": int(res.get("drift_count") or 0),
        "baseline_mismatch_count": int(res.get("baseline_mismatch_count") or 0),
        "alias_map": {str(k): str(v) for k, v in (res.get("alias_map") or {}).items()},
        "aligned_count": int(res.get("aligned_count") or 0),
        "alignment_evidence": _recon_safe(res.get("alignment_evidence") or {}),
    }
    block["reconciliation_sha256"] = table_reconciliation_sha256(block)
    return block


def validate_table_reconciliation(block: Any) -> list[str]:
    """Fail-closed block schema + internal-consistency validation."""
    errs: list[str] = []
    if not isinstance(block, Mapping):
        return ["table_reconciliation must be a JSON object"]
    if block.get("block_version") != TABLE_RECONCILIATION_BLOCK_VERSION:
        errs.append(f"block_version must be {TABLE_RECONCILIATION_BLOCK_VERSION!r}")
    sha = str(block.get("reconciliation_sha256") or "")
    if not _RECON_HEX64_RE.match(sha):
        errs.append("reconciliation_sha256 must be 64-hex")
    elif sha != table_reconciliation_sha256(block):
        errs.append("reconciliation_sha256 mismatch (tamper lock)")
    decision = str(block.get("decision") or "")
    if decision not in ("VERIFIED", "NEEDS_REVIEW"):
        errs.append(f"decision {decision!r} not in ['NEEDS_REVIEW', 'VERIFIED']")
    doc_ids = block.get("doc_ids")
    if not isinstance(doc_ids, list) or not all(isinstance(d, str) for d in doc_ids):
        errs.append("doc_ids must be a list of strings")
        doc_ids = []
    roles = block.get("roles")
    if roles is not None and (not isinstance(roles, list)
                              or not all(isinstance(r, str) for r in roles)):
        errs.append("roles must be a list of strings")
    filed_as_of = block.get("filed_as_of")
    if filed_as_of is not None:
        if not isinstance(filed_as_of, list) or not all(
                isinstance(f, (str, type(None))) for f in filed_as_of):
            errs.append("filed_as_of must be a list of date strings or nulls")
        elif isinstance(doc_ids, list) and doc_ids and len(filed_as_of) != len(doc_ids):
            errs.append("filed_as_of length != len(doc_ids)")
    for key in ("tol", "rel_tol"):
        v = block.get(key)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or float(v) < 0:
            errs.append(f"{key} must be a non-negative number")
    items = block.get("items")
    if not isinstance(items, list):
        errs.append("items must be a list")
        items = []
    seen_pairs: set[tuple[str, str]] = set()
    counts = {"RESTATED": 0, "UNCHANGED": 0,
              "UNMOTIVATED_DRIFT": 0, "PRIOR_BASELINE_MISMATCH": 0}
    for i, it in enumerate(items):
        if not isinstance(it, Mapping):
            errs.append(f"items[{i}] must be an object")
            continue
        status = str(it.get("status") or "")
        if status not in _RECON_ITEM_STATUSES:
            errs.append(f"items[{i}] unknown status {status!r}")
            continue
        counts[status] = counts[status] + 1
        pair = (str(it.get("row_key") or ""), str(it.get("period_key") or ""))
        if pair in seen_pairs:
            errs.append(f"items[{i}] duplicate (row_key, period_key) {pair!r}")
        seen_pairs.add(pair)
        if status in ("RESTATED", "UNCHANGED"):
            if str(it.get("decision") or "") != "VERIFIED" or it.get("grounded") is not True \
                    or it.get("value") is None:
                errs.append(f"items[{i}] {status} must be VERIFIED/grounded with a value")
        else:
            if str(it.get("decision") or "") != "NEEDS_REVIEW" or it.get("value") is not None:
                errs.append(f"items[{i}] {status} must be NEEDS_REVIEW with null value")
        for _src in [it, *(it.get("chain") or []), *(it.get("alternatives") or [])]:
            if isinstance(_src, Mapping):
                for _k in _RECON_ADDITIVE_CLAIM_KEYS:
                    if _k in _src and not isinstance(_src.get(_k), str):
                        errs.append(f"items[{i}] {_k} must be a string when present")
    for key, want in (("restated_count", counts["RESTATED"]),
                      ("unchanged_count", counts["UNCHANGED"]),
                      ("drift_count", counts["UNMOTIVATED_DRIFT"]),
                      ("baseline_mismatch_count", counts["PRIOR_BASELINE_MISMATCH"])):
        if int(block.get(key) or 0) != want:
            errs.append(f"{key} {block.get(key)!r} != recomputed {want} from items")
    alias_map = block.get("alias_map")
    if not isinstance(alias_map, Mapping):
        errs.append("alias_map must be an object")
        alias_map = {}
    if int(block.get("aligned_count") or 0) != len(alias_map):
        errs.append("aligned_count != len(alias_map)")
    want_decision = "VERIFIED" if (counts["UNMOTIVATED_DRIFT"] == 0
                                   and counts["PRIOR_BASELINE_MISMATCH"] == 0
                                   and items) else "NEEDS_REVIEW"
    if decision in ("VERIFIED", "NEEDS_REVIEW") and decision != want_decision:
        errs.append(f"decision {decision!r} != recomputed {want_decision!r} from items")
    return errs


def replay_table_reconciliation(block: Any, docs: Any) -> dict[str, Any]:
    """Re-run ``reconcile_tables`` from stored options and compare sections."""
    t0 = time.perf_counter()
    checks: dict[str, Any] = {}
    errors: list[str] = []
    if not isinstance(block, Mapping):
        return {"ok": False, "errors": ["table_reconciliation must be an object"],
                "checks": {"schema": False},
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    schema_errs = validate_table_reconciliation(block)
    checks["schema"] = not schema_errs
    checks["reconciliation_sha"] = not any("reconciliation_sha256" in e for e in schema_errs)
    errors.extend(schema_errs)
    if schema_errs:
        return {"ok": False, "errors": errors, "checks": checks,
                "stored_decision": block.get("decision"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    doc_ids = [str(d) for d in (block.get("doc_ids") or [])]
    roles = block.get("roles") or None
    try:
        entries = _normalize_doc_inputs(docs, doc_ids, roles)
    except Exception as e:
        return {"ok": False, "errors": [f"docs normalization failed: {e!r}"],
                "checks": checks, "stored_decision": block.get("decision"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    got_ids = [d for d, _, _ in entries]
    if got_ids != doc_ids:
        by_id = {d: (d, doc, rl) for d, doc, rl in entries}
        if set(by_id) == set(doc_ids):
            entries = [by_id[d] for d in doc_ids]
        else:
            errors.append(f"doc_ids mismatch: stored={doc_ids!r} docs={got_ids!r}")
            return {"ok": False, "errors": errors, "checks": checks,
                    "stored_decision": block.get("decision"),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    _stored_filed = block.get("filed_as_of")
    try:
        recomputed = reconcile_tables(
            entries, tol=float(block.get("tol") or 0.01),
            rel_tol=float(block.get("rel_tol") or 1e-4),
            align_renamed=bool(block.get("align_renamed")),
            filed_as_of=([str(f or "") or None for f in _stored_filed]
                         if isinstance(_stored_filed, list) else None))
    except Exception as e:
        return {"ok": False, "errors": [f"reconcile replay raised {e!r}"],
                "checks": checks, "stored_decision": block.get("decision"),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    _norm_stored_items, _norm_recomputed_items = _recon_norm_pair(
        block.get("items"), recomputed.get("items"))
    section_ok: dict[str, bool] = {}
    _sections = ["decision", "doc_ids", "items", "restated_count", "unchanged_count",
                 "drift_count", "baseline_mismatch_count", "alias_map",
                 "aligned_count", "alignment_evidence"]
    if isinstance(_stored_filed, list):
        _sections.append("filed_as_of")
    for key in _sections:
        if key == "items":
            same = _norm_stored_items == _norm_recomputed_items
        else:
            same = _recon_safe(block.get(key)) == _recon_safe(recomputed.get(key))
        section_ok[key] = same
        if not same:
            errors.append(f"{key} mismatch: stored={_recon_safe(block.get(key))!r:.200} "
                          f"replayed={_recon_safe(recomputed.get(key))!r:.200}")
    checks["replay"] = all(section_ok.values())
    checks.update({f"section:{k}": v for k, v in section_ok.items()})
    return {"ok": not errors, "errors": errors, "checks": checks,
            "stored_decision": block.get("decision"),
            "replayed_decision": recomputed.get("decision"),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

