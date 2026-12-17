"""Grounded table-cell claim extraction (pure; shared precision/scope primitives)."""
from dataclasses import dataclass
import functools
import hashlib
import math
import re
from typing import Any, Mapping, Sequence

from .. import grounding
from ..documents import Document
from ..identity import classify_evidence
from ..normalize.canonical import _eu_token_value, _extract_numeric
from .align import basis_compatible, clean_wrapped_label, detect_basis
from .hierarchy import (
    _all_table_boxes_by_page, _except_scope, _label_substantive_tokens,
    _parse_unit_match, _printed_ulp, _scope_tokens, _table_scope_fingerprint,
    nonfinancial_gate, tables_to_json,
)

_FN_TRAIL_RE = re.compile(r"(?:\s*(?:\(\s*[1-9a-h*†‡]\d?\s*\)|\[\s*[1-9a-h*†‡]\d?\s*\]|[*†‡¹²³⁴⁵⁶⁷⁸⁹]))+$")
_QUAL_ADJ_RE = re.compile(r"(?i)\b(?:restatement\s+adjustments?|adjustments?|variance|difference|change)\b")
_QUAL_PRIOR_RE = re.compile(r"(?i)\b(?:as\s+previously\s+reported|previously\s+reported|as\s+originally\s+reported|as\s+reported)\b")
_QUAL_RESTATED_RE = re.compile(r"(?i)\b(?:as\s+restated|restated|amended\s+and\s+restated|as\s+revised|revised)\b")
_QUAL_UNAUDITED_RE = re.compile(r"(?i)\b(?:unaudited|audited)\b")

_RESTATE_CUE_RE = re.compile(
    r"(?i)\b(?:restatement\s+of(?:\s+previously\s+issued)?|as\s+restated|"
    r"restated\s+(?:consolidated|financial|balances?|statements?|results?)|correction\s+of\s+(?:an?\s+)?errors?|"
    r"prior[- ]period\s+adjustment|revision\s+of\s+prior|amended\s+and\s+restated\s+(?:consolidated|financial|balances?|statements?|results?))\b")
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
# Leg 44.1 disclosed-explanation cues: header/label forms loose per-cell;
# page forms need disclosure context (a bare stub never grants authority).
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
    r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s+(19\d{2}|20\d{2})\b")
_BARE_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PAREN_QUAL_RE = re.compile(r"\([^)]{1,80}\)")
_NUM_CHECK_RE = re.compile(r"^-?\s*(?:\(\s*)?[$€£¥]?\s*\d[\d.,]*\s*(?:\))?\s*%?$")
_SPACE_PUNCT_RE = re.compile(r"[^a-z0-9]+")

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
    statement_type: str = "other"
    currency: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "doc": self.doc_index, "doc_id": self.doc_id, "role": self.role,
            "page_number": self.page_number, "row_key": self.row_key, "row_label": self.row_label,
            "row_qualifier": self.row_qualifier, "period_key": self.period_key, "col_header": self.col_header,
            "raw": self.raw_value, "col_qualifier": self.col_qualifier, "raw_value": self.raw_value,
            "numeric_value": self.numeric_value, "scale_multiplier": self.scale_multiplier,
            "scaled_value": self.scaled_value, "basis": self.basis, "unit_kind": self.unit_kind,
            "filed_as_of": self.filed_as_of, "verbatim": self.verbatim, "bbox": list(self.bbox),
            "restatement_verbatim": self.restatement_verbatim, "half_ulp": self.half_ulp,
            "ulp": 2.0 * self.half_ulp if self.half_ulp else 0.0, "table_title": self.table_title,
            "scope_row_keys": list(self.scope_row_keys), "scope_id": self.scope_id,
            "section_path": self.section_path, "section_sign": self.section_sign,
            "statement_type": self.statement_type,
            "normalized_value": (-self.scaled_value if self.section_sign < 0 else self.scaled_value),
        }
        if self.currency:
            out["currency"] = self.currency
        return out

@functools.lru_cache(maxsize=8192)
def _canon_row_key(label: str) -> tuple[str, str]:
    s = clean_wrapped_label(label)
    s = _FN_TRAIL_RE.sub("", s).strip()
    qual = ""
    if _QUAL_PRIOR_RE.search(s):
        qual = "prior_reported"; s = _QUAL_PRIOR_RE.sub("", s)
    elif _QUAL_RESTATED_RE.search(s):
        qual = "restated"; s = _QUAL_RESTATED_RE.sub("", s)
    elif _QUAL_UNAUDITED_RE.search(s):
        s = _QUAL_UNAUDITED_RE.sub("", s)
    s = _PAREN_QUAL_RE.sub(lambda m: "" if not any(ch.isalnum() for ch in m.group(0)[1:-1]) else m.group(0), s)
    s = s.replace("&", " and ")
    key = _SPACE_PUNCT_RE.sub(" ", s.lower()).strip()
    return key, qual

_SLASH_JOIN_RE = re.compile(r"\s*/\s*")
_JUNK_PERIOD_TOKS = frozenset({
    "as", "of", "at", "for", "the", "a", "an", "to", "in", "on", "by", "from", "through", "year", "ended",
    "period", "december", "dec", "january", "jan", "february", "feb", "march", "mar", "april", "apr", "may",
    "june", "jun", "july", "jul", "august", "aug", "september", "sep", "sept", "october", "oct", "november", "nov",
})

@functools.lru_cache(maxsize=8192)
def _parse_col_period_and_qual(header: str) -> tuple[str, str, float | None]:
    raw = " ".join((header or "").split()).strip()
    if not raw: return "", "", None
    if _PAGE_COL_RE.match(raw):
        # TOC "Page" columns are navigation, never fiscal periods.
        return "", "", None
    # Flatten " / " joins first so phrases/dates match contiguously;
    # otherwise "As / Restated" survives as junk period "as".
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
        _yr = m_q.group(2); yr = f"20{_yr}" if len(_yr) == 2 else _yr
        return f"{m_q.group(1).lower()} {yr}", qual, col_mult

    m_ye = _YEAR_END_DATE_RE.search(flat)
    if m_ye: return m_ye.group(1), qual, col_mult

    m_fy = _FY_YEAR_RE.search(flat)
    if m_fy:
        _yr = m_fy.group(1)
        return (f"20{_yr}" if len(_yr) == 2 else _yr), qual, col_mult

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
    if toks and all(t.isdigit() for t in toks) and all(int(t) < 1000 for t in toks):
        return "", qual, col_mult  # bare page-number header, never a period
    return " ".join(toks), qual, col_mult

def _normalize_numeric_token(tok: str, decimal_sep: str) -> float | None:
    """Float for a pure digit/separator token under the column locale.

    Both separators -> last is decimal (locale-independent). Otherwise
    ``decimal_sep`` is the decimal separator and the other char groups
    thousands; repeated decimal-sep chars must form 3-digit groups.
    """
    t = (tok or "").strip()
    if t.endswith("%"):
        t = t[:-1].strip()
    t = t.rstrip(".,")
    if not t or not t[0].isdigit() or not all(c.isdigit() or c in ".," for c in t):
        return None
    has_d, has_c = "." in t, "," in t
    if has_d and has_c:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        oth = "." if dec == "," else ","
        if t.count(dec) > 1:
            return None
        intpart, frac = t.split(dec)
        intpart = intpart.replace(oth, "")
        if not intpart.isdigit() or not frac.isdigit():
            return None
        return float(f"{intpart}.{frac}")
    sep = "," if decimal_sep == "," else "."
    oth = "." if sep == "," else ","
    if sep in t:
        parts = t.split(sep)
        if len(parts) > 2:
            if not all(len(p) == 3 for p in parts[1:]):
                return None
            digits = t.replace(sep, "")
            return float(digits) if digits.isdigit() else None
        intpart, frac = parts
        if not intpart.isdigit() or not frac.isdigit():
            return None
        return float(f"{intpart}.{frac}")
    if oth in t:
        digits = t.replace(oth, "")
        return float(digits) if digits.isdigit() else None
    return float(t) if t.isdigit() else None


_DEC_TOK_RE = re.compile(r"\d[\d.,]*")
_EUR_HDR_RE = re.compile(r"\bEUR\b", re.I)


def _infer_col_decimal_sep(col_cells: Any, col_header: str = "",
                           tbl_currency: str = "") -> str:
    """Per-column decimal separator: unambiguous cells vote first, then
    caption currency (EUR -> ``,``), defaulting to US ``.``."""
    eu = us = 0
    for raw in col_cells or ():
        if not raw:
            continue
        s = raw if type(raw) is str else str(raw)
        if "." not in s and "," not in s:
            continue
        m = _DEC_TOK_RE.search(s)
        if not m:
            continue
        tok = m.group(0).rstrip(".,")
        has_d, has_c = "." in tok, "," in tok
        if has_d and has_c:
            if tok.rfind(",") > tok.rfind("."):
                eu += 1
            else:
                us += 1
        elif has_c:
            parts = tok.split(",")
            if len(parts) > 2:
                us += 1
            elif len(parts[1]) != 3:
                eu += 1
        elif has_d:
            parts = tok.split(".")
            if len(parts) > 2:
                eu += 1
            elif len(parts[1]) != 3:
                us += 1
    if eu > us:
        return ","
    if us > eu:
        return "."
    cur = str(tbl_currency or "").strip().upper()
    hdr = str(col_header or "")
    if cur == "EUR" or "€" in hdr or _EUR_HDR_RE.search(hdr):
        return ","
    return "."


@functools.lru_cache(maxsize=16384)
def _parse_table_number(raw: str, *, decimal_sep: str = ".") -> float | None:
    s = (raw or "").strip()
    if not s or s in ("-", "—", "–", "--", "N/A", "n/a", "nil"): return None
    # Fast path for clean numeric cells (never "(8)" markers, sci notation, underscores).
    # US-locale only: EU columns and both-separator tokens take the slow path.
    _c0 = s[0]
    if decimal_sep == "." and not ("." in s and "," in s) and \
            ("0" <= _c0 <= "9" or _c0 in "$-") and "e" not in s and "E" not in s and "_" not in s and "(" not in s:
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
    # Peel outer currency/paren layers in any filing order.
    for _ in range(3):
        t = t.strip()
        if t[:1] in "$€£¥":
            t = t[1:].strip(); continue
        if t.startswith("(") and t.endswith(")"):
            neg = True; t = t[1:-1].strip(); continue
        break
    if t[:1] == "-":
        neg = True
        t = t[1:].strip()
        if t[:1] in "$€£¥":
            t = t[1:].strip()
    elif t[:1] == "+":
        t = t[1:].strip()
    if not _NUM_CHECK_RE.match(t): return None
    val = _normalize_numeric_token(t, decimal_sep)
    if val is None:
        val = _eu_token_value(t) if decimal_sep == "," else None
    if val is None:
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

def _printed_half_ulp(raw_value: Any, scale_multiplier: Any, *,
                      decimal_sep: str = ".") -> float:
    """Half ULP in scaled units: "2.45" -> 0.005; "1,000" @1e6 -> 500,000."""
    try:
        scale = abs(float(scale_multiplier or 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    return _printed_ulp(str(raw_value or ""), scale, decimal_sep=decimal_sep) * 0.5

_CUR_SYM_CODE = (("€", "EUR"), ("£", "GBP"), ("¥", "JPY"), ("$", "USD"))


def _tbl_currency_of(tbl: Any) -> str:
    return str(((tbl.get("scale_unit") or {}).get("currency")) or "")


def _claim_currency_of(tbl: Any, raw_v: str, unit_kind: str = "") -> str:
    """Stamp currency: cell symbol wins, then table scale-unit.

    Non-monetary rows (percent/ratio/shares) are never stamped.
    """
    if unit_kind in ("percent", "ratio", "shares"):
        return ""
    for _sym, _code in _CUR_SYM_CODE:
        if _sym in raw_v:
            return _code
    cur = _tbl_currency_of(tbl)
    if cur == "$":
        return "USD"
    return "" if cur == "%" else cur


def _col_seps(rows: Any, col_keys: Any, tbl_currency: str) -> dict[str, str]:
    return {
        ck: _infer_col_decimal_sep(
            [str((r.get("values") or {}).get(ck) or "") for r in rows],
            ck, tbl_currency)
        for ck in col_keys
    }


def _section_sign_counts(rows_list: Any, row_prep: Any, active_col_keys: Any,
                         col_sep: dict[str, str]) -> dict[tuple[int, str, str], list[int]]:
    counts: dict[tuple[int, str, str], list[int]] = {}
    for _i, _r in enumerate(rows_list):
        _lbl_i, _rk_i, _rq_i, _cap_i, _sub_i, _is_data_i, _sec = row_prep[_i]
        if not _is_data_i or not _sec:
            continue
        _vals = _r.get("values") or {}
        for _ck in active_col_keys:
            _rv = _vals.get(_ck)
            if not _rv:
                continue
            _n = _parse_table_number(str(_rv), decimal_sep=col_sep.get(_ck, "."))
            if not _n:
                continue
            _c = counts.setdefault((_sub_i, _sec, _ck), [0, 0])
            _c[1 if _n < 0 else 0] += 1
    return counts


def _scope_id(title: str, row_keys: Sequence[str]) -> str:
    """Deterministic fingerprint id for one subtable scope."""
    payload = f"{' '.join(str(title or '').lower().split())}|{','.join(sorted(row_keys or ()))}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

_RATIO_WORD_RE = re.compile(r"(?i)\bratio\b")
_PERCENT_WORD_RE = re.compile(r"(?i)\bpercent(?:age)?\b")

@functools.lru_cache(maxsize=8192)
def _row_unit_kind(label: str, col_header: str = "", except_scope: str = "") -> str:
    """Classify one row: currency|per_share|percent|ratio|shares|unknown (E3).

    Under a percent/ratio except-caption, margin/rate rows without a currency
    marker stay percent (38.5 stays 38.5%); percent values keep stated points.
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
    if except_scope in ("percent", "ratio", "mixed") and _PCT_SIGNAL_RE.search(lab) and "$" not in lab and "dollar" not in low:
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

def _ix_cell_multiplier(meta: Any, unit_kind: str, raw_v: str = "") -> float | None:
    """iXBRL cell ground truth (H1.1): 10**scale overrides the table banner,
    incl. per-share scale=0 inside an (in millions) statement. Percent/pure
    keeps printed-points semantics unless the tag scale itself is negative."""
    if not (isinstance(meta, dict) or isinstance(meta, Mapping)) or meta.get("scale") is None:
        return None
    try:
        scale = int(meta["scale"])
    except (TypeError, ValueError):
        return None
    if not (-9 <= scale <= 15):
        return None
    unit = str(meta.get("unit") or "").lower()
    if unit_kind == "per_share" and unit and "pershare" not in unit and "/share" not in unit:
        return None  # share-count row mislabeled per-share: printed count stands
    if unit_kind == "percent" or unit in ("pure", "percent", "%"):
        if scale < 0:
            return 10.0 ** scale
        if scale == 0:
            return 0.01 if str(raw_v).rstrip().endswith("%") else 1.0
        return 1.0
    return 10.0 ** scale


def _ix_num_mult(row: Any, ck: str, unit_kind: str, raw_v: str, num: float) -> tuple[float | None, float]:
    """(iXBRL multiplier or None, sign-corrected number) for one cell."""
    meta = (row.get("cell_meta") or {}).get(ck)
    mult = _ix_cell_multiplier(meta, unit_kind, raw_v)
    if mult is not None and (isinstance(meta, dict) or isinstance(meta, Mapping)) and str(meta.get("sign") or "") == "-" and num > 0:
        num = -num
    return mult, num


_PERIOD_FORM_RE = re.compile(r"^(\d{4})(?:-\d{2}-\d{2})?$")


def _period_year_form(pk: str) -> str:
    """Year for bare-year (``2024``) / ISO year-end (``2024-09-01``) forms."""
    _m = _PERIOD_FORM_RE.match(pk or "")
    return _m.group(1) if _m else ""


def _twin_note(index: dict, idx: int, claim: Any, row_key: str, col_qual: str) -> None:
    _y = _period_year_form(claim.period_key)
    if _y:
        index.setdefault((row_key, _y, col_qual), []).append(idx)


def _twin_merge(claims: list, index: dict, new_claim: Any, row_key: str, col_qual: str) -> int:
    """Scale twin across bare/ISO period forms (H1/COST): identical printed
    digits + same row/year at unequal scales is ONE figure; the larger
    multiplier wins and the loser is dropped. Equal scales never merge.
    Returns -1 unhandled, 0 dropped, or replaced-slot index + 1."""
    _y = _period_year_form(new_claim.period_key)
    if not _y:
        return -1
    _nm = float(new_claim.scale_multiplier)
    _less: list[int] = []
    for _idx in index.get((row_key, _y, col_qual), ()):
        _ex = claims[_idx]
        if _ex.period_key == new_claim.period_key:
            continue
        if not _nums_close(new_claim.numeric_value, _ex.numeric_value, 0.01, 1e-9):
            continue
        _em = float(_ex.scale_multiplier)
        if _em < _nm:
            _less.append(_idx)
        elif _em > _nm:
            return 0  # a better-scaled twin already claims this figure
    if _less:
        for _idx in _less:
            claims[_idx] = new_claim
        return _less[0] + 1
    return -1


def _cell_verbatim(doc: Any, pg_num: int, label: str, raw_v: str, pg_text: str,
                   fast_verbatim: bool, verb_cache: dict, lines_cache: dict,
                   val_index: dict, toks_cache: dict, pages_by_num: dict) -> str | None:
    if fast_verbatim and pg_text and raw_v in pg_text:
        return raw_v
    _vkey = (pg_num, label, raw_v)
    if _vkey not in verb_cache:
        verb_cache[_vkey] = _ground_cell_verbatim(
            doc, pg_num, label, raw_v, lines_cache=lines_cache,
            val_index=val_index, toks_cache=toks_cache, pages_by_num=pages_by_num)
    return verb_cache[_vkey]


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
    """True when a stub is only a scale caption (no alpha outside the phrase)."""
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

# Necessary lowercase substrings per cue regex: skips pages with zero root
# words entirely (sound superset, zero FNs) instead of scanning 300KB.
_CUE_SUBSTR_HINTS: dict[str, tuple[str, ...]] = {
    _RESTATE_CUE_RE.pattern: ("restatement", "restated", "correction", "adjustment", "revision"),
}

def _find_page_cue(doc: Document, page_numbers: Sequence[int], pattern: re.Pattern[str],
                   anchor: str = "", lines_cache: dict[int, list[str]] | None = None,
                   cue_index_cache: dict[tuple[Any, ...], Any] | None = None,
                   pages_by_num: dict[int, Any] | None = None) -> str:
    pg_map = pages_by_num if pages_by_num is not None else {p.number: p for p in doc.pages}
    _hints = _CUE_SUBSTR_HINTS.get(pattern.pattern)
    # Leg 40 E1: cue authority is statement-scoped (table pages only, cover
    # lines excluded); on giant single-page parses the cue must sit near the
    # table anchor. cue_index_cache memoises per-page cue line indexes.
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
                    cue_index_cache[_ckey] = (); continue
                if _hints is not None:
                    _pt_low = cue_index_cache.get((pn, "_low"))
                    if _pt_low is None:
                        _pt_low = _pt.lower(); cue_index_cache[(pn, "_low")] = _pt_low
                    if not any(h in _pt_low for h in _hints):
                        cue_index_cache[_ckey] = (); continue
                if pattern.search(_pt) is None:
                    cue_index_cache[_ckey] = (); continue
                lines = _page_lines(pg, lines_cache)
                cand_lines = [(i, ln) for i, ln in enumerate(lines)
                              if len(ln) >= 6 and pattern.search(ln) and not _COVER_CUE_RE.search(ln)]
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
                    lowered = [ln.lower() for ln in lines]; cue_index_cache[_lk] = lowered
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
            a = next((i for i, ln in enumerate(lines) if _anchor_l in ln.lower()), None)
            if a is None: continue
            lo, hi = max(0, a - 120), min(len(lines), a + 121)
        for idx in range(lo, hi):
            ln = lines[idx]
            if len(ln) < 6 or not pattern.search(ln): continue
            if _COVER_CUE_RE.search(ln): continue
            # Untruncated page lines pass exact locate trivially (perf only).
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

    # Prefer the exact rendered table line holding label tokens + value.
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
            lines_with_val = [(ln, ln.lower()) for ln in _page_lines(pg, lines_cache) if ln and rv in ln]
            if val_index is not None:
                val_index[_vkey2] = lines_with_val
        # First pass needs every label token; second needs any (or none).
        for _all in (True, False):
            for ln, low_ln in lines_with_val:
                _ok = (all(tk in low_ln for tk in lbl_toks) if _all and lbl_toks
                       else (not lbl_toks or any(tk in low_ln for tk in lbl_toks)))
                if not _ok:
                    continue
                if len(ln) <= 200:
                    return ln
                cand = ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand

    # Fallback: label+value or bare value exact on page.
    for probe in (f"{lbl} {rv}", rv):
        if probe and grounding.locate(probe, search_pages, exact=True): return probe
    if pg is not None and search_pages is not doc.pages:
        if grounding.locate(rv, doc.pages, exact=True): return rv
    return None

def _tbl_heading(tbl: dict[str, Any], doc: Document, idx: int, boxes: Any,
                 pages_by_num: dict[int, Any]) -> str:
    """Heading context above one table (fail-open to empty evidence)."""
    try:
        return str(_table_scope_fingerprint(
            tbl, doc, idx, boxes_by_page=boxes,
            pages_by_num=pages_by_num).get("heading") or "")
    except Exception:
        return ""


def _sub_statement_type(title: str, heading: str, col_keys: Sequence[str],
                        row_labels: Sequence[str], section_labels: Sequence[str],
                        override: str) -> str:
    """Seam-1 type for one subtable: title > caller override > full evidence."""
    title_type = classify_evidence(title=title)
    if title_type != "other":
        return title_type
    if override != "other":
        return override
    return classify_evidence(heading=heading, title=title, columns=col_keys,
                             row_labels=row_labels, section_labels=section_labels)


def _extract_table_claims_report(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
    filed_as_of: str = "",
    tbls: Sequence[dict[str, Any]] | None = None,
    fast_verbatim: bool = False,
    tbl_statement_types: Sequence[str] | None = None,
) -> tuple[list[TableCellClaim], list[dict[str, Any]], int]:
    """Extract claims plus (unit-ambiguous skips, duplicate count)."""
    claims: list[TableCellClaim] = []
    ambiguous: list[dict[str, Any]] = []
    duplicates = 0
    if tbls is None:
        tbls = tables_to_json(doc)
    if not tbls: return claims, ambiguous, duplicates
    scope_buckets: dict[tuple[str, str, str], list[list[Any]]] = {}
    _twin_index: dict[tuple[str, str, str], list[int]] = {}
    _lines_cache: dict[int, list[str]] = {}
    _verb_cache: dict[tuple[int, str, str], str | None] = {}
    _val_index: dict[tuple[int, str], list[str]] = {}
    _pages_by_num = {p.number: p for p in doc.pages}
    # Caller-owned memoisation of pure per-string parses (recurring labels/
    # headers/values dominate); identical outputs, no coverage change.
    _canon_cache: dict[str, tuple[str, str]] = {}
    _basis_cache: dict[str, str] = {}
    _num_cache: dict[str, float | None] = {}
    _unit_cache: dict[tuple[str, str, str], str] = {}
    _colparse_cache: dict[str, tuple[str, str, float | None]] = {}
    _cap_cache: dict[str, bool] = {}
    _toks_cache: dict[str, list[str]] = {}
    _cue_index_cache: dict[tuple[Any, ...], Any] = {}
    try:
        _tbl_boxes = _all_table_boxes_by_page(doc)
    except Exception:
        _tbl_boxes = None

    def _canon(lbl: str) -> tuple[str, str]:
        if lbl not in _canon_cache: _canon_cache[lbl] = _canon_row_key(lbl)
        return _canon_cache[lbl]

    def _basis_of(lbl: str) -> str:
        if lbl not in _basis_cache: _basis_cache[lbl] = detect_basis(lbl)
        return _basis_cache[lbl]

    def _num(raw: str) -> float | None:
        if raw not in _num_cache: _num_cache[raw] = _parse_table_number(raw)
        return _num_cache[raw]

    def _is_cap(lbl: str) -> bool:
        if lbl not in _cap_cache: _cap_cache[lbl] = _is_unit_caption_label(lbl)
        return _cap_cache[lbl]

    for _tbl_idx, tbl in enumerate(tbls):
        if nonfinancial_gate(tbl) is not None: continue  # H1.2 gate (bypasses tables_to_json filter)
        col_keys = list(tbl.get("columns") or [])
        _tbl_override = str(tbl_statement_types[_tbl_idx] or "other") if tbl_statement_types and _tbl_idx < len(tbl_statement_types) else "other"
        _heading = _tbl_heading(tbl, doc, _tbl_idx, _tbl_boxes, _pages_by_num)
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

        # Leg 44.1 scope fingerprint + section sign, once per table.
        rows_list = list(tbl.get("rows") or [])
        _col_sep = _col_seps(rows_list, active_col_keys, _tbl_currency_of(tbl))

        _col_meta = [(ck, parsed_cols[ck][0], parsed_cols[ck][1], parsed_cols[ck][2],
                      _basis_of(ck) == "non_gaap" and not _DRIFT_SPLIT_RE.search(ck))
                     for ck in active_col_keys]
        _tbl_has_scale = bool((tbl.get("scale_unit") or {}).get("multiplier"))

        _sub_title: dict[int, str] = {}
        for _st in tbl.get("subtables") or []:
            try:
                _sub_title[int(_st.get("index", 0) or 0)] = str(_st.get("title") or "").strip()
            except (TypeError, ValueError, AttributeError):
                continue  # malformed subtable entry
        _sub_seen: dict[int, set[str]] = {}
        _sub_labels: dict[int, list[str]] = {}
        _sub_sections: dict[int, list[str]] = {}
        _row_prep: list[tuple[str, str, str, bool, int, bool, str]] = []
        _cur_section = ""
        _cur_sub: int | None = None
        for _r in rows_list:
            try:
                _sub = int(_r.get("subtable_index") or 0)
            except (TypeError, ValueError):
                _sub = 0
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
            if _lbl:
                _sub_labels.setdefault(_sub, []).append(_lbl)
            if _kind == "section" and _lbl:
                _sub_sections.setdefault(_sub, []).append(_lbl)
            _row_prep.append((_lbl, _rk0, _rq0, _cap0, _sub, _kind == "data", _cur_section))
        _scope_by_sub: dict[int, tuple[str, tuple[str, ...], frozenset[str], str, str]] = {}
        for _sub, _rks_set in _sub_seen.items():
            _rks = tuple(sorted(_rks_set))
            _ttl = _sub_title.get(_sub) or cont_cap
            _stype = _sub_statement_type(
                _ttl, _heading, col_keys, _sub_labels.get(_sub, ()),
                _sub_sections.get(_sub, ()), _tbl_override)
            _scope_by_sub[_sub] = (_ttl, _rks, frozenset(_rks_set), _scope_id(_ttl, _rks), _stype)
        _sec_counts = _section_sign_counts(rows_list, _row_prep, active_col_keys, _col_sep)

        def _section_sign(_sub: int, _sec: str, _ck: str) -> int:
            _pos, _neg = _sec_counts.get((_sub, _sec, _ck), (0, 0))
            return -1 if (_neg and not _pos) else (1 if not _sec or (_pos and not _neg) else 0)

        _default_pg = pages[0] if pages else 1
        for _row_idx, row in enumerate(rows_list):
            raw_label, row_key, row_qual, _cap_row, _sub, _is_data, _sec_path = _row_prep[_row_idx]
            if not row_key or _cap_row: continue
            pg_num = int(row.get("page_number") or _default_pg)
            values = row.get("values") or {}
            bboxes = row.get("bboxes") or {}
            basis = _basis_of(raw_label)

            _ttl, _srks, _srks_fset, _sid, _stype = _scope_by_sub.get(
                _sub, (cont_cap, (), frozenset(), "", _tbl_override))
            if not _is_data: _sec_path = ""
            _pg_text = ((_pages_by_num.get(pg_num).text or "") if fast_verbatim and _pages_by_num.get(pg_num) is not None else "")

            for ck, p_key, col_qual, col_mult, _col_ng in _col_meta:
                raw_v = str(values.get(ck) or "").strip()
                if not raw_v: continue
                num = _parse_table_number(raw_v, decimal_sep=_col_sep.get(ck, "."))
                if num is None: continue
                _ukey = (raw_label, ck, except_scope)
                unit_kind = _unit_cache.get(_ukey)
                if unit_kind is None:
                    unit_kind = _row_unit_kind(raw_label, ck, except_scope)
                    _unit_cache[_ukey] = unit_kind
                if unit_kind == "currency" and raw_v.endswith("%"):
                    unit_kind = "percent"  # cell-carried % signal (20639 seam)
                if unit_kind == "unknown" and except_scope:
                    # E3 fail-closed: ambiguous row under except-caption skipped.
                    ambiguous.append({"doc_id": doc_id, "row_label": raw_label, "period_key": p_key,
                                      "col_header": ck, "except_scope": except_scope,
                                      "reason": "ambiguous_unit_under_except_caption"})
                    continue
                _ix_mult, num = _ix_num_mult(row, ck, unit_kind, raw_v, num)  # H1.1: cell scale overrides banner
                mult = _ix_mult if _ix_mult is not None else _row_multiplier(unit_kind, raw_label, col_mult, tbl_scale, except_scope)
                scaled = num * mult
                dedup_key = (row_key, p_key, col_qual)
                verb = _cell_verbatim(doc, pg_num, raw_label, raw_v, _pg_text, fast_verbatim,
                                      _verb_cache, _lines_cache, _val_index, _toks_cache, _pages_by_num)
                if not verb: continue
                _bb_raw = bboxes.get(ck)
                cb = tuple(_bb_raw) if _bb_raw else ()
                row_basis = "non_gaap" if (basis == "unknown" and _col_ng) else basis
                _sec_sign = _section_sign(_sub, _sec_path, ck) if _is_data else 1
                new_claim = TableCellClaim(
                    doc_index=doc_index, doc_id=doc_id, role=role, page_number=pg_num, row_key=row_key,
                    row_label=raw_label, row_qualifier=row_qual, period_key=p_key, col_header=ck,
                    col_qualifier=col_qual, raw_value=raw_v, numeric_value=num, scale_multiplier=mult,
                    scaled_value=scaled, verbatim=verb, bbox=cb, basis=row_basis, unit_kind=unit_kind,
                    filed_as_of=filed_as_of or "", restatement_verbatim=cue,
                    half_ulp=_printed_ulp(raw_v, mult, decimal_sep=_col_sep.get(ck, ".")) * 0.5,
                    table_title=_ttl, scope_row_keys=_srks,
                    scope_id=_sid, section_path=_sec_path, section_sign=_sec_sign,
                    statement_type=_stype, currency=_claim_currency_of(tbl, raw_v, unit_kind),
                )
                # Duplicate (summary reprint vs audited statement): first wins,
                # EXCEPT an explicitly scaled reprint of the identical figure
                # replaces an unscaled capture (AXON 454,844 at x1 vs x1000).
                explicit_scale = bool(col_mult is not None or _tbl_has_scale or _ix_mult is not None)
                _ti = _twin_merge(claims, _twin_index, new_claim, row_key, col_qual)
                if _ti >= 0:
                    duplicates += 1
                    if _ti: scope_buckets.setdefault(dedup_key, []).append([_srks_fset, explicit_scale, _ti - 1])
                    continue
                # Scope-aware dedup (44.1): a second claim survives only when
                # its subtable scope decisively differs from the bucket's.
                _bucket_list = scope_buckets.setdefault(dedup_key, [])
                _target = None
                for _b in _bucket_list:
                    _bset = _b[0]
                    _existing = claims[_b[2]]
                    # Scale twin: same printed digits at a different scale
                    # (unscaled summary reprint vs scaled statement) is one
                    # figure, never two claims — regardless of scope.
                    if _nums_close(num, _existing.numeric_value, 0.01, 1e-9) \
                            and float(mult) != float(_existing.scale_multiplier):
                        _target = _b
                        break
                    if (not _srks_fset or not _bset or _srks_fset == _bset
                            or _srks_fset <= _bset or _bset <= _srks_fset
                            or len(_srks_fset & _bset) / len(_srks_fset | _bset) >= 0.5):
                        _target = _b
                        break
                if _target is not None:
                    duplicates += 1
                    _pe, _pidx = _target[1], _target[2]
                    if _nums_close(num, claims[_pidx].numeric_value, 0.01, 1e-9) and (
                            float(mult) > float(claims[_pidx].scale_multiplier)
                            or (explicit_scale and not _pe)):
                        claims[_pidx] = new_claim
                        _target[1] = True
                        _twin_note(_twin_index, _pidx, new_claim, row_key, col_qual)
                    continue
                _bucket_list.append([_srks_fset, explicit_scale, len(claims)])
                claims.append(new_claim)
                _twin_note(_twin_index, len(claims) - 1, new_claim, row_key, col_qual)
    return claims, ambiguous, duplicates

def extract_table_claims(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
    filed_as_of: str = "",
    tbls: Sequence[dict[str, Any]] | None = None,
    tbl_statement_types: Sequence[str] | None = None,
) -> list[TableCellClaim]:
    """Extract normalized, grounded table line-item claims from one document at $0."""
    claims, _amb, _dup = _extract_table_claims_report(
        doc, doc_id, doc_index=doc_index, role=role, filed_as_of=filed_as_of, tbls=tbls,
        tbl_statement_types=tbl_statement_types)
    return claims

def _nums_close(a: float, b: float, tol: float, rel_tol: float) -> bool:
    limit = max(tol, rel_tol * max(abs(a), abs(b)))
    return abs(a - b) <= limit

def _interval_gap(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> float:
    if a_hi < b_lo:
        return b_lo - a_hi
    if b_hi < a_lo:
        return a_lo - b_hi
    return 0.0

def _cue_conflict(fp_a: dict[str, Any], fp_b: dict[str, Any]) -> bool:
    """Both sides cued but cue sets differ; cue-less breakdowns never conflict."""
    ca = set(fp_a.get("scope_cues") or [])
    cb = set(fp_b.get("scope_cues") or [])
    return bool(ca and cb and ca != cb)


# --- Table-cell evaluation shared with formulas (relocated from breaks.py) ---
_STRIP_LEAD_TOTAL_RE = re.compile(r"(?i)^\s*(?:grand\s+|sub-?\s*)?totals?\s*[:\-]?\s*")
_SCALE_WORD_MULT = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_SIG_STOP = frozenset({"the", "and", "for", "per"})
_VALID_PERIOD_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2])-\d{2})?|q[1-4] (?:19|20)\d{2}|(?:19|20)\d{2} q[1-4])")
_PERIOD_VOCAB = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "fiscal", "year", "years", "ended", "period", "month", "months", "quarter", "annual",
    "at", "as", "of", "the", "for", "in", "on",
})
_SHARES_WORD_RE = re.compile(r"(?i)\bshares?\b")
_SHARES_CAPTION_RE = re.compile(r"(?i)\bshares?\s+(?:authorized|issued|outstanding)\b")
_PER_END_RE = re.compile(r"(?i)\bper\s*$")
_SHARE_LEAD_RE = re.compile(r"(?i)share\b")


@functools.lru_cache(maxsize=8192)
def _stripped_total_key(label: str) -> str:
    return _canon_row_key(_STRIP_LEAD_TOTAL_RE.sub("", label or ""))[0]


def _mag_interval(lo: float, hi: float) -> tuple[float, float]:
    if lo <= 0.0 <= hi:
        return 0.0, max(abs(lo), abs(hi))
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))


def _tol_floor(tol: float, rel_tol: float, a: float, b: float) -> float:
    mag = max(abs(a), abs(b))
    return max(float(tol), float(rel_tol) * mag, 1e-9 * max(1.0, mag))


@functools.lru_cache(maxsize=4096)
def _col_alpha_tokens(col_key: str) -> frozenset[str]:
    """Metric (non-period) alpha tokens of a column header, e.g. salary."""
    return frozenset(t for t in _scope_tokens(col_key)
                     if len(t) >= 3 and t.isalpha() and t not in _PERIOD_VOCAB)


def _eval_table_cells(tbl: dict[str, Any], doc: Document,
                      _cache: dict[Any, Any] | None = None):
    """Per-row metadata + per-column cells with printed-precision intervals.

    Only strict-period columns participate (2024, q1 2024, ISO dates).
    ``_cache`` (scan-scoped) memoizes pure per-string parses across tables.
    """
    _c: dict[Any, Any] = _cache if _cache is not None else {}
    _c_get = _c.get
    _miss = object()

    def _subst(text: str) -> list[str]:
        v = _c_get(("subst", text), _miss)
        if v is _miss:
            v = _label_substantive_tokens(text); _c[("subst", text)] = v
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
        if not p_key or not _VALID_PERIOD_RE.fullmatch(p_key): continue
        col_info.append((ck, p_key, col_qual, col_mult)); col_alpha[ck] = _col_alpha_tokens(ck)
    if not col_info:
        return [], {}, [], {}
    # Percent-column sniff: % in header path, or most cells carry % suffix.
    _col_paths = tbl.get("column_paths") or ()
    percent_cols: set[str] = set()
    for _ci, ck in enumerate(cols):
        _comb = (" ".join(str(x or "") for x in (_col_paths[_ci] if _ci < len(_col_paths) else ())) + " " + ck).lower()
        if "%" in _comb or "percent" in _comb: percent_cols.add(ck)
    if rows and cols:
        for ck, _pk, _cq, _cm in col_info:
            if ck in percent_cols: continue
            _tot = _pct = 0
            for _row in rows:
                _raw = str((_row.get("values") or {}).get(ck) or "").strip()
                if _raw:
                    _tot += 1
                    if _raw[-1] == "%": _pct += 1
            if _tot >= 3 and _pct / _tot >= 0.5:
                percent_cols.add(ck)
    # Precompute column-level per-share/share-lead flags once per table.
    active_cols: list[tuple[str, str, str, float | None, bool, bool, bool]] = []
    for ck, p_key, col_qual, col_mult in col_info:
        if not p_key or col_qual == "adjustment": continue
        _ck_ps = _c_get(("pershareck", ck), _miss)
        if _ck_ps is _miss:
            _ck_ps = _PER_SHARE_RE.search(ck) is not None; _c[("pershareck", ck)] = _ck_ps
        _ck_share = _c_get(("ckshare", ck), _miss)
        if _ck_share is _miss:
            _ck_share = _SHARE_LEAD_RE.match(ck) is not None; _c[("ckshare", ck)] = _ck_share
        active_cols.append((ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, ck in percent_cols))
    metas: list[dict[str, Any]] = []
    cells: dict[tuple[int, str], dict[str, Any]] = {}
    _col_sep2 = _col_seps(rows, [a[0] for a in active_cols], _tbl_currency_of(tbl))
    for ri, row in enumerate(rows):
        label = str(row.get("label") or "").strip()
        _rb_key = ("rowbase", label, except_scope)
        _rb = _c_get(_rb_key, _miss)
        if _rb is _miss:
            _low_lbl = label.lower()
            row_key, _rq = _canon_row_key(label)
            _scope_lbl = _scope_tokens(label)
            sig = {t for t in _scope_lbl if len(t) >= 3 and t.isalpha() and t not in _SIG_STOP and t not in _PERIOD_VOCAB}
            _stripped_text = _STRIP_LEAD_TOTAL_RE.sub("", label)
            _subst_list = _subst(_stripped_text)
            _hint = _row_unit_kind(label, "", except_scope)
            _row_ltoks = frozenset(_scope_lbl)
            _row_ltoks_nt = frozenset(t for t in _scope_lbl if t not in ("total", "subtotal"))
            _has_share = "share" in _low_lbl or "stock" in _low_lbl or "par" in _low_lbl
            _lbl_shares_caption = _has_share and (_SHARES_CAPTION_RE.search(label) is not None)
            _lbl_shares_word = ("share" in _low_lbl) and (_SHARES_WORD_RE.search(label) is not None)
            _lbl_ends_per = _low_lbl.endswith("per") and (_PER_END_RE.search(label) is not None)
            _is_cap = _is_unit_caption_label(label)
            _basis = detect_basis(label)
            if _hint == "per_share" and _lbl_shares_caption: _hint = "unknown"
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
        _qual_fn = bool(_n_subst >= 2 or (_n_subst >= 1 and _row_path and len(_row_path) > 1
                    and len(_subst(" ".join(str(x or "") for x in _row_path[:-1]))) >= 1))
        _pg_no = int(row.get("page_number") or default_page)
        metas.append({"label": label, "kind": str(row.get("kind") or "data"),
                      "indent": int(row.get("indent_level") or 0),
                      "subtable": int(row.get("subtable_index") or 0), "page": _pg_no,
                      "row_key": row_key, "stripped_key": _stripped_key, "sig": sig, "basis": _basis,
                      "caption": _is_cap, "unit_hint": _hint, "qualified_prose": _qual_prose,
                      "qualified_footnote": _qual_fn})
        if _is_cap:
            continue
        _vals = row.get("values") or {}
        for ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, _is_pct_col in active_cols:
            raw = str(_vals.get(ck) or "").strip()
            if _ck_ps or (_lbl_ends_per and _ck_share):
                _uk = _row_unit_kind(label, ck, except_scope)
            else:
                _uk = _hint
            if _uk == "currency" and raw and raw[-1] == "%": _uk = "percent"
            if _is_pct_col and _uk == "currency": _uk = "percent"
            if _uk == "per_share" and _lbl_shares_caption: _uk = "unknown"
            if _uk == "currency" and _lbl_shares_word: _uk = "unknown"  # shares never currency
            num = _parse_table_number(raw, decimal_sep=_col_sep2.get(ck, ".")) if raw else None
            if num is not None:
                _ixm = (row.get("cell_meta") or {}).get(ck)
                _ix_mult = _ix_cell_multiplier(_ixm, _uk, raw)
                if _ix_mult is not None and (isinstance(_ixm, dict) or isinstance(_ixm, Mapping)) \
                        and str(_ixm.get("sign") or "") == "-" and num > 0:
                    num = -num
                mult = _row_multiplier(_uk, label, col_mult, tbl_scale, except_scope)
                _sep = _col_sep2.get(ck, ".")
                if _uk == "percent":
                    if _ix_mult is not None:
                        value, ulp = float(num * _ix_mult), _printed_ulp(raw, _ix_mult, decimal_sep=_sep)
                    elif col_mult is not None and col_mult <= 0.01 and abs(num) <= 1.5:
                        value, ulp = float(num * 100.0), _printed_ulp(raw, 100.0, decimal_sep=_sep)
                    else:
                        value, ulp = float(num), _printed_ulp(raw, 1.0, decimal_sep=_sep)
                elif _ix_mult is not None:
                    value, ulp = float(num * _ix_mult), _printed_ulp(raw, _ix_mult, decimal_sep=_sep)
                else:
                    value, ulp = float(num * mult), _printed_ulp(raw, mult, decimal_sep=_sep)
            else:
                value, ulp = None, 0.0
            _half = ulp * 0.5
            cells[(ri, ck)] = {"row_idx": ri, "label": label, "col_key": ck, "period_key": p_key,
                               "col_qualifier": col_qual, "raw": raw, "page": _pg_no, "num": num,
                               "value": value, "lo": (value - _half if value is not None else 0.0),
                               "hi": (value + _half if value is not None else 0.0), "ulp": ulp,
                               "unit_kind": _uk, "ltoks": _row_ltoks, "ltoks_nt": _row_ltoks_nt,
                               "basis": _basis}
    return metas, cells, col_info, col_alpha


def _total_blocks(tbl: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Block children per subtotal/total row (consumed-block aware)."""
    blocks: list[dict[str, Any]] = []
    cur: list[int] = []
    consumed: list[tuple[int, list[int], set[str]]] = []
    cur_sub: int | None = None
    for i, m in enumerate(metas):
        if cur_sub is None: cur_sub = m["subtable"]
        if m["subtable"] != cur_sub:
            cur, consumed, cur_sub = [], [], m["subtable"]
        kind = m["kind"]
        if kind == "section" or m["caption"]:
            if kind == "section":
                # Section bounds the block; consumed subtotal blocks survive
                # for a later token-gated grand total.
                cur = []
            continue
        if kind == "data":
            cur.append(i); continue
        if kind in ("subtotal", "total"):
            cand = list(cur)
            if kind == "total" and consumed:
                tot_toks = set(m["stripped_key"].split())
                # Grand total: union children of consumed blocks whose label
                # strictly covers this total's tokens (leg47: unrelated
                # consumed blocks — current-assets subtotal before a
                # liabilities grand total — must not veto the complete set;
                # bare "Total" / same-measure blocks never re-add).
                _qual = [ch for _si, ch, sub_toks in consumed if tot_toks and tot_toks < sub_toks]
                if _qual:
                    cand = [j for ch in _qual for j in ch] + cand
            deeper = [j for j in cand if metas[j]["indent"] > m["indent"]]
            if len(deeper) >= 2:
                # Direct children = shallowest deeper indent (deeper rows
                # belong to an intermediate data-row subtotal).
                shallow = min(metas[j]["indent"] for j in deeper)
                cand = [j for j in deeper if metas[j]["indent"] == shallow]
            blocks.append({"total_idx": i, "children": cand, "total_kind": kind})
            # Every totalish row closes its block for a possible later grand
            # total; consumed survives sections until the subtable ends.
            consumed.append((i, list(cur), set(m["stripped_key"].split()))); cur = []
    return blocks


def _children_sum(child_cells: list[dict[str, Any] | None],
                  total_cell: dict[str, Any],
                  mixed_level_abort: bool = False) -> dict[str, Any]:
    """Signed interval sum of same-unit children; abort on any ambiguity.

    mixed_level_abort: also abort when a child equals a contiguous sibling
    run (foreign intermediate subtotal). Formula verification must not
    abort there — its sum gate still applies.
    """
    used: list[dict[str, Any]] = []
    abort = False
    for c in child_cells:
        if c is None or c.get("num") is None or c["unit_kind"] == "unknown":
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
    if abort: return {"status": "abort", "used": used}
    if len(used) < 2: return {"status": "skip", "used": used}
    # Header-subtotal guard: a row whose tokens subset the following rows'
    # labels and whose value equals their sum is their subtotal — drop it.
    _toks = [c.get("ltoks_nt") or set(_scope_tokens(str(c["label"]))) for c in used]
    _drop: set[int] = set()
    for _i in range(len(used) - 1):
        if not _toks[_i]: continue
        _run: list[int] = []
        for _j in range(_i + 1, len(used)):
            if _toks[_i] < _toks[_j]: _run.append(_j)
            else: break
        if not _run: continue
        _rlo = sum(float(used[_j]["lo"]) for _j in _run); _rhi = sum(float(used[_j]["hi"]) for _j in _run)
        if _interval_gap(float(used[_i]["lo"]), float(used[_i]["hi"]), _rlo, _rhi) == 0.0:
            _drop.add(_i)
    if _drop:
        used = [c for _i, c in enumerate(used) if _i not in _drop]
        if len(used) < 2:
            return {"status": "skip", "used": used}
    # Mixed-level guard (leg47 F9): a child equal to the sum of a contiguous
    # sibling run is an intermediate subtotal of a foreign breakdown that was
    # attached to this total — pairing is unreliable, abort fail-soft.
    if mixed_level_abort:
        _plo, _phi = [0.0], [0.0]
        for _c in used:
            _plo.append(_plo[-1] + float(_c["lo"])); _phi.append(_phi[-1] + float(_c["hi"]))
        for _i, _c in enumerate(used):
            _clo, _chi = float(_c["lo"]), float(_c["hi"])
            for _a in range(_i - 1):  # contiguous runs of >=2 siblings only
                if _interval_gap(_clo, _chi, _plo[_i] - _plo[_a], _phi[_i] - _phi[_a]) == 0.0:
                    return {"status": "abort", "used": used}
            for _b in range(_i + 2, len(used)):
                if _interval_gap(_clo, _chi, _plo[_b + 1] - _plo[_i + 1],
                                 _phi[_b + 1] - _phi[_i + 1]) == 0.0:
                    return {"status": "abort", "used": used}
    lo = sum(float(c["lo"]) for c in used); hi = sum(float(c["hi"]) for c in used)
    value = sum(float(c["value"]) for c in used); ulp = sum(float(c["ulp"]) for c in used)
    return {"status": "ok", "used": used, "value": value, "lo": lo, "hi": hi, "ulp": ulp}

