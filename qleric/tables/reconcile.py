"""Cross-document table-to-table and table-to-prose restatement reconciliation.

Pure stdlib + internal ingest/tables/verify modules only. Zero LLM calls, zero ML deps,
zero domain vocabularies. Aligns row labels + period columns across sequential filings
with unit normalization, grounded cell provenance, and fail-closed Decision Gates.
"""
from dataclasses import dataclass, replace
import copy
import hashlib
import json
import re
import time
from collections.abc import Mapping
from typing import Any, Sequence

from .. import grounding
from ..documents import Document, Page
from ..normalize.canonical import _extract_numeric
from .align import align_renamed_rows, detect_basis, extract_fact_tags
from .hierarchy import _except_scope, _parse_unit_match, tables_to_json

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

@dataclass(frozen=True)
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
        }

def _canon_row_key(label: str) -> tuple[str, str]:
    s = " ".join((label or "").split()).strip()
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

def _parse_col_period_and_qual(header: str) -> tuple[str, str, float | None]:
    raw = " ".join((header or "").split()).strip()
    if not raw: return "", "", None
    if _PAGE_COL_RE.match(raw):
        # TOC "Page" columns are navigation, never fiscal periods (TSLA
        # "Item 10 .. 93 -> 1" fake restatements came from these).
        return "", "", None
    qual = ""
    if _QUAL_ADJ_RE.search(raw):
        qual = "adjustment"
    elif _QUAL_PRIOR_RE.search(raw):
        qual = "prior_reported"
    elif _QUAL_RESTATED_RE.search(raw):
        qual = "restated"

    col_unit = _parse_unit_match(raw)
    col_mult = float(col_unit["multiplier"]) if col_unit and col_unit.get("multiplier") else None

    cleaned = _QUAL_PRIOR_RE.sub("", raw)
    cleaned = _QUAL_RESTATED_RE.sub("", cleaned)
    cleaned = _QUAL_ADJ_RE.sub("", cleaned)
    cleaned = _QUAL_UNAUDITED_RE.sub("", cleaned)
    cleaned = _PAREN_QUAL_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ,:;-")

    m_q = _QUARTER_RE.search(raw)
    if m_q:
        yr = m_q.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{m_q.group(1).lower()} {yr}", qual, col_mult

    m_ye = _YEAR_END_DATE_RE.search(raw)
    if m_ye: return m_ye.group(1), qual, col_mult

    m_fy = _FY_YEAR_RE.search(raw)
    if m_fy:
        yr = m_fy.group(1)
        if len(yr) == 2:
            yr = f"20{yr}"
        return yr, qual, col_mult

    m_mdy = _MONTH_DATE_RE.search(raw)
    if m_mdy:
        mo = _MONTH_NUM.get(m_mdy.group(1).lower().rstrip("."))
        dy, yr = int(m_mdy.group(2)), m_mdy.group(3)
        if mo == 12 and dy == 31: return yr, qual, col_mult
        if mo: return f"{yr}-{mo:02d}-{dy:02d}", qual, col_mult

    m_yr = _BARE_YEAR_RE.search(cleaned or raw)
    if m_yr: return m_yr.group(1), qual, col_mult

    return _SPACE_PUNCT_RE.sub(" ", (cleaned or raw).lower()).strip(), qual, col_mult

def _parse_table_number(raw: str) -> float | None:
    s = " ".join((raw or "").split()).strip()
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


def _row_unit_kind(label: str, col_header: str = "", except_scope: str = "") -> str:
    """Classify one row: currency|per_share|percent|ratio|shares|unknown (E3).

    Under a percent/ratio except-caption, margin/rate/yield rows without a
    currency marker are percent rows (e.g. "Gross Margin" 38.5 under
    "(in thousands, except percentages and ratios)" stays 38.5, never x1000).
    Percent values keep their stated points (38.5 means 38.5%).
    """
    lab = label or ""
    both = f"{lab} {col_header or ''}"
    if _PER_SHARE_RE.search(both):
        return "per_share"
    if re.search(r"(?i)\bratio\b", lab):
        return "ratio"
    if "%" in lab or re.search(r"(?i)\bpercent(?:age)?\b", lab):
        return "percent"
    if except_scope in ("percent", "ratio", "mixed") and _PCT_SIGNAL_RE.search(lab) \
            and "$" not in lab and "dollar" not in lab.lower():
        return "percent"
    if _SHARES_COUNT_RE.search(lab):
        return "shares"
    if _SHARE_AMBIG_RE.search(lab):
        return "unknown"
    return "currency"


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

def _find_page_restatement_cue(doc: Document, page_numbers: Sequence[int],
                               anchor: str = "") -> str:
    pg_map = {p.number: p for p in doc.pages}
    # Leg 40 E1: cue authority is statement-scoped — only pages of the
    # table being extracted count (no page-1 fallback for later tables).
    # Cover/title lines never count. On giant single-page parses (HTML
    # filings flattened to one page) the cue must also sit near the table
    # anchor, otherwise every table in the filing inherits it.
    check_nums = list(dict.fromkeys(page_numbers))
    for pn in check_nums:
        pg = pg_map.get(pn)
        if pg is None: continue
        lines = [ln.strip() for ln in (pg.text or "").splitlines()]
        lo, hi = 0, len(lines)
        if anchor and len(lines) > 300:
            a = next((i for i, ln in enumerate(lines)
                      if anchor.lower() in ln.lower()), None)
            if a is None: continue
            lo, hi = max(0, a - 120), min(len(lines), a + 121)
        for idx in range(lo, hi):
            ln = lines[idx]
            if len(ln) < 6 or not _RESTATE_CUE_RE.search(ln): continue
            if _COVER_CUE_RE.search(ln): continue
            cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
            if grounding.locate(cand, [pg], exact=True): return cand
    return ""


def _ground_cell_verbatim(doc: Document, page_num: int, label: str, raw_val: str) -> str | None:
    pg = next((p for p in doc.pages if p.number == page_num), None)
    search_pages = [pg] if pg is not None else doc.pages
    rv = " ".join((raw_val or "").split()).strip()
    lbl = " ".join((label or "").split()).strip()
    if not rv: return None

    # Prefer the exact rendered table line containing all significant label tokens and value
    if pg is not None and pg.text:
        lbl_toks = [w for w in _SPACE_PUNCT_RE.sub(" ", lbl.lower()).split() if len(w) >= 3][:3]
        lines_with_val = [ln.strip() for ln in pg.text.splitlines() if ln.strip() and rv in ln]
        for ln in lines_with_val:
            low_ln = ln.lower()
            if lbl_toks and all(tk in low_ln for tk in lbl_toks):
                cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
                if grounding.locate(cand, [pg], exact=True): return cand
        for ln in lines_with_val:
            low_ln = ln.lower()
            if not lbl_toks or any(tk in low_ln for tk in lbl_toks):
                cand = ln[:200] if len(ln) <= 200 else ln[:200].rsplit(" ", 1)[0].strip()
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
) -> tuple[list[TableCellClaim], list[dict[str, Any]], int]:
    """Extract claims plus (unit-ambiguous skips, multi-page duplicate count)."""
    claims: list[TableCellClaim] = []
    ambiguous: list[dict[str, Any]] = []
    duplicates = 0
    tbls = tables_to_json(doc)
    if not tbls: return claims, ambiguous, duplicates
    seen: dict[tuple[str, str, str], tuple[float, bool, int]] = {}

    for tbl in tbls:
        pages = list(tbl.get("pages") or [])
        tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
        except_scope = _table_except_scope(tbl)
        _anchor = next((str(r.get("label") or "").strip()
                        for r in (tbl.get("rows") or [])
                        if str(r.get("label") or "").strip()), "")
        cue = _find_page_restatement_cue(doc, pages, anchor=_anchor)
        cont_cap = str(tbl.get("continued_caption") or "").strip()
        if not cue and cont_cap and _RESTATE_CUE_RE.search(cont_cap):
            if grounding.locate(cont_cap, doc.pages, exact=True):
                cue = cont_cap

        col_keys = list(tbl.get("columns") or [])
        parsed_cols: dict[str, tuple[str, str, float | None]] = {}
        for ck in col_keys[1:]:
            parsed_cols[ck] = _parse_col_period_and_qual(ck)

        for row in tbl.get("rows") or []:
            raw_label = str(row.get("label") or "").strip()
            row_key, row_qual = _canon_row_key(raw_label)
            if not row_key: continue
            if _is_unit_caption_label(raw_label): continue
            pg_num = int(row.get("page_number") or (pages[0] if pages else 1))
            values = row.get("values") or {}
            bboxes = row.get("bboxes") or {}
            basis = detect_basis(raw_label)

            for ck in col_keys[1:]:
                p_key, col_qual, col_mult = parsed_cols.get(ck, ("", "", None))
                if not p_key or col_qual == "adjustment": continue
                raw_v = str(values.get(ck) or "").strip()
                num = _parse_table_number(raw_v)
                if num is None: continue
                unit_kind = _row_unit_kind(raw_label, ck, except_scope)
                if unit_kind == "currency" and raw_v.rstrip().endswith("%"):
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
                verb = _ground_cell_verbatim(doc, pg_num, raw_label, raw_v)
                if not verb: continue
                cb = tuple(float(x) for x in (bboxes.get(ck) or ()))
                row_basis = basis
                if row_basis == "unknown":
                    col_basis = detect_basis(ck)
                    if col_basis == "non_gaap":
                        row_basis = col_basis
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
                )
                # Within-doc duplicate (MD&A summary reprint vs the audited
                # statement): first occurrence wins, EXCEPT an explicitly
                # scaled reprint of the identical stated figure replaces an
                # unscaled capture (AXON 454,844 MD&A no-banner vs balance
                # sheet "(in thousands)" -> false 1000x restatement).
                explicit_scale = bool(col_mult is not None
                                      or (tbl.get("scale_unit") or {}).get("multiplier"))
                if dedup_key in seen:
                    duplicates += 1
                    _ps, _pe, _pidx = seen[dedup_key]
                    if explicit_scale and not _pe and _nums_close(
                            num, claims[_pidx].numeric_value, 0.01, 1e-9):
                        claims[_pidx] = new_claim
                        seen[dedup_key] = (scaled, True, _pidx)
                    continue
                seen[dedup_key] = (scaled, explicit_scale, len(claims))
                claims.append(new_claim)
    return claims, ambiguous, duplicates


def extract_table_claims(
    doc: Document,
    doc_id: str,
    *,
    doc_index: int = 0,
    role: str = "base",
    filed_as_of: str = "",
) -> list[TableCellClaim]:
    """Extract normalized, grounded table line-item claims from one document at $0."""
    claims, _amb, _dup = _extract_table_claims_report(
        doc, doc_id, doc_index=doc_index, role=role, filed_as_of=filed_as_of)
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
    filed_as_of: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Reconcile matching row-key + period-column table values across ordered filings at $0.

    Series order follows ``filed_as_of`` (param per doc, else ``doc.meta``)
    when at least two docs carry dates: caller order contradicting filed
    dates is corrected (stable) and flagged, never silently trusted (E2).
    """
    entries = _normalize_doc_inputs(docs, doc_ids, roles)
    filed_list = [
        _doc_filed_as_of(doc, filed_as_of[i] if filed_as_of and i < len(filed_as_of) else None)
        for i, (_did, doc, _rl) in enumerate(entries)
    ]
    order_corrected = False
    dated = [d for d in filed_list if d]
    if len(dated) >= 2 and dated != sorted(dated):
        paired = sorted(enumerate(entries), key=lambda p: (filed_list[p[0]] or "9999", p[0]))
        entries = [e for _i, e in paired]
        filed_list = [filed_list[i] for i, _e in paired]
        order_corrected = True
    ordered_ids = [did for did, _, _ in entries]

    all_claims: list[TableCellClaim] = []
    unit_ambiguous_items: list[dict[str, Any]] = []
    duplicate_claim_count = 0
    for idx, (did, doc, rl) in enumerate(entries):
        _claims, _amb, _dup = _extract_table_claims_report(
            doc, did, doc_index=idx, role=rl, filed_as_of=filed_list[idx])
        all_claims.extend(_claims)
        unit_ambiguous_items.extend(_amb)
        duplicate_claim_count += int(_dup)

    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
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
                if c.row_key in alias_map:
                    rewritten.append(replace(c, row_key=alias_map[c.row_key]))
                else:
                    rewritten.append(c)
            all_claims = rewritten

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
    filed_as_of: Sequence[str | None] | None = None,
    coverage: str = "fast",
    tol: float = 0.01,
    rel_tol: float = 0.005,
    heal: bool = False,
    pdf_data: bytes | None = None,
    pdf_data_by_doc: dict[str, bytes] | None = None,
    heal_fn=None,
    heal_model: str | None = None,
    max_heal_rounds: int = 2,
    max_heal_crops: int = 6,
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
    if heal and violations:
        try:
            from ..heal import heal_table_prose_result as _heal_tp
            pdf_map: dict[str, bytes] = dict(pdf_data_by_doc or {})
            if pdf_data is not None and not pdf_map and len(entries) == 1:
                pdf_map[entries[0][0]] = pdf_data
            docs_by_id = {did: d for did, d, _ in entries}
            _heal_tp(out, docs_by_id, rules, pdf_data_by_doc=pdf_map,
                     heal_fn=heal_fn, model=heal_model,
                     max_heal_rounds=max_heal_rounds, max_heal_crops=max_heal_crops,
                     tol_default=tol, rel_tol=rel_tol)
        except Exception:
            pass
    if "repair_trace" not in out:
        out["repair_trace"] = []
    return out

# ---------------------------------------------------------------------------
# Leg 40.3: replay-verified ``table_reconciliation`` cert-bundle block
# ---------------------------------------------------------------------------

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
        counts[status] += 1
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
        # Reorder to stored filing order when the corpus carries the same ids.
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
