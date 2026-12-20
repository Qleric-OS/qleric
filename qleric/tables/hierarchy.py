"""Hierarchical table-to-JSON, scale-unit captions, and footnote linking.

Pure stdlib + internal ingest/tables modules: zero fitz, zero LLM, zero
domain vocabulary. Transforms a raw Table or cross-page StitchedTable into
lossless JSON with multi-level column header paths, quantized row-stub
hierarchies, compound subtable splits, scale units, and linked footnotes.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import re
from statistics import median
from typing import Any, Mapping, Sequence

from ..ingest.types import Document, Page, Table, TextBlock
from .stitch import (
    StitchedTable,
    _cell_rect_bbox,
    _flatten_header_cols,
    _full_cell_meta,
    _merge_label_wrap,
    _page_height,
    _split_header_and_body,
    stitch_tables,
)
from .tables import _FOOTER_RE, _PERIOD_RE, _SUMMARY_RE, _is_data_row, _is_value_cell, _norm_key

_CURRENCY_MAP = {
    "$": "$",
    "usd": "USD",
    "us$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
    "cad": "CAD",
    "c$": "CAD",
    "jpy": "JPY",
    "¥": "JPY",
}
_UNIT_MULT = {
    "hundred": 100,
    "hundreds": 100,
    "thousand": 1_000,
    "thousands": 1_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
    "%": 0.01,
    "percent": 0.01,
    "percentage": 0.01,
    "bps": 0.0001,
    "basis points": 0.0001,
}

_UNIT_PATTERNS = (
    # ($ in millions), (USD in thousands, except per share data)
    re.compile(
        r"(?i)\(\s*([$€£¥]|us\$|c\$|usd|eur|gbp|cad|jpy)?\s*in\s+"
        r"(hundreds?|thousands?|millions?|billions?)(?:[^)]{0,60})\)"
    ),
    # (in $ millions), (in thousands), (amounts in EUR millions)
    re.compile(
        r"(?i)\(\s*(?:(?:amounts?|values?|figures?|numbers?)\s+)?in\s+"
        r"([$€£¥]|us\$|c\$|usd|eur|gbp|cad|jpy)?\s*"
        r"(hundreds?|thousands?|millions?|billions?)(?:[^)]{0,60})\)"
    ),
    # (USD millions), ($ thousands)
    re.compile(
        r"(?i)\(\s*([$€£¥]|us\$|c\$|usd|eur|gbp|cad|jpy)\s+"
        r"(hundreds?|thousands?|millions?|billions?)(?:[^)]{0,60})\)"
    ),
    # Bare caption: "in € millions" heading tail or standalone line (no parens)
    re.compile(
        r"(?i)\bin\s+([$€£¥]|us\$|c\$|usd|eur|gbp|cad|jpy)\s+"
        r"(hundreds?|thousands?|millions?|billions?)\b"
    ),
    # Unparenthesized banner: Amounts in $ millions, Stated in thousands
    re.compile(
        r"(?i)(?:^|\b)(?:amounts?|values?|figures?)\s+(?:are\s+)?(?:stated\s+|expressed\s+|reported\s+)?in\s+"
        r"([$€£¥]|us\$|c\$|usd|eur|gbp|cad|jpy)?\s*"
        r"(hundreds?|thousands?|millions?|billions?)\b[^.\n]{0,50}"
    ),
    # (% of revenue), (in %), (in basis points)
    re.compile(
        r"(?i)\(\s*(?:in\s+)?(%|percent|percentage|bps|basis\s+points)(?:\s+of\s+[^)]{1,30})?\s*\)"
    ),
)
_DOLLAR_NUM_UNIT_RE = re.compile(r"(?i)[$€£¥]\s*\d[\d,.]*\s*(?:hundred|thousand|million|billion)")

_PANEL_RE = re.compile(r"(?i)^\s*(?:panel|part|schedule)\s+[A-Z0-9IVX]+\b")
_TOTAL_PREFIX_RE = re.compile(r"(?i)^\s*(?:grand\s+|sub-?\s*)?totals?\b")
_GRAND_TOTAL_RE = re.compile(r"(?i)^\s*grand\s+totals?\b")
_SUBTOTAL_RE = re.compile(r"(?i)^\s*sub-?\s*totals?\b")
_CONTINUATION_START_RE = re.compile(r"^(?!\([A-Za-z0-9]{1,2}\)\s)(?:[a-z(\[&,;]|(?i:and|or|of|for|to|in)\b)")
_DATA_LIKE_CELL_RE = re.compile(r"^\s*(?:[<>≤≥≈±$€£¥+]?\s*\d|-\s*\d|\(\s*\d)")
_YEAR_CELL_RE = re.compile(r"^\(?(?:19|20)\d{2}\)?$")
_YEAR_LABEL_RE = re.compile(r"^\(?(?:19|20)\d{2}\)?(?:\s+[A-Za-z].*)?$")
_CONTINUATION_END_RE = re.compile(r"(?:[-,&/]|\b(?:and|or|of|for|to|in|from|with|the))$", re.I)
# Dash/placeholder cells are missing values, never header text.
_DASH_CELL_RE = re.compile(r"(?i)^\s*(?:—|–|--|-|n/?a|none|…|\.\.\.)\s*$")
# Footnote-def marker at a word boundary (start of a glued footnote block).
_FN_MARKER_AT_RE = re.compile(r"(?<![\w(])(\((?:[1-9]|1\d|[a-h])\)|\[(?:[1-9]|1\d|[a-h*])\])\s+")

# Footnote patterns
_ACCT_NEG_RE = re.compile(r"^\s*[-+$€£¥]?\s*\(\s*[\d,]+(?:\.\d+)?\s*%?\s*\)\s*$")
_SUPERSCRIPT_CHARS = {"¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
_TRAIL_MARKER_RE = re.compile(
    r"(?:^|\s|(?<=[^\d\s.,%]))(\(([1-9]|1\d|[a-h*])\)|\[([1-9]|1\d|[a-h*])\]|([*†‡])|([¹²³⁴⁵⁶⁷⁸⁹]+))\s*$"
)
_ONLY_MARKER_RE = re.compile(
    r"^\s*(?:\(([1-9]|1\d|[a-h*])\)|\[([1-9]|1\d|[a-h*])\]|([*†‡])|([¹²³⁴⁵⁶⁷⁸⁹]+)|([1-9]|1\d))\s*$"
)
_FN_DEF_START_RE = re.compile(
    r"^\s*(?:\(([1-9]|1\d|[a-h*])\)|\[([1-9]|1\d|[a-h*])\]|([*†‡])|([¹²³⁴⁵⁶⁷⁸⁹])|([1-9]|1\d)[.)])\s+(\S.*)$"
)
_FN_DEF_BARE_SUP_RE = re.compile(r"^\s*([1-9]|1\d)\s+([A-Za-z(].{5,})$")
_FN_ANY_DEF_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?=(?:\([1-9]\)|\(1\d\)|\([a-h]\)|\[\d{1,2}\]|\[\*\]|\(\*\)|[*†‡]))"
)
_BARE_ATTACHED_SUP_RE = re.compile(r"(?<=[a-z)]{2})([1-9]|1\d)\s*$")
_CLEAN_MARKER_TRAIL_RE = re.compile(
    r"(?:\s*(?:\((?:[1-9]|1\d|[a-h*])\)|\[(?:[1-9]|1\d|[a-h*])\]|[*†‡]|[¹²³⁴⁵⁶⁷⁸⁹]+))+\s*$"
)

_TRAIL_MARKER_ENDS = frozenset(")]*†‡¹²³⁴⁵⁶⁷⁸⁹")
_EXC_PS_RE = re.compile(r"per\s*[- ]?(common\s+)?shares?|per\s+ads|earnings\s+per\s+share|\beps\b")
_EXC_PCT_RE = re.compile(r"percent|percentage|%|basis\s+points")
_EXC_RAT_RE = re.compile(r"\bratios?\b")
_EXC_SH_RE = re.compile(r"\bshares?\b")
_WS_COLLAPSE_RE = re.compile(r"\s+")
_TWO_ALPHA_RE = re.compile(r"[A-Za-z]{2,}")

def _strip_trail_markers(s: str, *, bare_markers: Sequence[str] = ()) -> str:
    raw = (s or "").strip()
    if not raw:
        return ""
    if not bare_markers and raw[-1] not in _TRAIL_MARKER_ENDS:
        return raw
    cur = _CLEAN_MARKER_TRAIL_RE.sub("", raw).strip() if raw[-1] in _TRAIL_MARKER_ENDS else raw
    for mk in bare_markers:
        if mk and mk.isdigit():
            m = _BARE_ATTACHED_SUP_RE.search(cur)
            if m and m.group(1) == mk:
                cur = cur[: m.start(1)].rstrip(" ,")
    return cur

_EXCEPT_RE = re.compile(r"(?i)\bexcept(?:\s+for)?\s+([^,;\)]{0,60})")


@functools.lru_cache(maxsize=1024)
def _except_scope(text: str) -> str:
    """Classify a caption except-clause: per_share|percent|ratio|shares|mixed|''."""
    m = _EXCEPT_RE.search(text or "")
    if not m:
        return ""
    clause = m.group(1).lower()
    kinds: list[str] = []
    if _EXC_PS_RE.search(clause):
        kinds.append("per_share")
    if _EXC_PCT_RE.search(clause):
        kinds.append("percent")
    if _EXC_RAT_RE.search(clause):
        kinds.append("ratio")
    if "per_share" not in kinds and _EXC_SH_RE.search(clause):
        kinds.append("shares")
    if not kinds:
        return "mixed"
    return kinds[0] if len(kinds) == 1 else "mixed"

_TRAILING_CCY_RES = (
    (re.compile(r"(?i)\b(?:euros?|eur)\b|€"), "EUR"),
    (re.compile(r"(?i)\b(?:pounds?(?:\s+sterling)?|sterling|gbp)\b|£"), "GBP"),
    (re.compile(r"(?i)\b(?:canadian\s+dollars?|cad)\b|c\$"), "CAD"),
    (re.compile(r"(?i)\b(?:swiss\s+francs?|chf)\b"), "CHF"),
    (re.compile(r"(?i)\b(?:yen|jpy)\b|¥"), "JPY"),
    (re.compile(r"(?i)\b(?:u\.?s\.?\s+dollars?|dollars?|usd)\b|\$"), "USD"),
)


def _unit_dict_from_match(s: str, m: re.Match[str]) -> dict[str, Any] | None:
    raw = m.group(0).strip()
    groups = m.groups()
    cur_raw = ""
    unit_raw = ""
    if len(groups) == 2:
        cur_raw = (groups[0] or "").strip().lower()
        unit_raw = (groups[1] or "").strip().lower()
    elif len(groups) == 1:
        unit_raw = _WS_COLLAPSE_RE.sub(" ", (groups[0] or "").strip().lower())
    mult = _UNIT_MULT.get(unit_raw)
    if mult is None: return None
    currency = _CURRENCY_MAP.get(cur_raw) if cur_raw else None
    if currency is None and "%" in unit_raw:
        currency = "%"
    if currency is None:
        for pat, code in _TRAILING_CCY_RES:
            if pat.search(raw):
                currency = code
                break
    return {"raw": raw, "currency": currency, "unit": unit_raw,
            "multiplier": mult, "except_scope": _except_scope(s)}


@functools.lru_cache(maxsize=2048)
def _parse_unit_match(text: str) -> dict[str, Any] | None:
    # Pure text->dict memo (callers read-only / spread-copy, never mutate).
    s = " ".join((text or "").split())
    if not s or len(s) > 120: return None
    if _DOLLAR_NUM_UNIT_RE.search(s): return None
    for pat in _UNIT_PATTERNS:
        m = pat.search(s)
        if not m: continue
        _d = _unit_dict_from_match(s, m)
        if _d is not None: return _d
    return None


def _search_unit_text(text: str) -> dict[str, Any] | None:
    """Banner search inside long prose blocks (no 120-char cap): first unit
    pattern match whose vicinity is not a $-amount phrase (H1.1 MD&A)."""
    s = " ".join((text or "").split())
    if not s: return None
    for pat in _UNIT_PATTERNS:
        m = pat.search(s)
        if not m: continue
        if _DOLLAR_NUM_UNIT_RE.search(s[max(0, m.start() - 40):m.end()]):
            continue
        _d = _unit_dict_from_match(s, m)
        if _d is not None: return _d
    return None

def _all_table_boxes_by_page(doc: Document | None) -> dict[int, list[tuple[float, float, float, float]]]:
    out: dict[int, list[tuple[float, float, float, float]]] = {}
    if doc is None: return out
    for t in doc.tables:
        bb = _cell_rect_bbox(t)
        if bb is not None:
            out.setdefault(t.page_number, []).append(bb)
    return out

def _extract_scale_unit(
    header_rows: list[list[str]],
    pages_by_num: dict[int, Page],
    page_start: int,
    bboxes_by_page: dict[int, tuple[float, float, float, float]],
    all_tboxes: dict[int, list[tuple[float, float, float, float]]],
    preceding_context: str = "",
) -> tuple[dict[str, Any] | None, list[list[str]]]:
    """Detect currency/scale caption in page blocks above table or inside header rows."""
    cleaned_headers = [list(r) for r in header_rows]
    found: dict[str, Any] | None = None

    # 1. Inspect header rows (strip standalone unit banner rows or col-0 unit annotation)
    drop_rows: set[int] = set()
    for ri, row in enumerate(cleaned_headers):
        non_empty = [(j, c.strip()) for j, c in enumerate(row) if (c or "").strip()]
        if not non_empty: continue
        first_txt = non_empty[0][1]
        if all(txt.lower() == first_txt.lower() for _, txt in non_empty):
            parsed = _parse_unit_match(first_txt)
            if parsed is not None:
                found = {**parsed, "page_number": page_start, "bbox": list(bboxes_by_page[page_start]) if page_start in bboxes_by_page else []}
                if len(cleaned_headers) - len(drop_rows) > 1:
                    drop_rows.add(ri)
                continue
        for j, txt in non_empty:
            parsed = _parse_unit_match(txt)
            if parsed is not None:
                found = {**parsed, "page_number": page_start, "bbox": list(bboxes_by_page[page_start]) if page_start in bboxes_by_page else []}
                if len(txt) == len(parsed["raw"]):
                    cleaned_headers[ri][j] = ""
                else:
                    cleaned_headers[ri][j] = txt.replace(parsed["raw"], "").strip(" ,;:-")

    if drop_rows:
        cleaned_headers = [r for i, r in enumerate(cleaned_headers) if i not in drop_rows]

    # 1b. Heading-reset preceding-block context (H1.1): sequential sibling
    # blocks attached at ingest beat geometry (single-page HTML y is synthetic
    # and banners often sit >110pt above the table top).
    if found is None and preceding_context:
        for _blk in reversed(preceding_context.split("\n")):
            _txt = " ".join(_blk.split()).strip()
            if not _txt:
                continue
            parsed = _parse_unit_match(_txt) or _parse_unit_match(_txt[-120:]) or _search_unit_text(_txt)
            if parsed is not None:
                found = {**parsed, "page_number": page_start, "bbox": list(bboxes_by_page[page_start]) if page_start in bboxes_by_page else [], "source": "preceding_context"}
                break

    # 2. Inspect TextBlocks directly above table on page_start
    page = pages_by_num.get(page_start)
    tbox = bboxes_by_page.get(page_start)
    if found is None and page is not None and page.blocks and tbox is not None:
        tx0, ty0, tx1, _ = tbox
        earlier_bottom = max(
            (bb[3] for bb in all_tboxes.get(page_start, ()) if bb[3] <= ty0 - 2.0 and bb != tbox),
            default=-1e9,
        )
        y_floor = max(earlier_bottom, ty0 - 110.0)
        cands = [
            b
            for b in page.blocks
            if b.text.strip()
            and y_floor <= b.bbox[3] <= ty0 + 4.0
            and b.bbox[2] >= tx0 - 25.0
            and b.bbox[0] <= tx1 + 25.0
        ]
        # Heading reset (H1.1): blocks before the last heading-like block
        # (font >=12pt) belong to the previous section and never bleed in.
        cands.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        _last_hdr = -1
        for _hi, _hb in enumerate(cands):
            if _hb.font_size >= 12.0:
                _last_hdr = _hi
        if _last_hdr > 0:
            cands = cands[_last_hdr:]
        # Prefer nearest block strictly above table top
        cands.sort(key=lambda b: abs(ty0 - b.bbox[3]))
        for b in cands:
            parsed = _parse_unit_match(b.text) or _search_unit_text(b.text)
            if parsed is not None:
                found = {**parsed, "page_number": page_start, "bbox": list(b.bbox)}
                break

    return found, cleaned_headers

_IX_SCALE_WORDS = {2: "hundreds", 3: "thousands", 6: "millions", 9: "billions", 12: "trillions"}
_IX_UNIT_CURRENCY = (("usd", "USD"), ("eur", "EUR"), ("gbp", "GBP"), ("cad", "CAD"), ("jpy", "JPY"))

def _ix_dominant_scale_unit(body_meta: Sequence[Sequence[tuple[int | None, str, str, str]]],
                            body_rows: Sequence[Sequence[str]],
                            banner: dict[str, Any] | None) -> dict[str, Any] | None:
    """Table-level scale from iXBRL ground truth (H1.1): plurality scale over
    tagged numeric cells (>=2 cells). Per-cell meta still overrides in claims;
    this covers untagged remainder cells and banner-missed tables."""
    counts: dict[int, int] = {}
    units_by_scale: dict[int, list[str]] = {}
    for ri, mrow in enumerate(body_meta or ()):
        row = body_rows[ri] if ri < len(body_rows) else ()
        for cj, meta in enumerate(mrow or ()):
            if not meta or meta[0] is None or cj == 0:
                continue
            _txt = str(row[cj] if cj < len(row) else "")
            if not any(ch.isdigit() for ch in _txt):
                continue
            counts[meta[0]] = counts.get(meta[0], 0) + 1
            if meta[1]:
                units_by_scale.setdefault(meta[0], []).append(str(meta[1]).lower())
    if not counts:
        return None
    mode_scale, mode_n = max(counts.items(), key=lambda kv: kv[1])
    if mode_n < 2 or not (-9 <= mode_scale <= 15):
        return None
    currency = None
    _units = units_by_scale.get(mode_scale) or []
    for _tok, _cur in _IX_UNIT_CURRENCY:
        if any(_tok in u for u in _units):
            currency = _cur
            break
    return {
        "raw": f"ixbrl scale={mode_scale}",
        "currency": currency,
        "unit": _IX_SCALE_WORDS.get(mode_scale, "scale"),
        "multiplier": float(10 ** mode_scale),
        "except_scope": str((banner or {}).get("except_scope") or ""),
        "source": "ixbrl",
    }

# --- Structural non-financial table gate (H1.2) ---
_GATE_PAGE_COL_RE = re.compile(r"(?i)^\s*(?:page|page\s*no\.?|page\s*number|pg\.?)\s*(?:\(\d+\))?\s*$")
_GATE_FISCAL_RE = re.compile(r"\b(?:19|20)\d{2}\b|\bq[1-4]\s*(?:19|20)\d{2}\b", re.I)
_GATE_SMALL_INT_RE = re.compile(r"^\(?\d{1,3}\)?$")
_GATE_ITEM_RE = re.compile(r"(?i)^\s*(?:part|item)\s+(?:\d+|[ivx]+)\b")
_GATE_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
_GATE_ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_GATE_PHONE_RE = re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b")
_GATE_MONEY_RE = re.compile(r"[$€£¥]\s*\(?\d|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\(\s*[$€£¥]?\d[\d,]*\s*\)")
_GATE_ADDR_CUE_RE = re.compile(r"(?i)\b(?:address|street|avenue|road|boulevard|drive|suite|zip|postal|jurisdiction|incorporat|employer identification)\b")
_GATE_DUP_SUFFIX_RE = re.compile(r"\s*\(\d+\)\s*$")

def nonfinancial_gate(tbl: Mapping[str, Any]) -> str | None:
    """Structural pre-claim gate (H1.2): pure TOC / cover-address / signature
    tables -> reason, else None. Zero domain vocabulary beyond the printed
    artifacts themselves; any fiscal-period column keeps the table (compact
    debt-maturity and covenant schedules are never gated)."""
    cols = [str(c or "") for c in (tbl.get("columns") or [])]
    rows = list(tbl.get("rows") or [])
    if not rows or len(cols) < 1:
        return None
    if any(_GATE_FISCAL_RE.search(c) for c in cols[1:]):
        return None
    data_keys = cols[1:]
    density = 0
    text_parts: list[str] = list(cols)
    for r in rows[:40]:
        if type(r) is not dict and not isinstance(r, Mapping):
            continue
        text_parts.append(str(r.get("label") or ""))
        vals = r.get("values") or {}
        for k in data_keys:
            v = str(vals.get(k) or "")
            text_parts.append(v)
            if v and _GATE_MONEY_RE.search(v):
                density += 1
    if density >= 3:
        return None
    text = " ".join(text_parts)[:20000]
    low = text.lower()
    n = len(rows)
    # TOC: page-number column (header is "Page"/pg or a bare small-int page
    # number from a first-row-as-header fragment) with page-int values.
    _last_frac_cache: list[float] = []

    def _last_page_frac() -> float:
        if _last_frac_cache:
            return _last_frac_cache[0]
        hits = tot = 0
        for r in rows:
            if not isinstance(r, Mapping):
                continue
            vals = r.get("values") or {}
            last = ""
            for k in reversed(data_keys):
                v = str(vals.get(k) or "").strip()
                if v:
                    last = v
                    break
            if last:
                tot += 1
                if _GATE_SMALL_INT_RE.match(last):
                    hits += 1
        _last_frac_cache.append(hits / tot if tot else 0.0)
        return _last_frac_cache[0]
    smallint_col = False
    for k in data_keys:
        hdr = _GATE_DUP_SUFFIX_RE.sub("", k).strip()
        if _GATE_PAGE_COL_RE.match(hdr) or _GATE_SMALL_INT_RE.match(hdr):
            hits = tot = 0
            for r in rows:
                if not isinstance(r, Mapping):
                    continue
                v = str((r.get("values") or {}).get(k) or "").strip()
                if v:
                    tot += 1
                    if _GATE_SMALL_INT_RE.match(v):
                        hits += 1
            if tot >= 2 and hits / tot >= 0.8:
                smallint_col = True
                break
    item_frac = 0.0
    if n:
        item_frac = sum(
            1 for r in rows
            if (type(r) is dict or isinstance(r, Mapping)) and _GATE_ITEM_RE.match(str(r.get("label") or ""))
        ) / n
    heading_toc = "table of contents" in str(tbl.get("preceding_context") or "").lower()
    # TOC vetoes: a repeated stub is a projected row header (scientific
    # rating tables), and real page numbers ascend down the rows.
    _stubs = [str(r.get("label") or "").strip() for r in rows if (type(r) is dict or isinstance(r, Mapping))]
    _top_stub_frac = 0.0
    if _stubs:
        _counts: dict[str, int] = {}
        for _s in _stubs:
            _counts[_s] = _counts.get(_s, 0) + 1
        _top_stub_frac = max(_counts.values()) / len(_stubs)
    def _page_col_ordered() -> bool:
        vals: list[int] = []
        for r in rows:
            if not isinstance(r, Mapping):
                continue
            _v = ((r.get("values") or {}).get(data_keys[-1]) if data_keys else "")
            _v = str(_v or "").strip()
            if _GATE_SMALL_INT_RE.match(_v):
                try:
                    vals.append(int(_v.strip("()")))
                except ValueError:
                    pass
        if len(vals) < 2:
            return False
        _asc = sum(1 for a, b in zip(vals, vals[1:]) if a <= b) / (len(vals) - 1)
        return _asc >= 0.8 and len(set(vals)) / len(vals) >= 0.5
    if n >= 2 and smallint_col and _top_stub_frac < 0.5 and _page_col_ordered() and _last_page_frac() >= 0.5:
        return "toc"
    if n >= 3 and density == 0 and _top_stub_frac < 0.5 and _page_col_ordered() and _last_page_frac() >= 0.8 and (heading_toc or item_frac >= 0.4):
        return "toc"
    # Cover/address box: EIN, or ZIP/phone with printed address cues, small.
    if n <= 6:
        if _GATE_EIN_RE.search(text):
            return "cover_address"
        if _GATE_ADDR_CUE_RE.search(text) and (
            _GATE_ZIP_RE.search(text) or _GATE_PHONE_RE.search(text)
        ):
            return "cover_address"
    # Signature block: /s/ runs or >=2 printed signature cues.
    if n <= 24:
        cues = sum(1 for c in ("signature", "duly authorized",
                               "pursuant to the requirements of the securities exchange act")
                   if c in low)
        if "/s/" in low or cues >= 2:
            return "signature"
    return None

def _build_column_paths(header_rows: Sequence[Sequence[str]], ncol: int) -> tuple[list[list[str]], list[str]]:
    if ncol <= 0: return [], []
    paths: list[list[str]] = []
    for j in range(ncol):
        path: list[str] = []
        for r in header_rows:
            seg = " ".join((r[j] if j < len(r) else "").split()).strip()
            if seg and (not path or path[-1].lower() != seg.lower()):
                path.append(seg)
        if not path:
            path = ["label"] if j == 0 else [f"col_{j}"]
        paths.append(path)

    keys: list[str] = []
    taken: set[str] = set()
    for j, path in enumerate(paths):
        base = " / ".join(path) if path else (f"col_{j}" if j > 0 else "label")
        k, n = base, 2
        while k in taken:
            k = f"{base} ({n})"
            n += 1
        taken.add(k)
        keys.append(k)
    return paths, keys

def _row_stub_geometry(
    ri: int,
    raw_label: str,
    cells: Sequence[Sequence[list[float]]],
    page: Page | None,
) -> tuple[float, float, float, bool, list[float]]:
    """Return ``(text_x0, cell_x0, font_size, bold, cell0_bbox)`` for col 0 of a body row."""
    cb = list(cells[ri][0]) if ri < len(cells) and cells[ri] and len(cells[ri][0]) == 4 else []
    lead_spaces = len(raw_label) - len(raw_label.lstrip(" "))
    if page is not None and getattr(page, "ocr", False) and cb: return cb[0], cb[0], 9.0, False, cb
    if page is not None and page.blocks and cb:
        cx0_2, cy0_2, cx1_2, cy1_2 = (cb[0] - 2.0) * 2.0, (cb[1] - 2.0) * 2.0, (cb[2] + 2.0) * 2.0, (cb[3] + 2.0) * 2.0
        inside = [
            b
            for b in page.blocks
            if b.text.strip()
            and cx0_2 <= b.bbox[0] + b.bbox[2] <= cx1_2
            and cy0_2 <= b.bbox[1] + b.bbox[3] <= cy1_2
        ]
        if inside:
            text_x0 = min(b.bbox[0] for b in inside)
            fs_vals = [b.font_size for b in inside if b.font_size > 0]
            fs = median(fs_vals) if fs_vals else 9.0
            is_bold = any(b.bold for b in inside)
            return text_x0, cb[0], fs, is_bold, cb
    cell_x0 = cb[0] if cb else 0.0
    return cell_x0 + lead_spaces * 3.0, cell_x0, 9.0, False, cb

def _cluster_indent_tiers(rel_xs: Sequence[float], quantum: float) -> list[int]:
    if not rel_xs: return []
    uniq = sorted(set(round(x, 2) for x in rel_xs))
    tier_centers: list[float] = [uniq[0]]
    for x in uniq[1:]:
        if x - tier_centers[-1] > quantum:
            tier_centers.append(x)
    tiers: list[int] = []
    for x in rel_xs:
        best_i = min(range(len(tier_centers)), key=lambda i: abs(x - tier_centers[i]))
        tiers.append(best_i)
    return tiers

def _parse_footnote_defs(
    pages_by_num: dict[int, Page],
    bboxes_by_page: dict[int, tuple[float, float, float, float]],
    all_tboxes: dict[int, list[tuple[float, float, float, float]]],
    body_fs: float,
) -> dict[str, dict[str, Any]]:
    """Collect structured footnote definitions directly beneath each page slice of a table."""
    defs: dict[str, dict[str, Any]] = {}
    for pg_no, tbox in sorted(bboxes_by_page.items()):
        page = pages_by_num.get(pg_no)
        if page is None or not page.blocks: continue
        ph = _page_height(page)
        tx0, ty0, tx1, ty1 = tbox
        later_top = min(
            (bb[1] for bb in all_tboxes.get(pg_no, ()) if bb[1] >= ty1 - 1.0 and bb != tbox),
            default=1e9,
        )
        y_ceil = min(ty1 + 260.0, later_top, 0.945 * ph)
        below = [
            b
            for b in page.blocks
            if b.text.strip()
            and b.bbox[1] >= ty1 - 2.0
            and b.bbox[3] <= y_ceil
            and b.bbox[2] >= tx0 - 30.0
            and b.bbox[0] <= tx1 + 30.0
        ]
        below.sort(key=lambda b: (round(b.bbox[1], 1), b.bbox[0]))

        active_key: str | None = None
        for b in below:
            txt = " ".join(b.text.split())
            if not txt: continue
            if b.font_size >= max(body_fs + 1.0, 11.5) and len(txt.split()) <= 10: break  # major section heading ends footnote region

            # Handle multi-line block containing multiple notes separated by newlines
            sub_chunks = [c.strip() for c in _FN_ANY_DEF_SPLIT_RE.split(b.text.strip()) if c.strip()]
            if len(sub_chunks) > 1:
                for chunk in sub_chunks:
                    c_flat = " ".join(chunk.split())
                    m = _FN_DEF_START_RE.match(c_flat)
                    if m:
                        raw_m = next(g for g in m.groups()[:-1] if g is not None)
                        canon = _SUPERSCRIPT_CHARS.get(raw_m, raw_m.lower())
                        body_txt = m.group(m.lastindex or len(m.groups())).strip()
                        if len(body_txt) >= 6 and _TWO_ALPHA_RE.search(body_txt):
                            defs[canon] = {
                                "marker": canon,
                                "text": body_txt,
                                "page_number": pg_no,
                                "bbox": list(b.bbox),
                            }
                            active_key = canon
                continue

            m = _FN_DEF_START_RE.match(txt)
            if not m and b.font_size > 0 and b.font_size <= max(body_fs - 0.5, 9.0):
                m = _FN_DEF_BARE_SUP_RE.match(txt)
            if m:
                raw_m = next(g for g in m.groups()[:-1] if g is not None)
                canon = _SUPERSCRIPT_CHARS.get(raw_m, raw_m.lower())
                body_txt = m.group(len(m.groups())).strip()
                if len(body_txt) >= 6 and _TWO_ALPHA_RE.search(body_txt):
                    defs[canon] = {
                        "marker": canon,
                        "text": body_txt,
                        "page_number": pg_no,
                        "bbox": list(b.bbox),
                    }
                    active_key = canon
                else:
                    active_key = None
            elif active_key and active_key in defs:
                prev_bb = defs[active_key]["bbox"]
                if b.bbox[1] - prev_bb[3] <= max(14.0, 1.8 * max(b.font_size, 8.0)):
                    defs[active_key]["text"] = f"{defs[active_key]['text']} {txt}".strip()
                    defs[active_key]["bbox"] = [
                        round(min(prev_bb[0], b.bbox[0]), 2),
                        round(min(prev_bb[1], b.bbox[1]), 2),
                        round(max(prev_bb[2], b.bbox[2]), 2),
                        round(max(prev_bb[3], b.bbox[3]), 2),
                    ]
                else:
                    active_key = None
    return defs

def _cell_footnote_markers(
    cell_text: str,
    cell_bbox: Sequence[float],
    page: Page | None,
    fn_defs: dict[str, dict[str, Any]],
    *,
    has_geom_markers: bool = True,
) -> list[str]:
    """Return resolved footnote marker keys for one cell, never confusing accounting negatives."""
    s = (cell_text or "").strip()
    if not s or not fn_defs: return []
    _last = s[-1]
    _could_trail = (_last in _TRAIL_MARKER_ENDS) or ("0" <= _last <= "9")
    if not _could_trail and not has_geom_markers:
        return []
    if _could_trail and _ACCT_NEG_RE.match(s):
        return []

    found: list[str] = []
    # 1. Iterative trailing marker scan on cell text
    if _could_trail:
        cur = s
        for _ in range(4):
            m = _TRAIL_MARKER_RE.search(cur)
            if m:
                prefix = cur[: m.start()].strip()
                if not prefix: break  # never match a standalone parenthesized marker without cell content
                tok = next((g for g in m.groups() if g is not None), "")
                tok_clean = tok.strip("()[] ")
                if len(tok_clean) > 1 and all(ch in _SUPERSCRIPT_CHARS for ch in tok_clean):
                    cands = [_SUPERSCRIPT_CHARS[ch] for ch in tok_clean]
                else:
                    cands = [_SUPERSCRIPT_CHARS.get(tok_clean, tok_clean.lower())]
                matched_here = [c for c in cands if c in fn_defs]
                if not matched_here: break
                for c in reversed(matched_here):
                    if c not in found:
                        found.insert(0, c)
                cur = prefix.rstrip(" ,")
                continue
            m_att = _BARE_ATTACHED_SUP_RE.search(cur)
            if m_att and m_att.group(1) in fn_defs:
                mk = m_att.group(1)
                if mk not in found:
                    found.insert(0, mk)
                cur = cur[: m_att.start(1)].rstrip()
                continue
            break

    # 2. Geometric superscript check using Page.blocks inside cell_bbox
    if has_geom_markers and page is not None and page.blocks and len(cell_bbox) == 4:
        cx0, cy0, cx1, cy1 = cell_bbox
        inside = [
            b
            for b in page.blocks
            if b.text.strip()
            and (b.bbox[0] + b.bbox[2]) / 2.0 >= cx0 - 2.0
            and (b.bbox[0] + b.bbox[2]) / 2.0 <= cx1 + 2.0
            and (b.bbox[1] + b.bbox[3]) / 2.0 >= cy0 - 2.0
            and (b.bbox[1] + b.bbox[3]) / 2.0 <= cy1 + 2.0
        ]
        if len(inside) >= 2:
            main_blocks = [b for b in inside if not _ONLY_MARKER_RE.match(b.text)]
            if main_blocks:
                main_fs = max(b.font_size for b in main_blocks)
                main_y1 = median(b.bbox[3] for b in main_blocks)
                for b in inside:
                    m_sup = _ONLY_MARKER_RE.match(b.text)
                    if not m_sup: continue
                    is_super = (b.font_size > 0 and b.font_size < 0.85 * main_fs) or (
                        b.bbox[3] < main_y1 - 1.2
                    )
                    if not is_super: continue
                    raw_tok = next(g for g in m_sup.groups() if g is not None)
                    cands = (
                        [_SUPERSCRIPT_CHARS[ch] for ch in raw_tok]
                        if all(ch in _SUPERSCRIPT_CHARS for ch in raw_tok)
                        else [_SUPERSCRIPT_CHARS.get(raw_tok, raw_tok.lower())]
                    )
                    for c in cands:
                        if c in fn_defs and c not in found:
                            found.append(c)
    return found

def _is_dash_cell(s: str) -> bool:
    return bool(_DASH_CELL_RE.match(s or ""))


def _harvest_fn_chunks(text: str, page_number: int, defs: dict[str, Any]) -> None:
    """Parse every ``(marker) body`` chunk in glued footnote text into defs."""
    markers = list(_FN_MARKER_AT_RE.finditer(text or ""))
    for idx, m in enumerate(markers):
        end = markers[idx + 1].start(1) if idx + 1 < len(markers) else len(text)
        chunk = " ".join(text[m.start(1):end].split())
        mm = _FN_DEF_START_RE.match(chunk)
        if not mm:
            continue
        raw_m = next(g for g in mm.groups()[:-1] if g is not None)
        canon = _SUPERSCRIPT_CHARS.get(raw_m, raw_m.lower())
        body = mm.group(len(mm.groups())).strip()
        if len(body) >= 6 and _TWO_ALPHA_RE.search(body) and canon not in defs:
            defs[canon] = {"marker": canon, "text": body,
                           "page_number": page_number, "bbox": []}


def _extract_glued_footnotes(
    merged_rows: list[list[str]], merged_pages: Sequence[int], fn_defs: dict[str, Any],
) -> set[int]:
    """Split footnote blocks glued onto row labels; return rows to drop.

    A label-only row that is itself a footnote block (marker-led prose,
    >= 2 markers or one long prose marker) is harvested into ``fn_defs``
    and dropped. A data label carrying a glued multi-marker footnote
    tail is truncated to ``label (marker)`` so emit-time marker linking
    still resolves the first footnote.
    """
    drop: set[int] = set()
    for ri, row in enumerate(merged_rows):
        if not row:
            continue
        label = row[0] or ""
        markers = list(_FN_MARKER_AT_RE.finditer(label))
        if not markers:
            continue
        first = markers[0]
        pg_no = merged_pages[ri] if ri < len(merged_pages) else 0
        no_data = all(not str(c or "").strip() or _is_dash_cell(str(c))
                      for c in row[1:])
        if no_data and not label[:first.start(1)].strip():
            body = label[first.end(1):].strip()
            if len(markers) >= 2 or (
                len(body) >= 60 and len(body.split()) >= 8
                and (". " in body or body.endswith("."))
            ):
                _harvest_fn_chunks(label[first.start(1):], pg_no, fn_defs)
                drop.add(ri)
            continue
        if len(markers) >= 2 and first.start(1) > 2:
            prefix = label[:first.start(1)].rstrip(" ,;:-")
            if len(prefix) >= 3:
                _harvest_fn_chunks(label[first.start(1):], pg_no, fn_defs)
                row[0] = f"{prefix} {first.group(1)}"
    return drop


def _promote_td_header_band(
    raw_headers: list[list[str]], body_rows: list[list[str]],
    body_cells: list[list[list[float]]], body_meta: list[Any],
    row_pages: list[int] | None = None,
) -> tuple[list[list[str]], list[list[str]], list[list[list[float]]], list[Any], list[int] | None]:
    """Promote leading non-``<th>`` header-band rows into the header block.

    SEC HTML tables often mark up header lines (``Maturity Dates``,
    ``December 31, 2025``, ``(in millions)``) as ``<td>`` rows, so the
    ``<th>`` row alone leaves placeholder columns while the real column
    captions sit in body rows. Rule: rows before the first numeric-value
    row that hold date/unit text (or, under placeholder headers, column
    captions) are headers. A band with no strong date/unit row — e.g. a
    lone section divider — promotes nothing.
    """
    if len(body_rows) < 2:
        return raw_headers, body_rows, body_cells, body_meta, row_pages
    headers_weak = not any(str(c or "").strip()
                            for hr in raw_headers for c in list(hr)[1:])

    def _has_value(row: Sequence[str]) -> bool:
        return any(_is_value_cell(c) for c in list(row)[1:])

    def _is_strong(row: Sequence[str]) -> bool:
        cells1 = [str(c or "").strip() for c in list(row)[1:] if str(c or "").strip()]
        if not cells1 or any(_is_dash_cell(c) for c in cells1):
            return False
        if any(_parse_unit_match(str(c or "")) for c in row if str(c or "").strip()):
            return True
        date_cells = [c for c in cells1
                      if _PERIOD_RE.search(c) or _YEAR_CELL_RE.match(c)
                      or _YEAR_LABEL_RE.match(c)]
        if len(date_cells) >= 2:
            return True
        if date_cells and _PERIOD_RE.search(date_cells[0]):
            return True
        if headers_weak:
            return any(not _YEAR_CELL_RE.match(c) and not _YEAR_LABEL_RE.match(c)
                       for c in cells1)
        return False

    fv = next((ri for ri, r in enumerate(body_rows[:6]) if _has_value(r)), None)
    if not fv:
        return raw_headers, body_rows, body_cells, body_meta, row_pages
    band = body_rows[:fv]
    if not any(_is_strong(r) for r in band):
        return raw_headers, body_rows, body_cells, body_meta, row_pages
    n = 0
    for r in band:
        if n >= 4:
            break
        cells = [str(c or "").strip() for c in r if str(c or "").strip()]
        if not cells or all(_is_dash_cell(c) for c in cells):
            break
        n += 1
    if not n:
        return raw_headers, body_rows, body_cells, body_meta, row_pages
    cells_aligned = len(body_cells) == len(body_rows)
    meta_aligned = len(body_meta) == len(body_rows)
    pages_aligned = row_pages is not None and len(row_pages) == len(body_rows)
    return (
        raw_headers + body_rows[:n],
        body_rows[n:],
        body_cells[n:] if cells_aligned else body_cells,
        body_meta[n:] if meta_aligned else body_meta,
        row_pages[n:] if pages_aligned else row_pages,
    )


def _row_has_data(row: Sequence[str], clean_lbl: str) -> bool:
    clean_norm = _norm_key(clean_lbl) if clean_lbl else ""
    for c in row[1:]:
        if not c: continue
        cs = c.strip()
        if not cs: continue
        if clean_norm and _norm_key(cs) == clean_norm: continue
        return True
    return False

def _matches_ancestor(target_norm: str, anc_label: str) -> bool:
    an = _norm_key(anc_label)
    if not target_norm or not an: return False
    return target_norm == an or target_norm in an or an in target_norm

def _table_merge_wrapped_rows(body_rows: Any, body_cells: Any, row_pages: Any, geoms: Any,
                                base_rel_by_page: Any, page_start: int,
                                body_meta: Any = ()) -> tuple[list[Any], list[Any], list[Any], list[float], list[bool], list[Any]]:
    merged_rows: list[list[str]] = []
    merged_cells: list[list[list[float]]] = []
    merged_meta: list[Any] = []
    merged_pages: list[int] = []
    merged_indents: list[float] = []
    merged_bold: list[bool] = []

    for ri, row in enumerate(body_rows):
        pg_no = row_pages[ri] if ri < len(row_pages) else page_start
        rel, _, _, is_bold, _ = geoms[ri]
        eff_indent = max(0.0, rel - base_rel_by_page.get(pg_no, 0.0))
        lbl = (row[0] if row else "").strip()
        cells_ri = body_cells[ri] if ri < len(body_cells) else []
        clean_lbl = _strip_trail_markers(lbl)

        is_wrap = False
        if (
            merged_rows
            and lbl
            and not _row_has_data(row, clean_lbl)
            and not _SUMMARY_RE.match(clean_lbl)
            and not _TOTAL_PREFIX_RE.match(clean_lbl)
            and not _PANEL_RE.match(clean_lbl)
            and not _FN_DEF_START_RE.match(lbl)
        ):
            prev_row = merged_rows[-1]
            prev_clean = _strip_trail_markers(prev_row[0] if prev_row else "")
            prev_has_vals = _row_has_data(prev_row, prev_clean)
            if prev_has_vals and not _SUMMARY_RE.match(prev_clean) and not _TOTAL_PREFIX_RE.match(prev_clean):
                if _CONTINUATION_START_RE.match(lbl) or _CONTINUATION_END_RE.search(prev_row[0] or ""):
                    is_wrap = True
                elif not is_bold and eff_indent > merged_indents[-1] + 2.0:
                    # Only merge deeper non-bold orphan line if next row doesn't nest beneath it
                    nxt_indent = (
                        max(0.0, geoms[ri + 1][0] - base_rel_by_page.get(row_pages[ri + 1], 0.0))
                        if ri + 1 < len(body_rows)
                        else 0.0
                    )
                    if nxt_indent <= eff_indent + 1.0:
                        is_wrap = True

        if is_wrap:
            merged_rows[-1][0] = _merge_label_wrap(merged_rows[-1][0], lbl)
            if merged_cells[-1] and len(merged_cells[-1][0]) == 4 and cells_ri and len(cells_ri[0]) == 4:
                b0, b1 = merged_cells[-1][0], cells_ri[0]
                if merged_pages[-1] == pg_no:
                    merged_cells[-1][0] = [
                        min(b0[0], b1[0]),
                        min(b0[1], b1[1]),
                        max(b0[2], b1[2]),
                        max(b0[3], b1[3]),
                    ]
            continue

        merged_rows.append(list(row))
        merged_cells.append(list(cells_ri))
        merged_meta.append(list(body_meta[ri]) if ri < len(body_meta) else [])
        merged_pages.append(pg_no)
        merged_indents.append(eff_indent)
        merged_bold.append(is_bold)
    return merged_rows, merged_cells, merged_pages, merged_indents, merged_bold, merged_meta


def _table_emit_rows(merged_rows: Any, merged_cells: Any, merged_pages: Any, merged_indents: Any,
                     col_paths: Any, col_keys: Any, quantum: float, fn_defs: Any,
                     fn_geom_pages: Any, ncol: int, pages_by_num: Any,
                     merged_meta: Any = ()) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    # 4. Quantize row indent tiers & emit compound subtables + hierarchical rows
    tiers = _cluster_indent_tiers(merged_indents, quantum)
    rows_out: list[dict[str, Any]] = []
    subtables_out: list[dict[str, Any]] = []
    used_fn_keys: set[str] = set()

    stack: list[tuple[int, str, str]] = []
    cur_col_paths = col_paths
    cur_col_keys = col_keys
    cur_sub_id = 0
    cur_sub_title: str | None = None
    cur_sub_row_indices: list[int] = []
    sub_start_paths = col_paths
    data_count_in_sub = 0

    def _flush_subtable() -> None:
        if cur_sub_row_indices or cur_sub_title is not None:
            subtables_out.append({
                "index": cur_sub_id,
                "title": cur_sub_title,
                "column_paths": sub_start_paths,
                "row_indices": list(cur_sub_row_indices),
            })

    i = 0
    while i < len(merged_rows):
        row = merged_rows[i]
        cells_i = merged_cells[i]
        pg_no = merged_pages[i]
        lvl = tiers[i] if i < len(tiers) else 0
        raw_lbl = (row[0] if row else "").strip()
        clean_lbl = _strip_trail_markers(raw_lbl)
        has_data = _row_has_data(row, clean_lbl)

        # Compound check A: explicit Panel / Part / Schedule divider
        if not has_data and clean_lbl and _PANEL_RE.match(clean_lbl):
            if cur_sub_row_indices or cur_sub_title is not None:
                _flush_subtable()
                cur_sub_id += 1
                cur_sub_row_indices = []
            cur_sub_title = clean_lbl
            sub_start_paths = cur_col_paths
            stack.clear()
            data_count_in_sub = 0
            i += 1
            continue

        # Compound check B: internal header band row (>= 2 filled header cells, followed by data)
        if (
            data_count_in_sub >= 2
            and i + 1 < len(merged_rows)
            and not _is_data_row(row)
            and not _SUMMARY_RE.match(clean_lbl)
            and not _TOTAL_PREFIX_RE.match(clean_lbl)
            and _is_data_row(merged_rows[i + 1])
        ):
            # Dash placeholders are missing values, not header text: an
            # undrawn facility row (label + maturity year + dashes) is a
            # data row. Bare years count as header evidence only as a
            # >= 2-cell year/date band, never as a lone maturity year.
            _tail = [c.strip() for c in row[1:] if c and c.strip() and not _is_dash_cell(c)]
            _has_dash = any(_is_dash_cell(c) for c in row[1:] if c and c.strip())
            _text_cells = [cs for cs in _tail
                           if not _YEAR_CELL_RE.match(cs) and not _YEAR_LABEL_RE.match(cs)]
            _year_cells = [cs for cs in _tail
                           if _YEAR_CELL_RE.match(cs) or _YEAR_LABEL_RE.match(cs)]
            _header_evidence = ((1 if clean_lbl else 0) + len(_text_cells)
                                + (len(_year_cells) if len(_year_cells) >= 2 else 0))
            if (
                not _has_dash
                and _header_evidence >= 2
                and (bool(_text_cells) or len(_year_cells) >= 2)
                and not any(
                    _DATA_LIKE_CELL_RE.match(cs)
                    and not _YEAR_CELL_RE.match(cs)
                    and not _YEAR_LABEL_RE.match(cs)
                    for cs in _tail
                )
            ):
                _flush_subtable()
                cur_sub_id += 1
                cur_sub_row_indices = []
                cur_sub_title = None
                cur_col_paths, cur_col_keys = _build_column_paths([row], ncol)
                sub_start_paths = cur_col_paths
                stack.clear()
                data_count_in_sub = 0
                i += 1
                continue

        # Determine row kind and update hierarchy stack
        is_tot_name = bool(
            _SUMMARY_RE.match(clean_lbl)
            or _TOTAL_PREFIX_RE.match(clean_lbl)
        )
        if not has_data:
            kind = "total" if is_tot_name else "section"
        elif _GRAND_TOTAL_RE.match(clean_lbl):
            kind = "total"
        elif _SUBTOTAL_RE.match(clean_lbl) or _TOTAL_PREFIX_RE.match(clean_lbl):
            kind = "subtotal" if _SUBTOTAL_RE.match(clean_lbl) else "total"
        else:
            kind = "data"

        if kind == "section":
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            row_path = [e[2] for e in stack] + ([clean_lbl] if clean_lbl else [])
            if clean_lbl:
                stack.append((lvl, "section", clean_lbl))
        elif kind in ("subtotal", "total"):
            if _GRAND_TOTAL_RE.match(clean_lbl):
                row_path = [clean_lbl]
                stack.clear()
            else:
                target = _TOTAL_PREFIX_RE.sub("", clean_lbl).strip(" :-")
                target_norm = _norm_key(target)
                matched_idx = None
                if target_norm:
                    for idx_s in range(len(stack) - 1, -1, -1):
                        if _matches_ancestor(target_norm, stack[idx_s][2]):
                            matched_idx = idx_s
                            break
                if matched_idx is not None:
                    row_path = [e[2] for e in stack[:matched_idx]] + ([clean_lbl] if clean_lbl else [])
                    stack = stack[:matched_idx]
                else:
                    while stack and (stack[-1][0] > lvl or (stack[-1][0] == lvl and stack[-1][1] == "data")):
                        stack.pop()
                    row_path = [e[2] for e in stack] + ([clean_lbl] if clean_lbl else [])
                    if stack and stack[-1][0] >= lvl:
                        stack.pop()
        else:
            # Data row: pop prior data entries >= lvl (and any section strictly deeper > lvl)
            while stack and (stack[-1][0] > lvl or (stack[-1][0] == lvl and stack[-1][1] == "data")):
                stack.pop()
            row_path = [e[2] for e in stack] + ([clean_lbl] if clean_lbl else [])
            if clean_lbl:
                stack.append((lvl, "data", clean_lbl))
            data_count_in_sub += 1

        # Cell values + per-cell footnote resolution
        pg_obj = pages_by_num.get(pg_no)
        row_footnotes: list[str] = []
        values_dict: dict[str, Any] = {}
        cell_meta_dict: dict[str, Any] = {}
        _meta_row = merged_meta[i] if i < len(merged_meta) else ()
        cell_bboxes_map: dict[str, list[float]] = {}
        row_clean_lbl = clean_lbl
        _row_len = len(row)
        _cells_len = len(cells_i)
        _ck_len = len(cur_col_keys)
        _has_gm = pg_no in fn_geom_pages
        for j in range(ncol):
            key = cur_col_keys[j] if j < _ck_len else (f"col_{j}" if j > 0 else "label")
            val = (row[j] if j < _row_len else "").strip()
            cb = cells_i[j] if j < _cells_len else []
            if fn_defs and val:
                fns = _cell_footnote_markers(val, cb, pg_obj, fn_defs, has_geom_markers=_has_gm)
                if fns:
                    for mk in fns:
                        if mk not in row_footnotes:
                            row_footnotes.append(mk)
                        used_fn_keys.add(mk)
                    cleaned_cell = _strip_trail_markers(val, bare_markers=fns)
                else:
                    cleaned_cell = val
            else:
                cleaned_cell = val
            values_dict[key] = cleaned_cell
            if j == 0:
                row_clean_lbl = cleaned_cell
            if cb:
                cell_bboxes_map[key] = list(cb)
            if j < len(_meta_row):
                _m = _meta_row[j]
                if _m and (_m[0] is not None or _m[1] or _m[2] or _m[3]):
                    cell_meta_dict[key] = {"scale": _m[0], "unit": _m[1], "decimals": _m[2], "sign": _m[3]}

        if row_clean_lbl != clean_lbl:
            clean_lbl = row_clean_lbl
            if row_path:
                row_path[-1] = clean_lbl
            if stack and stack[-1][2] != clean_lbl:
                stack[-1] = (stack[-1][0], stack[-1][1], clean_lbl)

        row_idx_out = len(rows_out)
        cur_sub_row_indices.append(row_idx_out)
        rows_out.append({
            "kind": kind,
            "subtable_index": cur_sub_id,
            "page_number": pg_no,
            "indent_level": lvl,
            "label": clean_lbl,
            "row_path": row_path,
            "values": values_dict,
            "bboxes": cell_bboxes_map,
            "footnotes": row_footnotes,
            "cell_meta": cell_meta_dict,
        })
        i += 1

    _flush_subtable()
    return rows_out, subtables_out, used_fn_keys


def table_to_json(
    table: Table | StitchedTable,
    doc: Document | None = None,
    *,
    pages_by_num: dict[int, Page] | None = None,
    boxes_by_page: dict[int, list[tuple[float, float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Convert a Table or StitchedTable into lossless hierarchical JSON at $0."""
    if isinstance(table, StitchedTable):
        raw_headers = [list(r) for r in table.header_rows]
        body_rows = [list(r) for r in table.rows]
        body_cells = [list(r) for r in table.cells]
        row_pages = list(table.row_pages)
        bboxes_by_page = dict(table.bboxes_by_page or {})
        pages = list(table.pages)
        page_start, page_end = table.page_start, table.page_end
        stitched_count = len(table.source_indices)
        continued_cap = table.continued_caption
        preceding_context = str(getattr(table, "preceding_context", "") or "")
        body_meta: list[list[tuple[int | None, str, str, str]]] = [list(r) for r in (table.cell_meta or ())]
    else:
        raw_h = [str(c or "") for c in (table.headers or ())]
        raw_r = [[str(c or "") for c in r] for r in (table.rows or ())]
        raw_headers, body_rows, n_fused = _split_header_and_body(raw_h, raw_r)
        raw_cells = [list(r) for r in (table.cells or ())]
        body_cells = raw_cells[n_fused:] if raw_h else raw_cells
        row_pages = [table.page_number] * len(body_rows)
        bb = _cell_rect_bbox(table)
        bboxes_by_page = {table.page_number: bb} if bb is not None else {}
        pages = [table.page_number]
        page_start = page_end = table.page_number
        stitched_count = 1
        continued_cap = None
        preceding_context = str(getattr(table, "preceding_context", "") or "")
        _full_meta = _full_cell_meta(table)
        body_meta = [list(r) for r in _full_meta[1 + n_fused:]] if _full_meta and raw_h else []
    while len(body_meta) < len(body_rows):
        body_meta.append([])

    # Non-<th> header bands (date/unit/caption <td> rows) belong to the
    # header block, not body rows — promote before scale/column mapping.
    raw_headers, body_rows, body_cells, body_meta, _rp_after = _promote_td_header_band(
        raw_headers, body_rows, body_cells, body_meta, row_pages)
    if _rp_after is not None:
        row_pages = _rp_after

    # Per-doc indexes are hoistable by tables_to_json (computed once per doc,
    # never cached module-globally); defaults preserve legacy per-call builds.
    if pages_by_num is None:
        pages_by_num = {p.number: p for p in doc.pages} if doc is not None else {}
    all_tboxes = boxes_by_page if boxes_by_page is not None else _all_table_boxes_by_page(doc)

    # 1. Scale / unit caption extraction & header cleanup
    scale_unit, clean_headers = _extract_scale_unit(
        raw_headers, pages_by_num, page_start, bboxes_by_page, all_tboxes,
        preceding_context=preceding_context,
    )
    # iXBRL ground truth (H1.1): dominant tagged scale beats a missed/rendered
    # banner for the untagged remainder; per-cell meta overrides in claims.
    _ix_scale = _ix_dominant_scale_unit(body_meta, body_rows, scale_unit)
    if _ix_scale is not None:
        scale_unit = _ix_scale
    ncol = max(
        [len(r) for r in clean_headers] + [len(r) for r in body_rows],
        default=0,
    )
    col_paths, col_keys = _build_column_paths(clean_headers, ncol)

    # 2. Recover per-row stub indent geometry and collapse wrapped 2nd-line continuations
    raw_geoms: list[tuple[float, float, float, bool, list[float], int]] = []
    cx0_by_page: dict[int, list[float]] = {}
    font_sizes: list[float] = []
    for ri, row in enumerate(body_rows):
        pg_no = row_pages[ri] if ri < len(row_pages) else page_start
        lbl = row[0] if row else ""
        gx0, cx0, fs, is_bold, cb = _row_stub_geometry(
            ri, lbl, body_cells, pages_by_num.get(pg_no)
        )
        raw_geoms.append((gx0, cx0, fs, is_bold, cb, pg_no))
        if cb:
            cx0_by_page.setdefault(pg_no, []).append(cx0)
        if fs > 0:
            font_sizes.append(fs)

    tight_origin_by_page: dict[int, float] = {}
    for pg_no, xs in cx0_by_page.items():
        pg_obj = pages_by_num.get(pg_no)
        is_ocr_pg = bool(pg_obj is not None and getattr(pg_obj, "ocr", False))
        if xs and (is_ocr_pg or (len(xs) >= 2 and (max(xs) - min(xs)) > 2.5)):
            tight_origin_by_page[pg_no] = min(xs)

    geoms: list[tuple[float, float, float, bool, list[float]]] = []
    rel_by_page: dict[int, list[float]] = {}
    for gx0, cx0, fs, is_bold, cb, pg_no in raw_geoms:
        origin_x0 = tight_origin_by_page.get(pg_no, cx0)
        rel = max(0.0, gx0 - origin_x0)
        geoms.append((rel, fs, 1.0 if is_bold else 0.0, is_bold, cb))
        rel_by_page.setdefault(pg_no, []).append(rel)

    med_fs = median(font_sizes) if font_sizes else 9.0
    any_ocr = any(
        pages_by_num.get(pg) is not None and getattr(pages_by_num.get(pg), "ocr", False)
        for pg in pages
    )
    quantum = max(4.5, 0.45 * med_fs) if any_ocr else max(3.0, 0.35 * med_fs)
    base_rel_by_page = {pg: min(xs) for pg, xs in rel_by_page.items() if xs}

    merged_rows, merged_cells, merged_pages, merged_indents, merged_bold, merged_meta = _table_merge_wrapped_rows(
        body_rows, body_cells, row_pages, geoms, base_rel_by_page, page_start, body_meta=body_meta)

    # 3. Parse footnote definitions directly beneath the table
    fn_defs = _parse_footnote_defs(pages_by_num, bboxes_by_page, all_tboxes, med_fs)
    fn_geom_pages: set[int] = set()
    if fn_defs:
        for _pg_k, _tbb in bboxes_by_page.items():
            _pg_o = pages_by_num.get(_pg_k)
            if _pg_o is None or not _pg_o.blocks:
                continue
            _tx0_2, _ty0_2 = (_tbb[0] - 2.0) * 2.0, (_tbb[1] - 2.0) * 2.0
            _tx1_2, _ty1_2 = (_tbb[2] + 2.0) * 2.0, (_tbb[3] + 2.0) * 2.0
            for _blk in _pg_o.blocks:
                _t = _blk.text.strip()
                if not _t or len(_t) > 6:
                    continue
                _bbb = _blk.bbox
                if not (_tx0_2 <= _bbb[0] + _bbb[2] <= _tx1_2 and _ty0_2 <= _bbb[1] + _bbb[3] <= _ty1_2):
                    continue
                _m_sup = _ONLY_MARKER_RE.match(_t)
                if not _m_sup:
                    continue
                _rt = next(g for g in _m_sup.groups() if g is not None)
                _cs = ([_SUPERSCRIPT_CHARS[ch] for ch in _rt]
                       if all(ch in _SUPERSCRIPT_CHARS for ch in _rt)
                       else [_SUPERSCRIPT_CHARS.get(_rt, _rt.lower())])
                if any(c in fn_defs for c in _cs):
                    fn_geom_pages.add(_pg_k)
                    break

    # Footnote blocks glued onto (or row-merged into) a data-row label are
    # harvested into fn_defs and removed/truncated before emission.
    _fn_drop = _extract_glued_footnotes(merged_rows, merged_pages, fn_defs)
    if _fn_drop:
        merged_rows = [r for i, r in enumerate(merged_rows) if i not in _fn_drop]
        merged_cells = [r for i, r in enumerate(merged_cells) if i not in _fn_drop]
        merged_pages = [r for i, r in enumerate(merged_pages) if i not in _fn_drop]
        merged_indents = [r for i, r in enumerate(merged_indents) if i not in _fn_drop]
        merged_bold = [r for i, r in enumerate(merged_bold) if i not in _fn_drop]
        merged_meta = [m for i, m in enumerate(merged_meta) if i not in _fn_drop]

    rows_out, subtables_out, used_fn_keys = _table_emit_rows(
        merged_rows, merged_cells, merged_pages, merged_indents, col_paths, col_keys,
        quantum, fn_defs, fn_geom_pages, ncol, pages_by_num, merged_meta=merged_meta)

    footnotes_out = {k: fn_defs[k] for k in sorted(used_fn_keys) if k in fn_defs}
    return {
        "page_start": page_start,
        "page_end": page_end,
        "pages": pages,
        "stitched_count": stitched_count,
        "continued_caption": continued_cap,
        "preceding_context": preceding_context,
        "scale_unit": scale_unit,
        "column_paths": col_paths,
        "columns": col_keys,
        "rows": rows_out,
        "subtables": subtables_out,
        "footnotes": footnotes_out,
        "bboxes_by_page": {str(k): list(v) for k, v in bboxes_by_page.items()},
    }

def tables_to_json(doc: Document) -> list[dict[str, Any]]:
    """Stitch multi-page tables in ``doc`` and convert each to hierarchical JSON.

    Result is cached per Document in ``doc.__dict__`` (the same lazy-cache
    pattern as ``Document.boilerplate_lines``): parsed documents are
    immutable in the pipeline (post-parse mutations touch only ``meta``,
    never pages/tables), and downstream scans read the converted dicts
    without mutating them. The cache carries a (pages, tables) length
    guard so structural mutation of those lists recomputes instead of
    serving stale tables. Explicit ``tbls=`` threading in scans bypasses
    this cache entirely; docs without a writable ``__dict__`` skip it.
    """
    _cache = getattr(doc, "__dict__", None)
    _guard = (len(doc.pages or []), len(doc.tables or []))
    if isinstance(_cache, dict):
        _hit = _cache.get("_tables_json_cache")
        if _hit is not None and _hit[0] == _guard:
            return _hit[1]
    stitched = stitch_tables(doc)
    if not stitched:
        result: list[dict[str, Any]] = []
        if isinstance(_cache, dict):
            _cache["_tables_json_cache"] = (_guard, result)
        return result
    pages_by_num = {p.number: p for p in doc.pages}
    boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for _st in stitched:
        for _pk, _bb in (_st.bboxes_by_page or {}).items():
            boxes_by_page.setdefault(_pk, []).append(_bb)
    result = [table_to_json(tbl, doc=doc, pages_by_num=pages_by_num,
                            boxes_by_page=boxes_by_page) for tbl in stitched]
    # H1.2 structural gate: pure TOC/cover/signature tables never reach
    # classification, claims, or IssuerState.
    result = [t for t in result if nonfinancial_gate(t) is None]
    if isinstance(_cache, dict):
        _cache["_tables_json_cache"] = (_guard, result)
    return result


# --- Printed-precision intervals & table-scope fingerprints (Leg 44.2) ---
# A printed number carries only its last-digit precision: ``1,250`` under an
# "(in millions)" caption is a 1e6-wide bin, ``$412.8 million`` a 1e5-wide
# bin. Comparisons downstream must use the half-ULP interval
# ``[value - ulp/2, value + ulp/2]`` and flag only disjoint intervals.

_PRINTED_NUM_RE = re.compile(r"\d[\d.,]*")
_SCOPE_WORD_RE = re.compile(r"[a-z0-9]+")
_SCOPE_CUE_WORDS = frozenset({
    "segment", "segments", "consolidated", "subsidiary", "subsidiaries",
    "combined", "parent",
})


def _scope_tokens(text: str) -> list[str]:
    """Singularized lowercase tokens for scope/label matching."""
    if not text:
        return []
    return [
        tok[:-1] if len(tok) > 3 and tok[-1] == "s" and tok[-2] != "s" else tok
        for tok in _SCOPE_WORD_RE.findall(text.lower())
    ]


@functools.lru_cache(maxsize=8192)
def _printed_dec(raw: str, decimal_sep: str = ".") -> int:
    m = _PRINTED_NUM_RE.search(raw or "")
    if not m:
        return 0
    tok = m.group(0).rstrip(".,")
    has_d, has_c = "." in tok, "," in tok
    if has_d and has_c:
        sep = "," if tok.rfind(",") > tok.rfind(".") else "."
    elif decimal_sep == ",":
        sep = "," if has_c and tok.count(",") == 1 else ""
    elif has_c and not has_d and tok.count(",") == 1 \
            and 1 <= len(tok.rsplit(",", 1)[1]) <= 2:
        sep = ","  # unambiguous EU decimal comma (drift-path default)
    else:
        sep = "." if has_d and tok.count(".") == 1 else ""
    if not sep or sep not in tok:
        return 0
    return len(tok.rsplit(sep, 1)[1])


def _printed_ulp(raw: str, multiplier: float = 1.0, *,
                 decimal_sep: str = ".") -> float:
    """Scaled width of one last printed digit in ``raw``."""
    dec = _printed_dec(raw or "", decimal_sep)
    return (10.0 ** (-dec)) * float(multiplier or 1.0)


def _norm_line(s: str) -> str:
    return " ".join((s or "").lower().split())


def _table_render_lines(tbl: dict[str, Any]) -> set[str]:
    """Normalized rendered row lines, for separating table text from prose."""
    cols = list(tbl.get("columns") or [])
    out: set[str] = set()
    for row in tbl.get("rows") or []:
        vals = row.get("values") or {}
        parts = [str(row.get("label") or "")]
        parts += [str(vals.get(c) or "") for c in cols[1:]]
        out.add(_norm_line(" ".join(parts)))
        out.add(_norm_line(str(row.get("label") or "")))
    return out


def _table_scope_fingerprint(
    tbl: dict[str, Any], doc: Document | None, table_index: int,
    *,
    boxes_by_page: dict[int, list[tuple[float, float, float, float]]] | None = None,
    pages_by_num: dict[int, Page] | None = None,
) -> dict[str, Any]:
    """Scope evidence for one table: heading context + row set + titles.

    Same label in two tables (statement total vs segment-note total) is two
    different scopes; downstream matching must consult this fingerprint
    before pairing a prose mention or a breakdown sum with a table cell.
    """
    rows = list(tbl.get("rows") or [])
    labels = [str(r.get("label") or "") for r in rows]
    heading = ""
    # H1.1: ingest-attached heading-reset context replaces the per-table
    # geometry/line scans (latency + no cross-section bleed).
    _prec = str(tbl.get("preceding_context") or "")
    if _prec:
        heading = " ".join(_prec.replace("\n", " ").split())[-240:]
    if doc is not None and rows and not heading:
        if pages_by_num is None:
            pages_by_num = {p.number: p for p in doc.pages}
        # Geometry first: heading blocks sitting above this table's bbox
        # (and below any previous table on the page). Flattened single-page
        # parses reorder raw text lines, so line order alone misattributes
        # headings between neighbouring tables. boxes_by_page is hoistable
        # per doc by the caller; default builds it as before.
        if boxes_by_page is None:
            boxes_by_page = _all_table_boxes_by_page(doc)
        tbl_boxes = tbl.get("bboxes_by_page") or {}
        for pg_no in (tbl.get("pages") or []):
            page = pages_by_num.get(int(pg_no))
            tbox = tbl_boxes.get(str(int(pg_no))) or tbl_boxes.get(int(pg_no))
            if page is None or not page.blocks or not tbox or len(tbox) != 4:
                continue
            top = float(tbox[1])
            prev_bottom = max(
                (float(b[3]) for b in boxes_by_page.get(int(pg_no), ())
                 if float(b[3]) <= top + 1.0 and float(b[1]) < top - 1.0),
                default=-1.0)
            above = [b for b in page.blocks
                     if b.text.strip()
                     and float(b.bbox[3]) <= top + 1.0
                     and float(b.bbox[1]) >= prev_bottom - 1.0]
            if above:
                above.sort(key=lambda b: (float(b.bbox[1]), float(b.bbox[0])))
                heading = " ".join(" ".join(b.text.split()) for b in above[-3:])[:240]
            break
        if not heading:
            render = _table_render_lines(tbl)
            first_label = _norm_line(labels[0]) if labels else ""
            for pg_no in (tbl.get("pages") or []):
                page = pages_by_num.get(int(pg_no))
                if page is None or not page.text:
                    continue
                lines = [ln.strip() for ln in page.text.splitlines()]
                anchor = next(
                    (i for i, ln in enumerate(lines)
                     if first_label and first_label in _norm_line(ln)), None)
                if anchor is None:
                    continue
                preceding = [ln for ln in lines[:anchor]
                             if ln and _norm_line(ln) not in render]
                if preceding:
                    heading = " ".join(preceding[-3:])[:240]
                break
    titles = [str(s.get("title") or "") for s in (tbl.get("subtables") or [])
              if s.get("title")]
    heading_tokens = _scope_tokens(heading)
    title_tokens: list[str] = []
    for t in titles:
        title_tokens += _scope_tokens(t)
    section_labels = [str(r.get("label") or "") for r in rows if r.get("kind") == "section"]
    cue_pool: set[str] = set(heading_tokens) | set(title_tokens)
    for lab in section_labels:
        cue_pool |= set(_scope_tokens(lab))
    row_tokens: set[str] = set()
    for lab in labels:
        row_tokens |= set(_scope_tokens(lab))
    return {
        "table_index": int(table_index),
        "heading": heading,
        "heading_tokens": sorted(set(heading_tokens)),
        "subtable_titles": titles,
        "section_labels": section_labels,
        "row_labels": labels,
        "row_tokens": sorted(row_tokens),
        "scope_cues": sorted(cue_pool & _SCOPE_CUE_WORDS),
    }


_GENERIC_LABEL_TOKENS = frozenset({"total", "subtotal", "grand"})


def _label_substantive_tokens(label: str) -> list[str]:
    """Alpha tokens carrying meaning beyond a bare total/subtotal stub."""
    return [t for t in _scope_tokens(label)
            if t.isalpha() and t not in _GENERIC_LABEL_TOKENS]
