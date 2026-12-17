"""Stateless cross-page table stitching with heading and prose barrier guards.

Pure stdlib + internal ingest/layout/tables modules: zero fitz, zero LLM, zero
domain vocabulary. Stitches multi-page tables split across consecutive pages
while blocking distinct tables separated by headings, prose, or geometry drift.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from statistics import median
from typing import Sequence

from ..ingest.types import Document, Page, Table, TextBlock
from ..layout.tree import SectionNode, build_tree, iter_nodes
from .tables import _FOOTER_RE, _SUMMARY_RE, _fuse_leading, _is_data_row

_CONT_RE = re.compile(
    r"(?i)(?:\(\s*cont(?:inued|\.)\s*\)|\bcontinued\b|\bcont['’]?d\b)"
)
_FOOTNOTE_LINE_RE = re.compile(
    r"^(?:\(\d{1,2}\)|\[\d{1,2}\]|\([a-h]\)|\(\*\)|[*†‡]|\d{1,2}[.)]\s+[A-Za-z])"
)
_NOTE_SOURCE_RE = re.compile(r"(?i)^(?:note|notes|source|sources)\s*[:.]")
_PAGE_NUM_RE = re.compile(
    r"^(?:\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—]|page\s+\d+(?:\s+of\s+\d+)?)$",
    re.I,
)
_UNIT_BANNER_RE = re.compile(
    r"(?i)^(?:\(?\s*(?:in|amounts?\s+in|expressed\s+in)\s+(?:[$€£¥]|usd|eur|gbp|cad|jpy)?\s*"
    r"(?:hundreds?|thousands?|millions?|billions?|%)\b|\(?\s*[$€£¥]\s*in\s+(?:thousands?|millions?|billions?)\b)"
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")
_WRAP_CONT_START_RE = re.compile(r"^(?!\([A-Za-z0-9]{1,2}\)\s)(?:[a-z(\[&,;]|(?i:and|or|of|for|to|in)\b)")
_WRAP_CONT_END_RE = re.compile(r"(?:[-,&/]|\b(?:and|or|of|for|to|in|from|with|the))$", re.I)
_NEW_TABLE_CAPTION_RE = re.compile(r"(?i)^(?:table|schedule|exhibit|statement|appendix)\s+[A-Z0-9IVX]+")
_STRIP_CONT_HDR_RE = re.compile(r"(?i)\s*\(\s*cont(?:inued|\.)\s*\)\s*$")

@dataclass(frozen=True)
class StitchedTable:
    """Logical multi-page (or single-page) table spanning 1..N consecutive pages."""

    page_start: int
    page_end: int
    pages: tuple[int, ...]
    headers: list[str]
    header_rows: list[list[str]]
    rows: list[list[str]]
    cells: list[list[list[float]]]
    header_cells: list[list[list[float]]]
    row_pages: list[int]
    source_indices: tuple[int, ...]
    continued_caption: str | None = None
    bboxes_by_page: dict[int, tuple[float, float, float, float]] | None = None
    preceding_context: str = ""
    # Combined per-cell iXBRL meta (scale, unit, decimals, sign) aligned rows.
    cell_meta: tuple[tuple[tuple[int | None, str, str, str], ...], ...] = ()

@dataclass
class _TablePart:
    src_idx: int
    raw_table: Table
    page_number: int
    header_rows: list[list[str]]
    body_rows: list[list[str]]
    header_cells: list[list[list[float]]]
    body_cells: list[list[list[float]]]
    bbox: tuple[float, float, float, float] | None
    col_xs: list[tuple[float, float] | None]
    body_meta: tuple[tuple[tuple[int | None, str, str, str], ...], ...] = ()

def _flatten_header_cols(header_rows: list[list[str]]) -> list[str]:
    if not header_rows: return []
    ncol = max(len(r) for r in header_rows)
    out: list[str] = []
    for j in range(ncol):
        parts: list[str] = []
        for r in header_rows:
            val = (r[j] if j < len(r) else "").strip()
            if val and (not parts or parts[-1].lower() != val.lower()):
                parts.append(val)
        out.append(" ".join(parts))
    return out

_NORM_HDR_RE = re.compile(r"[^a-z0-9]+")

def _norm_hdr(s: str | None) -> str:
    txt = _STRIP_CONT_HDR_RE.sub("", (s or "").strip())
    return _NORM_HDR_RE.sub(" ", txt.lower()).strip()

_BBOX_MISS = object()


def _cell_rect_bbox(tbl: Table) -> tuple[float, float, float, float] | None:
    d = getattr(tbl, "__dict__", None)
    if d is not None:
        cached = d.get("_rect_bbox_cache", _BBOX_MISS)
        if cached is not _BBOX_MISS:
            return cached
    x0 = y0 = 1e18
    x1 = y1 = -1e18
    found = False
    for row in (tbl.cells or ()):
        for c in row:
            if len(c) == 4:
                found = True
                if c[0] < x0: x0 = c[0]
                if c[1] < y0: y0 = c[1]
                if c[2] > x1: x1 = c[2]
                if c[3] > y1: y1 = c[3]
    if tbl.header_cells:
        for c in tbl.header_cells:
            if len(c) == 4:
                found = True
                if c[0] < x0: x0 = c[0]
                if c[1] < y0: y0 = c[1]
                if c[2] > x1: x1 = c[2]
                if c[3] > y1: y1 = c[3]
    res = (x0, y0, x1, y1) if found else None
    if d is not None:
        d["_rect_bbox_cache"] = res
    return res

def _column_x_bounds(
    header_cells: list[list[list[float]]],
    body_cells: list[list[list[float]]],
    ncol: int,
) -> list[tuple[float, float] | None]:
    cols: list[tuple[float, float] | None] = [None] * ncol
    all_rows = list(body_cells) + list(header_cells)
    for j in range(ncol):
        xs0: list[float] = []
        xs1: list[float] = []
        for r in all_rows:
            if j < len(r) and len(r[j]) == 4:
                xs0.append(r[j][0])
                xs1.append(r[j][2])
        if xs0 and xs1:
            cols[j] = (min(xs0), max(xs1))
    return cols

def _split_header_and_body(
    raw_headers: list[str],
    raw_rows: list[list[str]],
) -> tuple[list[list[str]], list[list[str]], int]:
    """Split table into ``(header_rows, body_rows, n_fused)`` without absorbing section dividers."""
    if not raw_headers: return [], raw_rows, 0
    _, n_fused = _fuse_leading(raw_headers, raw_rows)
    header_rows = [raw_headers]
    kept = 0
    for i in range(n_fused):
        r = raw_rows[i]
        prev = header_rows[-1]
        c0 = (r[0] if r else "").strip()
        rest_nonempty = any((c or "").strip() for c in r[1:])
        all_same_full = bool(c0) and len(r) >= 2 and all((c or "").strip() == c0 for c in r)
        prev_distinct = len({(c or "").strip().lower() for c in prev if (c or "").strip()})
        if (
            prev_distinct >= 2
            and c0
            and (
                all_same_full
                or (not rest_nonempty and not _UNIT_BANNER_RE.match(c0) and not _WRAP_CONT_START_RE.match(c0))
            )
        ):
            break
        header_rows.append(r)
        kept += 1

    # Also absorb stacked header rows when col 0 repeats its rowspan header text (e.g. col subheaders 1, 2, 3)
    h0_norm = (raw_headers[0] or "").strip().lower()
    if h0_norm and kept < len(raw_rows):
        while kept < min(len(raw_rows), 3):
            nxt = raw_rows[kept]
            n0 = (nxt[0] if nxt else "").strip().lower()
            prev = header_rows[-1]
            has_col_group_span = len(prev) >= 3 and len({c.strip().lower() for c in prev if c.strip()}) < len(prev)
            if n0 == h0_norm and (has_col_group_span or not _is_data_row(nxt)) and len(nxt) == len(raw_headers):
                header_rows.append(nxt)
                kept += 1
            else: break
    return header_rows, raw_rows[kept:], kept

def _full_cell_meta(tbl: Table) -> list[list[tuple[int | None, str, str, str]]]:
    """Combined iXBRL meta grid aligned [headers]+rows, or [] when untagged."""
    scales = getattr(tbl, "cell_scales", ()) or ()
    if not scales or len(scales) != 1 + len(tbl.rows or ()):
        return []
    units = getattr(tbl, "cell_units", ()) or ()
    decs = getattr(tbl, "cell_decimals", ()) or ()
    signs = getattr(tbl, "cell_signs", ()) or ()
    empty = (None, "", "", "")
    out: list[list[tuple[int | None, str, str, str]]] = []
    for r, srow in enumerate(scales):
        urow = units[r] if r < len(units) else ()
        drow = decs[r] if r < len(decs) else ()
        grow = signs[r] if r < len(signs) else ()
        out.append([
            (srow[c],
             urow[c] if c < len(urow) else "",
             drow[c] if c < len(drow) else "",
             grow[c] if c < len(grow) else "")
            if srow[c] is not None or (c < len(urow) and urow[c]) or (c < len(grow) and grow[c])
            else empty
            for c in range(len(srow))
        ])
    return out


def _to_part(src_idx: int, tbl: Table, *, need_col_xs: bool = False) -> _TablePart:
    raw_headers = [str(c or "") for c in (tbl.headers or ())]
    raw_rows = [[str(c or "") for c in r] for r in (tbl.rows or ())]
    raw_cells = [list(r) for r in (tbl.cells or ())]
    header_rows, body_rows, n_fused = _split_header_and_body(raw_headers, raw_rows)
    _full_meta = _full_cell_meta(tbl)
    body_meta = tuple(tuple(r) for r in _full_meta[1 + n_fused:]) if _full_meta else ()

    header_cells: list[list[list[float]]] = []
    if tbl.header_cells:
        header_cells.append([list(c) for c in tbl.header_cells])
    for i in range(n_fused):
        header_cells.append(raw_cells[i] if i < len(raw_cells) else [])
    body_cells = raw_cells[n_fused:] if raw_headers else raw_cells

    bbox = _cell_rect_bbox(tbl)
    if need_col_xs:
        ncol = max(
            [len(raw_headers)] + [len(r) for r in raw_rows],
            default=0,
        )
        col_xs = _column_x_bounds(header_cells, body_cells, ncol)
    else:
        col_xs = []
    return _TablePart(
        src_idx=src_idx,
        raw_table=tbl,
        page_number=tbl.page_number,
        header_rows=header_rows,
        body_rows=body_rows,
        header_cells=header_cells,
        body_cells=body_cells,
        bbox=bbox,
        col_xs=col_xs,
        body_meta=body_meta,
    )

def _x_interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0

def _columns_compatible(prev: _TablePart, nxt: _TablePart) -> bool:
    ncol_a = max([len(r) for r in prev.header_rows] + [len(r) for r in prev.body_rows], default=0)
    ncol_b = max([len(r) for r in nxt.header_rows] + [len(r) for r in nxt.body_rows], default=0)
    if ncol_a < 2 or ncol_a != ncol_b: return False

    if prev.bbox is not None and nxt.bbox is not None:
        horiz_iou = _x_interval_iou((prev.bbox[0], prev.bbox[2]), (nxt.bbox[0], nxt.bbox[2]))
        if horiz_iou >= 0.70:
            return True
        if not prev.col_xs:
            prev.col_xs = _column_x_bounds(prev.header_cells, prev.body_cells, ncol_a)
        if not nxt.col_xs:
            nxt.col_xs = _column_x_bounds(nxt.header_cells, nxt.body_cells, ncol_b)
        deltas: list[float] = []
        for ca, cb in zip(prev.col_xs, nxt.col_xs):
            if ca is not None and cb is not None:
                cxa = (ca[0] + ca[1]) / 2.0
                cxb = (cb[0] + cb[1]) / 2.0
                deltas.append(abs(cxa - cxb))
        if deltas:
            med_delta = median(deltas)
            max_delta = max(deltas)
            if not (med_delta <= 6.0 and max_delta <= 12.0): return False
        else:
            return False
    return True

def _headers_match(hdr_rows_a: Sequence[Sequence[str]], hdr_rows_b: Sequence[Sequence[str]]) -> int:
    """Return number of leading rows of ``hdr_rows_b`` matching ``hdr_rows_a``, else 0."""
    if not hdr_rows_a or not hdr_rows_b: return 0
    # Match exact multi-row stack if counts match; otherwise check stacked or row-0 equality.
    checks: list[int] = []
    if len(hdr_rows_b) >= len(hdr_rows_a):
        checks.append(len(hdr_rows_a))
    if len(hdr_rows_a) > 1:
        checks.append(1)

    for k in checks:
        all_ok = True
        for row_idx in range(k):
            ra = hdr_rows_a[row_idx]
            rb = hdr_rows_b[row_idx]
            ncol = max(len(ra), len(rb))
            if ncol == 0:
                all_ok = False
                break
            matches = sum(
                1
                for j in range(ncol)
                if _norm_hdr(ra[j] if j < len(ra) else "") == _norm_hdr(rb[j] if j < len(rb) else "")
            )
            if matches < 0.75 * ncol:
                all_ok = False
                break
        if all_ok: return k
    if len(hdr_rows_a) > 1 and len(hdr_rows_b) == 1:
        # Multi-row header repeated on next page as collapsed single row
        flat_a = _flatten_header_cols([list(r) for r in hdr_rows_a])
        rb = hdr_rows_b[0]
        ncol = max(len(flat_a), len(rb))
        if ncol:
            matches = sum(
                1
                for j in range(ncol)
                if _norm_hdr(flat_a[j] if j < len(flat_a) else "") == _norm_hdr(rb[j] if j < len(rb) else "")
            )
            if matches >= 0.75 * ncol: return 1
    return 0

def _page_height(page: Page) -> float:
    if page.blocks: return max(b.bbox[3] for b in page.blocks) + 20.0
    return 792.0

def _in_any_box(blk: TextBlock, boxes: Sequence[tuple[float, float, float, float]]) -> bool:
    cx = (blk.bbox[0] + blk.bbox[2]) / 2.0
    cy = (blk.bbox[1] + blk.bbox[3]) / 2.0
    return any(b[0] - 2.0 <= cx <= b[2] + 2.0 and b[1] - 2.0 <= cy <= b[3] + 2.0 for b in boxes)

def _gap_blocks_between(
    page_prev: Page | None,
    page_nxt: Page | None,
    prev_part: _TablePart,
    nxt_part: _TablePart,
    prev_boxes: Sequence[tuple[float, float, float, float]],
    nxt_boxes: Sequence[tuple[float, float, float, float]],
    skip: set[str],
) -> tuple[list[tuple[int, TextBlock]], str | None, set[str]]:
    """Return non-furniture gap blocks across page_prev bottom + page_nxt top and any continued caption."""
    gap: list[tuple[int, TextBlock]] = []
    cont_cap: str | None = None

    # Exclude identical running top-of-page furniture in 2-page docs (below Document.boilerplate_lines min_pages=3)
    top_repeat: set[str] = set()
    if page_prev is not None and page_prev.blocks and page_nxt is not None and page_nxt.blocks:
        prev_y0 = prev_part.bbox[1] if prev_part.bbox else _page_height(page_prev) * 0.25
        nxt_y0 = nxt_part.bbox[1] if nxt_part.bbox else _page_height(page_nxt) * 0.25
        prev_top_texts = {
            " ".join(b.text.split())
            for b in page_prev.blocks
            if b.text.strip() and b.bbox[3] <= prev_y0 + 2.0 and not _in_any_box(b, prev_boxes)
        }
        nxt_top_texts = {
            " ".join(b.text.split())
            for b in page_nxt.blocks
            if b.text.strip() and b.bbox[3] <= nxt_y0 + 2.0 and not _in_any_box(b, nxt_boxes)
        }
        top_repeat = {s for s in (prev_top_texts & nxt_top_texts) if not _NEW_TABLE_CAPTION_RE.match(s)}

    def _collect(page: Page | None, boxes: Sequence[tuple[float, float, float, float]], is_after: bool, y_ref: float | None):
        nonlocal cont_cap
        if page is None or not page.blocks or y_ref is None: return
        ph = _page_height(page)
        for blk in page.blocks:
            s = " ".join(blk.text.split())
            if not s or s in skip or s in top_repeat: continue
            if _in_any_box(blk, boxes): continue
            if is_after and blk.bbox[1] < y_ref - 1.0: continue
            if not is_after and blk.bbox[3] > y_ref + 1.0: continue
            if blk.bbox[3] <= 0.055 * ph or blk.bbox[1] >= 0.945 * ph: continue
            if _PAGE_NUM_RE.match(s): continue
            if is_after and (_FOOTNOTE_LINE_RE.match(s) or _NOTE_SOURCE_RE.match(s)): continue
            if _UNIT_BANNER_RE.match(s): continue
            if _CONT_RE.search(s) and len(s) <= 120:
                if not is_after:
                    cont_cap = s
                continue
            gap.append((page.number, blk))

    _collect(page_prev, prev_boxes, True, prev_part.bbox[3] if prev_part.bbox else None)
    _collect(page_nxt, nxt_boxes, False, nxt_part.bbox[1] if nxt_part.bbox else None)
    return gap, cont_cap, top_repeat

def _has_barrier(
    doc: Document,
    prev_part: _TablePart,
    nxt_part: _TablePart,
    page_prev: Page | None,
    page_nxt: Page | None,
    prev_boxes: Sequence[tuple[float, float, float, float]],
    nxt_boxes: Sequence[tuple[float, float, float, float]],
    heading_nodes_by_page: Any,
    body_fs: float,
) -> tuple[bool, str | None]:
    """Return (blocked, continued_caption) across a page boundary between two tables."""
    skip = doc.boilerplate_lines
    gap, cont_cap, top_repeat = _gap_blocks_between(
        page_prev, page_nxt, prev_part, nxt_part, prev_boxes, nxt_boxes, skip
    )

    # 2. Unclassified prominent heading / new-table caption lines or >= 2 full prose sentences
    # Check cheap gap-block barriers BEFORE invoking build_tree(doc) lazily.
    prose_texts: list[tuple[int, str]] = []
    for pg_no, blk in gap:
        txt = " ".join(blk.text.split())
        if _NEW_TABLE_CAPTION_RE.match(txt) and not _CONT_RE.search(txt): return True, cont_cap
        prominent = blk.bold or blk.font_size >= body_fs + 0.6
        if prominent and len(txt.split()) <= 14 and not txt.endswith(".") and len(txt) <= 100:
            # New heading right above table or after previous table
            return True, cont_cap
        prose_texts.append((pg_no, txt))

    if not prose_texts:
        # Flat-text fallback when Page.blocks is absent (e.g. minimal unit tests)
        if page_prev is not None and not page_prev.blocks and page_nxt is not None and not page_nxt.blocks:
            last_lines = [ln.strip() for ln in page_prev.text.splitlines() if ln.strip()][-4:]
            head_lines = [ln.strip() for ln in page_nxt.text.splitlines() if ln.strip()][:4]
            for ln in head_lines:
                if _NEW_TABLE_CAPTION_RE.match(ln) and not _CONT_RE.search(ln): return True, cont_cap
                if _CONT_RE.search(ln) and len(ln) <= 100:
                    cont_cap = cont_cap or ln
            joined = " ".join(last_lines + head_lines)
            if not cont_cap:
                for s in _SENTENCE_END_RE.split(joined):
                    if len(s.split()) >= 8 and s.endswith((".", "!", "?")):
                        # Only count when plain-text gap has multiple full sentences not part of cells
                        pass

    # Group gap lines by page to count prose sentences cleanly
    sentence_count = 0
    for pg_no in (prev_part.page_number, nxt_part.page_number):
        pg_lines = [txt for pno, txt in prose_texts if pno == pg_no]
        if not pg_lines: continue
        joined = " ".join(pg_lines)
        for seg in _SENTENCE_END_RE.split(joined):
            seg_s = seg.strip()
            if len(seg_s) >= 35 and seg_s[-1] in ".!?" and len(seg_s.split()) >= 6:
                sentence_count += 1
        # If no punctuation split caught multi-block trailing period sentences
        if sentence_count == 0 and sum(1 for ln in pg_lines if len(ln.split()) >= 6 and ln.endswith((".", "!", "?"))) >= 2:
            sentence_count += 2
    if sentence_count >= 2: return True, cont_cap

    # 1. Explicit SectionNode headings falling in the gap below prev or above nxt
    # (lazy: only computed when gap blocks survived the cheap checks above)
    hmap = heading_nodes_by_page() if callable(heading_nodes_by_page) else heading_nodes_by_page
    if prev_part.bbox is not None:
        for hn in hmap.get(prev_part.page_number, ()):
            if hn.bbox and hn.bbox[1] >= prev_part.bbox[3] - 1.0 and not _CONT_RE.search(hn.title): return True, cont_cap
    if nxt_part.bbox is not None:
        for hn in hmap.get(nxt_part.page_number, ()):
            if " ".join(hn.title.split()) in top_repeat: continue
            if hn.bbox and hn.bbox[3] <= nxt_part.bbox[1] + 1.0 and not _CONT_RE.search(hn.title): return True, cont_cap

    return False, cont_cap

def _col0_text_x0(
    row_idx: int,
    cells: Sequence[Sequence[list[float]]],
    page: Page | None,
) -> tuple[float | None, float | None, bool]:
    """Return (text_x0, cell_x0, is_bold) for column 0 of body row ``row_idx``."""
    if row_idx >= len(cells) or not cells[row_idx] or len(cells[row_idx][0]) != 4: return None, None, False
    cb = cells[row_idx][0]
    if page is None or not page.blocks: return cb[0], cb[0], False
    inside = [
        b
        for b in page.blocks
        if b.text.strip()
        and (b.bbox[0] + b.bbox[2]) / 2.0 >= cb[0] - 2.0
        and (b.bbox[0] + b.bbox[2]) / 2.0 <= cb[2] + 2.0
        and (b.bbox[1] + b.bbox[3]) / 2.0 >= cb[1] - 2.0
        and (b.bbox[1] + b.bbox[3]) / 2.0 <= cb[3] + 2.0
    ]
    if not inside: return cb[0], cb[0], False
    text_x0 = min(b.bbox[0] for b in inside)
    is_bold = any(b.bold for b in inside)
    return text_x0, cb[0], is_bold

def _merge_label_wrap(prev_label: str, cont_label: str) -> str:
    p = prev_label.rstrip()
    q = cont_label.strip()
    if not p: return q
    if not q: return p
    if p.endswith("-") and len(p) >= 2 and p[-2].isalpha() and q[0].islower(): return p[:-1] + q
    return f"{p} {q}"

def _should_merge_midrow_wrap(
    prev_row: list[str],
    prev_cells: list[list[float]],
    prev_page: Page | None,
    nxt_row0: list[str],
    nxt_cells0: list[list[float]],
    nxt_page: Page | None,
) -> bool:
    if not nxt_row0 or not (nxt_row0[0] or "").strip(): return False
    if any((c or "").strip() for c in nxt_row0[1:]): return False
    c0 = nxt_row0[0].strip()
    p0 = (prev_row[0] or "").strip()
    if not p0: return False
    if _SUMMARY_RE.match(c0) or _FOOTER_RE.match(c0): return False
    if _SUMMARY_RE.match(p0) or _FOOTER_RE.match(p0): return False
    prev_has_vals = any((c or "").strip() for c in prev_row[1:])
    if not prev_has_vals and not _WRAP_CONT_END_RE.search(p0): return False
    if _WRAP_CONT_START_RE.match(c0) or _WRAP_CONT_END_RE.search(p0): return True
    # Also allow non-bold deeper-indented continuation directly after a valued row
    nx0, ncell_x0, nxt_bold = _col0_text_x0(0, [nxt_cells0], nxt_page)
    px0, pcell_x0, _ = _col0_text_x0(0, [prev_cells], prev_page)
    if (
        not nxt_bold
        and nx0 is not None
        and ncell_x0 is not None
        and px0 is not None
        and pcell_x0 is not None
        and (nx0 - ncell_x0) > (px0 - pcell_x0) + 2.0
    ):
        return True
    return False

def _attempt_stitch(
    doc: Document,
    acc_body_rows: list[list[str]],
    acc_body_cells: list[list[list[float]]],
    acc_row_pages: list[int],
    acc_headers: list[list[str]],
    last_part: _TablePart,
    nxt_part: _TablePart,
    pages_by_num: dict[int, Page],
    boxes_by_page: dict[int, list[tuple[float, float, float, float]]],
    heading_nodes_by_page: dict[int, list[SectionNode]],
    body_fs: float,
) -> tuple[bool, list[list[str]], list[list[list[float]]], str | None, list[list[tuple[int | None, str, str, str]]]]:
    """Check whether ``nxt_part`` cleanly continues ``last_part`` across a page break."""
    if not _columns_compatible(last_part, nxt_part): return False, [], [], None, []

    blocked, cont_cap = _has_barrier(
        doc,
        last_part,
        nxt_part,
        pages_by_num.get(last_part.page_number),
        pages_by_num.get(nxt_part.page_number),
        boxes_by_page.get(last_part.page_number, ()),
        boxes_by_page.get(nxt_part.page_number, ()),
        heading_nodes_by_page,
        body_fs,
    )
    if blocked: return False, [], [], None, []

    # Combine raw rows of nxt_part ([nxt.headers] + nxt.rows) to decide header strip vs body wrap
    nxt_raw_hdr = [str(c or "") for c in (nxt_part.raw_table.headers or ())]
    nxt_raw_rows = [[str(c or "") for c in r] for r in (nxt_part.raw_table.rows or ())]
    nxt_all_rows = ([nxt_raw_hdr] if nxt_raw_hdr else []) + nxt_raw_rows
    nxt_all_cells: list[list[list[float]]] = []
    if nxt_raw_hdr:
        nxt_all_cells.append(
            [list(c) for c in nxt_part.raw_table.header_cells]
            if nxt_part.raw_table.header_cells
            else []
        )
    nxt_all_cells.extend(list(c) for c in (nxt_part.raw_table.cells or ()))

    nxt_all_meta = _full_cell_meta(nxt_part.raw_table)
    if len(nxt_all_meta) != len(nxt_all_rows):
        nxt_all_meta = []
    matched_k = _headers_match(acc_headers, nxt_all_rows)
    if matched_k > 0:
        cand_rows = nxt_all_rows[matched_k:]
        cand_cells = nxt_all_cells[matched_k:] if len(nxt_all_cells) >= matched_k else []
        cand_meta = nxt_all_meta[matched_k:] if nxt_all_meta else []
    elif _is_data_row(nxt_raw_hdr):
        # Headerless direct continuation
        cand_rows = nxt_all_rows
        cand_cells = nxt_all_cells
        cand_meta = nxt_all_meta
    elif (
        nxt_raw_hdr
        and (nxt_raw_hdr[0] or "").strip()
        and not any((c or "").strip() for c in nxt_raw_hdr[1:])
        and _WRAP_CONT_START_RE.match(nxt_raw_hdr[0].strip())
    ):
        # Mid-row wrapped continuation landed inside headers[0]
        cand_rows = nxt_all_rows
        cand_cells = nxt_all_cells
        cand_meta = nxt_all_meta
    elif cont_cap is not None and nxt_all_rows:
        # Explicit "(continued)" caption allows section-banner continuation if not conflicting headers
        if (nxt_raw_hdr[0] or "").strip() and not any((c or "").strip() for c in nxt_raw_hdr[1:]):
            cand_rows = nxt_all_rows
            cand_cells = nxt_all_cells
            cand_meta = nxt_all_meta
        else:
            cand_rows = nxt_all_rows[1:]
            cand_cells = nxt_all_cells[1:] if nxt_all_cells else []
            cand_meta = nxt_all_meta[1:] if nxt_all_meta else []
    else: return False, [], [], None, []

    if not cand_rows: return False, [], [], None, []

    # Merge mid-row page-break continuation label onto last accumulated body row if triggered
    if acc_body_rows and cand_rows:
        prev_cells = acc_body_cells[-1] if acc_body_cells else []
        nxt_cells0 = cand_cells[0] if cand_cells else []
        if _should_merge_midrow_wrap(
            acc_body_rows[-1],
            prev_cells,
            pages_by_num.get(acc_row_pages[-1]),
            cand_rows[0],
            nxt_cells0,
            pages_by_num.get(nxt_part.page_number),
        ):
            acc_body_rows[-1] = list(acc_body_rows[-1])
            acc_body_rows[-1][0] = _merge_label_wrap(acc_body_rows[-1][0], cand_rows[0][0])
            if (
                acc_body_cells
                and len(acc_body_cells[-1]) > 0
                and len(acc_body_cells[-1][0]) == 4
                and nxt_cells0
                and len(nxt_cells0[0]) == 4
                and acc_row_pages[-1] == nxt_part.page_number
            ):
                b0, b1 = acc_body_cells[-1][0], nxt_cells0[0]
                acc_body_cells[-1][0] = [
                    min(b0[0], b1[0]),
                    min(b0[1], b1[1]),
                    max(b0[2], b1[2]),
                    max(b0[3], b1[3]),
                ]
            cand_rows = cand_rows[1:]
            if cand_cells:
                cand_cells = cand_cells[1:]
            if cand_meta:
                cand_meta = cand_meta[1:]

    return True, cand_rows, cand_cells, cont_cap, cand_meta

def stitch_tables(
    doc: Document,
    *,
    section_tree: SectionNode | None = None,
) -> list[StitchedTable]:
    """Stitch multi-page tables across consecutive non-sparse pages safely."""
    if doc.format == "PDF" and doc.__dict__.get("_lazy_pdf_bytes"):
        from ..ingest.pdf import materialize_pages
        materialize_pages(doc, None)
    if not doc.tables: return []

    pages_by_num = {p.number: p for p in doc.pages}
    has_nonsparse = any(not p.sparse for p in doc.pages)
    active_page_nums = [
        p.number for p in doc.pages if not (has_nonsparse and p.sparse)
    ]
    next_active_page = {
        active_page_nums[i]: active_page_nums[i + 1]
        for i in range(len(active_page_nums) - 1)
    }

    body_fs: float | None = None
    heading_nodes_by_page: dict[int, list[SectionNode]] | None = None

    def _get_body_fs() -> float:
        nonlocal body_fs
        if body_fs is None:
            fs_vals = [
                b.font_size
                for p in doc.pages
                for b in p.blocks
                if len(b.text) >= 25 and b.font_size > 0
            ]
            body_fs = sorted(fs_vals)[len(fs_vals) // 2] if fs_vals else 10.0
        return body_fs

    def _get_headings() -> dict[int, list[SectionNode]]:
        nonlocal heading_nodes_by_page
        if heading_nodes_by_page is None:
            if section_tree is not None:
                tree = section_tree
            elif len(doc.pages) > 12:
                # Only pages participating in consecutive column-compatible
                # boundaries can ever be queried by _has_barrier; building the
                # section tree over that slice avoids classifying headings on
                # 100+ untouched pages of a long document.
                bp_nums: set[int] = set()
                for _p in parts:
                    _plist = parts_by_page.get(_p.page_number, ())
                    if not _plist or _plist[-1].src_idx != _p.src_idx:
                        continue
                    _npg = next_active_page.get(_p.page_number)
                    if _npg is None or _npg != _p.page_number + 1:
                        continue
                    _nlist = parts_by_page.get(_npg, ())
                    if _nlist and _columns_compatible(_p, _nlist[0]):
                        bp_nums.add(_p.page_number)
                        bp_nums.add(_npg)
                if bp_nums:
                    sub_doc = Document(
                        pages=[p for p in doc.pages if p.number in bp_nums],
                        tables=[t for t in doc.tables if t.page_number in bp_nums],
                        meta=doc.meta,
                        format=doc.format,
                    )
                    sub_doc.__dict__["_boilerplate_cache"] = doc.boilerplate_lines
                    tree = build_tree(sub_doc)
                else:
                    heading_nodes_by_page = {}
                    return heading_nodes_by_page
            else:
                tree = build_tree(doc)
            hmap: dict[int, list[SectionNode]] = {}
            for n in iter_nodes(tree):
                if n.level == 0:
                    continue
                hmap.setdefault(n.page_start, []).append(n)
            heading_nodes_by_page = hmap
        return heading_nodes_by_page

    parts = [_to_part(i, t) for i, t in enumerate(doc.tables)]
    parts.sort(key=lambda pt: (pt.page_number, pt.bbox[1] if pt.bbox else 0.0, pt.src_idx))

    parts_by_page: dict[int, list[_TablePart]] = {}
    boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for pt in parts:
        parts_by_page.setdefault(pt.page_number, []).append(pt)
        if pt.bbox is not None:
            boxes_by_page.setdefault(pt.page_number, []).append(pt.bbox)

    stitched_out: list[StitchedTable] = []
    consumed_src: set[int] = set()

    for pt in parts:
        if pt.src_idx in consumed_src: continue
        consumed_src.add(pt.src_idx)

        acc_headers = [list(r) for r in pt.header_rows]
        acc_header_cells = [list(r) for r in pt.header_cells]
        acc_rows = [list(r) for r in pt.body_rows]
        acc_cells = [list(r) for r in pt.body_cells]
        acc_meta: list[tuple[tuple[int | None, str, str, str], ...]] = [tuple(r) for r in pt.body_meta]
        while len(acc_meta) < len(acc_rows):
            acc_meta.append(())
        acc_row_pages = [pt.page_number] * len(acc_rows)
        acc_pages = [pt.page_number]
        acc_src = [pt.src_idx]
        cont_caps: list[str] = []
        bboxes_map: dict[int, tuple[float, float, float, float]] = {}
        if pt.bbox is not None:
            bboxes_map[pt.page_number] = pt.bbox

        cur_last = pt
        while True:
            pg_list = parts_by_page.get(cur_last.page_number, ())
            if not pg_list or pg_list[-1].src_idx != cur_last.src_idx: break  # not the last table on this page
            nxt_pg = next_active_page.get(cur_last.page_number)
            if nxt_pg is None or nxt_pg != cur_last.page_number + 1: break
            nxt_list = parts_by_page.get(nxt_pg, ())
            if not nxt_list: break
            nxt_cand = nxt_list[0]
            if nxt_cand.src_idx in consumed_src: break
            if not _columns_compatible(cur_last, nxt_cand): break

            eff_body_fs = _get_body_fs()
            ok, add_rows, add_cells, cap, add_meta = _attempt_stitch(
                doc,
                acc_rows,
                acc_cells,
                acc_row_pages,
                acc_headers,
                cur_last,
                nxt_cand,
                pages_by_num,
                boxes_by_page,
                _get_headings,
                eff_body_fs,
            )
            if not ok: break

            consumed_src.add(nxt_cand.src_idx)
            acc_rows.extend(list(r) for r in add_rows)
            if acc_cells or add_cells:
                # Pad acc_cells if a prior chunk lacked cell rects while another has them
                if len(acc_cells) < len(acc_rows) - len(add_rows):
                    acc_cells.extend([] for _ in range(len(acc_rows) - len(add_rows) - len(acc_cells)))
                if len(add_cells) == len(add_rows):
                    acc_cells.extend(list(c) for c in add_cells)
                else:
                    acc_cells.extend([] for _ in add_rows)
            if len(add_meta) == len(add_rows):
                acc_meta.extend(tuple(r) for r in add_meta)
            else:
                acc_meta.extend(() for _ in add_rows)
            acc_row_pages.extend([nxt_cand.page_number] * len(add_rows))
            if nxt_cand.page_number not in acc_pages:
                acc_pages.append(nxt_cand.page_number)
            acc_src.append(nxt_cand.src_idx)
            if cap:
                cont_caps.append(cap)
            if nxt_cand.bbox is not None:
                bboxes_map[nxt_cand.page_number] = nxt_cand.bbox
            cur_last = nxt_cand

        stitched_out.append(
            StitchedTable(
                page_start=acc_pages[0],
                page_end=acc_pages[-1],
                pages=tuple(acc_pages),
                headers=_flatten_header_cols(acc_headers),
                header_rows=acc_headers,
                rows=acc_rows,
                cells=acc_cells,
                header_cells=acc_header_cells,
                row_pages=acc_row_pages,
                source_indices=tuple(acc_src),
                continued_caption=cont_caps[-1] if cont_caps else None,
                bboxes_by_page=bboxes_map or None,
                preceding_context=getattr(pt.raw_table, "preceding_context", "") or "",
                cell_meta=tuple(acc_meta),
            )
        )

    return stitched_out
