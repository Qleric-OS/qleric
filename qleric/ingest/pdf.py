"""PDF intake: bytes -> pages with text, tables, provenance. Keyless, offline."""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Iterable

from .columns import _MAX_TABLE_DRAWINGS, _reorder_page
from .errors import EncryptedPDF, NoTextLayer
from .provenance import PageImages, Provenance
from .types import Document, Page, Table, TextBlock
from qleric.tables.segments import (
    _rect_band,
    _rows_and_header_from_rects,
    expand_spanning_grid,
    find_word_tables,
    find_word_tables_region,
)

def _import_fitz():
    """Import PyMuPDF without leaking its stdout layout recommendation.

    PyMuPDF prints "Consider using the pymupdf_layout package ..." to
    stdout on the first find_tables() call (and at import on some
    builds), corrupting JSON emitted on stdout by CLI callers such as
    ``qleric audit``. Redirect stdout during import and opt out of the
    recommendation process-wide when the installed version supports it.
    """
    with redirect_stdout(io.StringIO()):
        import fitz
    no_recommend_layout = getattr(fitz, "no_recommend_layout", None)
    if callable(no_recommend_layout):
        no_recommend_layout()
    return fitz


def _has_ruled_grid(drawings: list, page_rect=None) -> bool:
    """True when on-page vector drawings include cell boxes/quads or horizontal + vertical lines."""
    if page_rect is not None:
        rx0, ry0 = page_rect.x0 - 5, page_rect.y0 - 5
        rx1, ry1 = page_rect.x1 + 5, page_rect.y1 + 5
        max_span = max(page_rect.width, page_rect.height) + 10
    else:
        rx0 = ry0 = -1e9
        rx1 = ry1 = 1e9
        max_span = 1e9
    h = v = 0
    for d in drawings:
        for it in d.get("items", ()):
            op = it[0]
            if op == "re":
                rect = it[1]
                w, ht = abs(rect.width), abs(rect.height)
                if w > max_span or ht > max_span:
                    continue
                if w > 3 and ht > 3:
                    return True
                if w > 3:
                    h += 1
                elif ht > 3:
                    v += 1
            elif op == "l":
                p1, p2 = it[1], it[2]
                if not (ry0 <= p1.y <= ry1 and ry0 <= p2.y <= ry1 and rx0 <= p1.x <= rx1 and rx0 <= p2.x <= rx1):
                    continue
                dx, dy = abs(p2.x - p1.x), abs(p2.y - p1.y)
                if dy <= 2 and dx > 3:
                    h += 1
                elif dx <= 2 and dy > 3:
                    v += 1
            elif op == "qu":
                return True
        if v >= 2 and h >= 2:
            return True
    return False

def _tables_from_pdf_page(page, number: int, words: list | None = None) -> list[Table]:
    try:
        # Lines-strategy needs vector rulings; drawing-less, underline-only,
        # or vector-dense figure pages go straight to whitespace segmentation.
        drawings = page.get_drawings()
        if not drawings or len(drawings) > _MAX_TABLE_DRAWINGS or not _has_ruled_grid(drawings, page.rect):
            return _word_tables_from_page(page, number, words=words)
        finder = page.find_tables()
    except Exception:
        return []
    out: list[Table] = []
    grids: list[tuple] = []  # (data, flat rects)
    try:
        for t in finder:
            try:
                data = t.extract()
            except Exception:
                continue
            if not data:
                continue
            try:
                flat = list(t.cells)
            except Exception:
                flat = []
            grids.append((data, flat))
    except Exception:
        pass
    bands = [_rect_band(fl) for _, fl in grids]
    for i, (data, flat) in enumerate(grids):
        if len(data) >= 2 and flat:
            if words is None:
                try:
                    words = page.get_text("words")
                except Exception:
                    words = None
            grid, rect_grid = expand_spanning_grid(data, flat, words=words)
            heads = grid[0]
            rows = grid[1:]
        else:
            heads = [str(c or "") for c in data[0]]
            rows = [[str(c or "") for c in r] for r in data[1:]]
            rect_grid = []
        if heads and rows:
            if len(rect_grid) == len(data):
                header_rects = rect_grid[0]
                rects = rect_grid[1:]
            else:
                try:  # flat cell rects (order varies by fitz version): cluster into rows
                    header_rects, rects = _rows_and_header_from_rects(flat, len(data))
                except Exception:
                    header_rects, rects = [], []
            out.append(Table(page_number=number, headers=heads, rows=rows,
                             cells=rects, header_cells=header_rects))
        elif any(heads):
            out.append(Table(page_number=number, headers=heads, rows=[], cells=[]))
            band = bands[i]
            if band is None:
                continue
            top = band[0]
            later = [b[0] for j, b in enumerate(bands) if b and j != i and b[0] > top]
            bottom = min(later) if later else page.rect.height
            try:
                if words is None:
                    words = page.get_text("words")
                out.extend(find_word_tables_region(words, top, bottom, number, page.rect.height))
            except Exception:
                pass
    if out:
        return out  # ruled tables win; whitespace never double-counts
    return _word_tables_from_page(page, number, words=words)

def _word_tables_from_page(page, number: int, words: list | None = None) -> list[Table]:
    """Whitespace tables on drawing-less pages: header-anchored word blocks."""
    try:
        if words is None:
            words = page.get_text("words")
    except Exception:
        return []
    try:
        return find_word_tables(words, number, page.rect.height)
    except Exception:
        return []

_BOLD_FONT_TOKENS = ("bold", "black", "heavy", "demi", "medi", "semi", "bx")

def _segment_stats(spans: list[dict]) -> tuple[str, tuple[float, float, float, float], float, bool]:
    """Build text, bbox, weighted font_size, and bold flag for a line segment."""
    text = "".join(s.get("text", "") for s in spans).strip()
    x0 = min(s["bbox"][0] for s in spans)
    y0 = min(s["bbox"][1] for s in spans)
    x1 = max(s["bbox"][2] for s in spans)
    y1 = max(s["bbox"][3] for s in spans)
    bbox = (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
    sizes: list[tuple[float, int]] = []
    bold_chars = 0
    total_chars = 0
    for s in spans:
        st = (s.get("text") or "").strip()
        if not st:
            continue
        n = len(st)
        sz = float(s.get("size", 0.0) or 0.0)
        sizes.append((sz, n))
        total_chars += n
        flags = int(s.get("flags", 0) or 0)
        fname = (s.get("font") or "").lower()
        if (flags & 16) or any(tok in fname for tok in _BOLD_FONT_TOKENS):
            bold_chars += n
    font_size = 0.0
    if sizes and total_chars:
        sizes.sort(key=lambda it: it[0])
        half = total_chars / 2.0
        acc = 0
        for sz, n in sizes:
            acc += n
            if acc >= half:
                font_size = round(sz, 1)
                break
    return text, bbox, font_size, bool(total_chars and bold_chars * 2 >= total_chars)

_DOTTED_BOLD_RUNIN_RE = __import__("re").compile(r"^\d+(?:\.\d+)+\.?\s+\S.*\.$")

def _is_bold_span(s: dict) -> bool:
    flags = int(s.get("flags", 0) or 0)
    if flags & 16:
        return True
    fname = (s.get("font") or "").lower()
    return any(tok in fname for tok in _BOLD_FONT_TOKENS)

def _split_line_spans(spans: list[dict], mat=None) -> list[list[dict]]:
    """Split a PyMuPDF line on large horizontal gaps or run-in bold dotted headings."""
    fitz = _import_fitz()

    if mat is not None:
        transformed = []
        for s in spans:
            r = fitz.Rect(s["bbox"]) * mat
            transformed.append({**s, "bbox": (r.x0, r.y0, r.x1, r.y1)})
        spans = transformed

    segs: list[list[dict]] = []
    cur: list[dict] = []
    prev_ne: dict | None = None
    cur_fs = 10.0
    for s in spans:
        st = s.get("text") or ""
        if not st.strip():
            if cur:
                cur.append(s)
            continue
        sz = float(s.get("size", 0.0) or 0.0)
        if prev_ne is not None:
            gap = float(s["bbox"][0]) - float(prev_ne["bbox"][2])
            thresh = max(14.0, 1.8 * max(cur_fs, sz, 6.0))
            runin_split = False
            if (prev_ne.get("text") or "").strip().endswith(".") and _is_bold_span(prev_ne) and not _is_bold_span(s):
                cur_txt = "".join(x.get("text", "") for x in cur).strip()
                if len(cur_txt) <= 100 and _DOTTED_BOLD_RUNIN_RE.match(cur_txt):
                    runin_split = True
            if gap > thresh or runin_split:
                while cur and not (cur[-1].get("text") or "").strip():
                    cur.pop()
                if cur:
                    segs.append(cur)
                cur = [s]
                prev_ne = s
                cur_fs = sz or cur_fs
                continue
        cur.append(s)
        prev_ne = s
        if sz > 0:
            cur_fs = sz
    while cur and not (cur[-1].get("text") or "").strip():
        cur.pop()
    if cur:
        segs.append(cur)
    return segs

def _extract_blocks(page, reading_order: str,
                    table_rects: list[tuple[float, float, float, float]] | None = None) -> tuple[TextBlock, ...]:
    """Extract lightweight spatial TextBlocks ordered in reading order."""
    fitz = _import_fitz()

    try:
        flags = fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_PRESERVE_WHITESPACE
        info = page.get_text("dict", flags=flags)
    except Exception:
        return ()
    rot = getattr(page, "rotation", 0) % 360
    mat = None
    if rot:
        dirs = [ln.get("dir", (1.0, 0.0)) for blk in info.get("blocks", ()) if blk.get("type") == 0 for ln in blk.get("lines", ())]
        if dirs and sum(1 for d in dirs if abs(d[0] - 1.0) > 0.2) * 2 > len(dirs):
            mat = page.rotation_matrix
    raw_items: list[tuple[str, tuple[float, float, float, float], float, bool]] = []
    for blk in info.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", ()):
            for seg in _split_line_spans(ln.get("spans", ()), mat=mat):
                text, bbox, fs, bold = _segment_stats(seg)
                if text:
                    raw_items.append((text, bbox, fs, bold))
    if not raw_items:
        return ()

    def _sort_key(it):
        return (round(it[1][1] / 2.0), it[1][0])

    raw_blocks = [TextBlock(text=t, bbox=bb, font_size=fs, bold=bd, line_no=idx)
                  for idx, (t, bb, fs, bd) in enumerate(raw_items)]
    from qleric.layout.reading import order_blocks

    rect = page.rect * mat if mat is not None else page.rect
    ordered_blocks = order_blocks(raw_blocks, page_width=float(rect.width), page_height=float(rect.height),
                                  span_rects=table_rects)
    return tuple(TextBlock(text=b.text, bbox=b.bbox, font_size=b.font_size, bold=b.bold, line_no=idx)
                 for idx, b in enumerate(ordered_blocks))

def _extract_pdf_page_full(page, page_num: int, *, legacy_text: str | None = None):
    """Run full PDF extraction (tables, column reorder, spatial blocks) on one PyMuPDF page."""
    if legacy_text is None:
        try:
            legacy = page.get_text("text") or ""
        except Exception:
            legacy = ""
    else:
        legacy = legacy_text
    has_text = bool(legacy.split())
    page_words = None
    if has_text and not (getattr(page, "rotation", 0) % 360):
        try:
            page_words = page.get_text("words")
        except Exception:
            page_words = None
    pg_tables = _tables_from_pdf_page(page, page_num, words=page_words) if has_text else []
    pg_trects: list[tuple[float, float, float, float]] = []
    for tbl in pg_tables:
        rcs = [c for row in (tbl.cells or ()) for c in row if len(c) == 4]
        if tbl.header_cells:
            rcs.extend(c for c in tbl.header_cells if len(c) == 4)
        if rcs:
            pg_trects.append((min(r[0] for r in rcs), min(r[1] for r in rcs),
                              max(r[2] for r in rcs), max(r[3] for r in rcs)))
    if has_text:
        text, order = _reorder_page(page, legacy, words=page_words)
        blocks = _extract_blocks(page, order, table_rects=pg_trects)
        _attach_pdf_preceding_context(pg_tables, blocks, pg_trects)
        return text, order, blocks, pg_tables
    return "", "no-text-layer", (), []

def _attach_pdf_preceding_context(tables: list, blocks: tuple, rects: list) -> None:
    """Heading-reset preceding context per table (H1.1 PDF fallback): blocks
    above the table since the previous table, reset at the last heading-like
    block (font >= 12pt); last <=3 blocks, <=400 chars."""
    if not tables or not blocks or len(rects) != len(tables):
        return
    for idx, tbl in enumerate(tables):
        top = rects[idx][1]
        prev_bottom = max(
            (r[3] for j, r in enumerate(rects) if j != idx and r[3] <= top - 1.0),
            default=-1e9,
        )
        above = [b for b in blocks
                 if b.text.strip() and b.bbox[3] <= top + 2.0 and b.bbox[1] >= prev_bottom - 1.0]
        above.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        last_heading = -1
        for i, b in enumerate(above):
            if b.font_size >= 12.0:
                last_heading = i
        if last_heading > 0:
            above = above[last_heading:]
        picked: list[str] = []
        total = 0
        for b in reversed(above[-3:]):
            total += len(b.text) + 1
            if total > 401 and picked:
                break
            picked.append(b.text)
        picked.reverse()
        object.__setattr__(tbl, "preceding_context", "\n".join(picked)[:400])

def materialize_pages(document: Document, page_numbers: Iterable[int] | None = None) -> Document:
    """Pass-2 lazy PDF materializer: populate blocks, tables, and column order on target pages."""
    if document.format != "PDF":
        return document
    data = document.__dict__.get("_lazy_pdf_bytes")
    if not data:
        return document
    materialized: set[int] = document.__dict__.setdefault("_lazy_materialized", set())
    target_set = set(page_numbers) if page_numbers is not None else None
    todo = [
        p.number for p in document.pages
        if (target_set is None or p.number in target_set) and p.number not in materialized
    ]
    if not todo:
        return document

    fitz = _import_fitz()

    page_tables_map: dict[int, list[Table]] = document.__dict__.setdefault("_lazy_page_tables", {})
    fitz_doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        for pno in todo:
            if not (1 <= pno <= len(fitz_doc)):
                materialized.add(pno)
                continue
            existing = document.pages[pno - 1]
            text, _order, blocks, pg_tables = _extract_pdf_page_full(
                fitz_doc[pno - 1], pno, legacy_text=existing.text,
            )
            document.pages[pno - 1] = Page(
                number=pno,
                text=text,
                sparse=existing.sparse,
                blocks=blocks,
            )
            page_tables_map[pno] = pg_tables
            materialized.add(pno)
    finally:
        fitz_doc.close()

    document.tables[:] = [
        tbl
        for pno_k in sorted(page_tables_map)
        for tbl in page_tables_map[pno_k]
    ]
    for cache_key in ("_boilerplate_cache", "_body_text_cache", "_sec_tree_cache", "_stitched_tables_cache"):
        document.__dict__.pop(cache_key, None)
    if len(materialized) >= len(document.pages):
        for lazy_key in ("_lazy_pdf_bytes", "_lazy_page_tables", "_lazy_materialized", "_lazy_reordered"):
            document.__dict__.pop(lazy_key, None)
    return document

def check_reorder_lazy_pages(document: Document, page_numbers: Iterable[int]) -> bool:
    """Lightweight column-order check on hit pages of a lazy PDF without extracting blocks/tables.

    Returns True iff at least one page's text changed after 2D column reordering.
    """
    if document.format != "PDF":
        return False
    data = document.__dict__.get("_lazy_pdf_bytes")
    if not data:
        return False
    materialized: set[int] = document.__dict__.setdefault("_lazy_materialized", set())
    reordered: set[int] = document.__dict__.setdefault("_lazy_reordered", set())
    todo = [
        pno for pno in sorted(set(page_numbers))
        if 1 <= pno <= len(document.pages)
        and pno not in materialized
        and pno not in reordered
    ]
    if not todo:
        return False

    fitz = _import_fitz()

    changed = False
    fitz_doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        for pno in todo:
            existing = document.pages[pno - 1]
            page = fitz_doc[pno - 1]
            if not existing.text.split():
                reordered.add(pno)
                continue
            words = None
            if not (getattr(page, "rotation", 0) % 360):
                try:
                    words = page.get_text("words")
                except Exception:
                    words = None
            text, _order = _reorder_page(page, existing.text, words=words)
            reordered.add(pno)
            if text != existing.text:
                changed = True
                document.pages[pno - 1] = Page(
                    number=pno,
                    text=text,
                    sparse=existing.sparse,
                    ocr=existing.ocr,
                    blocks=existing.blocks,
                )
    finally:
        fitz_doc.close()
    if changed:
        for cache_key in ("_boilerplate_cache", "_body_text_cache", "_sec_tree_cache"):
            document.__dict__.pop(cache_key, None)
    return changed


def parse_pdf(
    data: bytes,
    *,
    lazy: bool = False,
    detect_strikethroughs: bool = False,
    extract_vectors: bool = False,
) -> Document:
    fitz = _import_fitz()

    doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        if doc.is_encrypted:
            raise EncryptedPDF("PDF is encrypted.")
        pages, tables = [], []
        raw, orders, imagelist, page_blocks = [], [], [], []
        materialized: set[int] = set()
        page_tables_map: dict[int, list[Table]] = {}
        for i, page in enumerate(doc, start=1):
            if lazy:
                try:
                    legacy = page.get_text("text") or ""
                except Exception:
                    legacy = ""
                if legacy.split():
                    raw.append(legacy)
                    orders.append("lazy")
                    page_blocks.append(())
                    imagelist.append(PageImages(total=0, placements=()))
                    continue
            text, order, blocks, pg_tables = _extract_pdf_page_full(page, i)
            tables.extend(pg_tables)
            page_tables_map[i] = pg_tables
            materialized.add(i)
            imagelist.append(PageImages(total=0, placements=()))
            raw.append(text)
            orders.append(order)
            page_blocks.append(blocks)
        multi = len(raw) > 1
        # Throwaway doc: boilerplate needs Document shape; skip caches boilerplate.
        probe = Document(format="PDF",
                         pages=[Page(number=i, text=t) for i, t in enumerate(raw, start=1)],
                         tables=tables)
        skip = probe.boilerplate_lines
        counts = [len(t.split()) for t in raw]
        total_words = sum(counts)
        pages = [Page(number=i, text=t,
                      # sparse only if tiny AND a small fraction (covers/maps, not short docs)
                      sparse=bool(multi and n < 30 and n < total_words * 0.1),
                      blocks=page_blocks[i - 1])
                 for i, (t, n) in enumerate(zip(raw, counts), start=1)]
        if not any(p.text.strip() for p in pages):
            raise NoTextLayer("No text content found (scanned image? OCR not supported).")
        prov = Provenance(
            reading_order=tuple(orders),
            sparse_pages=tuple(p.number for p in pages if p.sparse),
            images=tuple(imagelist))
        meta: dict = {"ingest": prov.as_dict()}
        result_doc = Document(format="PDF", pages=pages, tables=tables, meta=meta)
        result_doc.__dict__["_boilerplate_cache"] = skip
        if lazy and len(materialized) < len(pages):
            result_doc.__dict__["_lazy_pdf_bytes"] = data
            result_doc.__dict__["_lazy_materialized"] = materialized
            result_doc.__dict__["_lazy_page_tables"] = page_tables_map
        if detect_strikethroughs or extract_vectors:
            try:
                from .vectors import detect_strikethroughs as _detect_struck
                from .vectors import extract_vector_regions as _vec_regions
                if detect_strikethroughs:
                    try:
                        result_doc.meta["struck_spans"] = _detect_struck(data, result_doc, fdoc=doc)
                    except Exception:
                        result_doc.meta["struck_spans"] = []
                if extract_vectors:
                    try:
                        result_doc.meta["vector_regions"] = _vec_regions(data, result_doc, fdoc=doc)
                    except Exception:
                        result_doc.meta["vector_regions"] = []
            except Exception:
                pass
        return result_doc
    finally:
        doc.close()
