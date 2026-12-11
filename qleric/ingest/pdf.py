"""PDF intake: bytes -> pages with text, tables, provenance. Keyless, offline."""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Iterable

from .columns import _MAX_TABLE_DRAWINGS, _reorder_page
from .errors import EncryptedPDF, LowQualityScan, NoTextLayer
from .images import _page_images
from .ocr import OcrEngine, _ocr_page_rich, _tesseract_version, ocr_words_to_tables
from .provenance import PageImages, Provenance
from .scripts import _scripts_of, _units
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

def _extract_pdf_page_full(page, page_num: int, ocr_lang: str, *, legacy_text: str | None = None,
                            ocr_engine: OcrEngine | None = None):
    """Run full PDF extraction (tables, column reorder, spatial blocks, OCR) on one PyMuPDF page."""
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
    img_count = _page_images(page)
    if has_text:
        text, order = _reorder_page(page, legacy, words=page_words)
        blocks = _extract_blocks(page, order, table_rects=pg_trects)
        return text, order, False, blocks, pg_tables, img_count, False, False, False, 0.0, None
    ores = _ocr_page_rich(page, ocr_lang, engine=ocr_engine)
    if ores.status == "ok" and ores.text.strip():
        rot = bool(getattr(page, "rotation", 0) % 360)
        ocr_tables = ocr_words_to_tables(ores.words, page_num, float(page.rect.height or 792.0))
        return (ores.text, "ocr", True, ores.blocks, ocr_tables, img_count, True, True, rot, ores.ms,
                round(ores.mean_conf, 3))
    return ("", f"ocr-{ores.status}", False, (), [], img_count, True, False, False, ores.ms,
            round(ores.mean_conf, 3) if ores.status == "low-quality" else None)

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

    ocr_lang = document.__dict__.get("_lazy_ocr_lang", "eng")
    ocr_engine = document.__dict__.get("_lazy_ocr_engine")
    page_tables_map: dict[int, list[Table]] = document.__dict__.setdefault("_lazy_page_tables", {})
    fitz_doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        for pno in todo:
            if not (1 <= pno <= len(fitz_doc)):
                materialized.add(pno)
                continue
            existing = document.pages[pno - 1]
            text, _order, is_ocr_p, blocks, pg_tables, _img, _att, _pg, _rot, _ms, _conf = _extract_pdf_page_full(
                fitz_doc[pno - 1], pno, ocr_lang, legacy_text=existing.text, ocr_engine=ocr_engine,
            )
            document.pages[pno - 1] = Page(
                number=pno,
                text=text,
                sparse=existing.sparse,
                ocr=is_ocr_p,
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
        for lazy_key in ("_lazy_pdf_bytes", "_lazy_ocr_lang", "_lazy_ocr_engine", "_lazy_page_tables", "_lazy_materialized", "_lazy_reordered"):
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

def _select_ocr_pages(total_pages: int, max_pages: int | None) -> set[int] | None:
    """When capping OCR pages on very long scans, cover front summaries plus tail financial schedules."""
    if max_pages is None or max_pages <= 0 or total_pages <= max_pages:
        return None
    front = max(1, (max_pages * 2 + 2) // 3)
    tail = max_pages - front
    picked = set(range(1, min(total_pages, front) + 1))
    if tail > 0:
        for pno in range(max(1, total_pages - tail + 1), total_pages + 1):
            picked.add(pno)
    return picked

def parse_pdf(
    data: bytes,
    ocr_lang: str = "eng",
    *,
    lazy: bool = False,
    ocr_engine: OcrEngine | None = None,
    ocr_max_pages: int | None = None,
    detect_strikethroughs: bool = False,
    extract_vectors: bool = False,
) -> Document:
    fitz = _import_fitz()

    doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    try:
        if doc.is_encrypted:
            raise EncryptedPDF("PDF is encrypted.")
        pages, tables = [], []
        raw, orders, is_ocr, imagelist, page_blocks = [], [], [], [], []
        ocr_pages, ocr_attempted, ocr_rotated, ocr_ms = [], [], [], 0.0
        ocr_conf_map: dict[int, float] = {}
        low_quality_pages: list[int] = []
        materialized: set[int] = set()
        page_tables_map: dict[int, list[Table]] = {}
        ocr_allow = _select_ocr_pages(len(doc), ocr_max_pages)
        for i, page in enumerate(doc, start=1):
            if lazy:
                try:
                    legacy = page.get_text("text") or ""
                except Exception:
                    legacy = ""
                if legacy.split():
                    raw.append(legacy)
                    orders.append("lazy")
                    is_ocr.append(False)
                    page_blocks.append(())
                    imagelist.append(PageImages(total=0, placements=()))
                    continue
            if ocr_allow is not None and i not in ocr_allow:
                try:
                    legacy_chk = page.get_text("text") or ""
                except Exception:
                    legacy_chk = ""
                if not legacy_chk.split():
                    img_cnt = _page_images(page)
                    page_tables_map[i] = []
                    imagelist.append(img_cnt)
                    raw.append("")
                    orders.append("ocr-skipped")
                    is_ocr.append(False)
                    page_blocks.append(())
                    continue
            text, order, is_ocr_p, blocks, pg_tables, img_cnt, o_att, o_pg, o_rot, o_ms, o_conf = _extract_pdf_page_full(
                page, i, ocr_lang, ocr_engine=ocr_engine,
            )
            tables.extend(pg_tables)
            page_tables_map[i] = pg_tables
            materialized.add(i)
            imagelist.append(img_cnt)
            raw.append(text)
            orders.append(order)
            is_ocr.append(is_ocr_p)
            page_blocks.append(blocks)
            ocr_ms += o_ms
            if o_att:
                ocr_attempted.append(i)
            if o_pg:
                ocr_pages.append(i)
            if o_rot:
                ocr_rotated.append(i)
            if o_conf is not None:
                ocr_conf_map[i] = o_conf
            if order == "ocr-low-quality":
                low_quality_pages.append(i)
        multi = len(raw) > 1
        # Throwaway doc: boilerplate needs Document shape; skip set feeds scripts.
        probe = Document(format="PDF",
                         pages=[Page(number=i, text=t) for i, t in enumerate(raw, start=1)],
                         tables=tables)
        skip = probe.boilerplate_lines
        scripts, shares, raw_shares = [], [], []
        for p in probe.pages:
            s, share = _scripts_of(p.text, skip)
            scripts.append(s)
            raw_shares.append(share)
            shares.append(round(share, 3))
        counts = [_units(t, sh) for t, sh in zip(raw, raw_shares)]
        total_words = sum(counts)
        pages = [Page(number=i, text=t, ocr=is_ocr[i - 1],
                      # sparse only if tiny AND a small fraction (covers/maps, not short docs)
                      sparse=bool((i in low_quality_pages) or (multi and n < 30 and n < total_words * 0.1)),
                      blocks=page_blocks[i - 1])
                 for i, (t, n) in enumerate(zip(raw, counts), start=1)]
        if not any(p.text.strip() for p in pages):
            if low_quality_pages:
                raise LowQualityScan("OCR quality below confidence floor (< 0.45).")
            eng_avail = ocr_engine.is_available() if ocr_engine is not None else (_tesseract_version() is not None)
            if ocr_attempted and not eng_avail:
                raise NoTextLayer("No text content found (scanned image? "
                                  "install tesseract for OCR fallback).")
            if ocr_attempted:
                raise NoTextLayer("No text content found (OCR fallback found no text).")
            raise NoTextLayer("No text content found (scanned image? OCR not yet supported).")
        eng_name = (
            (ocr_engine.name if ocr_engine.is_available() else "none")
            if ocr_engine is not None
            else (_tesseract_version() or "none")
        )
        prov = Provenance(
            reading_order=tuple(orders), ocr_pages=tuple(ocr_pages),
            ocr_attempted=tuple(ocr_attempted), ocr_rotated=tuple(ocr_rotated),
            ocr_engine=eng_name, ocr_ms=round(ocr_ms),
            sparse_pages=tuple(p.number for p in pages if p.sparse),
            images=tuple(imagelist), scripts=tuple(scripts),
            cjk_share=tuple(shares))
        meta: dict = {"ingest": prov.as_dict()}
        if ocr_conf_map:
            meta["ocr_confidence"] = ocr_conf_map
        if low_quality_pages:
            meta["low_quality_pages"] = list(low_quality_pages)
        result_doc = Document(format="PDF", pages=pages, tables=tables, meta=meta)
        result_doc.__dict__["_boilerplate_cache"] = skip
        if lazy and len(materialized) < len(pages):
            result_doc.__dict__["_lazy_pdf_bytes"] = data
            result_doc.__dict__["_lazy_ocr_lang"] = ocr_lang
            result_doc.__dict__["_lazy_ocr_engine"] = ocr_engine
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
