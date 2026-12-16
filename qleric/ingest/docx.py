"""Native stdlib DOCX intake: XML styles, headings, gridSpan/vMerge tables, and Track Changes."""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

from .errors import IngestError, NoTextLayer
from .provenance import PageImages, Provenance
from .types import Document, Page, Table, TextBlock

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"
_WS_RE = re.compile(r"[ \t\r\f\v]+")


def _wattr(elem: ET.Element, name: str, default: str = "") -> str:
    return elem.attrib.get(f"{_W}{name}", elem.attrib.get(name, default))


def _load_styles(zf: zipfile.ZipFile) -> dict[str, tuple[str, int | None, bool, float]]:
    """Map DOCX styleId -> (name_lower, outline_lvl, bold, font_size_pt)."""
    if "word/styles.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("word/styles.xml"))
    except Exception:
        return {}
    out: dict[str, tuple[str, int | None, bool, float]] = {}
    for st in root.findall(f".//{_W}style"):
        sid = _wattr(st, "styleId")
        if not sid:
            continue
        name_el = st.find(f"{_W}name")
        sname = (_wattr(name_el, "val") if name_el is not None else sid).lower()
        ppr = st.find(f"{_W}pPr")
        lvl = None
        if ppr is not None:
            ol = ppr.find(f"{_W}outlineLvl")
            if ol is not None:
                try:
                    lvl = int(_wattr(ol, "val", "9"))
                except ValueError:
                    lvl = None
        if lvl is None and sname.startswith("heading"):
            m = re.search(r"(\d+)", sname)
            if m:
                lvl = max(0, int(m.group(1)) - 1)
        rpr = st.find(f"{_W}rPr")
        bold = False
        fs = 10.5
        if rpr is not None:
            bold = rpr.find(f"{_W}b") is not None
            sz = rpr.find(f"{_W}sz")
            if sz is not None:
                try:
                    fs = round(float(_wattr(sz, "val")) / 2.0, 1)
                except ValueError:
                    pass
        if lvl is not None and lvl <= 3 and fs <= 10.5:
            fs = max(11.5, 16.0 - 1.5 * lvl)
            bold = True
        out[sid] = (sname, lvl, bold, fs)
    return out


def _collect_run_text(elem: ET.Element, *, deleted: bool = False) -> tuple[str, bool, float | None, bool]:
    """Collect text, bold, font_size, and explicit page-break flag inside a w:r."""
    parts: list[str] = []
    has_page_break = False
    rpr = elem.find(f"{_W}rPr")
    bold = rpr is not None and rpr.find(f"{_W}b") is not None
    fs = None
    if rpr is not None:
        sz = rpr.find(f"{_W}sz")
        if sz is not None:
            try:
                fs = round(float(_wattr(sz, "val")) / 2.0, 1)
            except ValueError:
                pass
    target_tag = f"{_W}delText" if deleted else f"{_W}t"
    for child in elem:
        if child.tag == target_tag and child.text:
            parts.append(child.text)
        elif child.tag == f"{_W}tab":
            parts.append(" ")
        elif child.tag == f"{_W}br":
            if _wattr(child, "type").lower() == "page":
                has_page_break = True
            else:
                parts.append(" ")
    return "".join(parts), bold, fs, has_page_break


def _extract_paragraph(
    p_elem: ET.Element,
    styles: dict[str, tuple[str, int | None, bool, float]],
) -> tuple[str, str, bool, bool, float, bool, list[dict]]:
    """Parse a w:p -> (operative_text, original_text, is_heading, bold, fs, page_break, raw_events)."""
    ppr = p_elem.find(f"{_W}pPr")
    style_id = ""
    page_break_before = False
    outline_lvl = None
    if ppr is not None:
        ps = ppr.find(f"{_W}pStyle")
        if ps is not None:
            style_id = _wattr(ps, "val")
        if ppr.find(f"{_W}pageBreakBefore") is not None:
            page_break_before = True
        ol = ppr.find(f"{_W}outlineLvl")
        if ol is not None:
            try:
                outline_lvl = int(_wattr(ol, "val", "9"))
            except ValueError:
                outline_lvl = None

    sname, st_lvl, st_bold, st_fs = styles.get(style_id, (style_id.lower(), None, False, 10.5))
    is_heading = sname.startswith("heading") or sname.startswith("title") or (
        outline_lvl is not None and outline_lvl <= 5
    ) or (st_lvl is not None and st_lvl <= 5)

    op_chunks: list[str] = []
    orig_chunks: list[str] = []
    events: list[dict] = []
    run_bold = st_bold
    run_fs = st_fs
    has_page_break = page_break_before

    def _walk(node: ET.Element) -> None:
        nonlocal run_bold, run_fs, has_page_break
        for child in node:
            tag = child.tag
            if tag == f"{_W}r":
                txt, b, rfs, pbrk = _collect_run_text(child, deleted=False)
                if pbrk:
                    has_page_break = True
                if txt:
                    op_chunks.append(txt)
                    orig_chunks.append(txt)
                    events.append({"kind": "keep", "text": txt})
                    if b:
                        run_bold = True
                    if rfs is not None:
                        run_fs = max(run_fs, rfs)
            elif tag == f"{_W}ins":
                ins_parts: list[str] = []
                for sub in child.iter(f"{_W}r"):
                    txt, b, rfs, pbrk = _collect_run_text(sub, deleted=False)
                    if pbrk:
                        has_page_break = True
                    if txt:
                        ins_parts.append(txt)
                        if b:
                            run_bold = True
                        if rfs is not None:
                            run_fs = max(run_fs, rfs)
                ins_txt = "".join(ins_parts)
                if ins_txt:
                    op_chunks.append(ins_txt)
                    events.append({
                        "kind": "ins",
                        "text": ins_txt,
                        "author": _wattr(child, "author") or None,
                        "date": _wattr(child, "date") or None,
                    })
            elif tag == f"{_W}del":
                del_parts: list[str] = []
                for sub in child.iter(f"{_W}r"):
                    txt, _b, _rfs, _pbrk = _collect_run_text(sub, deleted=True)
                    if txt:
                        del_parts.append(txt)
                del_txt = "".join(del_parts)
                if del_txt:
                    orig_chunks.append(del_txt)
                    events.append({
                        "kind": "del",
                        "text": del_txt,
                        "author": _wattr(child, "author") or None,
                        "date": _wattr(child, "date") or None,
                    })
            elif tag in (f"{_W}hyperlink", f"{_W}smartTag", f"{_W}sdt", f"{_W}sdtContent"):
                _walk(child)

    _walk(p_elem)
    op_text = _WS_RE.sub(" ", "".join(op_chunks)).strip()
    orig_text = _WS_RE.sub(" ", "".join(orig_chunks)).strip()
    return op_text, orig_text, is_heading, (run_bold or is_heading), run_fs, has_page_break, events


def _events_to_revisions(events: list[dict], op_text: str, orig_text: str, page_number: int) -> list[dict]:
    """Coalesce adjacent w:del + w:ins pairs into structured replace/insert/delete records."""
    revs: list[dict] = []
    i = 0
    while i < len(events):
        ev = events[i]
        kind = ev["kind"]
        if kind == "keep":
            i += 1
            continue
        if kind == "del":
            j = i + 1
            while j < len(events) and events[j]["kind"] == "keep" and not events[j]["text"].strip():
                j += 1
            if j < len(events) and events[j]["kind"] == "ins":
                ins_ev = events[j]
                revs.append({
                    "type": "replace",
                    "page_number": page_number,
                    "author": ins_ev.get("author") or ev.get("author"),
                    "date": ins_ev.get("date") or ev.get("date"),
                    "deleted": ev["text"].strip(),
                    "inserted": ins_ev["text"].strip(),
                    "context": op_text,
                    "original": orig_text,
                })
                i = j + 1
                continue
            revs.append({
                "type": "delete",
                "page_number": page_number,
                "author": ev.get("author"),
                "date": ev.get("date"),
                "deleted": ev["text"].strip(),
                "inserted": "",
                "context": op_text,
                "original": orig_text,
            })
            i += 1
            continue
        if kind == "ins":
            revs.append({
                "type": "insert",
                "page_number": page_number,
                "author": ev.get("author"),
                "date": ev.get("date"),
                "deleted": "",
                "inserted": ev["text"].strip(),
                "context": op_text,
                "original": orig_text,
            })
        i += 1
    return [r for r in revs if r["deleted"] or r["inserted"]]


def _extract_table(
    tbl_elem: ET.Element,
    styles: dict[str, tuple[str, int | None, bool, float]],
    page_number: int,
    y_cursor: float,
    preceding_context: str = "",
) -> tuple[Table | None, float, list[dict]]:
    """Parse a w:tbl resolving w:gridSpan, w:vMerge, and Track Changes in cells."""
    raw_rows: list[list[tuple[str, int, str | None]]] = []
    revisions: list[dict] = []
    for tr in tbl_elem.findall(f"{_W}tr"):
        row_cells: list[tuple[str, int, str | None]] = []
        for tc in tr.findall(f"{_W}tc"):
            tcpr = tc.find(f"{_W}tcPr")
            grid_span = 1
            vmerge: str | None = None
            if tcpr is not None:
                gs = tcpr.find(f"{_W}gridSpan")
                if gs is not None:
                    try:
                        grid_span = max(1, min(50, int(_wattr(gs, "val", "1"))))
                    except ValueError:
                        grid_span = 1
                vm = tcpr.find(f"{_W}vMerge")
                if vm is not None:
                    vmerge = _wattr(vm, "val", "continue").lower() or "continue"
            cell_lines: list[str] = []
            for p_el in tc.findall(f".//{_W}p"):
                op_t, orig_t, _ih, _b, _fs, _pb, evs = _extract_paragraph(p_el, styles)
                if op_t:
                    cell_lines.append(op_t)
                if evs:
                    revisions.extend(_events_to_revisions(evs, op_t, orig_t, page_number))
            cell_txt = " ".join(cell_lines).strip()
            row_cells.append((cell_txt, grid_span, vmerge))
        if row_cells:
            raw_rows.append(row_cells)

    if not raw_rows:
        return None, y_cursor, revisions

    grid_rows: list[list[str]] = []
    vmerge_owners: dict[int, str] = {}
    for row_cells in raw_rows:
        col = 0
        row_out: list[str] = []
        for txt, gspan, vmerge in row_cells:
            for dc in range(gspan):
                c_idx = col + dc
                if vmerge == "restart":
                    val = txt
                    vmerge_owners[c_idx] = txt
                elif vmerge is not None:
                    val = txt if txt else vmerge_owners.get(c_idx, "")
                else:
                    val = txt
                    vmerge_owners.pop(c_idx, None)
                row_out.append(val)
            col += gspan
        grid_rows.append(row_out)

    max_cols = max((len(r) for r in grid_rows), default=0)
    if max_cols == 0:
        return None, y_cursor, revisions
    for r in grid_rows:
        while len(r) < max_cols:
            r.append("")

    headers = grid_rows[0]
    body = grid_rows[1:]
    col_w = round(500.0 / max(max_cols, 1), 2)
    row_h = 18.0
    header_cells = [
        [round(50.0 + c * col_w, 2), round(y_cursor, 2), round(50.0 + (c + 1) * col_w, 2), round(y_cursor + row_h, 2)]
        for c in range(max_cols)
    ]
    cells = [
        [
            [
                round(50.0 + c * col_w, 2),
                round(y_cursor + (ri + 1) * row_h, 2),
                round(50.0 + (c + 1) * col_w, 2),
                round(y_cursor + (ri + 2) * row_h, 2),
            ]
            for c in range(max_cols)
        ]
        for ri in range(len(body))
    ]
    new_y = round(y_cursor + (len(body) + 1) * row_h + 8.0, 2)
    tbl = Table(page_number=page_number, headers=headers, rows=body, cells=cells,
                header_cells=header_cells, preceding_context=preceding_context)
    return tbl, new_y, revisions


def parse_docx(data: bytes) -> Document:
    """Parse DOCX bytes using stdlib zipfile + XML (gridSpan/vMerge, headings, Track Changes)."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except Exception as e:
        raise IngestError(f"Invalid DOCX archive: {e}") from e

    with zf:
        if "word/document.xml" not in zf.namelist():
            raise IngestError("DOCX archive missing word/document.xml.")
        styles = _load_styles(zf)
        try:
            doc_root = ET.fromstring(zf.read("word/document.xml"))
        except Exception as e:
            raise IngestError(f"Invalid DOCX XML: {e}") from e

    body = doc_root.find(f"{_W}body")
    if body is None:
        raise NoTextLayer("DOCX document has no body.")

    # Detect explicit page breaks; if none exist, fall back to heading-split pseudo-pages.
    explicit_breaks = bool(body.findall(f".//{_W}pageBreakBefore")) or any(
        _wattr(br, "type").lower() == "page" for br in body.findall(f".//{_W}br")
    )

    pages_data: list[dict] = [{"blocks": [], "table_lines": [], "y": 50.0}]
    tables: list[Table] = []
    revisions: list[dict] = []
    # Heading-reset preceding-block context (H1.1): sibling paras since the
    # last heading/page break; a banner never bleeds across either.
    recent_blocks: list[str] = []

    def _context_snapshot() -> str:
        out: list[str] = []
        total = 0
        for txt in reversed(recent_blocks[-3:]):
            total += len(txt) + 1
            if total > 401 and out:
                break
            out.append(txt)
        out.reverse()
        return "\n".join(out)[:400]

    def _start_page() -> None:
        cur = pages_data[-1]
        if cur["blocks"] or cur["table_lines"] or any(t.page_number == len(pages_data) for t in tables):
            pages_data.append({"blocks": [], "table_lines": [], "y": 50.0})

    for elem in body:
        if elem.tag == f"{_W}p":
            op_t, orig_t, is_heading, bold, fs, pbrk, evs = _extract_paragraph(elem, styles)
            if pbrk:
                recent_blocks.clear()
            if pbrk or (not explicit_breaks and is_heading):
                _start_page()
            pno = len(pages_data)
            if evs:
                revisions.extend(_events_to_revisions(evs, op_t, orig_t, pno))
            if op_t:
                pg = pages_data[-1]
                y0 = round(pg["y"], 2)
                y1 = round(y0 + max(12.0, fs * 1.35), 2)
                pg["blocks"].append(
                    TextBlock(
                        text=op_t,
                        bbox=(50.0, y0, 562.0, y1),
                        font_size=round(fs, 1),
                        bold=bold,
                        line_no=len(pg["blocks"]),
                    )
                )
                pg["y"] = y1 + 4.0
                if is_heading:
                    recent_blocks.clear()
                recent_blocks.append(op_t)
                del recent_blocks[:-3]
        elif elem.tag == f"{_W}tbl":
            pg = pages_data[-1]
            pno = len(pages_data)
            tbl, new_y, trevs = _extract_table(elem, styles, pno, pg["y"],
                                               preceding_context=_context_snapshot())
            recent_blocks.clear()
            if trevs:
                revisions.extend(trevs)
            if tbl is not None:
                tables.append(tbl)
                pg["y"] = new_y
                if tbl.headers:
                    pg["table_lines"].append(" ".join(c for c in tbl.headers if c))
                for row in tbl.rows:
                    line = " ".join(c for c in row if c)
                    if line:
                        pg["table_lines"].append(line)

    pages: list[Page] = []
    for idx, pg in enumerate(pages_data, start=1):
        blocks = tuple(pg["blocks"])
        lines = [b.text for b in blocks if b.text] + list(pg["table_lines"])
        pg_text = "\n".join(lines).strip()
        if pg_text:
            pages.append(Page(number=idx, text=pg_text, blocks=blocks))

    if not pages:
        raise NoTextLayer("No text content found.")

    prov = Provenance(
        parser="docx",
        sparse_pages=(),
        reading_order=tuple(["legacy"] * len(pages)),
        images=tuple(PageImages(total=0, placements=()) for _ in pages),
    )
    meta: dict = {"ingest": prov.as_dict()}
    if revisions:
        meta["revisions"] = revisions
    return Document(format="DOCX", pages=pages, tables=tables, meta=meta)
