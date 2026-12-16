"""Native stdlib HTML & iXBRL parser -> Document (Pages, TextBlocks, filtered Tables)."""
from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Any

from .errors import NoTextLayer
from .provenance import PageImages, Provenance
from .types import Document, Page, Table, TextBlock

_SKIP_TAGS = frozenset({"script", "style", "noscript", "head", "title", "svg", "ix:header", "ix:hidden"})
_BLOCK_TAGS = frozenset({"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "section", "article"})
_HEADING_FS = {"h1": 20.0, "h2": 16.0, "h3": 14.0, "h4": 12.5, "h5": 11.5, "h6": 11.0}
_CURRENCY_LEFT_RE = re.compile(r"^[\$€£¥(]+$")
_PAREN_RIGHT_RE = re.compile(r"^\)+$")
_NUM_DATA_RE = re.compile(r"[-+]?\$?\d[\d,.]*\)?|^\(\s*\$?\d[\d,.]*\s*\)$")
_BULLET_STUB_RE = re.compile(r"^(?:[•·●▪◦\-*]|\(?[a-zA-Z0-9]{1,3}[.)]?)$")
_STYLE_HIDDEN_RE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.I)
_STYLE_PAGE_BREAK_RE = re.compile(
    r"(?:page-break-(?:before|after)\s*:\s*always|break-(?:before|after)\s*:\s*page)",
    re.I,
)
_STYLE_FS_RE = re.compile(r"font-size\s*:\s*(\d+(?:\.\d+)?)\s*(pt|px)?", re.I)
_STYLE_BOLD_RE = re.compile(r"font-weight\s*:\s*(bold|bolder|[6-9]\d\d)", re.I)
_STRIKE_TAGS = frozenset({"strike", "s", "del"})
_STYLE_STRIKE_RE = re.compile(r"text-decoration(?:-line)?\s*:[^;]*line-through", re.I)
_WS_RE = re.compile(r"[ \t\r\f\v]+")

def _looks_numeric_cell(text: str) -> bool:
    """True when a cell holds numeric data (or a currency/paren fragment), not a stub label."""
    t = (text or "").strip()
    if not t:
        return False
    return bool(
        _NUM_DATA_RE.fullmatch(t)
        or _CURRENCY_LEFT_RE.match(t)
        or _PAREN_RIGHT_RE.match(t)
    )

@dataclass
class _HtmlCell:
    text: str
    is_header: bool
    colspan: int
    rowspan: int
    tags: tuple[str, ...] = ()
    ix_scale: int | None = None
    ix_unit: str = ""
    ix_decimals: str = ""
    ix_sign: str = ""

@dataclass
class _HtmlTableFrame:
    role: str = ""
    has_nested: bool = False
    rows: list[list[_HtmlCell]] = field(default_factory=list)
    cur_row: list[_HtmlCell] | None = None
    cur_cell: dict[str, Any] | None = None
    in_thead: bool = False
    preceding_context: str = ""
class _DocHtmlParser(HTMLParser):

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages: list[dict[str, Any]] = []
        self._new_page()
        self._skip_depth = 0
        self._hidden_stack: list[bool] = []
        self._style_stack: list[tuple[bool, float]] = [(False, 10.5)]
        self._cur_block_chunks: list[str] = []
        self._cur_block_bold = False
        self._cur_block_fs = 10.5
        self._table_stack: list[_HtmlTableFrame] = []
        self._ix_stack: list[str] = []
        self._ix_meta_stack: list[dict[str, Any]] = []
        # Heading-reset preceding-block context (H1.1): sibling blocks since
        # the last h1-h4/section break; a banner never bleeds across either.
        self._recent_blocks: list[str] = []
        self._pending_heading_reset = False
        self._struck_stack: list[bool] = [False]
        self.struck_spans_raw: list[dict[str, Any]] = []
        self._struck_buf: list[str] = []
        self._struck_run_active = False
        self._struck_page_raw = 1
    def _new_page(self) -> None:
        self.pages.append({"blocks": [], "table_lines": [], "tables": [], "fact_tags": [], "y": 50.0})


    def _cur_page(self) -> dict[str, Any]:
        return self.pages[-1]

    def _flush_block(self) -> None:
        txt = _WS_RE.sub(" ", "".join(self._cur_block_chunks)).strip()
        self._cur_block_chunks.clear()
        if not txt:
            self._cur_block_bold = False
            self._cur_block_fs = 10.5
            return
        pg = self._cur_page()
        y0 = round(pg["y"], 2)
        h = max(12.0, round(self._cur_block_fs * 1.35, 2))
        y1 = round(y0 + h, 2)
        pg["blocks"].append(
            TextBlock(
                text=txt,
                bbox=(50.0, y0, 562.0, y1),
                font_size=round(self._cur_block_fs, 1),
                bold=self._cur_block_bold,
                line_no=len(pg["blocks"]),
            )
        )
        pg["y"] = y1 + 4.0
        self._cur_block_bold = False
        self._cur_block_fs = 10.5
        if self._pending_heading_reset:
            self._recent_blocks.clear()
            self._pending_heading_reset = False
        self._recent_blocks.append(txt)
        del self._recent_blocks[:-3]

    def _context_snapshot(self) -> str:
        """Last <=3 sibling blocks (<=400 chars) since heading/section reset."""
        out: list[str] = []
        total = 0
        for txt in reversed(self._recent_blocks[-3:]):
            total += len(txt) + 1
            if total > 401 and out:
                break
            out.append(txt)
        out.reverse()
        return "\n".join(out)[:400]

    def _reset_context(self) -> None:
        self._recent_blocks.clear()
        self._pending_heading_reset = False

    def _append_text(self, text: str) -> None:
        if not text:
            return
        if self._table_stack and self._table_stack[-1].cur_cell is not None:
            self._table_stack[-1].cur_cell["chunks"].append(text)
            return
        if not self._table_stack:
            bold, fs = self._style_stack[-1]
            if not self._cur_block_chunks:
                self._cur_block_bold = bold
                self._cur_block_fs = fs
            else:
                if bold and len("".join(self._cur_block_chunks).strip()) < 2:
                    self._cur_block_bold = True
                self._cur_block_fs = max(self._cur_block_fs, fs)
            self._cur_block_chunks.append(text)

    def _struck_begin(self) -> None:
        self._append_text(" ")
        self._struck_buf = []
        self._struck_page_raw = len(self.pages)
        self._struck_run_active = True

    def _struck_finish(self) -> None:
        txt = _WS_RE.sub(" ", "".join(self._struck_buf)).strip()
        self._struck_buf = []
        self._struck_run_active = False
        if txt:
            self.struck_spans_raw.append(
                {"page_number": self._struck_page_raw, "bbox": None,
                 "text": txt, "coverage": 1.0})
        self._append_text(" ")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        style = attr.get("style", "")
        is_hidden = (
            t in _SKIP_TAGS
            or "hidden" in attr
            or bool(style and _STYLE_HIDDEN_RE.search(style))
        )
        self._hidden_stack.append(is_hidden or (bool(self._hidden_stack) and self._hidden_stack[-1]))
        if self._hidden_stack[-1]:
            if t in _SKIP_TAGS:
                self._skip_depth += 1
            return
        if t.startswith("ix:"):
            concept = (attr.get("name") or "").strip()
            self._ix_stack.append(concept)
            _scale: int | None = None
            _raw_scale = (attr.get("scale") or "").strip()
            if _raw_scale:
                try:
                    _scale = int(float(_raw_scale))
                except ValueError:
                    _scale = None
            _ix_meta = {
                "scale": _scale,
                "unit": (attr.get("unitref") or "").strip(),
                "decimals": (attr.get("decimals") or "").strip(),
                "sign": (attr.get("sign") or "").strip(),
            }
            self._ix_meta_stack.append(_ix_meta)
            if concept and self._table_stack and self._table_stack[-1].cur_cell is not None:
                self._table_stack[-1].cur_cell.setdefault("tags", []).append(concept)
            if self._table_stack and self._table_stack[-1].cur_cell is not None:
                # First tagged fact in a cell owns its metadata (no nesting in EDGAR).
                self._table_stack[-1].cur_cell.setdefault("ix", _ix_meta)
            parent_bold, parent_fs = self._style_stack[-1]
            self._style_stack.append((parent_bold, parent_fs))
            self._struck_stack.append(self._struck_stack[-1])
            return

        if style and _STYLE_PAGE_BREAK_RE.search(style) and not self._table_stack:
            self._flush_block()
            self._reset_context()
            pg = self._cur_page()
            if pg["blocks"] or pg["tables"] or pg["table_lines"]:
                self._new_page()

        parent_bold, parent_fs = self._style_stack[-1]
        bold = parent_bold or t in ("b", "strong", "h1", "h2", "h3", "h4", "h5", "h6")
        if style and _STYLE_BOLD_RE.search(style):
            bold = True
        fs = _HEADING_FS.get(t, parent_fs)
        if style:
            m_fs = _STYLE_FS_RE.search(style)
            if m_fs:
                val = float(m_fs.group(1))
                unit = (m_fs.group(2) or "pt").lower()
                fs = val * 0.75 if unit == "px" else val
        self._style_stack.append((bold, fs))
        struck_here = t in _STRIKE_TAGS or bool(style and _STYLE_STRIKE_RE.search(style))
        struck_now = self._struck_stack[-1] or struck_here
        if struck_now and not self._struck_stack[-1] and not self._struck_run_active:
            self._struck_begin()
        self._struck_stack.append(struck_now)

        if t == "br":
            if self._table_stack and self._table_stack[-1].cur_cell is not None:
                self._table_stack[-1].cur_cell["chunks"].append(" ")
            elif not self._table_stack:
                self._flush_block()
            return
        if t == "hr" and not self._table_stack:
            self._flush_block()
            self._reset_context()
            pg = self._cur_page()
            cls_attr = attr.get("class", "").lower()
            has_pb = ("break" in cls_attr) or bool(style and _STYLE_PAGE_BREAK_RE.search(style))
            cur_chars = sum(len(b.text) for b in pg["blocks"])
            if (has_pb and (pg["blocks"] or pg["tables"])) or cur_chars >= 400:
                self._new_page()
            return

        if t == "table":
            if self._table_stack:
                self._table_stack[-1].has_nested = True
            else:
                self._flush_block()
            self._table_stack.append(_HtmlTableFrame(
                role=attr.get("role", "").lower(),
                preceding_context=self._context_snapshot() if not self._table_stack else "",
            ))
            return

        if self._table_stack:
            frame = self._table_stack[-1]
            if t == "thead":
                frame.in_thead = True
            elif t == "tr":
                frame.cur_row = []
            elif t in ("td", "th"):
                if frame.cur_row is None:
                    frame.cur_row = []
                try:
                    cs = max(1, min(50, int(attr.get("colspan") or "1")))
                except ValueError:
                    cs = 1
                try:
                    rs = max(1, min(50, int(attr.get("rowspan") or "1")))
                except ValueError:
                    rs = 1
                frame.cur_cell = {
                    "chunks": [],
                    "is_header": (t == "th") or frame.in_thead,
                    "colspan": cs,
                    "rowspan": rs,
                }
            elif t in _BLOCK_TAGS and frame.cur_cell is not None and frame.cur_cell["chunks"]:
                frame.cur_cell["chunks"].append(" ")
            return

        if t in _BLOCK_TAGS:
            self._flush_block()
            if t in ("h1", "h2", "h3", "h4") and not self._table_stack:
                # Set AFTER flushing the pre-heading block: that block belongs
                # to the old section and must not consume the reset.
                self._pending_heading_reset = True
    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        was_hidden = self._hidden_stack.pop() if self._hidden_stack else False
        if was_hidden:
            if t in _SKIP_TAGS and self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if t.startswith("ix:"):
            if self._ix_stack:
                self._ix_stack.pop()
            if self._ix_meta_stack:
                self._ix_meta_stack.pop()
            if len(self._style_stack) > 1:
                self._style_stack.pop()
            if len(self._struck_stack) > 1:
                self._struck_stack.pop()
            return
        if len(self._style_stack) > 1:
            self._style_stack.pop()
        if len(self._struck_stack) > 1:
            _was_struck = self._struck_stack[-1]
            self._struck_stack.pop()
            if _was_struck and not self._struck_stack[-1] and self._struck_run_active:
                self._struck_finish()

        if self._table_stack:
            frame = self._table_stack[-1]
            if t in ("td", "th") and frame.cur_cell is not None:
                # Soft hyphens are invisible wrap hints, never word breaks:
                # "Accumu­lated" must stay one token for stub matching.
                raw_txt = _WS_RE.sub(" ", "".join(frame.cur_cell["chunks"]).replace("\u00ad", "")).strip()
                _ixm = frame.cur_cell.get("ix") or {}
                cell = _HtmlCell(
                    text=raw_txt,
                    is_header=frame.cur_cell["is_header"],
                    colspan=frame.cur_cell["colspan"],
                    rowspan=frame.cur_cell["rowspan"],
                    tags=tuple(frame.cur_cell.get("tags") or ()),
                    ix_scale=_ixm.get("scale"),
                    ix_unit=str(_ixm.get("unit") or ""),
                    ix_decimals=str(_ixm.get("decimals") or ""),
                    ix_sign=str(_ixm.get("sign") or ""),
                )
                if frame.cur_row is not None:
                    frame.cur_row.append(cell)
                frame.cur_cell = None
                return
            if t == "tr" and frame.cur_row is not None:
                if any(c.text for c in frame.cur_row):
                    frame.rows.append(frame.cur_row)
                frame.cur_row = None
                return
            if t == "thead":
                frame.in_thead = False
                return
            if t == "table":
                finished = self._table_stack.pop()
                self._emit_table_frame(finished)
                return
            if t in _BLOCK_TAGS and frame.cur_cell is not None and frame.cur_cell["chunks"]:
                frame.cur_cell["chunks"].append(" ")
            return

        if t in _BLOCK_TAGS:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._hidden_stack and self._hidden_stack[-1]:
            return
        if self._struck_stack[-1]:
            self._struck_buf.append(data)
        self._append_text(data)

    def _emit_table_frame(self, frame: _HtmlTableFrame) -> None:
        # A table is a context barrier: its banner must never bleed to the next.
        self._reset_context()
        if not frame.rows:
            return
        if frame.has_nested or frame.role in ("presentation", "none"):
            self._flush_frame_as_blocks(frame)
            return
        for raw in frame.rows:
            if not raw or all(c.is_header for c in raw):
                continue
            # EDGAR indent pattern: empty leading <td/> cells precede the stub label.
            stub_idx = -1
            stub = ""
            for i, cell in enumerate(raw):
                t = (cell.text or "").strip()
                if not t or _looks_numeric_cell(t):
                    continue
                stub_idx = i
                stub = t
                break
            if stub_idx < 0:
                continue
            tag = ""
            for cell in raw[stub_idx + 1:]:
                for cand in (getattr(cell, "tags", ()) or ()):
                    if cand:
                        tag = cand
                        break
                if tag:
                    break
            if not tag:
                # Stub cell itself may carry the ix tag (e.g. ix:nonNumeric label).
                for cand in (getattr(raw[stub_idx], "tags", ()) or ()):
                    if cand:
                        tag = cand
                        break
            if tag:
                self._cur_page().setdefault("fact_tags", []).append({"label": stub, "tag": tag})

        _has_ix = any(c.ix_scale is not None or c.ix_unit or c.ix_sign
                      for _r in frame.rows for c in _r)
        grid, row_is_hdr, meta_grid = _expand_html_grid(frame.rows, with_meta=_has_ix)
        if not grid:
            return
        grid, meta_grid = _strip_empty_and_currency_cols(
            grid, row_is_hdr=row_is_hdr, meta=meta_grid if _has_ix else None)
        if not grid or len(grid) < 2 or len(grid[0]) < 2 or _is_layout_grid(grid):
            self._flush_grid_as_blocks(grid)
            return

        headers = grid[0]
        body = grid[1:]
        if not body:
            self._flush_grid_as_blocks(grid)
            return

        pg = self._cur_page()
        page_num = len(self.pages)
        ncols = len(headers)
        x_start = 50.0
        col_w = round(500.0 / max(ncols, 1), 2)
        y0 = round(pg["y"], 2)
        row_h = 18.0
        header_cells = [
            [round(x_start + c * col_w, 2), y0, round(x_start + (c + 1) * col_w, 2), round(y0 + row_h, 2)]
            for c in range(ncols)
        ]
        cells: list[list[list[float]]] = []
        for r_idx in range(len(body)):
            ry0 = round(y0 + (r_idx + 1) * row_h, 2)
            ry1 = round(ry0 + row_h, 2)
            cells.append([
                [round(x_start + c * col_w, 2), ry0, round(x_start + (c + 1) * col_w, 2), ry1]
                for c in range(ncols)
            ])
        pg["y"] = round(y0 + (len(body) + 1) * row_h + 8.0, 2)
        pg["tables"].append(
            Table(
                page_number=page_num,
                headers=headers,
                rows=body,
                cells=cells,
                header_cells=header_cells,
                preceding_context=frame.preceding_context,
                cell_scales=tuple(tuple(m[0] for m in row) for row in meta_grid) if meta_grid else (),
                cell_units=tuple(tuple(m[1] for m in row) for row in meta_grid) if meta_grid else (),
                cell_decimals=tuple(tuple(m[2] for m in row) for row in meta_grid) if meta_grid else (),
                cell_signs=tuple(tuple(m[3] for m in row) for row in meta_grid) if meta_grid else (),
            )
        )
        pg["table_lines"].append(" ".join(headers))
        for row in body:
            line = " ".join(c for c in row if c)
            if line:
                pg["table_lines"].append(line)

    def _flush_frame_as_blocks(self, frame: _HtmlTableFrame) -> None:
        pg = self._cur_page()
        for row in frame.rows:
            txt = " ".join(c.text for c in row if c.text).strip()
            if not txt:
                continue
            y0 = round(pg["y"], 2)
            y1 = round(y0 + 14.0, 2)
            pg["blocks"].append(
                TextBlock(text=txt, bbox=(50.0, y0, 562.0, y1), font_size=10.5, bold=False, line_no=len(pg["blocks"]))
            )
            pg["y"] = y1 + 4.0

    def _flush_grid_as_blocks(self, grid: list[list[str]]) -> None:
        pg = self._cur_page()
        for row in grid:
            txt = " ".join(c for c in row if c).strip()
            if not txt:
                continue
            y0 = round(pg["y"], 2)
            y1 = round(y0 + 14.0, 2)
            pg["blocks"].append(
                TextBlock(text=txt, bbox=(50.0, y0, 562.0, y1), font_size=10.5, bold=False, line_no=len(pg["blocks"]))
            )
            pg["y"] = y1 + 4.0

_IX_EMPTY = (None, "", "", "")

def _expand_html_grid(raw_rows: list[list[_HtmlCell]], *, with_meta: bool = True) -> tuple[list[list[str]], list[bool], list[list[tuple[int | None, str, str, str]]]]:
    """Expand colspan/rowspan cells into a rectangular string matrix, header
    flags, and the parallel iXBRL meta grid (scale, unit, decimals, sign)."""
    placed: dict[tuple[int, int], str] = {}
    placed_meta: dict[tuple[int, int], tuple[int | None, str, str, str]] = {}
    row_is_hdr: dict[int, bool] = {}
    max_col = 0
    for r_idx, row in enumerate(raw_rows):
        if row and all(cell.is_header for cell in row):
            row_is_hdr[r_idx] = True
        c_idx = 0
        for cell in row:
            while (r_idx, c_idx) in placed:
                c_idx += 1
            _meta = (cell.ix_scale, cell.ix_unit, cell.ix_decimals, cell.ix_sign) if with_meta else _IX_EMPTY
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    placed[(r_idx + dr, c_idx + dc)] = cell.text
                    if with_meta:
                        placed_meta[(r_idx + dr, c_idx + dc)] = _meta
                    if dr > 0 and cell.is_header and r_idx in row_is_hdr:
                        row_is_hdr[r_idx + dr] = True
            max_col = max(max_col, c_idx + cell.colspan)
            c_idx += cell.colspan
    nrows = (max((r for r, _ in placed), default=-1) + 1)
    if nrows <= 0 or max_col <= 0:
        return [], [], []
    grid = [[placed.get((r, c), "") for c in range(max_col)] for r in range(nrows)]
    meta_grid = [[placed_meta.get((r, c), _IX_EMPTY) for c in range(max_col)] for r in range(nrows)] if with_meta else []
    hdr_flags = [row_is_hdr.get(r, r == 0) for r in range(nrows)]
    return grid, hdr_flags, meta_grid

def _collapse_dup_cols_paired(work: list[list[str]], meta_work: list[list[tuple[int | None, str, str, str]]] | None) -> tuple[list[list[str]], list[list[tuple[int | None, str, str, str]]] | None]:
    """_collapse_dup_cols on text, applying the identical keep-set to meta."""
    if meta_work is None:
        return _collapse_dup_cols(work), None
    if not work or not work[0]:
        return work, meta_work
    ncols = len(work[0])
    keep = [0]
    for c in range(1, ncols):
        prev = keep[-1]
        if all(row[c] == row[prev] for row in work):
            continue
        keep.append(c)
    if len(keep) == ncols:
        return work, meta_work
    return ([[row[c] for c in keep] for row in work],
            [[row[c] if c < len(row) else _IX_EMPTY for c in keep] for row in meta_work])

def _collapse_dup_cols(work: list[list[str]]) -> list[list[str]]:
    """Collapse consecutive columns that are identical in every row (colspan repeat artifacts)."""
    if not work or not work[0]:
        return work
    ncols = len(work[0])
    keep = [0]
    for c in range(1, ncols):
        prev = keep[-1]
        if all(row[c] == row[prev] for row in work):
            continue
        keep.append(c)
    if len(keep) == ncols:
        return work
    return [[row[c] for c in keep] for row in work]

def _strip_empty_and_currency_cols(grid: list[list[str]], *,
                                    row_is_hdr: list[bool] | None = None,
                                    meta: list[list[tuple[int | None, str, str, str]]] | None = None) -> tuple[list[list[str]], list[list[tuple[int | None, str, str, str]]]]:
    """Drop empty spacer columns and merge EDGAR split currency/paren columns.

    The parallel iXBRL meta grid follows the identical column decisions; a
    fused currency+number column keeps the NUMBER column's meta."""
    if not grid:
        return [], []
    if meta is not None and len(meta) != len(grid):
        meta = [[_IX_EMPTY] * len(row) for row in grid]
    flags = row_is_hdr if row_is_hdr and len(row_is_hdr) == len(grid) else [r == 0 for r in range(len(grid))]
    body_rows = [r for r, is_h in enumerate(flags) if not is_h]
    if not body_rows:
        body_rows = list(range(1, len(grid)))
    ncols = len(grid[0])
    keep_cols = [c for c in range(ncols) if any(row[c].strip() for row in grid)]
    if not keep_cols:
        return [], []
    work, mwork = _collapse_dup_cols_paired(
        [[row[c].strip() for c in keep_cols] for row in grid],
        [[(meta[r][c] if c < len(meta[r]) else _IX_EMPTY) for c in keep_cols] for r in range(len(grid))] if meta is not None else None,
    )
    merged_cols: list[list[str]] = []
    merged_meta: list[list[tuple[int | None, str, str, str]]] = []
    c = 0
    ncols = len(work[0])

    def _hdr_compatible(c_a: int, c_b: int) -> bool:
        return all((not work[r][c_a]) or (not work[r][c_b]) or work[r][c_a] == work[r][c_b] for r, is_h in enumerate(flags) if is_h)

    while c < ncols:
        col_vals = [row[c] for row in work]
        body_non_empty = [work[r][c] for r in body_rows if work[r][c]]
        if (c + 1 < ncols and body_non_empty and _hdr_compatible(c, c + 1)
                and all(_CURRENCY_LEFT_RE.match(v) for v in body_non_empty)
                and any(_NUM_DATA_RE.search(work[r][c + 1]) for r in body_rows if work[r][c])):
            nxt = [work[r][c + 1] for r in range(len(work))]
            fused = [(nxt[r] if flags[r] and nxt[r] else (f"{col_vals[r]}{nxt[r]}".strip() if col_vals[r] else nxt[r]))
                     for r in range(len(work))]
            fused_meta = [mwork[r][c + 1] for r in range(len(work))] if mwork is not None else []
            c_prev = c + 1
            c += 2
            while c < ncols:
                t_body = [work[r][c] for r in body_rows if work[r][c]]
                if t_body and all(_PAREN_RIGHT_RE.match(v) for v in t_body) and _hdr_compatible(c, c_prev):
                    fused = [(fused[r] if flags[r] else f"{fused[r]}{work[r][c]}".strip())
                             for r in range(len(work))]
                    c += 1
                else:
                    break
            merged_cols.append(fused)
            if mwork is not None:
                merged_meta.append(fused_meta)
            continue
        if (merged_cols and all(not work[r][c] for r in body_rows)
                and all((not work[r][c]) or (not merged_cols[-1][r]) or work[r][c] == merged_cols[-1][r] for r, is_h in enumerate(flags) if is_h)):
            # Drop trailing empty data column duplicated from a colspan header
            c += 1
            continue
        if (merged_cols and body_non_empty
                and all(_PAREN_RIGHT_RE.match(v) for v in body_non_empty)
                and all((not work[r][c]) or (not merged_cols[-1][r]) or work[r][c] == merged_cols[-1][r] for r, is_h in enumerate(flags) if is_h)):
            merged_cols[-1] = [(merged_cols[-1][r] if flags[r] else f"{merged_cols[-1][r]}{col_vals[r]}".strip())
                               for r in range(len(work))]
            c += 1
            continue
        merged_cols.append(col_vals)
        if mwork is not None:
            merged_meta.append([mwork[r][c] for r in range(len(work))])
        c += 1
    out = [[merged_cols[ci][r] for ci in range(len(merged_cols))] for r in range(len(work))]
    if mwork is None:
        out = _collapse_dup_cols(out)
        return [row for row in out if any(cell for cell in row)], []
    out_meta = [[merged_meta[ci][r] for ci in range(len(merged_meta))] for r in range(len(work))]
    out, out_meta = _collapse_dup_cols_paired(out, out_meta)
    keep_rows = [r for r, row in enumerate(out) if any(cell for cell in row)]
    return [out[r] for r in keep_rows], [out_meta[r] for r in keep_rows]

def _is_layout_grid(grid: list[list[str]]) -> bool:
    """Reject 2-col narrative/bullet indent tables disguised as HTML tables."""
    if len(grid) < 2 or len(grid[0]) != 2:
        return False
    col0 = [r[0].strip() for r in grid if r[0].strip()]
    col1 = [r[1].strip() for r in grid if r[1].strip()]
    if not col0 or not col1:
        return True
    bullet_frac = sum(1 for v in col0 if _BULLET_STUB_RE.match(v)) / len(col0)
    avg_col1 = sum(len(v) for v in col1) / len(col1)
    has_numeric = any(_NUM_DATA_RE.search(v) for v in col1)
    if bullet_frac >= 0.5 and avg_col1 >= 50 and not has_numeric:
        return True
    return False

def parse_html(data: bytes) -> Document:
    """Parse native HTML / SEC EDGAR iXBRL bytes into a grounded Document."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="replace")
    parser = _DocHtmlParser()
    parser.feed(text)
    parser.close()
    if parser._struck_run_active:
        parser._struck_finish()
    parser._flush_block()

    pages: list[Page] = []
    tables: list[Table] = []
    pno = 1
    raw_to_final: dict[int, int] = {}
    for raw_idx, pg in enumerate(parser.pages, start=1):
        blocks = tuple(pg["blocks"])
        pg_tables: list[Table] = pg["tables"]
        lines = [b.text for b in blocks if b.text] + list(pg["table_lines"])
        pg_text = "\n".join(lines).strip()
        if not pg_text and not pg_tables:
            continue
        raw_to_final[raw_idx] = pno
        for tbl in pg_tables:
            tables.append(
                Table(
                    page_number=pno,
                    headers=tbl.headers,
                    rows=tbl.rows,
                    cells=tbl.cells,
                    header_cells=tbl.header_cells,
                    preceding_context=tbl.preceding_context,
                    cell_scales=tbl.cell_scales,
                    cell_units=tbl.cell_units,
                    cell_decimals=tbl.cell_decimals,
                    cell_signs=tbl.cell_signs,
                )
            )
        pages.append(Page(number=pno, text=pg_text, blocks=blocks))
        pno += 1

    if not pages or not any(p.text.strip() for p in pages):
        raise NoTextLayer("No readable text or tables found in HTML input.")

    prov = Provenance(
        parser="html",
        sparse_pages=(),
        reading_order=tuple(["legacy"] * len(pages)),
        images=tuple(PageImages(total=0, placements=()) for _ in pages),
    )
    fact_tags: list[dict[str, str]] = []
    for _pg in parser.pages:
        for _ft in (_pg.get("fact_tags") or ()):
            if isinstance(_ft, dict) and _ft.get("label") and _ft.get("tag"):
                fact_tags.append({"label": str(_ft["label"]), "tag": str(_ft["tag"])})
    meta: dict[str, Any] = {"ingest": prov.as_dict()}
    if fact_tags:
        meta["fact_tags"] = fact_tags
    struck_spans = [
        {"page_number": raw_to_final[s["page_number"]], "bbox": None,
         "text": s["text"], "coverage": 1.0}
        for s in parser.struck_spans_raw
        if s.get("page_number") in raw_to_final
    ]
    if struck_spans:
        meta["struck_spans"] = struck_spans
    return Document(format="HTML", pages=pages, tables=tables, meta=meta)
