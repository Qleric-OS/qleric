"""Ingest shared types. Zero logic, zero third-party deps."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Table:
    page_number: int
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    cells: list[list[list[float]]] = field(default_factory=list)  # per-row cell rects
    header_cells: list[list[float]] = field(default_factory=list)  # row-0 header rects
    # Heading-reset context: last <=3 blocks before this table since the last
    # heading/section break, <=400 chars, newline-joined (H1.1 fallback).
    preceding_context: str = ""
    # iXBRL ground truth per cell (HTML only; empty elsewhere): aligned with
    # [headers] + rows. scale=None means untagged.
    cell_scales: tuple[tuple[int | None, ...], ...] = ()
    cell_units: tuple[tuple[str, ...], ...] = ()
    cell_decimals: tuple[tuple[str, ...], ...] = ()
    cell_signs: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float = 0.0
    bold: bool = False
    line_no: int = 0


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    sparse: bool = False  # cover/toc page: little text, skip for spans
    ocr: bool = False  # true when text comes from OCR fallback
    blocks: tuple[TextBlock, ...] = ()


@dataclass(frozen=True)
class Document:
    format: str
    pages: list[Page]
    tables: list[Table] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # additive ingest provenance

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if not p.sparse)

    @property
    def boilerplate_lines(self) -> set[str]:
        """Lines repeated boilerplate-style (headers/footers/stamps), excluded from body_text."""
        # Direct __dict__ write: frozen __setattr__ is bypassed on purpose (lazy cache).
        cached = self.__dict__.get("_boilerplate_cache")
        if cached is None:
            cached = _boilerplate(self)
            self.__dict__["_boilerplate_cache"] = cached
        return cached

    @property
    def body_text(self) -> str:
        """Body text: non-sparse pages, boilerplate lines removed."""
        cached = self.__dict__.get("_body_text_cache")
        if cached is None:
            skip = self.boilerplate_lines
            out = []
            for p in self.pages:
                if p.sparse:
                    continue
                out += [ln for ln in p.text.splitlines() if ln.strip() not in skip]
            cached = "\n".join(out)
            self.__dict__["_body_text_cache"] = cached
        return cached


def doc_cache_key(doc: Document) -> tuple[int, int]:
    """Fingerprint for layout caches: page count + total text chars."""
    return (len(doc.pages), sum(len(p.text or "") for p in doc.pages))


def _boilerplate(doc: Document, min_pages: int = 3) -> set[str]:
    """Lines repeated across the doc: headers, footers, filing stamps, watermarks."""
    counts: Counter[str] = Counter()
    for p in doc.pages:
        for ln in p.text.splitlines():
            s = ln.strip()
            if len(s) > 4:
                counts[s] += 1
    repeated = {s for s, n in counts.items() if n >= 3}
    if min_pages < 3 and len(doc.pages) >= min_pages:
        pageseen: dict[str, set[int]] = {}
        for p in doc.pages:
            for ln in p.text.splitlines():
                s = ln.strip()
                if len(s) > 4:
                    pageseen.setdefault(s, set()).add(p.number)
        repeated |= {s for s, pg in pageseen.items() if len(pg) >= max(min_pages, len(doc.pages) // 2)}
    return repeated
