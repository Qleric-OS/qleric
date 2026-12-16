"""Public ingest entry point. Pack-agnostic: bytes + extension -> Document."""
from __future__ import annotations

from .docx import parse_docx
from .errors import NoTextLayer
from .pdf import parse_pdf
from .types import Document

_IMAGE_EXTS = frozenset({"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"})


def parse(
    data: bytes,
    extension: str,
    *,
    lazy: bool = False,
    detect_strikethroughs: bool = False,
    extract_vectors: bool = False,
    **kw,
) -> Document:
    if kw.get("detect_struck") or kw.get("exclude_struck") or kw.get("strikethroughs"):
        detect_strikethroughs = True
    if kw.get("vectors") or kw.get("extract_drawings") or kw.get("vector_regions"):
        extract_vectors = True
    ext = extension.lower().lstrip(".")
    if ext == "pdf":
        return parse_pdf(data, lazy=lazy, detect_strikethroughs=detect_strikethroughs,
                         extract_vectors=extract_vectors)
    if ext == "docx":
        return parse_docx(data)
    if ext in ("html", "htm", "xhtml"):
        from .html import parse_html
        return parse_html(data)
    if ext in _IMAGE_EXTS:
        raise NoTextLayer("No text content found (scanned image? OCR not supported).")
    raise ValueError(f"Unsupported extension: {extension}")
