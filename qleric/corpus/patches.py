"""Section-patch directives shared by the fast and unified resolve paths.

Leaf module: no intra-package imports.
"""

from __future__ import annotations

import re as _re

from qleric import grounding


_DATED = _re.compile(r"(?im)^\s*dated\s+.+")

# Section-addressed patch directives (Slice 7.1)
_SEC_KIND = r"(?:Section|Sec\.|Clause|Article|Art\.|Item|Part|Paragraph|Para\.|Rule|§+)"
_SEC_ID = r"([IVXLC]+|\d+(?:\.\d+)*(?:-\d+)?(?:[a-z]\d*(?:-\d+)?)?(?:\([a-z0-9]+\))*|[A-Z](?:\.\d+)+)"
_SEC_REF = rf"(?:{_SEC_KIND}\s*(?:No\.?\s*)?{_SEC_ID})"
_TRAILING_STOP = r"(?=\s*(?:\n\s*Dated\s+|\n\s*" + _SEC_KIND + r"\s*(?:No\.?\s*)?(?:[IVXLC]+|\d+|[A-Z]\.\d)|\Z))"

_PATCH_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?[^\n.]{{0,80}}?"
    rf"(?:deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    rf"replaced(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"substituted(?:\s+in\s+its\s+entirety)?\s+(?:by|with)|"
    rf"amended\s+and\s+restated(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"(?:amended|revised|modified)(?:\s+in\s+its\s+entirety)?\s+to\s+read|"
    rf"now\s+reads)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+as\s+follows)?\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_PATCH_IMP_REPLACE_RE = _re.compile(
    rf"(?ims)^[ \t]*((?:Replace|Revise|Substitute)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"[^\n.]{{0,60}}?(?:with|by|to\s+read(?:\s+as\s+follows)?)\s*[:.]?\s*(.+?)){_TRAILING_STOP}"
)
_REPLACE_CUE_RE = _re.compile(r"(?i)\b(?:replaced|substituted|restated|to\s+read|now\s+reads|in\s+lieu)\b")
_FULL_REPLACE_CUE_RE = _re.compile(
    r"(?i)\b(?:in\s+its\s+entirety|deleted\s+(?:in\s+its\s+entirety\s+)?and\s+replaced|"
    r"replaced|substituted|amended\s+and\s+restated)\b"
)
_PATCH_DELETE_RE = _re.compile(
    rf"(?im)(?<![A-Za-z0-9_])({_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s+"
    rf"(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:deleted|removed|repealed|revoked|"
    rf"struck|stricken|omitted|rescinded|voided|eliminated)"
    rf"(?:\s+in\s+its\s+entirety)?(?:\s+and\s+reserved)?\.?|"
    rf"(?:Delete|Remove|Repeal|Revoke|Strike)\s+{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?"
    rf"(?:\s+in\s+its\s+entirety)?\.?|"
    rf"{_SEC_REF}(?:\s*\([^)\n]{{1,60}}\))?\s*\[\s*Reserved\s*\])"
)
_SEC_ID_EXTRACT_RE = _re.compile(rf"(?i)^[ \t]*(?:Delete|Remove|Repeal|Revoke|Strike|Replace|Revise|Substitute)?\s*{_SEC_REF}")
_SEC_PREFIX_STRIP_RE = _re.compile(
    r"^(?:part|chapter|article|art\.?|section|sec\.?|clause|item|appendix|schedule|exhibit|paragraph|para\.?|rule|§+)\s*(?:no\.?\s*)?"
)


def _same(a: str, b: str) -> bool:
    return " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())


def _canon_sec_id(raw_id: str) -> str:
    s = " ".join((raw_id or "").strip().split()).lower().rstrip(".")
    s = _SEC_PREFIX_STRIP_RE.sub("", s)
    return s.strip().rstrip(".")


def _extract_section_patches(text: str) -> list[dict]:
    """Extract section-addressed replace/replacement-void and delete directives from revision text."""
    patches: list[dict] = []
    seen_spans: list[tuple[int, int]] = []

    def _add_replace(match: _re.Match, is_imp: bool) -> None:
        full_s = match.group(1).strip()
        body = match.group(match.lastindex or 2).strip()
        # Trim trailing Signature / Dated block from captured replacement body
        cut = next((k for k, ln in enumerate(body.splitlines()) if _DATED.match(ln)), None)
        body = "\n".join(body.splitlines()[:cut]).strip()
        m_id = (_re.search(rf"(?i)\b(?:Replace|Revise|Substitute)\s+{_SEC_REF}", full_s) if is_imp
                else _SEC_ID_EXTRACT_RE.match(full_s))
        tid = m_id.group(1) if m_id else ""
        if not tid:
            return
        seen_spans.append(match.span())
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "replace",
            "full_replace": bool(_FULL_REPLACE_CUE_RE.search(full_s)),
            "body": body,
            "verbatim": full_s,
            "start": match.start(),
        })

    for m in _PATCH_REPLACE_RE.finditer(text):
        _add_replace(m, False)
    for m in _PATCH_IMP_REPLACE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        _add_replace(m, True)

    for m in _PATCH_DELETE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in seen_spans):
            continue
        stmt = m.group(0).strip()
        # Check the containing line/sentence to ensure it isn't actually "deleted and replaced"
        ls = max(0, text.rfind("\n", 0, m.start()) + 1)
        le = text.find("\n", m.end())
        line = text[ls:(le if le != -1 else len(text))]
        if _REPLACE_CUE_RE.search(line):
            continue
        m_id = _re.search(rf"(?i){_SEC_REF}", stmt)
        tid = m_id.group(1) if m_id else ""
        if not tid:
            continue
        patches.append({
            "target_id": tid,
            "canon_id": _canon_sec_id(tid),
            "op": "delete",
            "full_replace": True,
            "body": "",
            "verbatim": stmt,
            "start": m.start(),
        })
    patches.sort(key=lambda p: p["start"])
    return patches


def _locate_verbatim(verb: str, doc) -> dict | None:
    if not verb:
        return None
    hit = grounding.locate(verb, doc.pages)
    if hit:
        return hit
    lines = [ln.strip() for ln in verb.splitlines() if ln.strip()]
    if len(lines) > 1 and all(grounding.locate(ln, doc.pages) for ln in lines):
        return grounding.locate(lines[0], doc.pages)
    return None


def _same_event(a: dict, b: dict) -> bool:
    va, vb = a.get("value"), b.get("value")
    if va is None or vb is None:
        return va is vb and a.get("op") == b.get("op") and a.get("target") == b.get("target")
    return _same(str(va), str(vb))


def _cov_is_complete(cov: dict | None) -> bool:
    if not isinstance(cov, dict) or cov.get("mode") != "full":
        return False
    return (
        float(cov.get("coverage_ratio", 0.0)) >= 0.9999
        and not cov.get("uninspected_pages")
        and not cov.get("low_quality_scan_pages")
        and not cov.get("uninspected_visual_pages")
        and not cov.get("budget_exceeded")
    )


def _enrich_item(it: dict, *, doc_id: str, role: str, order_index: int, page_number: int | None) -> dict:
    out = dict(it)
    out.setdefault("doc_id", doc_id)
    out.setdefault("role", role)
    out.setdefault("order_index", order_index)
    if page_number is not None and out.get("page_number") is None:
        out["page_number"] = page_number
    return out


_VISUAL_KEYS = ("crop_bbox", "crop_sha256", "crop_dpi", "verbatim_caption")


def _carry_visual(dst: dict, src: dict) -> None:
    if src.get("source") == "vlm-crop":
        dst["source"] = "vlm-crop"
        for k in _VISUAL_KEYS:
            if src.get(k) is not None:
                dst[k] = list(src[k]) if isinstance(src[k], list) else src[k]


