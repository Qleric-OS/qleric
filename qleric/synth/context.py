"""Deterministic $0 structural index (doc_index) and transitive closure packer.

Compresses 100-250p agreements and periodic filings into:
  1. A compact $0 structural skeleton (`build_doc_index`, ~5-15 KB/doc)
     stored optionally on `IssuerState.doc_index`: non-TOC operative
     sections with numeric/voting cues, formulaic defined terms,
     cross-document amendment overrides, and debt-schedule tables.
  2. A hard-capped surgical micro-context (`pack_query_context`, default
     <= 6,000 chars, $0, < 50 ms) built via 1-2 hop transitive closure
     over Amendments -> Operative Sections -> Formula Definitions ->
     Cross-References -> Bound Statement/Debt Rows.
"""
from __future__ import annotations

import re
import weakref
from typing import Any, Mapping, Sequence

from ..layout.graph import _norm_ws, build_graph
from .dossier import _doss_normalize_docs

__all__ = [
    "DEFAULT_CONTEXT_MAX_CHARS",
    "DEFAULT_SKELETON_MAX_CHARS",
    "CAPITAL_STRUCTURE_SLOT_MAX_CHARS",
    "VALID_LENSES",
    "normalize_lens",
    "build_doc_index",
    "merge_doc_index",
    "render_skeleton",
    "pack_query_context",
]

DEFAULT_CONTEXT_MAX_CHARS = 6000
DEFAULT_SKELETON_MAX_CHARS = 2500
VALID_LENSES: tuple[str, ...] = ("finance", "legal")
_LENS_ALIASES: dict[str, str] = {
    "finance": "finance",
    "financial": "finance",
    "credit": "finance",
    "legal": "legal",
    "counsel": "legal",
}
_LEGAL_LENS_TITLE_RE = re.compile(
    r"(?i)amendment|consent|waiver|voting|supplemental|event of default|remedies|"
    r"subordination|intercreditor|guarante|release|lien|covenant|restriction")
_FINANCE_LENS_TITLE_RE = re.compile(
    r"(?i)financial|ratio|leverage|ebitda|indebtedness|debt|basket|borrowing|"
    r"interest|maturity|prepayment|payment|liquidity|cash")


def normalize_lens(lens: str | None) -> str | None:
    """Validate and normalize an optional view lens ('finance' | 'legal' | None)."""
    if lens is None:
        return None
    raw = str(lens).strip().lower()
    if not raw:
        return None
    norm = _LENS_ALIASES.get(raw)
    if norm is None:
        raise ValueError(f"unknown lens {lens!r}; expected one of {VALID_LENSES}")
    return norm

_STOP = frozenset(
    "the and for with that this from what when which does shall will under over per are was were "
    "has have had how much many who whom into onto upon than then them they its it is as at by of "
    "on in to a an or be do if so such any all each other about give exact what whether both only "
    "must not may can does would could should between after before during without within".split()
)
_TOK_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_SECT_NUM_RE = re.compile(r"(?i)\b(?:section|sec\.?)\s*(\d+(?:\.\d+)+(?:[a-z])?(?:\([a-z0-9]+\))?)")
_BARE_SEC_QUERY_RE = re.compile(r"§\s*(\d+(?:\.\d+)+(?:\([a-z0-9]+\))?)")
_CONCEPT_TITLE_BOOSTS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"(?i)\b(?:consent|amend|sacred|threshold|voting|waiv|holdout|bypass|unanimous|each\s+holder|required\s+lender|extend.*maturit|release.*liens?|coupon)\b"),
     re.compile(r"(?i)amendment|with\s+consent|without\s+consent|waiver|voting|supplemental\s+indenture")),
    (re.compile(r"(?i)\b(?:leverage|ratio|headroom|maintenance|relief|springing|coverage|fccr|financial\s+covenant|pro\s+forma|breach)\b"),
     re.compile(r"(?i)financial\s+covenant|financial\s+ratio|leverage|ratio|incurrence|indebtedness|covenant")),
    (re.compile(r"(?i)\b(?:lien|collateral|principal\s+property|sale[- ]leaseback|cnta|tangible)\b"),
     re.compile(r"(?i)lien|sale[\s.\-/]*leaseback|principal\s+property|negative\s+pledge")),
    (re.compile(r"(?i)\b(?:convert|conversion|convertible|shares?)\b"),
     re.compile(r"(?i)conversion|convertible|amendment|with\s+consent")),
    (re.compile(r"(?i)\b(?:restricted\s+payment|dividend|rp\b|junior\s+debt)\b"),
     re.compile(r"(?i)restricted\s+payment|dividend")),
    (re.compile(r"(?i)\b(?:indebtedness|incur|debt\s+basket|credit\s+facilit|bottleneck|borrowing\s+base)\b"),
     re.compile(r"(?i)indebtedness|debt|incurrence|borrowing\s+base|credit")),
)
_ART_QUERY_RE = re.compile(r"(?i)\barticle\s+(\d+|[ivxlc]+)\b")
_HEAD_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:SECTION|Section|Sec\.)\s+(\d+(?:\.\d+)+[a-z]?)\s*[.\-:\s]\s*"
    r"([A-Z\[][^.;:\n]{1,94}?)(?:[.;:](?=\s)|\n)")
_BARE_HEAD_RE = re.compile(
    r"(?:^|\n)\s*(\d+\.\d{1,2})\.?\s+([A-Z\[][\[\]A-Za-z0-9 ,;&'/()\-]{1,79}?)(?:\.(?=\s)|\n)")
_ART_HEAD_RE = re.compile(
    r"(?:^|\n)\s*ARTICLE\s+(\d+|[IVXLC]+)\s*[.\-:\s]*([A-Z][A-Za-z0-9 ,;&'/()\-]{2,80}?)(?:\n|\s{2,})")
_TOC_DOT_RE = re.compile(r"\.{4,}|\s{4,}\d{1,3}\s*(?:$|\n)")
_CUE_NUM_RE = re.compile(
    r"(?:\$\s*[\d,]+(?:\.\d+)?\s*(?:million|billion|thousand|mm|bn|m|b)?|"
    r"\d+(?:\.\d+)?\s*%|"
    r"\d+(?:\.\d+)?\s*(?:to\s*1\.00|:\s*1\.00|x\b)|"
    r"each\s+(?:affected\s+)?(?:holder|lender)|majority\s+in\s+(?:aggregate\s+)?principal|"
    r"required\s+lenders|supermajority|66[\s\-]*(?:2/3|\.67|\.7)%|two[- ]thirds)",
    re.I,
)
_FORMULA_DEF_RE = re.compile(
    r"(?i)%|percent|ratio\s+of|\bless\b|\bplus\b|\bminus\b|greater\s+of|not\s+to\s+exceed|"
    r"\bsum\b|multiplied|divided|aggregate|threshold|conversion\s+rate|principal\s+(?:amount|property)|"
    r"net\s+worth|capitalization|ebitda|more\s+than|at\s+least")
_OPERATIVE_SENT_RE = re.compile(
    r"(?i)\$|%|percent|ratio|\d+\.\d+|million|billion|thousand|provided,?\s*(?:however|that)|"
    r"\bexcept\b|notwithstanding|subject\s+to|each\s+(?:affected\s+)?(?:holder|lender)|"
    r"majority|required\s+lenders|consent|amend|exceed|less\s+than|greater\s+of|at\s+least|"
    r"conversion|principal|maturity|leverage|ebitda|tangible|net\s+worth|capitalization|subordinat|66[\s\-]*2/3")
_DEBT_TABLE_RE = re.compile(
    r"(?i)debt|borrowings?|notes?\s+payable|credit\s+facilit|convertible|senior\s+notes|"
    r"term\s+loan|revolving|principal|maturit|goodwill|intangible|stockholders|shareholders|"
    r"total\s+assets|total\s+liabilit|net\s+worth|interest\s+expense|carrying\s+amount")


def _pages_concat(doc: Any) -> tuple[str, list[tuple[int, int]], dict[int, str]]:
    pages = [(int(getattr(p, "number", i + 1) or (i + 1)), str(getattr(p, "text", "") or ""))
             for i, p in enumerate(getattr(doc, "pages", ()) or ())]
    offsets: list[tuple[int, int]] = []
    by_num: dict[int, str] = {}
    pos = 0
    parts: list[str] = []
    for num, txt in pages:
        offsets.append((pos, num))
        by_num[num] = txt
        parts.append(txt)
        pos += len(txt) + 1
    return "\n".join(parts), offsets, by_num


def _page_at(offsets: Sequence[tuple[int, int]], off: int) -> int:
    if not offsets:
        return 1
    page = offsets[0][1]
    for start, num in offsets:
        if start > off:
            break
        page = num
    return page


def _extract_cues(text: str, limit: int = 6) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _CUE_NUM_RE.finditer(text or ""):
        tok = _norm_ws(m.group(0))[:36]
        low = tok.lower()
        if low and low not in seen:
            seen.add(low)
            out.append(tok)
            if len(out) >= limit:
                break
    return out


def _is_toc_hit(full: str, start: int, span_len: int) -> bool:
    if len(full) <= 25000:
        return False
    near = full[max(0, start - 60): min(len(full), start + 180)]
    if start < int(len(full) * 0.12) and (_TOC_DOT_RE.search(near) or span_len < 160):
        return True
    if _TOC_DOT_RE.search(full[start: min(len(full), start + 140)]) and span_len < 220:
        return True
    return False


def _extract_sections_for_doc(doc_id: str, doc: Any) -> list[dict[str, Any]]:
    full, offsets, _by_num = _pages_concat(doc)
    if len(full) < 200:
        return []
    # Quick skip for pure financial periodic filings with no legal section structure
    has_legal = bool(re.search(r"(?i)\bsection\s+\d+\.\d+\b|\barticle\s+(?:[ivxlc]+|\d+)\b", full[:120000]))
    if not has_legal:
        return []
    hits: list[tuple[int, str, str]] = []
    seen_pos: set[int] = set()
    for rx in (_HEAD_RE, _BARE_HEAD_RE):
        for m in rx.finditer(full):
            st = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            if st in seen_pos:
                continue
            sid = m.group(1).rstrip(".")
            title = _norm_ws(m.group(2))
            if not (2 <= len(title) <= 95) or len(title.split()) > 14:
                continue
            seen_pos.add(st)
            hits.append((st, sid, title))
    for m in _ART_HEAD_RE.finditer(full):
        st = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        if st in seen_pos:
            continue
        sid = f"Article {m.group(1)}"
        title = _norm_ws(m.group(2))
        if 2 <= len(title) <= 85:
            seen_pos.add(st)
            hits.append((st, sid, title))
    hits.sort(key=lambda x: x[0])
    by_sid: dict[str, dict[str, Any]] = {}
    for i, (start, sid, title) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(full)
        span_len = end - start
        if _is_toc_hit(full, start, span_len):
            continue
        # 1-line sections ([Reserved] / Intentionally Omitted stubs) are
        # real operative sections: keep short spans that say so instead
        # of dropping them from the index.
        _span_low = full[start:min(end, start + 200)].lower()
        if span_len < 80 and "reserv" not in _span_low \
                and "intentionally omitted" not in _span_low \
                and "intentionally left blank" not in _span_low:
            continue
        prev = by_sid.get(sid)
        if prev is not None and int(prev["char_len"]) >= span_len:
            continue
        span_head = full[start: min(end, start + 6000)]
        by_sid[sid] = {
            "doc_id": doc_id,
            "section_id": sid,
            "title": title,
            "page_start": _page_at(offsets, start),
            "page_end": _page_at(offsets, max(start, end - 1)),
            "char_len": span_len,
            "cues": _extract_cues(span_head, limit=6),
        }
    rows = list(by_sid.values())
    rows.sort(key=lambda r: (r["page_start"], r["section_id"]))
    if len(rows) > 140:
        # Keep all sections with cues or Article headings, then longest remaining
        priority = [r for r in rows if r["cues"] or str(r["section_id"]).startswith("Article")]
        rest = [r for r in rows if r not in priority]
        rest.sort(key=lambda r: -int(r["char_len"]))
        rows = (priority + rest)[:140]
        rows.sort(key=lambda r: (r["page_start"], r["section_id"]))
    return rows


def _extract_definitions_for_doc(doc_id: str, doc: Any, graph: Any | None = None) -> list[dict[str, Any]]:
    _full, _offsets, by_num = _pages_concat(doc)
    if graph is None:
        if not re.search(r"(?i)means,?\s+|shall\s+mean\b", _full[:160000]):
            return []
        try:
            graph = build_graph(doc)
        except Exception:
            return []
    defs = getattr(graph, "definitions", None) or {}
    out: list[tuple[int, dict[str, Any]]] = []
    for d in defs.values():
        term = str(getattr(d, "term", "") or "").strip()
        if len(term) < 3 or len(term) > 80:
            continue
        pg = int(getattr(d, "page_number", 0) or 1)
        verb = _norm_ws(str(getattr(d, "verbatim", "") or ""))
        if len(verb) < 220 and pg in by_num:
            ptxt = _norm_ws(by_num[pg])
            idx = ptxt.find(verb[:36]) if len(verb) >= 18 else ptxt.lower().find(term.lower())
            if idx >= 0:
                verb = ptxt[idx: idx + 450]
        if not verb or not _FORMULA_DEF_RE.search(verb):
            continue
        score = (3 if ("%" in verb or "percent" in verb.lower()) else 0) + (
            2 if re.search(r"(?i)ratio\s+of|greater\s+of|\bless\b|\bplus\b|conversion", verb) else 0) + (
            1 if "$" in verb else 0)
        out.append((score, {
            "doc_id": doc_id,
            "term": term,
            "page": pg,
            "has_formula": True,
            "excerpt": verb[:220],
        }))
    out.sort(key=lambda x: (-x[0], x[1]["term"]))
    return [row for _sc, row in out[:120]]


def _extract_debt_tables(statements: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(statements, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for doc_id, tbls in statements.items():
        tlist = tbls.get("tables") if isinstance(tbls, Mapping) else tbls
        if not isinstance(tlist, list):
            continue
        kept_rows = 0
        for tbl in tlist:
            if not isinstance(tbl, Mapping):
                continue
            stype = str(tbl.get("statement_type") or "other")
            title = str(tbl.get("title") or tbl.get("table_title") or "")
            claims = tbl.get("claims") or []
            if not isinstance(claims, list) or not claims:
                continue
            matched: list[dict[str, Any]] = []
            tbl_hit = stype in ("balance_sheet", "income_statement", "debt_maturity", "nongaap_reconciliation") \
                or bool(_DEBT_TABLE_RE.search(title))
            for c in claims:
                if not isinstance(c, Mapping):
                    continue
                val = c.get("scaled_value", c.get("numeric_value"))
                if val is None or isinstance(val, bool):
                    continue
                rk = str(c.get("row_key") or c.get("row_label") or "").strip()
                if not rk:
                    continue
                if tbl_hit or _DEBT_TABLE_RE.search(rk):
                    matched.append({
                        "row": rk[:80],
                        "period": str(c.get("period_key") or "")[:24],
                        "value": val,
                        "unit": str(c.get("unit_kind") or ""),
                    })
                    if len(matched) >= 16:
                        break
            if matched:
                out.append({
                    "doc_id": str(doc_id),
                    "table_id": str(tbl.get("table_id") or "")[:64],
                    "statement_type": stype,
                    "title": title[:80],
                    "rows": matched,
                })
                kept_rows += len(matched)
                if kept_rows >= 80:
                    break
    return out


def build_doc_index(docs: Any, *, statements: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build compact $0 structural skeleton for one or more parsed Documents."""
    entries, given = _doss_normalize_docs(docs, None)
    sections: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []
    overrides: list[dict[str, Any]] = []
    doc_meta: dict[str, dict[str, Any]] = {}
    for doc_id, doc, role in entries:
        pg_count = len(getattr(doc, "pages", ()) or ())
        doc_meta[doc_id] = {"pages": pg_count, "role": role or ""}
        secs = _extract_sections_for_doc(doc_id, doc)
        sections.extend(secs)
        g = given.docs[doc_id].graph if (given is not None and doc_id in given.docs) else None
        if secs or g is not None:
            defs = _extract_definitions_for_doc(doc_id, doc, graph=g)
            definitions.extend(defs)
            if g is None and secs:
                try:
                    g = build_graph(doc)
                except Exception:
                    g = None
            if g is not None:
                for tgt, edges in (getattr(g, "incoming_overrides", None) or {}).items():
                    for e in (edges or ())[:2]:
                        overrides.append({
                            "source_doc": doc_id,
                            "target_doc": doc_id,
                            "target_section": str(tgt)[:40],
                            "page": int(getattr(e, "page_number", 0) or 1),
                            "excerpt": _norm_ws(str(getattr(e, "verbatim", "") or ""))[:180],
                        })
                        if len(overrides) >= 30:
                            break
    # Cross-doc amendment pointers (lightweight $0 scan when >=2 docs have legal sections)
    if len(entries) >= 2:
        base_sids: dict[str, str] = {}
        for s in sections:
            base_sids.setdefault(str(s["section_id"]).lower(), str(s["doc_id"]))
        for doc_id, doc, _role in entries:
            full, offsets, _by = _pages_concat(doc)
            if not re.search(r"(?i)amendment\s+no\.|hereby\s+amended|is\s+amended\s+by", full[:40000]):
                continue
            for m in re.finditer(
                    r"(?i)section\s+(\d+\.\d+(?:\([a-z0-9]+\))?)\s+(?:of\s+the\s+[\w\s]{0,35}?)?"
                    r"(?:is\s+hereby\s+amended|shall\s+be\s+amended|is\s+deleted|is\s+replaced)",
                    full):
                sid = m.group(1)
                tgt_doc = base_sids.get(sid.split("(")[0].lower(), "")
                if tgt_doc and tgt_doc != doc_id:
                    overrides.append({
                        "source_doc": doc_id,
                        "target_doc": tgt_doc,
                        "target_section": sid,
                        "page": _page_at(offsets, m.start()),
                        "excerpt": _norm_ws(full[max(0, m.start() - 40): m.end() + 180])[:220],
                    })
                    if len(overrides) >= 40:
                        break
    return {
        "docs": doc_meta,
        "sections": sections,
        "definitions": definitions,
        "overrides": overrides[:40],
        "debt_tables": _extract_debt_tables(statements),
    }


def merge_doc_index(base: Mapping[str, Any] | None, extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge two compact doc_index dicts (replacing entries for re-ingested doc_ids)."""
    if not extra:
        return dict(base or {})
    if not base:
        return dict(extra)
    new_docs = set((extra.get("docs") or {}).keys())
    out_docs = dict(base.get("docs") or {})
    out_docs.update(extra.get("docs") or {})
    return {
        "docs": out_docs,
        "sections": [r for r in (base.get("sections") or []) if r.get("doc_id") not in new_docs]
        + list(extra.get("sections") or []),
        "definitions": [r for r in (base.get("definitions") or []) if r.get("doc_id") not in new_docs]
        + list(extra.get("definitions") or []),
        "overrides": [r for r in (base.get("overrides") or []) if r.get("source_doc") not in new_docs]
        + list(extra.get("overrides") or []),
        "debt_tables": [r for r in (base.get("debt_tables") or []) if r.get("doc_id") not in new_docs]
        + list(extra.get("debt_tables") or []),
    }


def render_skeleton(doc_index: Mapping[str, Any] | None, *,
                    max_chars: int = DEFAULT_SKELETON_MAX_CHARS,
                    lens: str | None = None,
                    capital_structure: Mapping[str, Any] | None = None) -> str:
    """Render a <= 2,500-char structural map of an IssuerState for zero-wandering routing.

    Optional ``lens`` ('finance' | 'legal') reorders and focuses the map:
    'finance' leads with capital structure + statement/debt tables + numeric
    covenant sections; 'legal' leads with overrides + operative sections +
    formula definitions and omits financial table listings.
    """
    norm_lens = normalize_lens(lens)
    if not isinstance(doc_index, Mapping) or not doc_index:
        return "(empty doc_index)"
    cap = max(200, int(max_chars))
    docs = doc_index.get("docs") or {}
    ovs = doc_index.get("overrides") or []
    all_secs = list(doc_index.get("sections") or [])
    secs = [s for s in all_secs if s.get("cues") or str(s.get("section_id", "")).startswith("Article")]
    if not secs:
        secs = all_secs
    defs = doc_index.get("definitions") or []
    dtbls = doc_index.get("debt_tables") or []

    if norm_lens == "finance":
        lines: list[str] = ["## Document Skeleton (finance)"]
        if docs:
            lines.append("Docs: " + ", ".join(f"{k}({v.get('pages', '?')}p)" for k, v in docs.items()))
        if isinstance(capital_structure, Mapping) and capital_structure:
            cs_txt, _ = _render_capital_structure(capital_structure, min(750, max(200, cap // 2)))
            if cs_txt:
                lines.append(cs_txt)
        if dtbls:
            lines.append("Tables: " + ", ".join(
                f"{t.get('doc_id')}:{t.get('statement_type')}:{t.get('title', '')[:30]}" for t in dtbls[:16]))
        fin_secs = [s for s in secs if s.get("cues") or _FINANCE_LENS_TITLE_RE.search(str(s.get("title") or ""))]
        if fin_secs:
            lines.append("Numeric Sections:")
            for s in fin_secs[:30]:
                cues = ", ".join(s.get("cues") or [])[:70]
                cue_s = f" [{cues}]" if cues else ""
                lines.append(f"  - {s.get('doc_id')} §{s.get('section_id')} {s.get('title', '')[:50]} (p.{s.get('page_start')}){cue_s}")
        if defs:
            lines.append("Formula Definitions: " + ", ".join(
                f"{d.get('term')}({d.get('doc_id')} p.{d.get('page')})" for d in defs[:20]))
        return "\n".join(lines)[:cap]

    if norm_lens == "legal":
        lines = ["## Document Skeleton (legal)"]
        if docs:
            lines.append("Docs: " + ", ".join(f"{k}({v.get('pages', '?')}p)" for k, v in docs.items()))
        if ovs:
            lines.append("Overrides:")
            for o in ovs[:10]:
                lines.append(f"  - {o.get('source_doc')} p.{o.get('page')} -> {o.get('target_doc')} §{o.get('target_section')}")
        leg_secs = sorted(
            secs,
            key=lambda s: (0 if _LEGAL_LENS_TITLE_RE.search(str(s.get("title") or "")) else 1),
        )
        if leg_secs:
            lines.append("Sections:")
            for s in leg_secs[:50]:
                cues = ", ".join(s.get("cues") or [])[:70]
                cue_s = f" [{cues}]" if cues else ""
                lines.append(f"  - {s.get('doc_id')} §{s.get('section_id')} {s.get('title', '')[:50]} (p.{s.get('page_start')}){cue_s}")
        if defs:
            lines.append("Formula Definitions: " + ", ".join(
                f"{d.get('term')}({d.get('doc_id')} p.{d.get('page')})" for d in defs[:35]))
        return "\n".join(lines)[:cap]

    lines = ["## Document Skeleton"]
    if docs:
        lines.append("Docs: " + ", ".join(f"{k}({v.get('pages', '?')}p)" for k, v in docs.items()))
    if ovs:
        lines.append("Overrides:")
        for o in ovs[:6]:
            lines.append(f"  - {o.get('source_doc')} p.{o.get('page')} -> {o.get('target_doc')} §{o.get('target_section')}")
    if secs:
        lines.append("Sections:")
        for s in secs[:45]:
            cues = ", ".join(s.get("cues") or [])[:70]
            cue_s = f" [{cues}]" if cues else ""
            lines.append(f"  - {s.get('doc_id')} §{s.get('section_id')} {s.get('title', '')[:50]} (p.{s.get('page_start')}){cue_s}")
    if defs:
        lines.append("Formula Definitions: " + ", ".join(f"{d.get('term')}({d.get('doc_id')} p.{d.get('page')})" for d in defs[:25]))
    if dtbls:
        lines.append("Tables: " + ", ".join(f"{t.get('doc_id')}:{t.get('statement_type')}:{t.get('title', '')[:30]}" for t in dtbls[:12]))
    text = "\n".join(lines)
    return text[:cap]


def _norm_sid(value: Any) -> str:
    """Normalize a section pin: 'Section X.YY' / '§X.YY' / 'X.YY' -> 'x.yy'."""
    t = str(value or "").strip().lower().lstrip("§").strip()
    t = re.sub(r"^(?:section|sec\.?)\s+", "", t)
    return re.sub(r"\s+", " ", t).strip().rstrip(".")


def _sid_base(sid: str) -> str:
    return str(sid or "").split("(")[0].strip().rstrip(".")


def _explicit_section_refs(query: str, section_ids: Sequence[str] | None) -> list[str]:
    """Ordered section pins: explicit ``section_ids`` first, then every
    ``Section X`` / ``§X`` / ``Article X`` citation in the query, in order."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        n = _norm_sid(raw)
        if n and n not in seen:
            seen.add(n)
            out.append(n)

    for s in section_ids or ():
        if str(s).strip():
            _add(s)
    q = query or ""
    hits: list[tuple[int, str]] = []
    for rx in (_SECT_NUM_RE, _BARE_SEC_QUERY_RE):
        hits.extend((m.start(), m.group(1)) for m in rx.finditer(q))
    hits.extend((m.start(), f"article {m.group(1)}") for m in _ART_QUERY_RE.finditer(q))
    for _pos, ref in sorted(hits):
        _add(ref)
    return out


def _pinned_span_text(doc: Any, pin: str) -> tuple[int, str] | None:
    """Raw fallback span for a pinned section the heading index missed ($0).

    Prefers an explicit ``Section X`` heading; falls back to a bare
    ``X <Title>`` line. Cuts at the next heading so 1-line [Reserved]
    stubs stay 1 line instead of bleeding into the following section.
    """
    base = _sid_base(pin)
    if not base:
        return None
    full, offsets, _by = _pages_concat(doc)
    if base.startswith("article "):
        pats = (rf"(?i)\barticle\s+{re.escape(base[8:].strip())}\b",)
    else:
        esc = re.escape(base)
        pats = (
            rf"(?i)(?:\b(?:section|sec\.?)\s*{esc}\b|§\s*{esc}\b)",
            rf"(?im)^\s*{esc}(?:\.)?\s+(?=[A-Z\[])",
        )
    m = None
    fallback_m = None
    for pat in pats:
        for cand in re.finditer(pat, full):
            fallback_m = cand
            nxt_c = re.search(
                r"(?i)(?:\n|\s{2,})(?:section|sec\.?|article)\s+\d+\.\d+\b"
                r"|(?:\n|\s{2,})\d+\.\d{1,2}\.?\s+[A-Z\[]",
                full[cand.start() + 20:cand.start() + 400],
            )
            span_est = (20 + nxt_c.start()) if nxt_c else 400
            line_end = full.find("\n", cand.start())
            line = full[cand.start(): (line_end if line_end >= 0 else cand.start() + 180)]
            if not _is_toc_hit(full, cand.start(), span_est) and not _TOC_DOT_RE.search(line):
                m = cand
                break
        if m:
            break
    if m is None:
        m = fallback_m
    if not m:
        return None
    start = m.start()
    nxt = re.search(
        r"(?i)(?:\n|\s{2,})(?:section|sec\.?|article)\s+\d+\.\d+\b"
        r"|(?:\n|\s{2,})\d+\.\d{1,2}\.?\s+[A-Z\[]",
        full[start + 20:start + 1200],
    )
    end = start + 20 + nxt.start() if nxt else min(len(full), start + 600)
    text = _norm_ws(full[start:end])[:800]
    return _page_at(offsets, start), text


def _query_terms(query: str) -> tuple[set[str], set[str], set[str], set[str]]:
    qlow = (query or "").lower()
    raw_toks = _TOK_RE.findall(qlow)
    toks = {t for t in raw_toks if len(t) >= 3 and t not in _STOP}
    sec_refs = {m.group(1).lower() for m in _SECT_NUM_RE.finditer(query or "")}
    sec_refs.update(m.group(1).lower() for m in _BARE_SEC_QUERY_RE.finditer(query or ""))
    sec_refs.update(f"article {m.group(1).lower()}" for m in _ART_QUERY_RE.finditer(query or ""))
    base_refs = {s.split("(")[0] for s in sec_refs}
    cap_ph = {s.lower() for s in re.findall(r"[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+){1,4}", query or "")}
    # Add content bigrams (catches lowercase exact phrases like "total current", "conversion rate", "cost savings")
    content_seq = [t for t in raw_toks if len(t) >= 3 and t not in _STOP]
    for i in range(len(content_seq) - 1):
        bg = f"{content_seq[i]} {content_seq[i + 1]}"
        if len(bg) >= 8:
            cap_ph.add(bg)
    # Specific numeric & clause anchors in the query (rates, years, ratios, dollar numbers, clause (v))
    num_cues = {m.group(0).lower() for m in re.finditer(
        r"\d+\.\d+\s*%|\d+\.\d+x|\$[\d,.]+\s*(?:million|billion|m|b)?|\b20\d{2}\b|"
        r"\bclause\s*\([a-z0-9]{1,4}\)|\([ivx]{1,4}\)|\([0-9]{1,2}\)", query or "", re.I)}
    return toks, sec_refs | base_refs, cap_ph, num_cues


def _window_score(seg: str, q_toks: set[str], cap_phrases: set[str], num_cues: set[str]) -> float:
    low = seg.lower()
    stoks = set(_TOK_RE.findall(low))
    sc = len(stoks & q_toks) * 2.5
    sc += sum(5.5 for ph in cap_phrases if ph in low)
    sc += sum(8.0 for nc in num_cues if nc in low)
    if _OPERATIVE_SENT_RE.search(seg):
        sc += 2.5
    return sc


def _prune_operative_text(text: str, q_toks: set[str], budget: int,
                          cap_phrases: set[str] | None = None,
                          num_cues: set[str] | None = None) -> str:
    """Extract 1-2 verbatim contiguous peak windows (zero mid-clause shattering)."""
    clean = _norm_ws(text)
    if len(clean) <= budget:
        return clean
    caps = cap_phrases or set()
    nums = num_cues or set()
    n = len(clean)
    n_wins = 2 if (budget >= 1100 and n > int(budget * 1.45)) else 1
    win_len = (budget - 8) // n_wins if n_wins == 2 else budget
    step = max(180, win_len // 3)
    scored: list[tuple[float, int]] = []
    for off in range(0, max(1, n - win_len // 2), step):
        seg = clean[off: off + win_len]
        sc = _window_score(seg, q_toks, caps, nums) + (10.0 if off == 0 else 0.0)
        scored.append((sc, off))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: list[tuple[int, int]] = []
    for _sc, off in scored:
        end = min(n, off + win_len)
        if off > 0:
            ws = clean.rfind(" ", max(0, off - 40), off + 1)
            if ws >= 0:
                off = ws + 1
                end = min(n, off + win_len)
        if any(not (end <= s0 or off >= e0) for s0, e0 in chosen):
            continue
        chosen.append((off, end))
        if len(chosen) >= n_wins:
            break
    chosen.sort(key=lambda x: x[0])
    return " ... ".join(clean[s:e].strip() for s, e in chosen)[:budget]


def _page_span_text(doc: Any, p_start: int, p_end: int, section_id: str, title: str,
                    *, char_len: int = 0, max_span: int = 16000) -> str:
    pages = getattr(doc, "pages", ()) or ()
    by_num = {int(getattr(p, "number", i + 1) or (i + 1)): str(getattr(p, "text", "") or "")
              for i, p in enumerate(pages)}
    lo = max(1, int(p_start or 1))
    hi = min(max(by_num) if by_num else lo, max(lo, int(p_end or lo)))
    chunk = "\n".join(by_num.get(n, "") for n in range(lo, min(hi, lo + 8) + 1))
    norm = _norm_ws(chunk)
    span_cap = min(max_span, max(400, int(char_len) + 220)) if char_len > 0 else max_span
    sid_clean = str(section_id or "").replace("Article ", "").strip()
    pos = -1
    if sid_clean:
        m = re.search(rf"(?i)(?:section|sec\.?|article)\s+{re.escape(sid_clean)}\b", norm)
        if m:
            pos = m.start()
    if pos < 0 and title:
        pos = norm.lower().find(title[:32].lower())
    if pos >= 0:
        end = pos + span_cap
        if 0 < char_len < 400:
            # Short sections (incl. [Reserved] stubs): stop at the next
            # heading instead of bleeding into the following section.
            nxt = re.search(r"(?i)\b(?:section|sec\.?|article)\s+\d+\.\d+\b", norm[pos + 20:end])
            if nxt:
                end = pos + 20 + nxt.start()
        return norm[pos:end]
    return norm[:span_cap]


def _def_span_text(doc: Any, pg: int, term: str, *, max_span: int = 12000) -> str:
    """Pull a multi-page definition span starting at ``term`` on page ``pg``."""
    pages = getattr(doc, "pages", ()) or ()
    by_num = {int(getattr(p, "number", i + 1) or (i + 1)): str(getattr(p, "text", "") or "")
              for i, p in enumerate(pages)}
    lo = max(1, int(pg or 1))
    chunk = _norm_ws("\n".join(by_num.get(n, "") for n in range(lo, lo + 5)))
    low = chunk.lower()
    tlow = term.lower()
    pos = -1
    for pat in (f'"{tlow}"', f'\u201c{tlow}\u201d', f"{tlow} means", f"{tlow} shall mean", tlow):
        idx = low.find(pat)
        if idx >= 0:
            pos = idx
            break
    if pos >= 0:
        return chunk[pos: pos + max_span]
    return chunk[:max_span]


_BIG_NUM_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\$\s*\d+(?:\.\d+)?")
_RATE_NUM_RE = re.compile(r"\d+\.\d+\s*(?:%|x|to\s*1|:\s*1)")
_PAGE_CACHE: dict[int, list[tuple[int, str, str, frozenset[str], int, float]]] = {}


def _cached_pages(doc: Any) -> list[tuple[int, str, str, frozenset[str], int, float]]:
    """Per-Document cached (page_num, norm_text, low_text, token_set, big_nums, has_nums)."""
    key = id(doc)
    hit = _PAGE_CACHE.get(key)
    if hit is not None:
        return hit
    raw_pages = getattr(doc, "pages", ()) or ()
    n_pages = len(raw_pages)
    toc_cap = max(3, int(n_pages * 0.08))
    out: list[tuple[int, str, str, frozenset[str], int, float]] = []
    for i, p in enumerate(raw_pages):
        num = int(getattr(p, "number", i + 1) or (i + 1))
        txt = _norm_ws(str(getattr(p, "text", "") or ""))
        if len(txt) < 60:
            continue
        if n_pages > 25 and num <= toc_cap and _TOC_DOT_RE.search(txt[:1800]):
            continue
        low = txt.lower()
        ptoks = frozenset(_TOK_RE.findall(low))
        big_nums = len(_BIG_NUM_RE.findall(txt))
        has_nums = 2.5 if (big_nums >= 2 or _RATE_NUM_RE.search(txt)) else 0.0
        out.append((num, txt, low, ptoks, big_nums, has_nums))
    try:
        weakref.finalize(doc, _PAGE_CACHE.pop, key, None)
        _PAGE_CACHE[key] = out
    except TypeError:
        pass
    return out


def _best_page_windows(doc: Any, doc_id: str, q_toks: set[str], cap_phrases: set[str],
                       num_cues: set[str], budget: int, *, max_wins: int = 2,
                       prefer_tables: bool = False) -> list[tuple[int, int, str]]:
    """Non-TOC page-window scorer for periodic filings, amendments & missed headings ($0)."""
    pages = _cached_pages(doc)
    if not pages:
        return []
    scored: list[tuple[float, float, int, str]] = []  # (gen_sc, tab_sc, pnum, txt)
    for num, txt, low, ptoks, big_nums, has_nums in pages:
        overlap = len(ptoks & q_toks)
        phrase_hits = sum(5.0 for ph in cap_phrases if len(ph) >= 5 and ph in low)
        num_hits = sum(5.0 for nc in num_cues if nc in low)
        gen_sc = overlap * 2.0 + phrase_hits + num_hits + has_nums
        # Tabular financial score: dense formatted numbers + query overlap (balance sheets / debt schedules)
        tab_sc = (overlap * 2.5 + phrase_hits + num_hits + min(big_nums, 25) * 0.8) if big_nums >= 6 else 0.0
        if gen_sc >= 4.0 or tab_sc >= 12.0:
            scored.append((gen_sc, tab_sc, num, txt))
    if not scored:
        return []
    picks: list[tuple[float, int, str]] = []
    seen_p: set[int] = set()
    if prefer_tables and max_wins >= 2:
        by_tab = sorted(scored, key=lambda x: (-x[1], x[2]))
        if by_tab and by_tab[0][1] >= 12.0:
            _g, ts, pn, tx = by_tab[0]
            picks.append((ts, pn, tx))
            seen_p.add(pn)
    for gs, _ts, pn, tx in sorted(scored, key=lambda x: (-x[0], x[2])):
        if len(picks) >= max_wins:
            break
        if pn not in seen_p:
            picks.append((gs, pn, tx))
            seen_p.add(pn)
    out: list[tuple[int, int, str]] = []
    per = max(900, budget // max(1, len(picks)))
    for sc, num, txt in picks:
        if len(txt) <= per:
            out.append((int(sc), num, txt))
            continue
        low = txt.lower()
        step = max(120, per // 5)
        best_c, best_pos = -1.0, 0
        for off in range(0, max(1, len(txt) - per // 2), step):
            seg = low[off: off + per]
            w = set(_TOK_RE.findall(seg))
            bnums = len(re.findall(r"\b\d{1,3}(?:,\d{3})+\b", seg)) if prefer_tables else 0
            c = len(w & q_toks) * 2.5 + sum(6.0 for ph in cap_phrases if len(ph) >= 5 and ph in seg) \
                + sum(5.0 for nc in num_cues if nc in seg) + min(bnums, 12) * 0.6
            if c > best_c:
                best_c, best_pos = c, off
        lo = max(0, best_pos - 80)
        out.append((int(sc), num, txt[lo: lo + per]))
    return out


def _select_sections_for_query(
    idx: Mapping[str, Any],
    doc_map: Mapping[str, Any],
    q_toks: set[str],
    q_secs: set[str],
    cap_phrases: set[str],
    want_sids: set[str],
    active_boosts: Sequence[re.Pattern[str]],
    pinned_sids: Sequence[str] = (),
) -> tuple[list[tuple[float, dict[str, Any]]], dict[str, list[tuple[float, dict[str, Any]]]], list[tuple[float, dict[str, Any]]]]:
    pinned_set = {_norm_sid(w) for w in want_sids if _norm_sid(w)} | {_norm_sid(q) for q in q_secs if _norm_sid(q)}
    pinned_set |= {_norm_sid(p) for p in pinned_sids if _norm_sid(p)}
    pinned_bases = {_sid_base(p) for p in pinned_set}
    sec_by_doc: dict[str, list[tuple[float, dict[str, Any]]]] = {did: [] for did in doc_map}
    all_sec_hits: list[tuple[float, dict[str, Any]]] = []
    for s in idx.get("sections") or []:
        did = str(s.get("doc_id") or "")
        if did not in sec_by_doc:
            continue
        sid_l = str(s.get("section_id") or "").lower()
        t_l = str(s.get("title") or "").lower()
        cues_l = " ".join(str(c) for c in (s.get("cues") or [])).lower()
        stoks = set(_TOK_RE.findall(t_l + " " + cues_l))
        tok_overlap = len(stoks & q_toks)
        sc = 0.0
        if pinned_set and (_norm_sid(sid_l) in pinned_set or _sid_base(_norm_sid(sid_l)) in pinned_bases):
            # Explicit pin (section_ids arg or a Section X citation in the
            # query): always strong, even with zero token overlap (e.g. a
            # [Reserved] stub) and even when the same sid exists in
            # another doc (matches are score-ordered below).
            sc += 60.0
        sc += tok_overlap * 4.5
        for ph in cap_phrases:
            if len(ph) >= 5 and ph in t_l:
                sc += 12.0
        for t_rx in active_boosts:
            if t_rx.search(t_l):
                sc += 14.0
            elif t_rx.search(cues_l):
                sc += 6.0
        if s.get("cues"):
            sc += 2.0
        if sc >= 8.0:
            sec_by_doc[did].append((sc, s))
            all_sec_hits.append((sc, s))
    for did in sec_by_doc:
        sec_by_doc[did].sort(key=lambda x: (-x[0], -int(x[1].get("char_len") or 0)))
    all_sec_hits.sort(key=lambda x: (-x[0], -int(x[1].get("char_len") or 0)))

    # 1. Explicit pins first, in citation order, bypassing the per-doc
    # top-1 and extra-match caps below: "Section X.01, Section X.02, and
    # Section X.03" must pin all three, never crowd one out by score.
    selected: list[tuple[float, dict[str, Any]]] = []
    seen_skey: set[tuple[str, str]] = set()
    pinned_ordered = [_norm_sid(p) for p in pinned_sids if _norm_sid(p)] or sorted(pinned_set)
    for pin in pinned_ordered:
        pin_base = _sid_base(pin)
        for sc, s in all_sec_hits:
            sid_n = _norm_sid(str(s.get("section_id") or ""))
            if sid_n == pin or _sid_base(sid_n) == pin_base:
                key = (str(s.get("doc_id")), str(s.get("section_id")))
                if key not in seen_skey:
                    selected.append((max(sc, 60.0), s))
                    seen_skey.add(key)

    # 2. Top 1 strong section per legal doc, plus extra strong matches
    # (relative floor avoids noise dilution)
    for did in doc_map:
        for sc, s in sec_by_doc[did][:1]:
            key = (did, str(s.get("section_id")))
            if key not in seen_skey:
                selected.append((sc, s))
                seen_skey.add(key)
    extra_floor = 15.0
    cap_n = max(4 if len(active_boosts) >= 2 else 3, len(selected))
    for sc, s in all_sec_hits:
        if len(selected) >= cap_n:
            break
        key = (str(s.get("doc_id")), str(s.get("section_id")))
        if key not in seen_skey and sc >= extra_floor:
            selected.append((sc, s))
            seen_skey.add(key)
    return selected, sec_by_doc, all_sec_hits


CAPITAL_STRUCTURE_SLOT_MAX_CHARS = 1100

# Query-only gate for the dynamic capital-structure slot. Word-boundary
# aware: "footnotes"/"footnote" must not trip "notes", while "the notes",
# "notes payable" and "maturity extension" do trip.
_CAPITAL_GATE_RE = re.compile(
    r"(?i)(?<![\w-])(?:debt|leverage|tranches?|notes?|balance[-\s]sheet"
    r"|assets?|cnta|headroom|maturity)(?![\w-])")


def _cs_from_state(state: Any) -> Mapping[str, Any]:
    if state is None:
        return {}
    cs = (state.get("capital_structure") if isinstance(state, Mapping)
          else getattr(state, "capital_structure", None))
    return cs if isinstance(cs, Mapping) else {}


def _cs_fmt_amount(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def _render_capital_structure(cs: Mapping[str, Any],
                              max_chars: int) -> tuple[str, list[dict[str, Any]]]:
    """Render the <= ``max_chars`` '## Capital Structure' slot.

    Per doc/period group header carries the reconciliation status;
    each row line shows label, amount+currency, secured hint and
    entity group. Returns (text, included row dicts)."""
    if not isinstance(cs, Mapping) or not cs or max_chars <= 0:
        return "", []
    lines = ["## Capital Structure"]
    included: list[dict[str, Any]] = []
    done = False
    for doc_id in sorted(cs, key=str):
        if done:
            break
        sched = cs[doc_id]
        if not isinstance(sched, Mapping):
            continue
        rows = [r for r in (sched.get("rows") or sched.get("tranches") or [])
                if isinstance(r, Mapping)]
        if not rows:
            continue
        recon_status: dict[str, str] = {}
        for rec in sched.get("reconciliations") or []:
            if isinstance(rec, Mapping):
                recon_status[str(rec.get("period") or "")] = str(rec.get("status") or "")
        groups: dict[str, list[Any]] = {}
        order: list[str] = []
        for r in rows:
            p = str(r.get("period") or "")
            if p not in groups:
                groups[p] = []
                order.append(p)
            groups[p].append(r)
        for period in order:
            if done:
                break
            status = recon_status.get(period, "")
            hdr = f"[{doc_id} | {period} | {status}]" if status else f"[{doc_id} | {period}]"
            if len("\n".join(lines + [hdr])) > max_chars:
                done = True
                break
            lines.append(hdr)
            for r in groups[period]:
                fields = [str(r.get("label") or "")]
                amt = " ".join(x for x in (_cs_fmt_amount(r.get("amount")),
                                           str(r.get("currency") or "")) if x)
                if amt:
                    fields.append(amt)
                hint = str(r.get("secured_hint") or "")
                if hint and hint != "unspecified":
                    fields.append(hint)
                ent = str(r.get("entity_group") or "")
                if ent:
                    fields.append(ent)
                line = "- " + " | ".join(f for f in fields if f)
                if len("\n".join(lines + [line])) > max_chars:
                    done = True
                    break
                lines.append(line)
                included.append({**dict(r), "doc_id": str(doc_id)})
    if not included:
        return "", []
    return "\n".join(lines)[:max_chars], included


def _weighted_slots(weights: Sequence[float], total_budget: int, min_slot: int) -> list[int]:
    if not weights:
        return []
    n = len(weights)
    if n == 1:
        return [total_budget]
    w_sum = sum(max(1.0, w) for w in weights)
    raw = [max(min_slot, int(total_budget * (max(1.0, w) / w_sum))) for w in weights]
    cur = sum(raw)
    if cur > total_budget:
        scale = total_budget / float(cur)
        raw = [max(220, int(r * scale)) for r in raw]
    return raw


def _legal_doc_headers(doc_map: Mapping[str, Any], idx: Mapping[str, Any],
                       max_chars: int = 480) -> str:
    """Compact page-1 cover snippet per structured-section doc ($0).

    Instrument title, aggregate principal, coupon, and maturity frequently live
    only on page 1 before Section 1.01; keeping one bounded header line per
    legal doc ensures cover terms stay grounded inside the <=6k packet."""
    legal_dids = {str(s.get("doc_id") or "") for s in (idx.get("sections") or ())
                  if str(s.get("doc_id") or "") in doc_map}
    if not legal_dids:
        return ""
    lines = ["## Document Headers"]
    per_doc = max(140, (max_chars - 24) // max(1, len(legal_dids)))
    for did in sorted(legal_dids):
        doc = doc_map.get(did)
        pages = getattr(doc, "pages", None) or []
        if not pages:
            continue
        p1 = _norm_ws(str(getattr(pages[0], "text", "") or ""))
        if not p1:
            continue
        toc_i = re.search(r"(?i)\btable\s+of\s+contents\b", p1)
        if toc_i and toc_i.start() >= 60:
            p1 = p1[:toc_i.start()].strip()
        lines.append(f"[{did} p.1] {p1[:per_doc]}")
    return "\n".join(lines)[:max_chars] if len(lines) > 1 else ""


def _assemble_packet_parts(
    *, ov_text: str, cs_text: str, stmt_text: str,
    sec_blocks: Sequence[str], def_blocks: Sequence[str],
    sec_budget: int, def_budget: int, budget: int, norm_lens: str | None,
    hdr_text: str = "",
) -> str:
    sec_str = ("## Operative Sections\n" + "\n\n".join(sec_blocks))[:max(200, sec_budget)] if sec_blocks else ""
    def_str = ("## Referenced Definitions\n" + "\n".join(def_blocks))[:max(200, def_budget)] if def_blocks else ""
    if norm_lens == "finance":
        ordered = [cs_text, stmt_text, hdr_text, ov_text, sec_str, def_str]
    elif norm_lens == "legal":
        ordered = [hdr_text, ov_text, sec_str, def_str]
    else:
        ordered = [hdr_text, ov_text, cs_text, stmt_text, sec_str, def_str]
    return "\n\n".join(p for p in ordered if p)[:budget]


def _add_pinned_fallbacks(
    selected_scored: list[tuple[float, dict[str, Any]]],
    pinned_sids: Sequence[str],
    doc_map: Mapping[str, Any],
) -> list[tuple[float, dict[str, Any]]]:
    """Recover pinned sections the heading index missed, in citation order."""
    covered = {_sid_base(_norm_sid(str(s.get("section_id") or "")))
               for _sc, s in selected_scored}
    fallback: list[tuple[float, dict[str, Any]]] = []
    for pin in pinned_sids:
        if _sid_base(pin) in covered:
            continue
        for did, doc in doc_map.items():
            got = _pinned_span_text(doc, pin)
            if got is None:
                continue
            pg, txt = got
            sid_disp = f"Article {pin[8:].upper()}" if pin.startswith("article ") else pin
            fallback.append((70.0, {
                "doc_id": did, "section_id": sid_disp, "title": "",
                "page_start": pg, "page_end": pg, "char_len": len(txt), "cues": [],
            }))
    if not fallback:
        return selected_scored
    merged = fallback + selected_scored
    rank = {_sid_base(p): i for i, p in enumerate(pinned_sids)}

    def _key(item: tuple[float, dict[str, Any]]) -> int:
        return rank.get(_sid_base(_norm_sid(str(item[1].get("section_id") or ""))), 1 << 30)

    front = sorted((it for it in merged if _key(it) < (1 << 30)), key=_key)
    return front + [it for it in merged if _key(it) >= (1 << 30)]


def pack_query_context(docs: Any, query: str, *,
                       doc_index: Mapping[str, Any] | None = None,
                       state: Any = None,
                       section_ids: Sequence[str] | None = None,
                       terms: Sequence[str] | None = None,
                       max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
                       lens: str | None = None) -> dict[str, Any]:
    """Build a surgical <= ``max_chars`` transitive-closure packet at $0.

    Optional ``lens`` ('finance' | 'legal') tunes slot budgets and ordering:
    'finance' always surfaces capital structure + statement rows first;
    'legal' drops tabular slots so 100% of budget goes to overrides,
    operative sections, and referenced definitions.
    """
    norm_lens = normalize_lens(lens)
    budget = max(800, int(max_chars or DEFAULT_CONTEXT_MAX_CHARS))
    entries, _given = _doss_normalize_docs(docs, None)
    doc_map = {did: d for did, d, _r in entries}
    stmts = None
    if state is not None:
        stmts = state.get("statements") if isinstance(state, Mapping) else getattr(state, "statements", None)
    idx = dict(doc_index) if isinstance(doc_index, Mapping) and doc_index else None
    if idx is None and state is not None:
        st_idx = state.get("doc_index") if isinstance(state, Mapping) else getattr(state, "doc_index", None)
        if isinstance(st_idx, Mapping) and st_idx:
            idx = dict(st_idx)
    if idx is None or not (set((idx.get("docs") or {}).keys()) & set(doc_map.keys())):
        idx = build_doc_index(docs, statements=stmts)

    cs_gate = (norm_lens == "finance") or (norm_lens is None and bool(_CAPITAL_GATE_RE.search(query or "")))
    cs_text, cs_rows = "", []
    if cs_gate:
        raw_cs_cap = 1800 if norm_lens == "finance" else CAPITAL_STRUCTURE_SLOT_MAX_CHARS
        cs_cap = min(raw_cs_cap, max(200, budget - 400))
        cs_text, cs_rows = _render_capital_structure(_cs_from_state(state), cs_cap)

    q_toks, q_secs, cap_phrases, num_cues = _query_terms(query)
    # Pins = explicit section_ids arg + every Section X citation in the
    # query text itself, normalized ('Section X.YY' -> 'x.yy'), in order.
    pinned_sids = _explicit_section_refs(query, section_ids)
    want_sids = set(pinned_sids)
    want_terms = {str(t).strip().lower() for t in (terms or ()) if str(t).strip()}
    active_boosts = [t_rx for q_rx, t_rx in _CONCEPT_TITLE_BOOSTS if q_rx.search(query or "")]
    if norm_lens == "legal":
        active_boosts.append(_LEGAL_LENS_TITLE_RE)
    elif norm_lens == "finance":
        active_boosts.append(_FINANCE_LENS_TITLE_RE)

    # 1. Score & select operative sections across all legal docs
    selected_scored, sec_by_doc, all_sec_hits = _select_sections_for_query(
        idx, doc_map, q_toks, q_secs, cap_phrases, want_sids, active_boosts,
        pinned_sids=pinned_sids)
    selected_secs = [s for _sc, s in selected_scored]

    # 1b. Pinned sections the heading index missed entirely (unusual
    # heading shapes): recover them verbatim from raw pages so an
    # explicit citation is never silently dropped.
    selected_scored = _add_pinned_fallbacks(selected_scored, pinned_sids, doc_map)
    selected_secs = [s for _sc, s in selected_scored]

    # 2. Gather matching overrides (cross-doc amendments or explicit operative section overrides — skip boilerplate schedules)
    sel_sids = {str(s.get("section_id") or "").split("(")[0].lower() for s in selected_secs} | q_secs
    ov_blocks: list[str] = []
    ov_meta: list[dict[str, Any]] = []
    ov_max = 6 if norm_lens == "legal" else 4
    for ov in idx.get("overrides") or []:
        if str(ov.get("source_doc") or "") not in doc_map:
            continue
        ts = str(ov.get("target_section") or "").split("(")[0].lower()
        ex_l = str(ov.get("excerpt") or "").lower()
        is_cross = bool(ov.get("source_doc") and ov.get("target_doc") and ov.get("source_doc") != ov.get("target_doc"))
        is_numeric_sec = bool(re.match(r"^\d+\.\d+", ts))
        if (is_cross and (ts in sel_sids or len(set(_TOK_RE.findall(ex_l)) & q_toks) >= 2)) or (is_numeric_sec and ts in sel_sids):
            ov_meta.append(ov)
            ov_blocks.append(
                f"- [{ov.get('source_doc')} p.{ov.get('page')} -> {ov.get('target_doc')} §{ov.get('target_section')}] "
                f"{ov.get('excerpt', '')}")
            if len(ov_blocks) >= ov_max:
                break

    # 3. Materialize operative section spans + non-TOC page windows for periodic/uncovered docs
    pre_sec_units: list[tuple[float, str, str, bool]] = []  # (score, header, text, should_prune)
    combined_sec_text = ""
    for sc, s in selected_scored:
        did = str(s.get("doc_id") or "")
        doc = doc_map.get(did)
        if doc is None:
            continue
        raw_span = _page_span_text(doc, int(s.get("page_start") or 1), int(s.get("page_end") or 1),
                                   str(s.get("section_id") or ""), str(s.get("title") or ""),
                                   char_len=int(s.get("char_len") or 0))
        hdr = f"[{did} §{s.get('section_id')} {s.get('title', '')} p.{s.get('page_start')}]"
        pre_sec_units.append((sc, hdr, raw_span, True))
        combined_sec_text += "\n" + raw_span

    covered_docs = {str(s.get("doc_id")) for s in selected_secs}
    n_uncovered = sum(1 for did in doc_map if did not in covered_docs)
    for did, doc in doc_map.items():
        top_sc = sec_by_doc[did][0][0] if sec_by_doc[did] else 0.0
        has_legal_secs = any(str(s.get("doc_id")) == did for s in (idx.get("sections") or ()))
        is_small = len(getattr(doc, "pages", ()) or ()) <= 40
        if did not in covered_docs or (top_sc < 18.0) or (is_small and top_sc < 25.0):
            win_budget = max(1800, (budget - 400) // max(1, n_uncovered)) if not selected_secs else 2200
            for wsc, pnum, win in _best_page_windows(
                    doc, did, q_toks, cap_phrases, num_cues,
                    budget=win_budget, max_wins=(2 if (not has_legal_secs or is_small) else 1),
                    prefer_tables=(not has_legal_secs and norm_lens != "legal")):
                pre_sec_units.append((max(14.0, float(wsc)), f"[{did} p.{pnum}]", win, False))
                combined_sec_text += "\n" + win

    # 4. Score formulaic definitions across ALL docs; drop weak noise when top match is strong
    ref_hay = (query + "\n" + combined_sec_text).lower()
    def_hits: list[tuple[float, dict[str, Any]]] = []
    for d in idx.get("definitions") or []:
        if str(d.get("doc_id") or "") not in doc_map:
            continue
        term = str(d.get("term") or "")
        tlow = term.lower()
        if len(tlow) < 3:
            continue
        sc = 0.0
        if tlow in want_terms:
            sc += 60.0
        if tlow in query.lower():
            sc += 42.0
        if tlow in ref_hay:
            sc += 16.0
        dtoks = set(_TOK_RE.findall(tlow + " " + str(d.get("excerpt") or "").lower()))
        sc += len(dtoks & q_toks) * 2.5
        if sc >= 14.0:
            def_hits.append((sc, d))
    def_hits.sort(key=lambda x: (-x[0], -len(str(x[1].get("term") or ""))))
    top_def_sc = def_hits[0][0] if def_hits else 0.0
    def_floor = top_def_sc * 0.48 if top_def_sc >= 38.0 else 14.0
    picked_defs: list[tuple[float, dict[str, Any]]] = []
    seen_dkey: set[tuple[str, str]] = set()
    def_max = 6 if norm_lens == "legal" else 4
    for sc, d in def_hits:
        if sc < def_floor and len(picked_defs) >= 1:
            break
        dkey = (str(d.get("doc_id")), str(d.get("term")).lower())
        if dkey not in seen_dkey:
            picked_defs.append((sc, d))
            seen_dkey.add(dkey)
        if len(picked_defs) >= def_max:
            break

    # 5. Matching statement & debt-schedule rows (skipped under legal lens; deduplicated when cs_text covers the doc)
    stmt_lines: list[str] = []
    stmt_rows_meta: list[dict[str, Any]] = []
    if norm_lens != "legal":
        cs_doc_ids = {str(r.get("doc_id") or "") for r in cs_rows}
        stmt_row_max = 16 if norm_lens == "finance" else 12
        for tbl in idx.get("debt_tables") or []:
            if str(tbl.get("doc_id") or "") not in doc_map:
                continue
            stype = str(tbl.get("statement_type") or "")
            if cs_doc_ids and str(tbl.get("doc_id") or "") in cs_doc_ids and stype in ("debt_schedule", "debt_maturity"):
                continue
            t_head = f"{stype} {tbl.get('title', '')}".lower()
            for r in tbl.get("rows") or []:
                rk = str(r.get("row") or "")
                rtoks = set(_TOK_RE.findall(rk.lower() + " " + t_head))
                if len(rtoks & q_toks) >= 1 or stype in ("balance_sheet", "debt_maturity"):
                    stmt_rows_meta.append({"doc_id": tbl.get("doc_id"), **r})
                    stmt_lines.append(f"- [{tbl.get('doc_id')} {stype}] {rk} ({r.get('period')}): {r.get('value')}")
                    if len(stmt_lines) >= stmt_row_max:
                        break
            if len(stmt_lines) >= stmt_row_max:
                break

    # 6. Dynamic weighted budget allocation
    ov_frac = 0.24 if norm_lens == "legal" else (0.12 if norm_lens == "finance" else 0.20)
    ov_text = ("## Overrides\n" + "\n".join(ov_blocks))[: int(budget * ov_frac)] if ov_blocks else ""
    if norm_lens == "legal":
        stmt_text = ""
    elif norm_lens == "finance":
        stmt_text = ("## Bound Statement & Debt Rows\n" + "\n".join(stmt_lines))[: int(budget * 0.24)] if stmt_lines else ""
    else:
        stmt_frac = 0.08 if cs_text else 0.18
        stmt_text = ("## Bound Statement & Debt Rows\n" + "\n".join(stmt_lines))[: int(budget * stmt_frac)] if stmt_lines else ""
    hdr_text = _legal_doc_headers(doc_map, idx, max_chars=min(480, int(budget * 0.10)))
    rem = max(600, budget - len(hdr_text) - len(ov_text) - len(stmt_text) - len(cs_text) - 80)
    top_sec_sc = all_sec_hits[0][0] if all_sec_hits else 0.0
    if picked_defs:
        if top_def_sc >= 38.0 and top_sec_sc < 20.0:
            def_share = 0.72
        elif top_def_sc >= 38.0:
            def_share = 0.42
        else:
            def_share = 0.30
        def_budget = int(rem * def_share)
        sec_budget = rem - def_budget
    else:
        def_budget = 0
        sec_budget = rem

    sec_blocks: list[str] = []
    if pre_sec_units:
        sec_slots = _weighted_slots([u[0] for u in pre_sec_units], max(300, sec_budget - 40), min_slot=420)
        for (_sc, hdr, raw_text, should_prune), slot in zip(pre_sec_units, sec_slots):
            body = _prune_operative_text(raw_text, q_toks, slot, cap_phrases, num_cues) if should_prune else raw_text[:slot]
            sec_blocks.append(f"{hdr}\n{body}")

    def_blocks: list[str] = []
    resolved_defs: list[str] = []
    if picked_defs:
        def_slots = _weighted_slots([sc for sc, _d in picked_defs], max(300, def_budget - 40), min_slot=380)
        for (_sc, d), slot in zip(picked_defs, def_slots):
            did = str(d.get("doc_id") or "")
            term = str(d.get("term") or "")
            pg = int(d.get("page") or 1)
            doc = doc_map.get(did)
            raw_def = _def_span_text(doc, pg, term) if doc is not None else str(d.get("excerpt") or "")
            snippet = _prune_operative_text(raw_def, q_toks, max(300, slot - 40), cap_phrases, num_cues)
            def_blocks.append(f"- [{did} p.{pg}] {term}: {snippet}")
            resolved_defs.append(term)

    text = _assemble_packet_parts(
        ov_text=ov_text, cs_text=cs_text, stmt_text=stmt_text,
        sec_blocks=sec_blocks, def_blocks=def_blocks,
        sec_budget=sec_budget, def_budget=def_budget,
        budget=budget, norm_lens=norm_lens,
        hdr_text=hdr_text,
    )
    low_conf = (top_sec_sc < 10.0 and top_def_sc < 18.0 and not sec_blocks)
    res: dict[str, Any] = {
        "text": text,
        "char_len": len(text),
        "selected_sections": [{"doc_id": s.get("doc_id"), "section_id": s.get("section_id"),
                               "title": s.get("title"), "page_start": s.get("page_start")}
                              for s in selected_secs],
        "resolved_definitions": resolved_defs,
        "overrides": ov_meta,
        "statement_rows": stmt_rows_meta,
        "capital_structure": cs_rows,
        "low_confidence": low_conf,
    }
    if norm_lens is not None:
        res["lens"] = norm_lens
    return res
