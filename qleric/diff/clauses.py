"""Covenant-delta locator and capacity diff (split from qleric/temporal.py; see qleric/temporal/__init__.py)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .. import grounding
from ..ingest.types import Document
from ..layout.graph import _canon_bare, _canon_nid
from ..layout.tree import build_tree, iter_nodes
from ..corpus.patches import _extract_section_patches

from ..temporal.validity import _coerce_corpus, _extract_numerics, _head_verbatim, _jaccard, _norm_text, _num_close, _num_context, _num_norm, _patch_mapped_diffs, _scan_dates, _section_map, _sentence_for_span, _sentences, _suspension_targets, _tok_set, extract_validity, polarity
from .terms import _dt_atoms, _dt_bounds, _dt_remap_ref, _dt_renumber_map, _dt_title_key
# ---------------------------------------------------------------------------
# Covenant-delta locator (Leg 46.1, $0)
# ---------------------------------------------------------------------------
#
# Walks one instrument chain (base -> amendment -> ... -> amendment) and
# isolates only the clauses whose operative content changed: numeric caps,
# ratio thresholds, basket structures (operators / exclusions / enumerated
# items / formulas / cross-refs), temporal windows, or deontic polarity.
# Everything is deterministic text/atom comparison over the helpers above
# plus exact-locate grounding -- no model calls, no query input.

_COV_ENUM_RE = re.compile(r"\(([A-Za-z]{1,3}|\d{1,2})\)\s")
_COV_CATEGORY_ORDER = (
    "numeric_cap", "ratio_threshold", "basket_structure",
    "temporal_window", "polarity_flip",
)


def _dc_substantive_span(span: str) -> bool:
    """True when a struck span carries operative substance.

    Punctuation-only or very short spans (pkg02 meta carries "," and
    "or" fragments) must never be global-subbed: they would strip every
    comma / "or" substring in the document ("Borrower" -> "B rower").
    Substantive = digit-bearing or at least 4 alphanumeric chars.
    """
    s = span or ""
    return any(ch.isdigit() for ch in s) or sum(ch.isalnum() for ch in s) >= 4


def _dc_struck_texts(doc: Any) -> list[str]:
    """Substantive struck span texts on ``doc.meta['struck_spans']``.

    Non-substantive fragments (","/"or") are filtered at the source:
    every consumer (strip/ranges/redline pairing and the mini-doc meta
    copy feeding ``compile_from_docs``) must never see them, since a
    bbox=None copy poisons downstream struck-verbatim checks.
    """
    meta = getattr(doc, "meta", None) or {}
    spans = meta.get("struck_spans") if isinstance(meta, Mapping) else None
    out: list[str] = []
    for s in spans or ():
        if isinstance(s, Mapping) and isinstance(s.get("text"), str) and s["text"].strip():
            if _dc_substantive_span(s["text"]):
                out.append(s["text"])
        elif isinstance(s, str) and s.strip():
            if _dc_substantive_span(s):
                out.append(s)
    return out


def _dc_struck_pattern(span: str) -> str:
    return r"(?<!\w)" + r"\s+".join(re.escape(t) for t in span.split()) + r"(?!\w)"


def _dc_struck_ranges(text: str, spans: Sequence[str]) -> list[tuple[int, int]]:
    """Char ranges of substantive struck spans (whitespace-tolerant,
    word-boundary matched)."""
    ranges: list[tuple[int, int]] = []
    body = text or ""
    for span in spans or ():
        if not _dc_substantive_span(span):
            continue
        pat = _dc_struck_pattern(span)
        if pat:
            ranges.extend(m.span() for m in re.finditer(pat, body))
    return ranges


def _dc_strip_struck(text: str, doc: Any) -> str:
    """``text`` minus substantive struck spans (operative-text view)."""
    out = text or ""
    for span in _dc_struck_texts(doc):
        if not _dc_substantive_span(span):
            continue
        pat = _dc_struck_pattern(span)
        if pat:
            out = re.sub(pat, " ", out)
    return re.sub(r"\s+", " ", out).strip() if out != (text or "") else out


def _cov_enum_count(text: str) -> int:
    """Distinct enumerated-item markers ``(a)``/``(1)``/... in clause text."""
    return len({m.group(1).lower() for m in _COV_ENUM_RE.finditer(text or "")})


_COV_SPLIT_RE = re.compile(
    r"(?m)^[ \t]*(?:"
    r"[“\"'](?P<defname>[A-Z][A-Za-z0-9 /&\-]{2,60}?)[”\"']\s+"
    r"(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to)\b"
    r"|(?P<item>Item\s+\d+\.\d+)\b[^\n]{0,80}"
    r"|(?P<art>(?:ARTICLE|Article|Section|Sec\.)\s+[\dIVXLC]+\b[^\n]{0,80})"
    r")"
)


def _cov_split_long_text(text: str) -> list[tuple[str | None, str]]:
    """Split a giant container text at definition/item/section headings.

    Returns ``[(None, preamble), (sub_id, chunk), ...]`` where sub_id is
    the definition term or Item/Section heading (stable across docs).
    Only fires on texts over 3000 chars with at least one interior
    heading; otherwise returns the whole text as the preamble chunk.
    """
    body = text or ""
    if len(body) <= 3000:
        return [(None, body)]
    heads: list[tuple[int, str]] = []
    for m in _COV_SPLIT_RE.finditer(body):
        if m.start() <= 10:
            continue
        lab = (m.group("defname") or m.group("item") or m.group("art") or "").strip()
        lab = " ".join(lab.split()).rstrip(" .:")
        if lab:
            heads.append((m.start(), lab))
    if not heads:
        return [(None, body)]
    out: list[tuple[str | None, str]] = [(None, body[:heads[0][0]])]
    for i, (pos, lab) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(body)
        out.append((lab, body[pos:end]))
    return out


def _cov_body_norm(text: str) -> str:
    """Normalized body under the heading line (heading carries the number)."""
    lines = (text or "").splitlines()
    if len(lines) > 1:
        body = _norm_text("\n".join(lines[1:]))
        if body:
            return body
    return _norm_text(text or "")


def _cov_located(doc: Document | None, verbatim: str) -> bool:
    return bool(
        doc is not None and verbatim
        and grounding.locate(verbatim, doc.pages, exact=True) is not None
    )


def _cov_cite(doc: Document | None, text: str, start: int, end: int) -> str:
    sent = _sentence_for_span(text or "", start, end)
    return sent if _cov_located(doc, sent) else ""


def _cov_bound_deltas(
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    patch_doc: Document | None = None,
) -> list[dict[str, Any]]:
    """Aligned bound changes (money/percent/count/ratio/spelled) w/ cites.

    Bounds come from :func:`_dt_bounds` (superset of ``_extract_numerics``:
    ratio ``4.00x``/``4:1`` and spelled-out figures included, scale-folded).
    Entries whose sentence citation does not locate exactly are dropped,
    mirroring :func:`_numeric_diff`.
    """
    olds = _dt_bounds(old_text or "")
    news = _dt_bounds(new_text or "")
    out: list[dict[str, Any]] = []

    def _cite_fallback(doc: Document | None, b: dict[str, Any]) -> str:
        """Sentence containing the bound value in the ORIGINAL doc text.

        Struck-redline clauses: the stripped-text sentence does not
        locate in the page (struck run interspersed), but the original
        sentence containing the inserted amount does.
        """
        if doc is None or not b:
            return ""
        needles: list[str] = []
        val = b.get("value")
        if isinstance(val, (int, float)):
            needles.append(f"{float(val):,.0f}" if float(val).is_integer() else str(val))
        raw = re.sub(r"[$\s]", "", str(b.get("raw") or ""))
        if raw and raw not in needles:
            needles.append(raw)
        full = "\n".join(p.text or "" for p in doc.pages)
        for sent in _sentences(full):
            if any(n and n in sent for n in needles) \
                    and grounding.locate(sent, doc.pages, exact=True):
                return sent
        return ""

    def _cite_new(n: dict[str, Any]) -> str:
        return _cov_cite(new_doc, new_text, n["start"], n["end"]) or (
            _cov_cite(patch_doc, new_text, n["start"], n["end"])
            if patch_doc is not None else ""
        ) or _cite_fallback(new_doc, n) or _cite_fallback(patch_doc, n)

    def _emit(change, o, n, o_cite, n_cite):
        delta = rel = None
        if o is not None and n is not None:
            delta = float(n["value"]) - float(o["value"])
            rel = delta / abs(float(o["value"])) if float(o["value"]) else None
        out.append({
            "unit": (n or o).get("unit") or "",
            "change": change,
            "old_raw": o.get("raw") if o else None,
            "new_raw": n.get("raw") if n else None,
            "old_value": float(o["value"]) if o else None,
            "new_value": float(n["value"]) if n else None,
            "delta": delta,
            "rel_delta": rel,
            "currency": (n or o).get("currency") or (o or n).get("currency"),
            "operator_old": o.get("operator") if o else None,
            "operator_new": n.get("operator") if n else None,
            "old_verbatim": o_cite,
            "new_verbatim": n_cite,
        })

    by_unit_old: dict[str, list[dict[str, Any]]] = {}
    by_unit_new: dict[str, list[dict[str, Any]]] = {}
    for b in olds:
        by_unit_old.setdefault(b["unit"], []).append(b)
    for b in news:
        by_unit_new.setdefault(b["unit"], []).append(b)
    for unit in sorted(set(by_unit_old) | set(by_unit_new)):
        rem_o: list[dict[str, Any]] = []
        avail_n = list(by_unit_new.get(unit, []))
        for o in by_unit_old.get(unit, []):
            hit = next(
                (n for n in avail_n
                 if _num_close(o, n) and (o.get("operator") or "") == (n.get("operator") or "")),
                None,
            )
            if hit is None:
                rem_o.append(o)
            else:
                avail_n.remove(hit)
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(old_text or "", o["start"], o["end"])
            best, best_sim = None, 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(new_text or "", n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            o_cite = _cov_cite(old_doc, old_text, o["start"], o["end"]) \
                or _cite_fallback(old_doc, o)
            n_cite = _cite_new(n)
            if o_cite and n_cite:
                _emit("modified", o, n, o_cite, n_cite)
        for o in rem_o:
            if id(o) in paired_o:
                continue
            o_cite = _cov_cite(old_doc, old_text, o["start"], o["end"]) \
                or _cite_fallback(old_doc, o)
            if o_cite:
                _emit("removed", o, None, o_cite, "")
        for n in still_n:
            n_cite = _cite_new(n)
            if n_cite:
                _emit("added", None, n, "", n_cite)
    return out


_AMEND_CUE_RE = re.compile(
    r"(?i)\bhereby\s+amended\b|\bamendment\s+no\.?\s*(?:\d|to\b)")
_FULL_REPLACEMENT_TITLE_RE = re.compile(
    r"(?i)^(?:[a-z]+\s+){0,2}amended\s+and\s+restated\s+(?:credit\s+)?agreement\.?$")


def _cov_full_replacement_header(text: str) -> bool:
    """True when doc_b presents as a standalone Amended & Restated agreement
    (pure title line, or the phrase up front with no amending cue). An
    'Amendment No. 1 TO ... AMENDED AND RESTATED ...' title is an amending
    instrument, never a full-replacement header."""
    for ln in (text or "").splitlines()[:60]:
        s = ln.strip()
        if s and _FULL_REPLACEMENT_TITLE_RE.match(s):
            return True
    head = " ".join((text or "")[:1500].lower().split())
    return ("amended and restated credit agreement" in head
            and not _AMEND_CUE_RE.search(head))


def _cov_is_suspension_only(doc: Any) -> bool:
    """Pure waiver/suspension instrument: operative suspension targets but
    no sections of its own. Such letters ride the patch hop (F-SL1): only
    named targets change, unmentioned sections stay unchanged instead of
    being deleted by a whole-doc walk."""
    try:
        return bool(_suspension_targets(doc)) and not _section_map(doc)
    except Exception:
        return False


def _cov_is_patch_amendment(text_b: str, n_old: int, n_new: int) -> bool:
    """PATCH_AMENDMENT classification (H2.1): doc_b carries amending-instrument
    cues, is short vs doc_a (<35% of its sections), and lacks a full-replacement
    header. In patch mode unmentioned doc_a sections stay unchanged; only
    explicit amend/insert/delete directive targets become deltas. Naive
    whole-doc walk on these instruments floods spurious deletions (SAIA
    344 deltas) and burns minutes in downstream compilation."""
    if n_old <= 0 or n_new < 0 or n_new >= 0.35 * n_old:
        return False
    if _cov_full_replacement_header(text_b or ""):
        return False
    return bool(_AMEND_CUE_RE.search(text_b or ""))


_COV_SEC_ID = r"[0-9]+(?:\.[0-9]+)*(?:\([A-Za-z0-9]{1,20}\))?"
_COV_MID = r"(?:(?!\.\s)[\s\S]){0,180}?"
_COV_SEC_AMEND_RE = re.compile(
    r"(?i)\bSection\s+(?P<sec>" + _COV_SEC_ID + r"|[IVXLC]+)(?=[\s(]|$)"
    r"(?P<mid>" + _COV_MID + r")\bis\s+hereby\s+(?:further\s+)?amended\b")
_COV_DEF_AMEND_RE = re.compile(
    r"(?i)\bThe\s+definitions?\s+of\s+"
    r"(?P<terms>(?:[“\"'][^”\"'\n]{1,80}[”\"']\s*(?:,\s*and\s+|and\s+)?)+)"
    r"\s+set\s+forth\s+in\s+Section\s+(?P<sec>" + _COV_SEC_ID + r")(?=[\s(]|$)"
    r"(?P<mid>" + _COV_MID + r")\b(?:is|are)\s+(?:each\s+)?hereby\s+amended\b")
_COV_DEF_OF_RE = re.compile(r"(?i)\bdefinition\s+of\s+[“\"'](?P<term>[^”\"']{1,80})[”\"']")
_COV_CLAUSE_OF_RE = re.compile(
    r"(?i)\bclause\s+(?P<lab>\((?:[A-Za-z]{1,3}|\d{1,2})\)(?:\([A-Za-z0-9]{1,4}\))?)")
_COV_AS_FOLLOWS_RE = re.compile(r"(?i)\bas\s+follows\s*:?")
# Amendment-article end: a numbered/capitalized article heading line followed
# by a fresh operative sentence (structural shape only, no domain vocabulary).
_COV_ARTICLE_END_RE = re.compile(
    r"(?im)^[ \t]*(?:\d+\.\s+)?[A-Z][A-Za-z ]{2,48}\.\s+"
    r"(?:The|This|Each|Upon|\([a-z]{1,3}\))\b|\[Signature|IN\s+WITNESS\s+WHEREOF")
_COV_QUOTED_RE = re.compile(r"[“\"']([^”\"']{1,80})[”\"']")


def _cov_sentence_end(text: str, start: int) -> int:
    m = re.search(r"\.(?:\s+|$)", (text or "")[start:])
    return start + m.end() if m else len(text or "")


def _cov_strip_outer_quotes(body: str) -> str:
    s = (body or "").strip()
    core = s.rstrip()
    if core and core[-1] in ".,":
        core = core[:-1].rstrip()
    if len(core) > 2 and core[0] in "“\"" and core[-1] in "”\"":
        return core[1:-1].strip()
    return s


def _cov_amendment_directives(text: str) -> list[dict[str, Any]]:
    """Explicit amendment directives from amending-instrument text (H2.1).

    Covers the shapes real standalone amendments use (none matched the
    legacy section-patch extractor): ``Section X ... is hereby amended to
    amend and restate clause (vi) thereof ... as follows:``, ``Section X
    ... is hereby amended and restated in its entirety as follows:``,
    definition restatements (``The definition(s) of "T" set forth in
    Section 1.01 ... hereby amended ... as follows:`` / ``by amending and
    restating the definition of "T" to read as follows:``), ``by inserting
    ... the following new definitions:``, ``by deleting the definition of
    "T".``, and delete-reference/substitute sentences. Each directive:
    ``{op: replace|insert|delete_definition, section_id, term, terms,
    clause, new_text, verbatim, start}``; ``verbatim`` is the header
    through ``as follows:`` (or the full sentence), whitespace-collapsed.
    """
    full = text or ""
    if not full:
        return []
    headers: list[dict[str, Any]] = []
    for m in _COV_SEC_AMEND_RE.finditer(full):
        headers.append({"start": m.start(), "anchor_end": m.end(),
                        "sec": m.group("sec"), "mid": m.group("mid"), "terms": []})
    for m in _COV_DEF_AMEND_RE.finditer(full):
        headers.append({"start": m.start(), "anchor_end": m.end(),
                        "sec": m.group("sec"), "mid": m.group("mid"),
                        "terms": _COV_QUOTED_RE.findall(m.group("terms"))})
    headers.sort(key=lambda h: h["start"])
    deduped: list[dict[str, Any]] = []
    for h in headers:
        if deduped and h["start"] < deduped[-1]["anchor_end"]:
            continue
        deduped.append(h)
    headers = deduped
    starts = [h["start"] for h in headers]
    out: list[dict[str, Any]] = []
    for idx, h in enumerate(headers):
        anchor_end = h["anchor_end"]
        window = full[anchor_end:anchor_end + 500]
        low = " ".join(window.lower().split())[:400]
        follows = _COV_AS_FOLLOWS_RE.search(window[:400])
        sent_end = _cov_sentence_end(full, anchor_end)
        term = (h["terms"][0] if h["terms"] else None)
        if term is None:
            dm = _COV_DEF_OF_RE.search(h["mid"] + " " + window[:300])
            term = dm.group("term").strip() if dm else None
        clause_m = _COV_CLAUSE_OF_RE.search(
            " ".join((h["mid"] + " " + window[:300]).split()))
        clause = clause_m.group("lab") if clause_m else None
        if clause is None:
            pm = re.search(r"\(([^)]+)\)$", h["sec"] or "")
            if pm:
                clause = f"({pm.group(1)})"
        if follows:
            body_start = anchor_end + follows.end()
            op = "insert" if ("insert" in low and "definition" in low) else "replace"
            body_end = len(full)
            for s in starts:
                if s > body_start:
                    body_end = min(body_end, s)
                    break
            em = _COV_ARTICLE_END_RE.search(full, body_start)
            if em:
                body_end = min(body_end, em.start())
            body = _cov_strip_outer_quotes(full[body_start:body_end])
            verbatim = " ".join(full[h["start"]:body_start].split())[:320]
        elif "deleting the definition" in low or "delete the definition" in low:
            op = "delete_definition"
            body = full[h["start"]:sent_end].strip()
            verbatim = " ".join(body.split())[:320]
            body = " ".join(body.split())
        elif "insert" in low:
            op = "insert"
            colon = window.find(":")
            if colon >= 0:
                body_start = anchor_end + colon + 1
                body_end = len(full)
                for s in starts:
                    if s > body_start:
                        body_end = min(body_end, s)
                        break
                em = _COV_ARTICLE_END_RE.search(full, body_start)
                if em:
                    body_end = min(body_end, em.start())
                body = _cov_strip_outer_quotes(full[body_start:body_end])
                verbatim = " ".join(full[h["start"]:body_start].split())[:320]
            else:
                body = full[h["start"]:sent_end].strip()
                verbatim = " ".join(full[h["start"]:sent_end].split())[:320]
        else:
            op = "replace"
            body = full[h["start"]:sent_end].strip()
            verbatim = " ".join(body.split())[:320]
            body = " ".join(body.split())
        base = {"op": op, "section_id": h["sec"], "term": term,
                "terms": list(h["terms"]), "clause": clause,
                "verbatim": verbatim, "start": h["start"]}
        # Multi-term restatement: split the body at each quoted term heading.
        terms = h["terms"]
        if len(terms) > 1 and body:
            bounds: list[tuple[str, int]] = []
            for t in terms:
                tm = re.search(r"[“\"']\s*" + re.escape(t) + r"\s*[”\"']", body, re.I)
                if tm:
                    bounds.append((t, tm.start()))
            if len(bounds) == len(terms):
                bounds.sort(key=lambda b: b[1])
                for bi, (t, bs) in enumerate(bounds):
                    be = bounds[bi + 1][1] if bi + 1 < len(bounds) else len(body)
                    out.append({**base, "term": t, "new_text": body[bs:be].strip()})
                continue
        out.append({**base, "new_text": body})
    return out


def _cov_clause_segment(text: str, label: str) -> str:
    """Old-section slice starting at a line-start clause marker like ``(vi)``
    (to the next sibling clause marker); full text when absent. Narrows a
    clause-level restatement compare so sibling clauses' bounds are not
    reported as removed."""
    body = text or ""
    if not body or not label:
        return body
    m = re.search(r"(?m)^[ \t]*" + re.escape(label) + r"(?=[\s(])", body)
    if not m:
        return body
    nxt = re.search(r"(?m)^[ \t]*\([a-z]{1,3}\)(?:\([A-Za-z0-9]{1,4}\))?\s", body[m.end():])
    end = m.end() + nxt.start() if nxt else len(body)
    seg = body[m.start():end].strip()
    return seg or body


def _cov_locate_directive_verb(directive: Mapping[str, Any], doc: Any) -> tuple[str | None, int | None]:
    """First locatable verbatim candidate (header, then first body sentence)."""
    cands: list[str] = []
    verb = " ".join(str(directive.get("verbatim") or "").split())
    if verb:
        cands.append(verb[:320])
    for sent in _sentences(directive.get("new_text") or ""):
        c = " ".join(sent.split())
        if len(c) >= 8:
            cands.append(c[:320])
            break
    for cand in cands:
        loc = grounding.locate(cand, doc.pages, exact=True) if doc is not None else None
        if loc:
            return cand, int(loc["page_number"])
    return None, None


def _cov_strip_patch_preamble(text: str) -> str:
    """Operative replacement body after ``... replaced to read as follows:``.

    The preamble itself (target label + delete/replace verbs) is addressing
    machinery, not operative text: counting its self-reference or suspension
    shape as a clause change would flag every patch.
    """
    m = re.search(r"\bas follows:?\s*", text or "", re.I)
    if m and m.start() < 240:
        return (text or "")[m.end():].strip() or (text or "")
    return text or ""


def _cov_structure(
    old_text: str, new_text: str, renumber: dict[str, str],
    self_tokens: Sequence[str] = (),
) -> tuple[bool, dict[str, Any]]:
    ao, an = _dt_atoms(old_text or ""), _dt_atoms(new_text or "")
    self_set = (
        {t.lower().rstrip(".") for t in self_tokens if t}
        | {_canon_nid(t).lower() for t in self_tokens if t}
        | {_canon_bare(t).lower() for t in self_tokens if t}
    )

    def _keep(ref: str) -> bool:
        return ref.rsplit(" ", 1)[-1].lower().rstrip(".") not in self_set

    cross_o = (
        {_dt_remap_ref(r, renumber) for r in ao["crossrefs"]}
        if renumber else set(ao["crossrefs"])
    )
    cross_n = set(an["crossrefs"])
    cross_o = {r for r in cross_o if _keep(r)}
    cross_n = {r for r in cross_n if _keep(r)}
    forms_o = [{"operator": f["operator"], "values": list(f["values"])} for f in ao["formulas"]]
    forms_n = [{"operator": f["operator"], "values": list(f["values"])} for f in an["formulas"]]
    enum_o, enum_n = _cov_enum_count(old_text or ""), _cov_enum_count(new_text or "")
    changed = bool(
        ao["operators"] != an["operators"]
        or ao["exclusion_count"] != an["exclusion_count"]
        or enum_o != enum_n
        or forms_o != forms_n
        or cross_o != cross_n
    )
    return changed, {
        "operators_old": list(ao["operators"]),
        "operators_new": list(an["operators"]),
        "exclusion_count_old": ao["exclusion_count"],
        "exclusion_count_new": an["exclusion_count"],
        "enum_count_old": enum_o,
        "enum_count_new": enum_n,
        "formulas_old": forms_o,
        "formulas_new": forms_n,
        "crossrefs_added": sorted(cross_n - cross_o),
        "crossrefs_removed": sorted(cross_o - cross_n),
    }


def _cov_section_validity(
    doc_id: str, text: str, fallback: str | None,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Clause-local validity: section text only, no instrument-header bleed.

    ``extract_validity`` on the real doc lets header cues (``through`` dates
    or suspension shapes anywhere on page 1) leak into every clause of a
    short patch instrument. A pageless surrogate doc makes the section text
    the only cue source; ``valid_from`` still falls back to the instrument
    date but callers never compare it.
    """
    return extract_validity(
        Document(format="TXT", pages=[]), doc_id,
        section_text=text or "", filed_fallback=fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )


def _cov_temporal(
    old_doc: Document | None, old_id: str, old_text: str,
    new_doc: Document | None, new_id: str, new_text: str,
    *,
    old_fallback: str | None = None,
    new_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> tuple[bool, dict[str, Any]]:
    empty = {"valid_from": None, "valid_to": None, "is_temp": False}

    def _side(doc, did, text, fb):
        dates = sorted({d for d, _, _ in _scan_dates(text or "")})
        if doc is None:
            return {**empty, "dates": dates}
        vw = _cov_section_validity(
            did, text or "", fb,
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )
        return {
            "valid_from": vw["valid_from"], "valid_to": vw["valid_to"],
            "is_temp": bool(vw["is_temp"]), "dates": dates,
        }

    wo = _side(old_doc, old_id, old_text, old_fallback)
    wn = _side(new_doc, new_id, new_text, new_fallback)
    changed = bool(
        wo["dates"] != wn["dates"]
        or wo["valid_to"] != wn["valid_to"]
        or wo["is_temp"] != wn["is_temp"]
    )
    return changed, {"old": wo, "new": wn}


def _cov_redline_convert(
    bound_entries: list[dict[str, Any]],
    old_text: str,
    new_text: str,
    new_doc: Document | None,
    new_id: str,
) -> list[dict[str, Any]]:
    """Redline pairs by adjacency in the after-doc page text (pkg02).

    Amendment redlines strike the old figure in place and insert the new
    one immediately after it (``$ 175,000,000 200,000,000`` -- struck run
    delimited, inserted sibling next). Pair each struck occurrence with
    the nearest following inserted amount in the same sentence; amounts
    without a struck sibling (pure insertions, e.g. JV $250M caps) stay
    ordinary added bounds. If the struck value also exists in the prior
    clause, the docA diff provenance wins and no redline entry is made.
    """
    if new_doc is None or not bound_entries:
        return bound_entries
    spans = _dc_struck_texts(new_doc)
    if not spans:
        return bound_entries
    full = "\n".join(p.text or "" for p in new_doc.pages)
    if not full:
        return bound_entries
    old_money = {
        round(float(n["value"]), 6)
        for n in _extract_numerics(old_text or "") if n["unit"] == "money"
    }

    def _span_value(span: str) -> tuple[float, str] | None:
        for n in _extract_numerics(span):
            if n["unit"] == "money":
                return float(n["value"]), n["raw"]
        m = re.search(r"\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?", span)
        if m:
            v, _u, _c = _num_norm(m.group(0), "money")
            if v is not None:
                return float(v), m.group(0).strip()
        return None

    occs: list[tuple[int, int, float, str, str]] = []
    for span in spans:
        parsed = _span_value(span)
        if parsed is None:
            continue
        val, raw = parsed
        for (s, e) in _dc_struck_ranges(full, [span]):
            occs.append((s, e, val, raw, span.strip()))
    if not occs:
        return bound_entries
    occs = sorted(set(occs))
    struck_ranges = [(s, e) for s, e, _v, _r, _sp in occs]

    def _overlaps_struk(s: int, e: int) -> bool:
        return any(s < re_ and rs < e for rs, re_ in struck_ranges)

    # Scan a struck-masked copy so greedy space-group matching cannot eat
    # the inserted amount's first digit group into the struck match
    # ("175,000,000 200" read as one space-grouped number).
    _masked = list(full)
    for _rs, _re in struck_ranges:
        for _i in range(_rs, _re):
            _masked[_i] = " "
    _masked_text = "".join(_masked)
    inserted: list[tuple[int, int, float, str]] = []
    for m in re.finditer(r"\d[\d,]*(?:[ ]\d{3})*(?:\.\d+)?", _masked_text):
        if _overlaps_struk(m.start(), m.end()):
            continue
        # Require a currency marker nearby before the digits (the "$" of
        # "$ 175,000,000 200,000,000" serves the inserted sibling too) or
        # an explicit scale word after, to avoid section numbers/dates.
        window_before = full[max(0, m.start() - 20):m.start()]
        window_after = full[m.end():m.end() + 12]
        if "$" not in window_before and "€" not in window_before \
                and not re.match(r"\s*(million|billion|thousand)\b", window_after, re.I):
            continue
        v, _u, _c = _num_norm(m.group(0), "money")
        if v is not None:
            inserted.append((m.start(), m.end(), float(v), m.group(0).strip()))
    inserted.sort()

    def _sentence_with(raw: str) -> str:
        if not raw:
            return ""
        needles = [raw]
        digits = re.sub(r"[$\s]", "", raw)
        if digits and digits != raw:
            needles.append(digits)
        for sent in _sentences(full):
            if any(n in sent for n in needles) \
                    and grounding.locate(sent, new_doc.pages, exact=True):
                return sent
        return ""

    pairs: list[tuple[float, str, str, float, str]] = []
    used_ins: set[int] = set()
    for (s, e, val, raw, span) in occs:
        if round(val, 6) in old_money:
            continue
        best = None
        for j, (is_, _ie, ival, iraw) in enumerate(inserted):
            if j in used_ins or is_ < e:
                continue
            gap_text = full[e:is_]
            if len(gap_text) > 120 or "." in gap_text:
                break
            best = j
            break
        if best is None:
            continue
        used_ins.add(best)
        _is, _ie2, ival, iraw = inserted[best]
        if abs(ival - val) <= 1e-9 * max(1.0, abs(val)):
            continue
        pairs.append((val, raw, span, ival, iraw))
    if not pairs:
        return bound_entries

    used_entries: set[int] = set()
    appended: list[dict[str, Any]] = []
    for val, raw, span, ival, iraw in pairs:
        hit = None
        for idx, e in enumerate(bound_entries):
            if idx in used_entries or e.get("change") != "added" \
                    or e.get("unit") != "money" or e.get("new_value") is None:
                continue
            if abs(float(e["new_value"]) - ival) <= 1e-9 * max(1.0, abs(ival)):
                hit = idx
                break
        sent = _sentence_with(iraw)
        if hit is not None:
            used_entries.add(hit)
            e = bound_entries[hit]
            e["change"] = "modified"
            e["old_value"] = val
            e["old_raw"] = raw
            e["delta"] = float(e["new_value"]) - val
            e["rel_delta"] = e["delta"] / abs(val) if val else None
            e["old_verbatim"] = span
            if sent:
                e["new_verbatim"] = sent
            e["provenance"] = "redline"
            e["struck_old_verbatim"] = e["old_verbatim"]
            e["inserted_new_verbatim"] = re.sub(r"[$\s]", "", e["new_raw"] or "") \
                or e["new_verbatim"]
            e["old_doc_id"] = new_id
        else:
            appended.append({
                "unit": "money", "change": "modified",
                "old_raw": raw, "new_raw": iraw,
                "old_value": val, "new_value": ival,
                "delta": ival - val,
                "rel_delta": (ival - val) / abs(val) if val else None,
                "currency": "USD",
                "operator_old": None, "operator_new": None,
                "old_verbatim": span, "new_verbatim": sent,
                "provenance": "redline",
                "struck_old_verbatim": span,
                "inserted_new_verbatim": re.sub(r"[$\s]", "", iraw),
                "old_doc_id": new_id,
            })
    bound_entries.extend(appended)
    return bound_entries


def _cov_compare(
    old_text: str,
    new_text: str,
    old_doc: Document | None,
    new_doc: Document | None,
    *,
    old_id: str = "",
    new_id: str = "",
    patch_doc: Document | None = None,
    renumber: dict[str, str] | None = None,
    self_tokens: Sequence[str] = (),
    old_fallback: str | None = None,
    new_fallback: str | None = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Operative-change bundle for one aligned clause pair."""
    bound_entries = _cov_redline_convert(
        _cov_bound_deltas(old_text, new_text, old_doc, new_doc, patch_doc=patch_doc),
        old_text, new_text, new_doc, new_id,
    )
    struct_changed, structure = _cov_structure(old_text, new_text, renumber or {}, self_tokens)
    temp_changed, window = _cov_temporal(
        old_doc, old_id, old_text, new_doc, new_id, new_text,
        old_fallback=old_fallback, new_fallback=new_fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )
    pol_o, pol_n = polarity(old_text or ""), polarity(new_text or "")
    found = set()
    for b in bound_entries:
        found.add("ratio_threshold" if b["unit"] == "ratio" else "numeric_cap")
    if struct_changed:
        found.add("basket_structure")
    if temp_changed:
        found.add("temporal_window")
    if pol_o != pol_n:
        found.add("polarity_flip")
    return {
        "categories": [c for c in _COV_CATEGORY_ORDER if c in found],
        "numeric_deltas": bound_entries,
        "structure_changes": structure,
        "temporal_window": window if temp_changed else None,
        "old_polarity": pol_o,
        "new_polarity": pol_n,
    }


def _cov_single_categories(
    text: str, doc: Document, doc_id: str, fallback: str | None,
    *,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> list[str]:
    """Categories present in a one-sided (added/deleted) clause."""
    found = set()
    bounds = _dt_bounds(text or "")
    for b in bounds:
        found.add("ratio_threshold" if b["unit"] == "ratio" else "numeric_cap")
    atoms = _dt_atoms(text or "")
    if (atoms["exclusion_count"] or _cov_enum_count(text or "") >= 2
            or atoms["formulas"] or (atoms["operators"] and bounds)):
        found.add("basket_structure")
    dates = _scan_dates(text or "")
    vw = _cov_section_validity(
        doc_id, text or "", fallback,
        from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
    )
    if dates or vw["valid_to"] is not None or vw["is_temp"]:
        found.add("temporal_window")
    return [c for c in _COV_CATEGORY_ORDER if c in found]


def _cov_match_sections(
    sec_old: dict[str, dict[str, Any]],
    sec_new: dict[str, dict[str, Any]],
    old_doc: Document,
    new_doc: Document,
) -> tuple[dict[str, str], dict[str, str]]:
    """Align old->new section canons by content, then id, renumber, title."""
    renumber = _dt_renumber_map(old_doc, new_doc)
    pairs: dict[str, str] = {}
    used: set[str] = set()

    def _take(oc: str, nc: str) -> None:
        pairs[oc] = nc
        used.add(nc)

    # 1. Body-normalized identity (unique both sides): renumber-proof. The
    # heading line carries the section number, so identity compares the
    # normalized body under it, not the full section text.
    from collections import Counter as _Counter

    def _identity(e: dict[str, Any]) -> str:
        return _cov_body_norm(e["text"] or "") or e["norm"]

    old_norm_counts = _Counter(_identity(e) for e in sec_old.values())
    new_norm_counts = _Counter(_identity(e) for e in sec_new.values())
    norm_new: dict[str, str] = {}
    for nc, ne in sec_new.items():
        if new_norm_counts[_identity(ne)] == 1:
            norm_new[_identity(ne)] = nc
    for oc, oe in sec_old.items():
        if oc in pairs:
            continue
        if old_norm_counts[_identity(oe)] != 1:
            continue
        nc = norm_new.get(_identity(oe))
        if nc is not None and nc not in used:
            _take(oc, nc)
    # 2. Renumber map (title-identical renumbering) BEFORE canon identity:
    # a shifted number must not steal the section now holding its old number.
    for oc in sec_old:
        if oc in pairs:
            continue
        nc = renumber.get(oc)
        if nc is not None and nc in sec_new and nc not in used:
            _take(oc, nc)
    # 3. Canon identity.
    for oc in sec_old:
        if oc not in pairs and oc in sec_new and oc not in used:
            _take(oc, oc)
    # 4. Unique title key.
    def _titles(sec: dict[str, dict[str, Any]]) -> dict[str, str]:
        by_key: dict[str, str] = {}
        counts: dict[str, int] = {}
        for cn, e in sec.items():
            key = _dt_title_key((e["text"] or "").splitlines()[0] if e["text"] else "", cn)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            by_key.setdefault(key, cn)
        return {k: v for k, v in by_key.items() if counts.get(k) == 1}

    new_titles = _titles({k: v for k, v in sec_new.items() if k not in used})
    old_titles = _titles({k: v for k, v in sec_old.items() if k not in pairs})
    for key in sorted(set(old_titles) & set(new_titles)):
        oc, nc = old_titles[key], new_titles[key]
        if oc not in pairs and nc not in used:
            _take(oc, nc)
    # 5. Fuzzy mutual-best body match for still-unmatched sections
    # (e.g. Exhibit 10.1 -> Exhibit 10.2 restatements whose headings,
    # numbers, and redlined amounts all shifted). Conservative: unique
    # greedy assignment at token-Jaccard >= 0.75 only.
    _fuzzy: list[tuple[float, str, str]] = []
    for oc, oe in sec_old.items():
        if oc in pairs:
            continue
        otoks = _tok_set(oe["text"] or "")
        if not otoks:
            continue
        for nc, ne in sec_new.items():
            if nc in used:
                continue
            ntoks = _tok_set(ne["text"] or "")
            if not ntoks:
                continue
            jac = _jaccard(otoks, ntoks)
            if jac >= 0.75:
                _fuzzy.append((jac, oc, nc))
    _fuzzy.sort(key=lambda t: (-t[0], t[1], t[2]))
    for _jac, oc, nc in _fuzzy:
        if oc not in pairs and nc not in used:
            _take(oc, nc)
    # 6. Container-kind pairing: a lone unmatched Exhibit/Schedule/Annex/
    # Appendix section per side restates wholesale across instruments
    # (number shifts 10.1 -> 10.2, body grows) -- pair them so clause
    # deltas inside compare as modified instead of delete+add.
    def _kind_of(sec: dict[str, dict[str, dict[str, Any]]], cn: str) -> str:
        head = (sec[cn].get("text") or "").splitlines()[0] if sec[cn].get("text") else ""
        m = re.match(r"(?i)\s*(exhibit|schedule|annex|appendix|attachment)\b", head) \
            or re.match(r"(?i)\s*(exhibit|schedule|annex|appendix|attachment)\b",
                        sec[cn].get("section_id") or "")
        return m.group(1).lower() if m else ""

    for _kind in ("exhibit", "schedule", "annex", "appendix", "attachment"):
        _olds = [oc for oc in sec_old
                 if oc not in pairs and _kind_of(sec_old, oc) == _kind]
        _news = [nc for nc in sec_new
                 if nc not in used and _kind_of(sec_new, nc) == _kind]
        if len(_olds) == 1 and len(_news) == 1:
            _take(_olds[0], _news[0])
    return pairs, renumber



def _cov_doc_sections(cg: Any, did: str, sec_cache: dict[str, Any], agg_cache: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if did not in sec_cache:
        if did not in cg.docs:
            sec_cache[did] = {}
            agg_cache[did] = set()
            return sec_cache[did]
        # Same pass as _section_map, plus pure-aggregate detection: a
        # parent node with children and no own body (e.g. "Article 7")
        # only re-states its descendants, so the whole-doc walk must not
        # emit it alongside them. Patch steps may still target it.
        doc = cg.docs[did].doc
        out: dict[str, dict[str, Any]] = {}
        agg: set[str] = set()
        try:
            root = build_tree(doc)
        except Exception:
            root = None
        if root is not None:
            _base_out: dict[str, dict[str, Any]] = {}
            _base_agg: set[str] = set()
            for node in iter_nodes(root):
                if getattr(node, "level", 0) == 0:
                    continue
                cn = _canon_nid(node.id or "")
                if not cn or cn in _base_out:
                    continue
                text0 = f"{node.title or ''}\n{node.full_body() or ''}".strip()
                text0 = _dc_strip_struck(text0, doc)
                if len(_norm_text(text0)) < 4:
                    continue
                verb0, pno0 = _head_verbatim(doc, node)
                _base_out[cn] = {
                    "section_id": node.id, "text": text0,
                    "norm": _norm_text(text0), "verbatim": verb0,
                    "page_number": pno0,
                }
                if getattr(node, "children", None) \
                        and not (node.body or "").strip():
                    _base_agg.add(cn)
            # Pass 2 -- sub-segment giant containers (>3000 chars):
            # preamble keeps parent id only when operative (amounts/
            # dates); sub-chunks already covered by their own tree
            # node in this doc are suppressed (amounts emitted once,
            # under their own section -- pkg03 h_5/Item 1.01 shape).
            _base_canons = set(_base_out)
            _base_labels = {
                str(e.get("section_id") or "").strip().lower()
                for e in _base_out.values()}
            for cn, entry in list(_base_out.items()):
                _txt = entry["text"]
                if len(_txt) <= 3000:
                    out[cn] = entry
                    if cn in _base_agg:
                        agg.add(cn)
                    continue
                _parts = _cov_split_long_text(_txt)
                if len(_parts) <= 1:
                    out[cn] = entry
                    if cn in _base_agg:
                        agg.add(cn)
                    continue
                for _idx, (_sub_id, _sub_text) in enumerate(_parts):
                    if _idx == 0:
                        if not _extract_numerics(_sub_text) \
                                and not _scan_dates(_sub_text):
                            continue
                        out[cn] = {
                            "section_id": entry["section_id"],
                            "text": _sub_text,
                            "norm": _norm_text(_sub_text),
                            "verbatim": entry["verbatim"],
                            "page_number": entry["page_number"],
                        }
                        if cn in _base_agg:
                            agg.add(cn)
                        continue
                    _sid = _sub_id or f"{entry['section_id']}#{_idx}"
                    _scn = _canon_nid(str(_sid))
                    if not _scn or _scn in out or _scn in _base_canons \
                            or str(_sid).strip().lower() in _base_labels:
                        continue
                    _verb, _pno = "", entry["page_number"]
                    for _sent in _sentences(_sub_text):
                        if len(_sent) < 8:
                            continue
                        _loc = grounding.locate(
                            _sent, doc.pages, exact=True)
                        if _loc:
                            _verb = _sent
                            _pno = int(_loc["page_number"])
                            break
                    if not _verb:
                        _verb = entry["verbatim"]
                    out[_scn] = {
                        "section_id": _sid, "text": _sub_text,
                        "norm": _norm_text(_sub_text), "verbatim": _verb,
                        "page_number": _pno,
                    }
        sec_cache[did] = out
        agg_cache[did] = agg
    return sec_cache[did]


def _cov_discover_specs(cg: Any, sec_fn: Any, from_cues: Any, to_cues: Any, filed_cues: Any) -> list[tuple[str, str, frozenset[str]]]:
    edges_by_pair: dict[tuple[str, str], list[str]] = {}
    for e in cg.cross_doc_overrides:
        if e.target_doc_id in cg.docs and e.source_doc_id in cg.docs:
            edges_by_pair.setdefault((e.target_doc_id, e.source_doc_id), []).append(e.kind)
    specs: list[tuple[str, str, frozenset[str]]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pos, src in enumerate(cg.ordered_doc_ids):
        if pos == 0:
            continue
        src_pairs = [(t, ks) for (t, s), ks in edges_by_pair.items() if s == src]
        src_pairs.sort(key=lambda p: cg.docs[p[0]].order_index)
        if src_pairs:
            new_full = "\n".join(p.text or "" for p in cg.docs[src].doc.pages)
            for tgt, kinds in src_pairs:
                old_e, new_e = tgt, src
                spec_kinds = kinds
                # Direction authority: attachment-role ordering can sort a
                # later amendment before the base agreement, emitting a
                # reversed override edge. If the edge *target* is itself a
                # patch amendment of the source, the edge runs backwards.
                tgt_full = "\n".join(p.text or "" for p in cg.docs[tgt].doc.pages)
                if _cov_is_patch_amendment(
                        tgt_full, len(sec_fn(src)), len(sec_fn(tgt))) or (
                        _cov_is_suspension_only(cg.docs[tgt].doc)):
                    old_e, new_e = src, tgt
                    spec_kinds = frozenset({"patch_amendment"})
                elif _cov_is_patch_amendment(
                        new_full, len(sec_fn(tgt)), len(sec_fn(src))) or (
                        _cov_is_suspension_only(cg.docs[src].doc)):
                    spec_kinds = frozenset({"patch_amendment"})
                if (old_e, new_e) not in seen_pairs:
                    seen_pairs.add((old_e, new_e))
                    specs.append((old_e, new_e, frozenset(spec_kinds)))
            continue
        pred = cg.ordered_doc_ids[pos - 1]
        # CorpusGraph ordering is role-first and can sort a later amendment
        # before an attachment-classified agreement; filed dates, when both
        # are known, are the direction authority for fallback pairs.
        pair_old, pair_new = pred, src
        pred_date = cg.docs[pred].date_iso
        src_date = cg.docs[src].date_iso
        if pred_date and src_date and pred_date > src_date:
            pair_old, pair_new = pair_new, pair_old
        cdoc = cg.docs[pair_new]
        new_doc = cdoc.doc
        full = "\n".join(p.text or "" for p in new_doc.pages)
        is_patch = _cov_is_patch_amendment(
            full, len(sec_fn(pair_old)), len(sec_fn(pair_new))) or (
            _cov_is_suspension_only(new_doc))
        shares = bool(set(sec_fn(pair_old)) & set(sec_fn(pair_new)))
        has_patches = bool(_extract_section_patches(full))
        is_temp = bool(extract_validity(
            new_doc, pair_new, filed_fallback=cdoc.date_iso,
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )["is_temp"])
        matched = 0
        if shares or has_patches or is_temp or cdoc.role in ("amendment", "supplement"):
            matched = 1
        else:
            matched_pairs, _rn = _cov_match_sections(
                sec_fn(pair_old), sec_fn(pair_new),
                cg.docs[pair_old].doc, new_doc,
            )
            matched = len(matched_pairs)
        if is_patch:
            matched = 1
        if matched:
            if (pair_old, pair_new) not in seen_pairs:
                seen_pairs.add((pair_old, pair_new))
                spec_kinds = (frozenset({"patch_amendment"}) if is_patch
                              else frozenset({"ordered_predecessor"}))
                specs.append((pair_old, pair_new, spec_kinds))
    return specs


def _cov_lineage_state() -> dict[str, Any]:
    lineages: dict[str, dict[str, Any]] = {}
    current_index: dict[str, str] = {}
    checked_ids: list[str] = []
    dropped_set: set[str] = set()
    def _lineage_old(key: str) -> str:
        lid = current_index.get(key)
        if lid is None:
            lid = key
            lineages[lid] = {"status": "unchanged", "born_added": False, "current_id": key}
            current_index[key] = lid
            checked_ids.append(lid)
        return lid
    def _lineage_added(key: str) -> str:
        lid = current_index.get(key)
        if lid is not None:
            return lid
        lid = key
        lineages[lid] = {"status": "added", "born_added": True, "current_id": key}
        current_index[key] = lid
        checked_ids.append(lid)
        return lid
    def _reindex(lid: str, new_key: str) -> None:
        cur = lineages[lid]["current_id"]
        if current_index.get(cur) == lid and new_key != cur:
            del current_index[cur]
        lineages[lid]["current_id"] = new_key
        current_index[new_key] = lid
    def _set_status(lid: str, status: str) -> None:
        cur = lineages[lid]["status"]
        if cur == "deleted":
            return
        if status == "deleted":
            lineages[lid]["status"] = "deleted"
        elif status == "modified" and cur != "added":
            lineages[lid]["status"] = "modified"
    deltas: list[dict[str, Any]] = []
    trans_summaries: list[dict[str, Any]] = []
    chain_docs: set[str] = set()
    # Operative text/doc/verbatim/page/label per lineage as of the last hop
    # that touched it. Patch hops compare against this current state, not
    # the base text, so a revert-to-base patch still emits in its hop.
    current_state: dict[str, tuple[str, str, str, Any, str]] = {}
    def _make_delta(
        kind: str, lid: str,
        old_id: str | None, new_id: str | None,
        old_label: str | None, new_label: str | None,
        old_verb: str, new_verb: str,
        old_page: int | None, new_page: int | None,
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        section_id = new_label if kind in ("modified", "added") else old_label
        doc_id = new_id if kind in ("modified", "added") else old_id
        nums = bundle["numeric_deltas"]
        for b in nums:
            b["doc_id"] = old_id or new_id
            b["section_id"] = old_label or new_label
        d: dict[str, Any] = {
            "kind": kind,
            "categories": list(bundle["categories"]),
            "doc_id": doc_id,
            "section_id": section_id,
            "old_section_id": old_label,
            "new_section_id": new_label,
            "old_doc_id": old_id,
            "new_doc_id": new_id,
            "via_doc_id": new_id,
            "partition_id": lid,
            "old_verbatim": old_verb if kind in ("modified", "deleted") else "",
            "new_verbatim": new_verb if kind in ("modified", "added") else "",
            "old_page_number": old_page if kind in ("modified", "deleted") else None,
            "new_page_number": new_page if kind in ("modified", "added") else None,
            "old_polarity": bundle["old_polarity"],
            "new_polarity": bundle["new_polarity"],
            "numeric_deltas": nums,
            "structure_changes": bundle["structure_changes"],
        }
        if bundle.get("temporal_window") is not None:
            d["temporal_window"] = bundle["temporal_window"]
        for _e in nums:
            if _e.get("provenance") == "redline":
                d["struck_old_verbatim"] = _e.get("struck_old_verbatim") or _e.get("old_verbatim") or ""
                d["inserted_new_verbatim"] = _e.get("inserted_new_verbatim") or _e.get("new_verbatim") or ""
                break
        return d
    return {
        "lineages": lineages, "current_index": current_index, "checked_ids": checked_ids,
        "dropped_set": dropped_set, "deltas": deltas, "trans_summaries": trans_summaries,
        "chain_docs": chain_docs, "current_state": current_state,
        "_lineage_old": _lineage_old, "_lineage_added": _lineage_added,
        "_reindex": _reindex, "_set_status": _set_status, "_make_delta": _make_delta,
    }


def _cov_hop_setup(st: dict[str, Any], sec_fn: Any, spec: tuple[str, str, frozenset[str]]) -> dict[str, Any]:
    old_id, new_id, kinds = spec
    cg = st["cg"]; from_cues = st["from_cues"]; to_cues = st["to_cues"]; filed_cues = st["filed_cues"]
    fb_fn = st["fb_fn"]
    lineages = st["lineages"]; current_index = st["current_index"]; checked_ids = st["checked_ids"]
    dropped_set = st["dropped_set"]; deltas = st["deltas"]; trans_summaries = st["trans_summaries"]
    chain_docs = st["chain_docs"]; current_state = st["current_state"]
    _lineage_old = st["_lineage_old"]; _lineage_added = st["_lineage_added"]
    _reindex = st["_reindex"]; _set_status = st["_set_status"]; _make_delta = st["_make_delta"]
    chain_docs.add(old_id)
    chain_docs.add(new_id)
    old_doc = cg.docs[old_id].doc
    new_doc = cg.docs[new_id].doc
    sec_old, sec_new = sec_fn(old_id), sec_fn(new_id)
    patch_only = kinds == {"section_patch"} or "patch_amendment" in kinds
    allow_empty = bool(kinds & {"doc_supersession", "attachment_override"})
    tally = {"deltas": 0, "unchanged": 0, "cosmetic_suppressed": 0,
             "dropped_ungrounded": 0, "sections_checked": 0}
    bare_old = {_canon_bare(cn): cn for cn in sec_old}
    # Heading-number index: some trees key sections by full heading line
    # ("section 5.09. secured debt. the company will not..."), so a bare
    # "5.09" directive target resolves only via the heading text. Unique
    # numbers only; ambiguous numbers stay unresolvable.
    _num_old_multi: dict[str, set[str]] = {}
    for _cn, _entry in sec_old.items():
        _head = ((_entry.get("text") or "").splitlines() or [""])[0]
        for _src in (_head, _entry.get("section_id") or ""):
            _nm = re.search(
                r"(?i)\b(?:section|sec\.?|schedule|exhibit|article|clause)\s+"
                r"(\d+(?:\.\d+)*(?:\([A-Za-z0-9]{1,20}\))?)", _src or "")
            if _nm:
                _num_old_multi.setdefault(_canon_nid(_nm.group(1)), set()).add(_cn)
                _num_old_multi.setdefault(_canon_bare(_nm.group(1)), set()).add(_cn)
    _num_old = {k: next(iter(v)) for k, v in _num_old_multi.items() if len(v) == 1}
    def _find_old(canon: str) -> str | None:
        if canon in sec_old:
            return canon
        cn = _canon_nid(canon or "")
        if cn in sec_old:
            return cn
        hit = bare_old.get(_canon_bare(canon or ""))
        if hit is not None:
            return hit
        hit = _num_old.get(cn) or _num_old.get(_canon_bare(canon or ""))
        if hit is not None:
            return hit
        bare = re.sub(r"\([^)]*\)$", "", _canon_bare(canon or ""))
        return _num_old.get(bare)
    whole_pairs: dict[str, str] = {}
    renumber: dict[str, str] = {}
    if not patch_only:
        whole_pairs, renumber = _cov_match_sections(sec_old, sec_new, old_doc, new_doc)
    patch_mod, patch_del = _patch_mapped_diffs(
        {old_id: old_doc}, {old_id: old_doc, new_id: new_doc}, {old_id: sec_old},
    )
    amend_directives = (
        _cov_amendment_directives("\n".join(p.text or "" for p in new_doc.pages))
        if patch_only else [])
    covered: set[str] = set()
    used_new: set[str] = set()
    def _pair_outcome(
        lid: str,
        old_text: str, new_text: str,
        old_verb: str, new_verb: str,
        old_page, new_page,
        old_label, new_label,
        *, patch_doc=None, identity_equal: bool = False,
    ) -> str:
        """Returns delta|unchanged|cosmetic|dropped; emits when operative."""
        st = current_state.get(lid)
        if st is not None:
            cmp_old_text, cmp_old_doc_id, cmp_old_verb, _cmp_page, cmp_old_label = st
            cmp_old_doc = cg.docs[cmp_old_doc_id].doc if cmp_old_doc_id in cg.docs else old_doc
            identity_equal = (
                _cov_body_norm(cmp_old_text) == _cov_body_norm(new_text)
            )
        else:
            cmp_old_text, cmp_old_doc_id, cmp_old_verb = old_text, old_id, old_verb
            cmp_old_doc, cmp_old_label = old_doc, old_label
        old_ok = _cov_located(cmp_old_doc, cmp_old_verb)
        new_ok = _cov_located(patch_doc or new_doc, new_verb)
        tally["sections_checked"] += 1
        if not (old_ok and new_ok):
            tally["dropped_ungrounded"] += 1
            dropped_set.add(lid)
            return "dropped"
        if identity_equal or _norm_text(cmp_old_text) == _norm_text(new_text):
            tally["unchanged"] += 1
            current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
            return "unchanged"
        bundle = _cov_compare(
            cmp_old_text, new_text, cmp_old_doc, new_doc,
            old_id=cmp_old_doc_id, new_id=new_id, patch_doc=patch_doc,
            renumber=renumber,
            self_tokens=[t for t in (cmp_old_label, new_label) if t],
            old_fallback=fb_fn(cmp_old_doc_id), new_fallback=fb_fn(new_id),
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )
        if not bundle["categories"]:
            tally["cosmetic_suppressed"] += 1
            tally["unchanged"] += 1
            current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
            return "cosmetic"
        deltas.append(_make_delta(
            "modified", lid, cmp_old_doc_id, new_id, cmp_old_label, new_label,
            cmp_old_verb, new_verb, old_page, new_page, bundle,
        ))
        tally["deltas"] += 1
        _set_status(lid, "modified")
        current_state[lid] = (new_text, new_id, new_verb, new_page, new_label)
        return "delta"
    def _whole_new_key(oc: str, fallback_key: str) -> str:
        nc = whole_pairs.get(oc)
        if nc is not None and nc in sec_new:
            used_new.add(nc)
            return f"{new_id}#{sec_new[nc]['section_id']}"
        return fallback_key
    return {
        "old_id": old_id, "new_id": new_id, "kinds": kinds, "allow_empty": allow_empty,
        "old_doc": old_doc, "new_doc": new_doc, "sec_old": sec_old, "sec_new": sec_new,
        "patch_only": patch_only, "tally": tally, "whole_pairs": whole_pairs,
        "renumber": renumber, "patch_mod": patch_mod, "patch_del": patch_del,
        "amend_directives": amend_directives,
        "covered": covered, "used_new": used_new, "_find_old": _find_old,
        "_pair_outcome": _pair_outcome, "_whole_new_key": _whole_new_key,
    }


def _cov_hop_patch_steps(env: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    cg = st["cg"]; from_cues = st["from_cues"]; to_cues = st["to_cues"]; filed_cues = st["filed_cues"]
    fb_fn = st["fb_fn"]
    lineages = st["lineages"]; current_index = st["current_index"]; checked_ids = st["checked_ids"]
    dropped_set = st["dropped_set"]; deltas = st["deltas"]; trans_summaries = st["trans_summaries"]
    chain_docs = st["chain_docs"]; current_state = st["current_state"]
    _lineage_old = st["_lineage_old"]; _lineage_added = st["_lineage_added"]
    _reindex = st["_reindex"]; _set_status = st["_set_status"]; _make_delta = st["_make_delta"]
    old_id = env["old_id"]; new_id = env["new_id"]; kinds = env["kinds"]
    old_doc = env["old_doc"]; new_doc = env["new_doc"]; sec_old = env["sec_old"]; sec_new = env["sec_new"]
    patch_only = env["patch_only"]; tally = env["tally"]; whole_pairs = env["whole_pairs"]
    renumber = env["renumber"]; patch_mod = env["patch_mod"]; patch_del = env["patch_del"]
    covered = env["covered"]; used_new = env["used_new"]
    amend_directives = env.get("amend_directives") or []
    _find_old = env["_find_old"]; _pair_outcome = env["_pair_outcome"]; _whole_new_key = env["_whole_new_key"]

    def _emit_deleted(oc: str) -> None:
        oentry = sec_old[oc]
        old_key = f"{old_id}#{oentry['section_id']}"
        lid = _lineage_old(old_key)
        tally["sections_checked"] += 1
        if not _cov_located(old_doc, oentry["verbatim"]):
            tally["dropped_ungrounded"] += 1
            dropped_set.add(lid)
            _reindex(lid, old_key)
            return
        _set_status(lid, "deleted")
        cats = _cov_single_categories(
            oentry["text"], old_doc, old_id, fb_fn(old_id),
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )
        _touched, window = _cov_temporal(
            old_doc, old_id, oentry["text"], None, new_id, "",
            old_fallback=fb_fn(old_id), new_fallback=fb_fn(new_id),
            from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
        )
        _changed, structure = _cov_structure(oentry["text"], "", {})
        deltas.append(_make_delta(
            "deleted", lid, old_id, new_id, oentry["section_id"], None,
            oentry["verbatim"], "",
            oentry["page_number"], None,
            {
                "categories": cats,
                "numeric_deltas": _cov_bound_deltas(oentry["text"], "", old_doc, None),
                "structure_changes": structure,
                "temporal_window": window if "temporal_window" in cats else None,
                "old_polarity": polarity(oentry["text"]),
                "new_polarity": None,
            },
        ))
        tally["deltas"] += 1
        current_state.pop(lid, None)
        current_index.pop(lineages[lid]["current_id"], None)
    # 1. Patch-mapped replacements.
    for e in patch_mod:
        oc = _find_old(e.get("section_id") or "")
        if oc is None or oc in covered:
            continue
        covered.add(oc)
        oentry = sec_old[oc]
        old_key = f"{old_id}#{oentry['section_id']}"
        lid = _lineage_old(old_key)
        new_key = old_key if patch_only else _whole_new_key(oc, old_key)
        outcome = _pair_outcome(
            lid, oentry["text"],
            _cov_strip_patch_preamble(e.get("new_text") or e.get("new_verbatim") or ""),
            e.get("old_verbatim") or "", e.get("new_verbatim") or "",
            e.get("old_page_number"), e.get("new_page_number"),
            oentry["section_id"],
            (sec_new[whole_pairs[oc]]["section_id"] if oc in whole_pairs else oentry["section_id"]),
            patch_doc=new_doc,
        )
        if outcome in ("delta", "unchanged", "cosmetic", "dropped"):
            _reindex(lid, new_key)
    # 1b. Explicit amendment directives (clause/definition restatements,
    # inserted definitions, delete-definition) the legacy patch extractor
    # misses. Replace directives group per resolved old section (term
    # sub-section preferred over host); inserts emit as modified-with-
    # added-bounds (never compare a giant host section to a fragment).
    _dir_groups: dict[str, list[dict[str, Any]]] = {}
    _dir_order: list[str] = []
    for _d in amend_directives:
        _op = _d.get("op") or "replace"
        _term = _d.get("term") or ""
        _oc_term = _find_old(_term) if _term else None
        _oc_host = _find_old(_d.get("section_id") or "")
        if _op == "delete_definition":
            if _oc_term is not None and _oc_term not in covered:
                covered.add(_oc_term)
                _emit_deleted(_oc_term)
            elif _oc_host is not None and _oc_host not in covered:
                _dir_groups.setdefault(_oc_host, []).append(_d)
                if _oc_host not in _dir_order:
                    _dir_order.append(_oc_host)
            continue
        if _op == "insert":
            _oc = _oc_term or _oc_host
            if _oc is None or _oc in covered:
                continue
            covered.add(_oc)
            _oentry = sec_old[_oc]
            _old_key = f"{old_id}#{_oentry['section_id']}"
            _lid = _lineage_old(_old_key)
            _body = _d.get("new_text") or ""
            _verb, _page = _cov_locate_directive_verb(_d, new_doc)
            if _verb is None:
                tally["sections_checked"] += 1
                tally["dropped_ungrounded"] += 1
                dropped_set.add(_lid)
                _reindex(_lid, _old_key)
                continue
            tally["sections_checked"] += 1
            _cats = _cov_single_categories(
                _body, new_doc, new_id, fb_fn(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _touched, _window = _cov_temporal(
                None, old_id, "", new_doc, new_id, _body,
                old_fallback=fb_fn(old_id), new_fallback=fb_fn(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _changed, _structure = _cov_structure("", _body, {})
            deltas.append(_make_delta(
                "modified", _lid, old_id, new_id, _oentry["section_id"],
                _oentry["section_id"], _oentry["verbatim"], _verb,
                _oentry["page_number"], _page,
                {
                    "categories": _cats,
                    "numeric_deltas": _cov_bound_deltas("", _body, None, new_doc),
                    "structure_changes": _structure,
                    "temporal_window": _window if "temporal_window" in _cats else None,
                    "old_polarity": polarity(_oentry["text"]),
                    "new_polarity": polarity(_body),
                },
            ))
            tally["deltas"] += 1
            _set_status(_lid, "modified")
            current_state[_lid] = (
                (_oentry["text"] + "\n" + _body).strip(), new_id, _verb,
                _page, _oentry["section_id"],
            )
            continue
        _oc = _oc_term or _oc_host
        if _oc is None:
            continue
        _dir_groups.setdefault(_oc, []).append(_d)
        if _oc not in _dir_order:
            _dir_order.append(_oc)
    for _oc in _dir_order:
        if _oc in covered:
            continue
        covered.add(_oc)
        _group = _dir_groups[_oc]
        _oentry = sec_old[_oc]
        _old_key = f"{old_id}#{_oentry['section_id']}"
        _lid = _lineage_old(_old_key)
        _new_text = "\n".join((_d.get("new_text") or "") for _d in _group)
        _old_text = _oentry["text"]
        if len(_group) == 1 and _group[0].get("clause"):
            _old_text = _cov_clause_segment(_old_text, _group[0]["clause"]) or _old_text
        _verb, _page = _cov_locate_directive_verb(_group[0], new_doc)
        if _verb is None:
            tally["sections_checked"] += 1
            tally["dropped_ungrounded"] += 1
            dropped_set.add(_lid)
            _reindex(_lid, _old_key)
            continue
        _pair_outcome(
            _lid, _old_text, _new_text, _oentry["verbatim"], _verb,
            _oentry["page_number"], _page,
            _oentry["section_id"], _oentry["section_id"],
            patch_doc=new_doc,
        )
        _reindex(_lid, _old_key if patch_only else _whole_new_key(_oc, _old_key))
    # 2. Suspension targets (waiver windows without restated values).
    # Delete-patch targets belong to step 3 (kind=deleted), not here.
    _delete_canons = {
        p.get("canon_id") or ""
        for p in _extract_section_patches("\n".join(pg.text or "" for pg in new_doc.pages))
        if p.get("op") == "delete" and (p.get("canon_id") or "")
    }
    susp_hits = 0
    for tgt in _suspension_targets(new_doc):
        if (tgt.get("canon_id") or "") in _delete_canons:
            continue
        oc = _find_old(tgt.get("canon_id") or "")
        if oc is None or oc in covered:
            continue
        covered.add(oc)
        susp_hits += 1
        oentry = sec_old[oc]
        old_key = f"{old_id}#{oentry['section_id']}"
        lid = _lineage_old(old_key)
        verb = tgt.get("verbatim") or ""
        loc = grounding.locate(verb, new_doc.pages, exact=True) if verb else None
        new_label = sec_new[whole_pairs[oc]]["section_id"] if oc in whole_pairs else oentry["section_id"]
        new_key = old_key if patch_only else _whole_new_key(oc, old_key)
        _pair_outcome(
            lid, oentry["text"], verb, oentry["verbatim"], verb,
            oentry["page_number"], int(loc["page_number"]) if loc else 1,
            oentry["section_id"], new_label,
        )
        _reindex(lid, new_key)
    # 3. Patch deletions.
    for e in patch_del:
        oc = _find_old(e.get("section_id") or "")
        if oc is None or oc in covered:
            continue
        covered.add(oc)
        _emit_deleted(oc)
    env["susp_hits"] = susp_hits
    return env


def _cov_hop_walk_steps(env: dict[str, Any], st: dict[str, Any]) -> None:
    cg = st["cg"]; from_cues = st["from_cues"]; to_cues = st["to_cues"]; filed_cues = st["filed_cues"]
    fb_fn = st["fb_fn"]
    lineages = st["lineages"]; current_index = st["current_index"]; checked_ids = st["checked_ids"]
    dropped_set = st["dropped_set"]; deltas = st["deltas"]; trans_summaries = st["trans_summaries"]
    chain_docs = st["chain_docs"]; current_state = st["current_state"]
    _lineage_old = st["_lineage_old"]; _lineage_added = st["_lineage_added"]
    _reindex = st["_reindex"]; _set_status = st["_set_status"]; _make_delta = st["_make_delta"]
    agg_fn = st["agg_fn"]
    old_id = env["old_id"]; new_id = env["new_id"]; kinds = env["kinds"]
    old_doc = env["old_doc"]; new_doc = env["new_doc"]; sec_old = env["sec_old"]; sec_new = env["sec_new"]
    patch_only = env["patch_only"]; tally = env["tally"]; whole_pairs = env["whole_pairs"]
    renumber = env["renumber"]; patch_mod = env["patch_mod"]; patch_del = env["patch_del"]
    covered = env["covered"]; used_new = env["used_new"]
    _find_old = env["_find_old"]; _pair_outcome = env["_pair_outcome"]; _whole_new_key = env["_whole_new_key"]
    allow_empty = env["allow_empty"]; susp_hits = env["susp_hits"]
    # 4. Whole-doc walk / patch-only remainder.
    if patch_only:
        for oc, oentry in sec_old.items():
            if oc in covered or oc in agg_fn(old_id):
                continue
            covered.add(oc)
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            tally["sections_checked"] += 1
            if _cov_located(old_doc, oentry["verbatim"]):
                tally["unchanged"] += 1
                if lid not in current_state:
                    current_state[lid] = (
                        oentry["text"], old_id, oentry["verbatim"],
                        oentry["page_number"], oentry["section_id"],
                    )
            else:
                tally["dropped_ungrounded"] += 1
                dropped_set.add(lid)
            _reindex(lid, old_key)
    elif sec_new or patch_mod or susp_hits or allow_empty:
        for oc, nc in whole_pairs.items():
            if oc in agg_fn(old_id) or nc in agg_fn(new_id):
                continue
            used_new.add(nc)
            if oc in covered:
                continue
            covered.add(oc)
            oentry, nentry = sec_old[oc], sec_new[nc]
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            _pair_outcome(
                lid, oentry["text"], nentry["text"],
                oentry["verbatim"], nentry["verbatim"],
                oentry["page_number"], nentry["page_number"],
                oentry["section_id"], nentry["section_id"],
                identity_equal=(
                    _cov_body_norm(oentry["text"]) == _cov_body_norm(nentry["text"])
                ),
            )
            _reindex(lid, f"{new_id}#{nentry['section_id']}")
        for oc, oentry in sec_old.items():
            if oc in covered or oc in agg_fn(old_id):
                continue
            covered.add(oc)
            old_key = f"{old_id}#{oentry['section_id']}"
            lid = _lineage_old(old_key)
            tally["sections_checked"] += 1
            if not _cov_located(old_doc, oentry["verbatim"]):
                tally["dropped_ungrounded"] += 1
                dropped_set.add(lid)
                _reindex(lid, old_key)
                continue
            _set_status(lid, "deleted")
            cats = _cov_single_categories(
                oentry["text"], old_doc, old_id, fb_fn(old_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _touched, window = _cov_temporal(
                old_doc, old_id, oentry["text"], None, new_id, "",
                old_fallback=fb_fn(old_id), new_fallback=fb_fn(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _changed, structure = _cov_structure(oentry["text"], "", {})
            deltas.append(_make_delta(
                "deleted", lid, old_id, new_id, oentry["section_id"], None,
                oentry["verbatim"], "", oentry["page_number"], None,
                {
                    "categories": cats,
                    "numeric_deltas": _cov_bound_deltas(oentry["text"], "", old_doc, None),
                    "structure_changes": structure,
                    "temporal_window": window if "temporal_window" in cats else None,
                    "old_polarity": polarity(oentry["text"]),
                    "new_polarity": None,
                },
            ))
            tally["deltas"] += 1
            current_state.pop(lid, None)
            current_index.pop(lineages[lid]["current_id"], None)
        for nc, nentry in sec_new.items():
            if nc in used_new or nc in agg_fn(new_id):
                continue
            new_key = f"{new_id}#{nentry['section_id']}"
            lid = _lineage_added(new_key)
            tally["sections_checked"] += 1
            if not _cov_located(new_doc, nentry["verbatim"]):
                tally["dropped_ungrounded"] += 1
                dropped_set.add(lid)
                continue
            cats = _cov_single_categories(
                nentry["text"], new_doc, new_id, fb_fn(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _touched, window = _cov_temporal(
                None, old_id, "", new_doc, new_id, nentry["text"],
                old_fallback=fb_fn(old_id), new_fallback=fb_fn(new_id),
                from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
            )
            _changed, structure = _cov_structure("", nentry["text"], {})
            deltas.append(_make_delta(
                "added", lid, old_id, new_id, None, nentry["section_id"],
                "", nentry["verbatim"], None, nentry["page_number"],
                {
                    "categories": cats,
                    "numeric_deltas": _cov_bound_deltas("", nentry["text"], None, new_doc),
                    "structure_changes": structure,
                    "temporal_window": window if "temporal_window" in cats else None,
                    "old_polarity": None,
                    "new_polarity": polarity(nentry["text"]),
                },
            ))
            tally["deltas"] += 1
            current_state[lid] = (
                nentry["text"], new_id, nentry["verbatim"],
                nentry["page_number"], nentry["section_id"],
            )
    trans_summaries.append({
        "old_doc_id": old_id,
        "new_doc_id": new_id,
        "target_doc_id": old_id,
        "source_doc_id": new_id,
        "kind": "+".join(sorted(kinds)),
        "deltas": tally["deltas"],
        "unchanged": tally["unchanged"],
        "cosmetic_suppressed": tally["cosmetic_suppressed"],
        "dropped_ungrounded": tally["dropped_ungrounded"],
        "sections_checked": tally["sections_checked"],
    })

def _cov_compose_result(cg: Any, sec_fn: Any, agg_fn: Any, st: dict[str, Any]) -> dict[str, Any]:
    lineages = st["lineages"]; checked_ids = st["checked_ids"]; dropped_set = st["dropped_set"]
    chain_docs = st["chain_docs"]; deltas = st["deltas"]; trans_summaries = st["trans_summaries"]
    partition: dict[str, list[str]] = {
        "modified": [], "added": [], "deleted": [], "unchanged": [],
    }
    dropped_ids: list[str] = []
    for lid in checked_ids:
        if lid in dropped_set:
            dropped_ids.append(lid)
        else:
            partition[lineages[lid]["status"]].append(lid)
    unchanged_sections = [
        {"doc_id": lid.rsplit("#", 1)[0], "section_id": lid.rsplit("#", 1)[1]}
        for lid in partition["unchanged"]
    ]
    inventory: list[dict[str, Any]] = []
    for did in cg.ordered_doc_ids:
        if did not in chain_docs:
            continue
        for cn, e in sec_fn(did).items():
            if cn in agg_fn(did):
                continue
            if _cov_located(cg.docs[did].doc, e["verbatim"]):
                inventory.append({
                    "doc_id": did, "section_id": e["section_id"],
                    "page_number": e["page_number"], "verbatim": e["verbatim"],
                })
    by_kind: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for d in deltas:
        by_kind[d["kind"]] = by_kind.get(d["kind"], 0) + 1
        for c in d["categories"]:
            by_cat[c] = by_cat.get(c, 0) + 1
    total_cosmetic = sum(t["cosmetic_suppressed"] for t in trans_summaries)
    patch_mode = any("patch" in str(t.get("kind") or "") for t in trans_summaries)
    return {
        "mode": "PATCH_AMENDMENT" if patch_mode else "FULL",
        "patch_amendment": patch_mode,
        "deltas": deltas,
        "unchanged_section_ids": list(partition["unchanged"]),
        "unchanged_sections": unchanged_sections,
        "partition": partition,
        "checked_section_ids": list(checked_ids),
        "dropped_section_ids": dropped_ids,
        "inventory": inventory,
        "chain": list(cg.ordered_doc_ids),
        "transitions": trans_summaries,
        "cosmetic_suppressed": total_cosmetic,
        "dropped_ungrounded": len(dropped_ids),
        "ungrounded_dropped": len(dropped_ids),
        "grounded": True,
        "false_grounds": 0,
        "cost_usd": 0.0,
        "llm_calls": 0,
        "counts": {
            "deltas": len(deltas),
            "by_kind": by_kind,
            "by_category": by_cat,
            "unchanged": len(partition["unchanged"]),
            "cosmetic_suppressed": total_cosmetic,
            "dropped_ungrounded": len(dropped_ids),
            "sections_checked": len(checked_ids),
            "transitions": len(trans_summaries),
        },
    }


def _cov_pair_entry(entry: Any, default_id: str) -> tuple[str, Document]:
    if isinstance(entry, Document):
        return default_id, entry
    if isinstance(entry, Mapping) and len(entry) == 1:
        did, val = next(iter(entry.items()))
        doc = val.doc if hasattr(val, "doc") and hasattr(val, "doc_id") else val
        return str(did), doc
    if isinstance(entry, (list, tuple)) and len(entry) >= 2 \
            and isinstance(entry[1], Document):
        return str(entry[0]), entry[1]
    raise ValueError(
        "expected Document/(doc_id, Document)/single-entry map for a "
        f"(doc_a, doc_b) pair side, got {type(entry).__name__}")


def _cov_pair_corpus(doc_a: Any, doc_b: Any) -> dict[str, Document]:
    ida, da = _cov_pair_entry(doc_a, "v1")
    idb, db = _cov_pair_entry(doc_b, "v2")
    if ida == idb:
        ida = f"{ida}__pre"
    return {ida: da, idb: db}


def locate_covenant_deltas(
    corpus: Any = None,
    doc_b: Any = None,
    *,
    docs: Any = None,
    sequence: Any = None,
    from_cues: Sequence[str] = (),
    to_cues: Sequence[str] = (),
    filed_cues: Sequence[str] = (),
) -> dict[str, Any]:
    """Locate operative covenant deltas across one instrument chain at ``$0``.

    ``corpus`` is a :class:`CorpusGraph`, ``{doc_id: Document}`` map, or
    ``(doc_id, Document[, role])`` sequence (``docs=``/``sequence=`` also
    accepted); a bare :class:`Document` yields an empty result. A
    ``(doc_a, doc_b)`` positional pair (two Documents, ``(doc_id, Document)``
    tuples, or single-entry maps) is coerced to a two-doc corpus — the
    unified pair form shared with :func:`diff_defined_terms` and
    :func:`diff_covenant_capacity`. Short amending instruments classify
    as ``PATCH_AMENDMENT`` (see :func:`_cov_is_patch_amendment`): the
    result then carries ``mode == "PATCH_AMENDMENT"`` and only
    directive-targeted sections emit. No user query is taken and no
    model is called.

    Walk: transitions are the CorpusGraph incoming-override pairs
    (target = earlier instrument, source = later amendment), grouped per
    pair. ``section_patch`` pairs diff patch-mapped replacements (plus
    suspension targets); ``doc_supersession``/``attachment_override``
    pairs whole-doc section walk; an amendment/supplement doc with no
    override edge (restated form -- CorpusGraph emits no edge for a plain
    "Amended and Restated" title) falls back to its immediate ordered
    predecessor, as does a section-sharing, content-matching, or temporary
    instrument. Fallback direction follows filed dates when both are known
    (CorpusGraph ordering is role-first and can sort a later amendment
    before an attachment-classified agreement). The
    input is expected to be a single chain (one base + its amendments);
    ``transitions[].sections_checked`` proves walk breadth vs edge count.

    Alignment is by content identity first (unique exact normalized text),
    then canon id, renumber map, unique title -- pure renumbering with
    identical normalized text is unchanged, never delete+add. A modified
    clause emits only when an operative category changed: ``numeric_cap``
    / ``ratio_threshold`` (aligned scale-folded bounds incl. spelled
    figures), ``basket_structure`` (operators, exclusion/enumerated-item
    counts, formulas, renumber-canonicalized cross-refs), ``temporal_window``
    (clause dates, ``valid_to``/``is_temp``), or ``polarity_flip``. Suppression
    is by operative-delta absence, never keywords: a cosmetic-looking edit
    coinciding with a numeric change emits. Truly added/deleted sections
    always emit (kind ``added``/``deleted``); categories may be empty for
    prose-only add/delete. Norm-different sections with no operative change
    are cosmetic-suppressed (counted, and in the unchanged partition --
    unchanged means verified-no-operative-change).

    Per-delta join keys: ``kind`` in {modified, added, deleted};
    ``old_section_id``/``new_section_id`` (None on the absent side);
    ``section_id`` = new side for modified/added, old side for deleted;
    ``doc_id`` = that same side's doc. ``partition_id`` is the lineage id
    (``"<birth_doc>#<birth_section>"``): unchanged/modified/deleted use the
    initial doc#section, added uses the birth doc#section. Top-level
    ``partition``/``deltas`` composition is cumulative lineage folding over
    hops: status precedence deleted > added(born) > modified > unchanged,
    modified-then-reverted stays modified (per-hop ``transitions`` are the
    audit log), added-then-deleted ends deleted. Accounting identity:
    ``checked_section_ids`` == disjoint union of ``partition`` lists and
    ``dropped_section_ids`` (sections whose present-side verbatim failed
    exact grounding; ``dropped_ungrounded`` counts those lineage ids,
    alias ``ungrounded_dropped`` is equal by construction).
    ``grounded`` is True iff every emitted delta verbatim located exactly
    on its doc(s); absent sides carry ``""`` verbatim / ``None`` page.
    ``cosmetic_suppressed`` sums per-hop cosmetic candidates.
    """
    seq_obj = sequence if sequence is not None else docs
    if doc_b is not None:
        if seq_obj is not None:
            raise ValueError("pass either (doc_a, doc_b) positional pair or docs=/sequence=, not both")
        if corpus is None:
            raise ValueError("locate_covenant_deltas requires doc_a with doc_b")
        corpus = _cov_pair_corpus(corpus, doc_b)
    if seq_obj is not None and corpus is not None:
        raise ValueError("pass either corpus positional or docs=/sequence=, not both")
    if corpus is None:
        corpus = seq_obj
    if corpus is None:
        raise ValueError("locate_covenant_deltas requires a corpus")
    if isinstance(corpus, Document):
        corpus = {"document": corpus}
    elif isinstance(corpus, (list, tuple)) and len(corpus) == 2 \
            and all(isinstance(x, Document) for x in corpus):
        corpus = _cov_pair_corpus(corpus[0], corpus[1])
    cg = _coerce_corpus(corpus)

    sec_cache: dict[str, dict[str, Any]] = {}
    agg_cache: dict[str, set[str]] = {}

    def _sec(did: str) -> dict[str, dict[str, Any]]:
        return _cov_doc_sections(cg, did, sec_cache, agg_cache)

    def _agg(did: str) -> set[str]:
        _sec(did)
        return agg_cache.get(did, set())

    def _fb(did: str) -> str | None:
        return cg.docs[did].date_iso if did in cg.docs else None


    specs = _cov_discover_specs(cg, _sec, from_cues, to_cues, filed_cues)
    st = _cov_lineage_state()
    st.update(cg=cg, from_cues=from_cues, to_cues=to_cues, filed_cues=filed_cues,
              fb_fn=_fb, agg_fn=_agg)
    for spec in specs:
        env = _cov_hop_setup(st, _sec, spec)
        env = _cov_hop_patch_steps(env, st)
        _cov_hop_walk_steps(env, st)
    return _cov_compose_result(cg, _sec, _agg, st)


# ---------------------------------------------------------------------------
# Leg 46.2: before/after compilation & solver economic diff.
#
# Shared-AST lock: the pre-amendment program is compiled ONCE. The post
# program is that same RuleProgram with only locator-flagged mutated
# components replaced (dataclasses.replace); unchanged BasketSpec /
# ExceptionSpec objects are shared by identity and are never
# re-proposed. Post-side compilation sees mutated clause texts only.
# Join route: per-clause compiles return partial programs; their
# component ids are registered in ``section_components`` keyed by
# locator section key ("doc#sec" and bare section id), which is how
# clause-level locator verdicts join to component-level programs.
# ---------------------------------------------------------------------------

