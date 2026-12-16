"""Defined-term structural diff (split from qleric/temporal.py; see qleric/temporal/__init__.py)."""

from __future__ import annotations

import re
from typing import Any, Sequence

from .. import grounding
from ..corpus.types import CorpusGraph
from ..ingest.types import Document
from ..layout.graph import _DEF_STOPLIST, _canon_bare, _canon_nid, _extract_typed_refs, build_graph
from ..layout.tree import build_tree, iter_nodes

from ..temporal.validity import _extract_numerics, _jaccard, _norm_text, _num_close, _num_context, _section_map, extract_validity

__all__ = ["diff_defined_terms"]
# ---------------------------------------------------------------------------
# Defined-term structural diff
# ---------------------------------------------------------------------------
#
# Compares normalized structural atoms only: numeric bounds (value, unit,
# scale-folded, currency), comparison/formula operators, exclusion counts,
# enumerated-item counts, and cross-ref sets canonicalized through a
# section-title renumber map. Raw prose, numbering style, punctuation, and
# term casing never reach the comparison, so formatting-only churn yields
# zero structural drift by construction.

_DT_TERM_WORD = r"[A-Za-z][A-Za-z0-9/\-]*(?:\s+(?:[A-Za-z0-9][A-Za-z0-9/\-]*|of|for|the|and|to|in)){0,5}"
_DT_MEANS_RE = re.compile(
    r'["“‘](' + _DT_TERM_WORD + r')["”’]\s+'
    r'(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to|is\s+defined\s+as)\b', re.I)
_DT_PAREN_RE = re.compile(
    r'\(\s*(?:the\s+)?["“‘](' + _DT_TERM_WORD + r')["”’]\s*\)', re.I)
_DT_ROMAN_RE = re.compile(r"^[IVXLC]+$")
_DT_SENT_BOUND_RE = re.compile(r"(?<=[.!?])\s+(?=\S)")
_DT_FORMULA_RE = re.compile(r"\b(greater|lesser|higher|lower)\s+of\b", re.I)
_DT_EXCL_RE = re.compile(
    r"\b(?:excluding|exclusions?|except(?:ing|ed)?|exclusive\s+of|other\s+than|carve[-\s]?out)\b", re.I)
_DT_ENUM_RE = re.compile(
    r"(?:^|[;:\n]\s*|\.\s+|\bmeans\s*:?\s+)\((?:[A-Za-z]{1,3}|\d{1,2})\)\s+")
_DT_RATIO_X_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(?:x|×|times)\b", re.I)
_DT_RATIO_COLON_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\b")
_DT_WORD_RE = re.compile(r"[A-Za-z]+|%")
_DT_SYM_OP = {">=": ">=", "<=": "<=", ">": ">", "<": "<", "≥": ">=", "≤": "<="}
_DT_OP_PATTERNS = (
    (">=", re.compile(r"\b(?:at\s+least|no\s+less\s+than|not\s+less\s+than|minimum\s+of)\b", re.I)),
    ("<=", re.compile(r"\b(?:not\s+to\s+exceed\w*|not\s+exceed\w*|no\s+more\s+than|not\s+greater\s+than|up\s+to|at\s+most)\b", re.I)),
    (">", re.compile(r"\b(?:greater\s+than|more\s+than|exceed\w*|over)\b", re.I)),
    ("<", re.compile(r"\b(?:less\s+than|fewer\s+than|below)\b", re.I)),
    ("==", re.compile(r"\b(?:equal\s+to|equals)\b", re.I)),
    ("greater_of", re.compile(r"\b(?:greater|higher)\s+of\b", re.I)),
    ("lesser_of", re.compile(r"\b(?:lesser|lower)\s+of\b", re.I)),
)
_DT_NUMWORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_DT_SCALES = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9}
_DT_UNITWORDS = {
    "dollar": ("money", None), "dollars": ("money", None),
    "percent": ("percent", None), "%": ("percent", None),
    "day": ("count:day", None), "days": ("count:day", None),
    "month": ("count:month", None), "months": ("count:month", None),
    "year": ("count:year", None), "years": ("count:year", None),
    "unit": ("count:unit", None), "units": ("count:unit", None),
    "share": ("count:share", None), "shares": ("count:share", None),
}


def _dt_operator_at(text: str, start: int) -> str | None:
    """Normalized comparison/formula operator nearest before offset ``start``."""
    lo = max(0, start - 64)
    window = (text or "")[lo:start]
    low = window.lower()
    best: tuple[int, int, str] | None = None

    def _consider(end: int, prio: int, op: str) -> None:
        nonlocal best
        if re.search(r"[.;\n]", window[end:]):
            return
        cand = (end, -prio, op)
        if best is None or cand[:2] > best[:2]:
            best = cand

    for prio, (op, rx) in enumerate(_DT_OP_PATTERNS):
        for m in rx.finditer(low):
            _consider(m.end(), prio, op)
    for m in re.finditer(r"(>=|<=|≥|≤|>|<)\s*$", window):
        _consider(m.end(), 0, _DT_SYM_OP[m.group(1)])
    return best[2] if best else None


def _dt_word_value(words: Sequence[str]) -> float:
    total = 0.0
    current = 0.0
    for w in words:
        if w in _DT_NUMWORDS:
            current += _DT_NUMWORDS[w]
        elif w == "hundred":
            current = (current or 1.0) * 100.0
        elif w in _DT_SCALES:
            total += (current or 1.0) * _DT_SCALES[w]
            current = 0.0
        elif w == "and":
            continue
        else:
            return 0.0
    return total + current


def _dt_spelled_bounds(text: str, taken: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Word-number bounds ("fifteen percent", "twenty-five million dollars")."""
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in _DT_WORD_RE.finditer(text or "")]
    out: list[dict[str, Any]] = []

    def _gap_ok(a_end: int, b_start: int) -> bool:
        return not (text or "")[a_end:b_start].strip(" \t\r\n-")

    def _free(s: int, e: int) -> bool:
        return not any(s < b and a < e for a, b in taken)

    i = 0
    while i < len(toks):
        word = toks[i][0]
        if word not in _DT_NUMWORDS and word not in _DT_SCALES:
            i += 1
            continue
        j = i
        words: list[str] = []
        while j < len(toks):
            w = toks[j][0]
            if w in _DT_NUMWORDS or w in _DT_SCALES:
                if words and not _gap_ok(toks[j - 1][2], toks[j][1]):
                    break
                words.append(w)
                j += 1
                continue
            if w == "and" and words and j + 1 < len(toks) and (
                toks[j + 1][0] in _DT_NUMWORDS or toks[j + 1][0] in _DT_SCALES
            ) and _gap_ok(toks[j - 1][2], toks[j][1]):
                words.append(w)
                j += 1
                continue
            break
        if j < len(toks) and toks[j][0] in _DT_UNITWORDS and _gap_ok(toks[j - 1][2], toks[j][1]):
            unit, cur = _DT_UNITWORDS[toks[j][0]]
            s, e = toks[i][1], toks[j][2]
            twin = re.search(r"\s*\(\s*[\d,]", (text or "")[e:e + 16])
            if _free(s, e) and not twin:
                out.append({
                    "raw": (text or "")[s:e].strip(), "value": _dt_word_value(words),
                    "unit": unit, "currency": cur, "start": s, "end": e,
                })
                taken = list(taken) + [(s, e)]
            i = j + 1
            continue
        i = max(j, i + 1)
    return out


def _dt_bounds(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in _extract_numerics(text):
        value = n["value"]
        if n["unit"] == "money":
            # Attached scale suffixes ("$25m", "2.5k") miss the word-boundary
            # scale fold in _num_norm; fold them here so "$25m" == "$25,000,000".
            sm = re.search(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|[bmk])\b",
                           n["raw"] or "", re.I)
            if sm:
                _scale = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
                          "b": 1e9, "billion": 1e9}[sm.group(2).lower()]
                value = float(sm.group(1).replace(",", "")) * _scale
        out.append({
            "raw": n["raw"], "value": value, "unit": n["unit"],
            "currency": n["currency"], "start": n["start"], "end": n["end"],
        })
    spans = [(b["start"], b["end"]) for b in out]

    def _free(s: int, e: int) -> bool:
        return not any(s < b and a < e for a, b in spans)

    for m in _DT_RATIO_X_RE.finditer(text or ""):
        if _free(m.start(), m.end()):
            out.append({
                "raw": m.group(0).strip(), "value": float(m.group(1).replace(",", "")),
                "unit": "ratio", "currency": None, "start": m.start(), "end": m.end(),
            })
            spans.append((m.start(), m.end()))
    for m in _DT_RATIO_COLON_RE.finditer(text or ""):
        if _free(m.start(), m.end()):
            a, b = float(m.group(1)), float(m.group(2))
            out.append({
                "raw": m.group(0).strip(), "value": (a / b if b else a),
                "unit": "ratio", "currency": None, "start": m.start(), "end": m.end(),
            })
            spans.append((m.start(), m.end()))
    out.extend(_dt_spelled_bounds(text or "", spans))
    for b in out:
        b["operator"] = _dt_operator_at(text or "", b["start"])
    out.sort(key=lambda b: b["start"])
    return out


def _dt_formulas(text: str, bounds: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    sigs: list[dict[str, Any]] = []
    for m in _DT_FORMULA_RE.finditer(text or ""):
        op = "greater_of" if m.group(1).lower() in ("greater", "higher") else "lesser_of"
        bm = _DT_SENT_BOUND_RE.search(text or "", m.end())
        scope_end = bm.start() if bm else len(text or "")
        vals = [round(float(b["value"]), 6) for b in bounds if m.start() <= b["start"] < scope_end]
        sigs.append({"operator": op, "values": vals, "start": m.start(), "end": scope_end})
    return sigs


def _dt_exclusions(text: str) -> tuple[int, list[str]]:
    """Count excluded items: each trigger scopes an item list (commas/ands)."""
    text = text or ""
    hits = list(_DT_EXCL_RE.finditer(text))
    ctxs: list[str] = []
    total = 0
    for m in hits:
        scope = text[m.end():m.end() + 220]
        stop = len(scope)
        for pat in (r";", r"\.\s", r"\bprovided\b", r"\bwhich\b", r"\bthat\b"):
            sm = re.search(pat, scope, re.I)
            if sm:
                stop = min(stop, sm.start())
        piece = re.sub(r"\d[\d,]*", "0", scope[:stop])
        total += 1 + piece.count(",") + len(re.findall(r"\band\b", piece, re.I))
        ctxs.append(" ".join(text[max(0, m.start() - 30):m.end() + 40].split()))
    return total, ctxs[:12]


def _dt_enum_count(text: str) -> int:
    n = 0
    for m in _DT_ENUM_RE.finditer(text or ""):
        seg = (text or "")[m.end():m.end() + 160]
        cut = re.search(r";|\.\s", seg)
        piece = seg[:cut.start()] if cut else seg
        if len(piece.strip()) >= 10:
            n += 1
    return n


def _dt_atoms(text: str) -> dict[str, Any]:
    bounds = _dt_bounds(text or "")
    formulas = _dt_formulas(text or "", bounds)
    operators = sorted(
        {b["operator"] for b in bounds if b["operator"]}
        | {f["operator"] for f in formulas}
    )
    crossrefs = sorted({f"{k} {t}" for k, t in _extract_typed_refs(text or "")})
    excl_count, triggers = _dt_exclusions(text or "")
    return {
        "bounds": bounds,
        "operators": operators,
        "crossrefs": crossrefs,
        "exclusion_count": excl_count,
        "exclusion_triggers": triggers,
        "enum_count": _dt_enum_count(text or ""),
        "formulas": formulas,
    }


def _dt_atoms_public(atoms: dict[str, Any]) -> dict[str, Any]:
    return {
        "bounds": [
            {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
             "raw": b["raw"], "operator": b.get("operator")}
            for b in atoms["bounds"]
        ],
        "operators": list(atoms["operators"]),
        "crossrefs": list(atoms["crossrefs"]),
    }


def _dt_empty_atoms_public() -> dict[str, Any]:
    return {"bounds": [], "operators": [], "crossrefs": []}


def _dt_bound_key(b: dict[str, Any], *, with_operator: bool = True) -> tuple[Any, ...]:
    cur = b.get("currency") or ("USD" if b.get("unit") == "money" else "")
    key: tuple[Any, ...] = (b.get("unit") or "", round(float(b["value"]), 6), cur)
    return key + (((b.get("operator") or ""),) if with_operator else ())


_DT_BOILERPLATE_MIN_DOCS = 3


def _dt_boilerplate_refs(
    atoms_o: dict[str, dict[str, Any]], atoms_n: dict[str, dict[str, Any]],
) -> frozenset[str]:
    """Refs cited by >=3 distinct definitions in either version.

    Incorporation-by-reference boilerplate (exhibit/schedule attachments
    named from definition after definition) repeats across definitions;
    identity-bearing refs are term-specific. Frequency, not kind, is the
    predicate: a section cited by many definitions is boilerplate too.
    """
    out: set[str] = set()
    for atoms in (atoms_o, atoms_n):
        counts: dict[str, int] = {}
        for a in atoms.values():
            for ref in a["crossrefs"]:
                counts[ref] = counts.get(ref, 0) + 1
        out.update(r for r, c in counts.items() if c >= _DT_BOILERPLATE_MIN_DOCS)
    return frozenset(out)


def _dt_substantive(atoms: dict[str, Any], boilerplate: frozenset[str] = frozenset()) -> bool:
    """True when atoms carry matched-able substance: a numeric bound, a
    formula (operator + operand scope), or a non-boilerplate cross-ref.
    Operators/counts alone never count -- empty fingerprints are trivially
    equal and must not certify a rename."""
    return bool(
        atoms["bounds"] or atoms["formulas"]
        or [r for r in atoms["crossrefs"] if r not in boilerplate]
    )


def _dt_fingerprint(atoms: dict[str, Any], crossrefs: Sequence[str]) -> tuple[Any, ...]:
    return (
        tuple(sorted(_dt_bound_key(b) for b in atoms["bounds"])),
        tuple(atoms["operators"]),
        tuple(sorted(crossrefs)),
        atoms["exclusion_count"],
        atoms["enum_count"],
        tuple(sorted((f["operator"], tuple(f["values"])) for f in atoms["formulas"])),
    )


def _dt_is_continuation(seg: str) -> bool:
    head = (seg or "")[:48]
    if re.match(r"(?:\([A-Za-z]{1,3}\)|[A-Za-z]\)|\d{1,2}\))\s", head):
        return True
    if re.match(r"(?:and|or)\s+\(", head):
        return True
    return bool(head[:1].islower())


def _dt_means_span_end(text: str, start: int, hard_end: int) -> int:
    end = hard_end
    pos = start
    while True:
        m = _DT_SENT_BOUND_RE.search(text, pos, hard_end)
        if not m:
            break
        nxt = text[m.end():hard_end].lstrip()
        if _dt_is_continuation(nxt):
            pos = m.end()
            continue
        end = m.start()
        break
    return end


def _dt_sentence_at(text: str, pos: int, hard_end: int | None = None) -> str:
    text = text or ""
    hard_end = len(text) if hard_end is None else min(hard_end, len(text))
    lo = 0
    for m in _DT_SENT_BOUND_RE.finditer(text, 0, hard_end):
        if m.end() <= pos:
            lo = m.end()
        elif m.start() >= pos:
            return text[lo:m.start()].strip()
    return text[lo:hard_end].strip()


def _dt_first_sentence(span: str) -> str:
    text = " ".join((span or "").split())
    m = _DT_SENT_BOUND_RE.search(text, 8)
    head = text[:m.end()].strip() if m else text
    if len(head) > 400:
        head = head[:400].rsplit(" ", 1)[0]
    return head


def _dt_definitions(doc: Document) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    graph = None
    try:
        graph = build_graph(doc)
    except Exception:
        graph = None
    chunks: list[tuple[str, str, int]] = []
    if graph is not None:
        for node in iter_nodes(graph.tree):
            if node.level == 0:
                continue
            text = "\n".join(x for x in (node.title, node.body) if x and x.strip()).strip()
            if text:
                chunks.append((node.id, text, int(node.page_start or 1)))
    if not chunks and doc is not None:
        for p in doc.pages:
            if (p.text or "").strip():
                chunks.append((f"Page {p.number}", p.text or "", int(p.number)))
    for node_id, text, pg0 in chunks:
        matches: list[tuple[int, int, str, str]] = []
        for m in _DT_MEANS_RE.finditer(text):
            matches.append((m.start(), m.end(), m.group(1), "means"))
        for m in _DT_PAREN_RE.finditer(text):
            matches.append((m.start(), m.end(), m.group(1), "paren"))
        matches.sort()
        starts = [mm[0] for mm in matches]
        for idx, (s, e, raw_term, kind) in enumerate(matches):
            term = " ".join((raw_term or "").split()).strip(" ,;:")
            tnorm = term.lower()
            if (len(term) < 4 or len(term) > 60 or tnorm in _DEF_STOPLIST
                    or _DT_ROMAN_RE.match(term) or tnorm in recs):
                continue
            hard_end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
            if kind == "means":
                span = text[s:_dt_means_span_end(text, e, hard_end)]
            else:
                span = _dt_sentence_at(text, s, hard_end)
            recs[tnorm] = {
                "term": term, "term_norm": tnorm, "node_id": node_id,
                "page_number": pg0, "verbatim": _dt_first_sentence(span),
                "span": span.strip(), "match_kind": kind,
            }
    if graph is not None:
        for tnorm, dt in graph.definitions.items():
            if tnorm not in recs:
                recs[tnorm] = {
                    "term": dt.term, "term_norm": tnorm, "node_id": dt.node_id,
                    "page_number": int(dt.page_number or 1), "verbatim": dt.verbatim,
                    "span": (dt.verbatim or "").strip(), "match_kind": "graph",
                }
    return recs


def _dt_cite(doc: Document | None, rec: dict[str, Any] | None,
             span_pos: int | None = None) -> tuple[str, int]:
    if doc is None or rec is None:
        return "", int((rec or {}).get("page_number") or 1)
    cands: list[str] = []
    if span_pos is not None:
        cands.append(_dt_sentence_at(rec.get("span") or "", span_pos))
    cands.append(rec.get("verbatim") or "")
    for cand in cands:
        clean = " ".join((cand or "").split())
        if len(clean) > 400:
            clean = clean[:400].rsplit(" ", 1)[0]
        if len(clean) < 6:
            continue
        loc = grounding.locate(clean, doc.pages, exact=True)
        if loc is not None:
            return clean, int(loc["page_number"])
    return "", int(rec.get("page_number") or 1)


def _dt_title_key(title: str, canon: str) -> str:
    toks = _norm_text(title or "").split()
    id_toks = {t for t in re.split(r"[^a-z0-9]+", canon or "") if t}
    kind_toks = {"section", "sec", "clause", "article", "art", "item", "part",
                 "chapter", "paragraph", "para", "rule", "schedule", "exhibit",
                 "appendix", "appendices", "annex", "addendum", "attachment", "§"}
    while toks and (toks[0] in kind_toks or toks[0] in id_toks
                    or all(p in id_toks for p in re.split(r"[^a-z0-9]+", toks[0]) if p)
                    or re.fullmatch(r"\d+", toks[0]) or re.fullmatch(r"[ivxlc]+", toks[0])
                    or toks[0] in ("no", "number")):
        toks.pop(0)
    return " ".join(toks)


def _dt_renumber_map(old_doc: Document, new_doc: Document) -> dict[str, str]:
    """Old section ref -> new ref for title-identical sections (renumber only)."""

    def _cmap(doc: Document) -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
        by_key: dict[str, tuple[str, str]] = {}
        counts: dict[str, int] = {}
        try:
            tree = build_tree(doc)
        except Exception:
            return by_key, counts
        for node in iter_nodes(tree):
            if node.level == 0:
                continue
            canon = _canon_nid(node.id or "")
            if not canon:
                continue
            key = _dt_title_key(node.title or node.id or "", canon)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            by_key.setdefault(key, (canon, _canon_bare(node.id or "")))
        return by_key, counts

    old_map, old_counts = _cmap(old_doc)
    new_map, new_counts = _cmap(new_doc)
    out: dict[str, str] = {}
    for key, (co, bo) in old_map.items():
        if old_counts.get(key, 0) != 1 or new_counts.get(key, 0) != 1 or key not in new_map:
            continue
        cn, bn = new_map[key]
        if co == cn and bo == bn:
            continue
        out[co] = cn
        if bo:
            out[bo] = bn
    return out


def _dt_remap_ref(ref: str, renumber: dict[str, str]) -> str:
    if ref in renumber:
        return renumber[ref]
    parts = (ref or "").split(None, 1)
    if len(parts) == 2 and parts[1] in renumber:
        mapped = renumber[parts[1]]
        return mapped if " " in mapped else f"{parts[0]} {mapped}"
    return ref


def _dt_common_term_mutations(
    rec_o: dict[str, Any], rec_n: dict[str, Any],
    atoms_o: dict[str, Any], atoms_n: dict[str, Any],
    old_doc: Document, new_doc: Document,
    old_id: str, new_id: str, renumber: dict[str, str],
    dropped: list[int],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    span_o = rec_o.get("span") or ""
    span_n = rec_n.get("span") or ""

    def _mk(kind: str, **extra: Any) -> dict[str, Any]:
        return {
            "kind": kind,
            "term": rec_n.get("term") or rec_o.get("term"),
            "term_norm": rec_n.get("term_norm") or rec_o.get("term_norm"),
            "old_term": rec_o.get("term"), "new_term": rec_n.get("term"),
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": rec_o.get("node_id"), "new_section_id": rec_n.get("node_id"),
            "atoms_old": _dt_atoms_public(atoms_o),
            "atoms_new": _dt_atoms_public(atoms_n),
            **extra,
        }

    def _finish(f: dict[str, Any], pos_o: int | None, pos_n: int | None) -> None:
        verb_o, page_o = _dt_cite(old_doc, rec_o, pos_o)
        verb_n, page_n = _dt_cite(new_doc, rec_n, pos_n)
        if not verb_o or not verb_n:
            dropped[0] += 1
            return
        f["old_verbatim"], f["old_page_number"] = verb_o, page_o
        f["new_verbatim"], f["new_page_number"] = verb_n, page_n
        out.append(f)

    # --- numeric bounds: cancel exact, flag operator-only moves, pair rest
    by_unit_o: dict[str, list[dict[str, Any]]] = {}
    by_unit_n: dict[str, list[dict[str, Any]]] = {}
    for b in atoms_o["bounds"]:
        by_unit_o.setdefault(b["unit"], []).append(b)
    for b in atoms_n["bounds"]:
        by_unit_n.setdefault(b["unit"], []).append(b)
    for unit in sorted(set(by_unit_o) | set(by_unit_n)):
        olds = list(by_unit_o.get(unit, []))
        news = list(by_unit_n.get(unit, []))
        rem_o: list[dict[str, Any]] = []
        avail_n: list[dict[str, Any]] = list(news)
        for o in olds:
            hit = next((n for n in avail_n if _num_close(o, n)), None)
            if hit is None:
                rem_o.append(o)
                continue
            avail_n.remove(hit)
            op_o, op_n = o.get("operator"), hit.get("operator")
            if op_o == op_n or op_o in ("greater_of", "lesser_of") or op_n in ("greater_of", "lesser_of"):
                continue
            _finish(_mk(
                "OPERATOR_CHANGED", unit=unit,
                old_raw=o["raw"], new_raw=hit["raw"],
                old_value=o["value"], new_value=hit["value"],
                old_operator=op_o, new_operator=op_n,
                delta=0.0, rel_delta=0.0,
                impact_usd=(0.0 if unit == "money" else None),
            ), o["start"], hit["start"])
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        still_n = list(avail_n)
        for o in rem_o:
            o_ctx = _num_context(span_o, o["start"], o["end"])
            best = None
            best_sim = 0.2
            for n in still_n:
                sim = _jaccard(o_ctx, _num_context(span_n, n["start"], n["end"]))
                if sim > best_sim:
                    best, best_sim = n, sim
            if best is not None:
                pairs.append((o, best))
                still_n.remove(best)
        paired_o = {id(o) for o, _ in pairs}
        for o, n in pairs:
            delta = float(n["value"]) - float(o["value"])
            rel = (delta / abs(float(o["value"]))) if float(o["value"]) else None
            _finish(_mk(
                "NUMERIC_CHANGED", unit=unit,
                old_raw=o["raw"], new_raw=n["raw"],
                old_value=o["value"], new_value=n["value"],
                old_operator=o.get("operator"), new_operator=n.get("operator"),
                delta=delta, rel_delta=rel,
                impact_usd=(abs(delta) if unit == "money" else None),
            ), o["start"], n["start"])
        for o in rem_o:
            if id(o) in paired_o:
                continue
            verb_o, page_o = _dt_cite(old_doc, rec_o, o["start"])
            if not verb_o:
                dropped[0] += 1
                continue
            out.append(_mk(
                "NUMERIC_REMOVED", unit=unit,
                old_raw=o["raw"], new_raw=None,
                old_value=o["value"], new_value=None,
                old_operator=o.get("operator"), new_operator=None,
                delta=None, rel_delta=None, impact_usd=None,
                old_verbatim=verb_o, old_page_number=page_o,
                new_verbatim="", new_page_number=None,
            ))
        for n in still_n:
            verb_n, page_n = _dt_cite(new_doc, rec_n, n["start"])
            if not verb_n:
                dropped[0] += 1
                continue
            out.append(_mk(
                "NUMERIC_ADDED", unit=unit,
                old_raw=None, new_raw=n["raw"],
                old_value=None, new_value=n["value"],
                old_operator=None, new_operator=n.get("operator"),
                delta=None, rel_delta=None, impact_usd=None,
                old_verbatim="", old_page_number=None,
                new_verbatim=verb_n, new_page_number=page_n,
            ))

    # --- greater_of / lesser_of formula structure
    def _fsigs(atoms: dict[str, Any]) -> list[tuple[str, tuple[float, ...]]]:
        return [(f["operator"], tuple(f["values"])) for f in atoms["formulas"]]

    sigs_o, sigs_n = _fsigs(atoms_o), _fsigs(atoms_n)
    if sorted(sigs_o) != sorted(sigs_n):
        rem_o_f = list(sigs_o)
        rem_n_f = list(sigs_n)
        for sig in list(rem_o_f):
            if sig in rem_n_f:
                rem_o_f.remove(sig)
                rem_n_f.remove(sig)
        flips: list[tuple[tuple[str, tuple[float, ...]], tuple[str, tuple[float, ...]]]] = []
        used_n: set[int] = set()
        for sig_o in rem_o_f:
            for j, sig_n in enumerate(rem_n_f):
                if j in used_n:
                    continue
                if sig_o[1] == sig_n[1] and sig_o[0] != sig_n[0]:
                    flips.append((sig_o, sig_n))
                    used_n.add(j)
                    break
        for sig_o, sig_n in flips:
            _finish(_mk(
                "FORMULA_OPERATOR_FLIPPED",
                old_formula={"operator": sig_o[0], "values": list(sig_o[1])},
                new_formula={"operator": sig_n[0], "values": list(sig_n[1])},
                old_operator=sig_o[0], new_operator=sig_n[0],
            ), None, None)
        leftover_o = list(rem_o_f)
        for sig_o, _sig_n in flips:
            if sig_o in leftover_o:
                leftover_o.remove(sig_o)
        leftover_n = [s for j, s in enumerate(rem_n_f) if j not in used_n]
        _pure_value_change = (
            bool(leftover_o) and bool(leftover_n)
            and sorted(s[0] for s in leftover_o) == sorted(s[0] for s in leftover_n)
            and len(leftover_o) == len(leftover_n)
        )
        if (leftover_o or leftover_n) and not _pure_value_change:
            _finish(_mk(
                "FORMULA_CHANGED",
                old_formulas=[{"operator": s[0], "values": list(s[1])} for s in leftover_o],
                new_formulas=[{"operator": s[0], "values": list(s[1])} for s in leftover_n],
            ), None, None)

    # --- exclusion counts
    if atoms_o["exclusion_count"] != atoms_n["exclusion_count"]:
        _finish(_mk(
            "EXCLUSION_COUNT_CHANGED",
            old_count=atoms_o["exclusion_count"], new_count=atoms_n["exclusion_count"],
            direction=("increased" if atoms_n["exclusion_count"] > atoms_o["exclusion_count"] else "decreased"),
            old_triggers=atoms_o["exclusion_triggers"],
            new_triggers=atoms_n["exclusion_triggers"],
        ), None, None)

    # --- enumerated item counts (renumbering keeps the count: no drift)
    if atoms_o["enum_count"] != atoms_n["enum_count"]:
        _finish(_mk(
            "ENUMERATED_ITEM_COUNT_CHANGED",
            old_count=atoms_o["enum_count"], new_count=atoms_n["enum_count"],
            direction=("increased" if atoms_n["enum_count"] > atoms_o["enum_count"] else "decreased"),
        ), None, None)

    # --- cross-ref sets (old side remapped through the renumber map)
    refs_o = [_dt_remap_ref(r, renumber) for r in atoms_o["crossrefs"]]
    orig_by_remapped: dict[str, str] = {}
    for orig, remapped in zip(atoms_o["crossrefs"], refs_o):
        orig_by_remapped.setdefault(remapped, orig)
    set_o, set_n = set(refs_o), set(atoms_n["crossrefs"])
    for ref in sorted(set_n - set_o):
        kind, _, tok = ref.partition(" ")
        verb_n, page_n = _dt_cite(new_doc, rec_n)
        if not verb_n:
            dropped[0] += 1
            continue
        out.append(_mk(
            "XREF_ADDED", ref=ref, ref_kind=kind, ref_token=tok,
            old_verbatim="", old_page_number=None,
            new_verbatim=verb_n, new_page_number=page_n,
        ))
    for ref in sorted(set_o - set_n):
        kind, _, tok = ref.partition(" ")
        verb_o, page_o = _dt_cite(old_doc, rec_o)
        if not verb_o:
            dropped[0] += 1
            continue
        out.append(_mk(
            "XREF_REMOVED", ref=orig_by_remapped.get(ref, ref),
            ref_canonical=ref, ref_kind=kind, ref_token=tok,
            old_verbatim=verb_o, old_page_number=page_o,
            new_verbatim="", new_page_number=None,
        ))
    return out


def _dt_diff_pair(
    old_entry: tuple[str, Document] | None,
    new_entry: tuple[str, Document] | None,
    dropped: list[int],
) -> dict[str, Any]:
    old_id = old_entry[0] if old_entry else None
    new_id = new_entry[0] if new_entry else None
    old_doc = old_entry[1] if old_entry else None
    new_doc = new_entry[1] if new_entry else None
    recs_o = _dt_definitions(old_doc) if old_doc is not None else {}
    recs_n = _dt_definitions(new_doc) if new_doc is not None else {}
    atoms_o = {tn: _dt_atoms(r.get("span") or "") for tn, r in recs_o.items()}
    atoms_n = {tn: _dt_atoms(r.get("span") or "") for tn, r in recs_n.items()}
    renumber = _dt_renumber_map(old_doc, new_doc) if (old_doc is not None and new_doc is not None) else {}

    def _remapped_refs(tn: str) -> list[str]:
        return [_dt_remap_ref(r, renumber) for r in atoms_o[tn]["crossrefs"]]

    fp_o = {tn: _dt_fingerprint(atoms_o[tn], _remapped_refs(tn)) for tn in recs_o}
    fp_n = {tn: _dt_fingerprint(atoms_n[tn], atoms_n[tn]["crossrefs"]) for tn in recs_n}

    only_o = sorted(set(recs_o) - set(recs_n))
    only_n = sorted(set(recs_n) - set(recs_o))
    mutations: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    cosmetic: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    unchanged: list[str] = []

    # PATCH_AMENDMENT (H2.1/H2.2): in a short amending instrument, terms
    # doc_b never mentions are unchanged, not DEFINITION_REMOVED — only an
    # explicit delete-definition directive removes a term. Full
    # replacements (restated agreements) keep removal semantics.
    patch_unmentioned: list[str] = []
    if old_doc is not None and new_doc is not None and only_o:
        _full_n = "\n".join(p.text or "" for p in new_doc.pages)
        _low_n = _full_n.lower()
        if "hereby amended" in _low_n or "amendment no" in _low_n:
            try:
                from .clauses import _cov_amendment_directives, _cov_is_patch_amendment
                if _cov_is_patch_amendment(
                        _full_n, len(_section_map(old_doc)), len(_section_map(new_doc))):
                    _deleted_terms = {
                        " ".join(str(d.get("term") or "").lower().split())
                        for d in _cov_amendment_directives(_full_n)
                        if d.get("op") == "delete_definition" and d.get("term")
                    }
                    patch_unmentioned = [tn for tn in only_o if tn not in _deleted_terms]
                    if patch_unmentioned:
                        _skip = set(patch_unmentioned)
                        only_o = [tn for tn in only_o if tn not in _skip]
                        unchanged.extend(patch_unmentioned)
            except Exception:
                patch_unmentioned = []

    # Cosmetic renames first: added/removed pairs with identical atoms are a
    # single rename record, never a dropped-plus-added pair. A rename claim
    # needs positive matched identity: fingerprint equality already forces
    # both sides to carry the same atoms, so requiring one substantive atom
    # (bound, formula, or non-boilerplate cross-ref) on either side
    # certifies both. Vacuous empty-equal fingerprints and boilerplate-only
    # matches collide unrelated definitions; those stay REMOVED+ADDED as
    # AMBIGUOUS_RENAME candidates for the gate to escalate.
    boilerplate_refs = _dt_boilerplate_refs(atoms_o, atoms_n)
    used_n: set[str] = set()
    still_o: list[str] = []
    for tn_o in only_o:
        if not _dt_substantive(atoms_o[tn_o], boilerplate_refs):
            still_o.append(tn_o)
            continue
        match = next((tn_n for tn_n in only_n if tn_n not in used_n and fp_n[tn_n] == fp_o[tn_o]), None)
        if match is None:
            still_o.append(tn_o)
            continue
        verb_o, page_o = _dt_cite(old_doc, recs_o[tn_o])
        verb_n, page_n = _dt_cite(new_doc, recs_n[match])
        if not verb_o or not verb_n:
            dropped[0] += 1
            still_o.append(tn_o)
            continue
        used_n.add(match)
        shared = [
            {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
             "raw": b["raw"], "operator": b.get("operator")}
            for b in atoms_o[tn_o]["bounds"]
        ]
        cand = {
            "old_term": recs_o[tn_o]["term"], "new_term": recs_n[match]["term"],
            "old_term_norm": tn_o, "new_term_norm": match,
            "classification": "COSMETIC_RENAME", "shared_bounds": shared,
            "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
            "atoms_new": _dt_atoms_public(atoms_n[match]),
        }
        candidates.append(cand)
        cosmetic.append({
            "kind": "COSMETIC_RENAME",
            "suggested_gate_outcome": "SUPPRESS_COSMETIC", "gate_confirmed": False,
            "old_term": recs_o[tn_o]["term"], "new_term": recs_n[match]["term"],
            "old_term_norm": tn_o, "new_term_norm": match,
            "term": recs_n[match]["term"], "term_norm": match,
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": recs_o[tn_o].get("node_id"),
            "new_section_id": recs_n[match].get("node_id"),
            "old_page_number": page_o, "new_page_number": page_n,
            "old_verbatim": verb_o, "new_verbatim": verb_n,
            "shared_bounds": shared,
            "atoms_old": cand["atoms_old"], "atoms_new": cand["atoms_new"],
        })
    only_o = still_o
    only_n = [tn for tn in only_n if tn not in used_n]

    # Partial-overlap rename candidates: evidence for the confirmation gate,
    # never suppression on their own.
    for tn_o in only_o:
        keys_o = {_dt_bound_key(b, with_operator=False) for b in atoms_o[tn_o]["bounds"]}
        for tn_n in only_n:
            keys_n = {_dt_bound_key(b, with_operator=False) for b in atoms_n[tn_n]["bounds"]}
            shared_keys = keys_o & keys_n
            insufficient = not shared_keys and fp_o[tn_o] == fp_n[tn_n]
            if not shared_keys and not insufficient:
                continue
            shared = [
                {"value": b["value"], "unit": b["unit"], "currency": b["currency"],
                 "raw": b["raw"], "operator": b.get("operator")}
                for b in atoms_o[tn_o]["bounds"]
                if _dt_bound_key(b, with_operator=False) in shared_keys
            ]
            candidates.append({
                "old_term": recs_o[tn_o]["term"], "new_term": recs_n[tn_n]["term"],
                "old_term_norm": tn_o, "new_term_norm": tn_n,
                "classification": "AMBIGUOUS_RENAME", "shared_bounds": shared,
                "reason": "insufficient_atoms" if insufficient else "shared_bounds",
                "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
                "atoms_new": _dt_atoms_public(atoms_n[tn_n]),
            })

    for tn_o in only_o:
        verb_o, page_o = _dt_cite(old_doc, recs_o[tn_o])
        if not verb_o:
            dropped[0] += 1
            continue
        mutations.append({
            "kind": "DEFINITION_REMOVED",
            "term": recs_o[tn_o]["term"], "term_norm": tn_o,
            "old_term": recs_o[tn_o]["term"], "new_term": None,
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": recs_o[tn_o].get("node_id"), "new_section_id": None,
            "old_page_number": page_o, "new_page_number": None,
            "old_verbatim": verb_o, "new_verbatim": "",
            "atoms_old": _dt_atoms_public(atoms_o[tn_o]),
            "atoms_new": _dt_empty_atoms_public(),
        })
    for tn_n in only_n:
        verb_n, page_n = _dt_cite(new_doc, recs_n[tn_n])
        if not verb_n:
            dropped[0] += 1
            continue
        mutations.append({
            "kind": "DEFINITION_ADDED",
            "term": recs_n[tn_n]["term"], "term_norm": tn_n,
            "old_term": None, "new_term": recs_n[tn_n]["term"],
            "old_doc_id": old_id, "new_doc_id": new_id,
            "old_section_id": None, "new_section_id": recs_n[tn_n].get("node_id"),
            "old_page_number": None, "new_page_number": page_n,
            "old_verbatim": "", "new_verbatim": verb_n,
            "atoms_old": _dt_empty_atoms_public(),
            "atoms_new": _dt_atoms_public(atoms_n[tn_n]),
        })

    for tn in sorted(set(recs_o) & set(recs_n)):
        found = _dt_common_term_mutations(
            recs_o[tn], recs_n[tn], atoms_o[tn], atoms_n[tn],
            old_doc, new_doc, old_id, new_id, renumber, dropped,
        )
        if found:
            mutations.extend(found)
            continue
        if _norm_text(recs_o[tn].get("span") or "") != _norm_text(recs_n[tn].get("span") or ""):
            verb_o, page_o = _dt_cite(old_doc, recs_o[tn])
            verb_n, page_n = _dt_cite(new_doc, recs_n[tn])
            if verb_o and verb_n:
                suppressed.append({
                    "kind": "SUPPRESS_FORMATTING",
                    "gate_outcome": "SUPPRESS_FORMATTING",
                    "term": recs_n[tn]["term"], "term_norm": tn,
                    "old_term": recs_o[tn]["term"], "new_term": recs_n[tn]["term"],
                    "old_doc_id": old_id, "new_doc_id": new_id,
                    "old_section_id": recs_o[tn].get("node_id"),
                    "new_section_id": recs_n[tn].get("node_id"),
                    "old_page_number": page_o, "new_page_number": page_n,
                    "old_verbatim": verb_o, "new_verbatim": verb_n,
                    "atoms_old": _dt_atoms_public(atoms_o[tn]),
                    "atoms_new": _dt_atoms_public(atoms_n[tn]),
                })
            else:
                dropped[0] += 1
                unchanged.append(tn)
        else:
            unchanged.append(tn)

    checked = (len(set(recs_o) & set(recs_n)) + len(only_o) + len(only_n)
               + len(cosmetic) + len(patch_unmentioned))
    return {
        "mutations": mutations, "suppressed": suppressed,
        "cosmetic_renames": cosmetic, "rename_candidates": candidates,
        "unchanged_terms": unchanged, "definitions_checked": checked,
    }


def _dt_coerce_side(obj: Any, default_id: str) -> list[tuple[str, Document]]:
    if isinstance(obj, Document):
        return [(default_id, obj)]
    if isinstance(obj, CorpusGraph):
        entries = sorted(obj.docs.items(), key=lambda kv: (kv[1].order_index, kv[0]))
        return [(str(did), cdoc.doc) for did, cdoc in entries]
    if isinstance(obj, dict):
        out: list[tuple[str, Document]] = []
        for did, val in obj.items():
            doc = val.doc if hasattr(val, "doc") and hasattr(val, "doc_id") else val
            out.append((str(did), doc))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for i, entry in enumerate(obj):
            if isinstance(entry, Document):
                out.append((f"doc{i}", entry))
            elif hasattr(entry, "doc") and hasattr(entry, "doc_id"):
                out.append((str(entry.doc_id), entry.doc))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                doc = entry[1].doc if hasattr(entry[1], "doc") and hasattr(entry[1], "doc_id") else entry[1]
                out.append((str(entry[0]), doc))
            else:
                raise ValueError(f"expected Document/(doc_id, Document) entry, got {type(entry).__name__}")
        return out
    raise TypeError(f"expected Document/dict/sequence/CorpusGraph, got {type(obj).__name__}")


def diff_defined_terms(
    old_docs: Any = None,
    new_docs: Any = None,
    *,
    docs: Any = None,
    sequence: Any = None,
) -> dict[str, Any]:
    """Structural diff of defined terms across sequential document versions.

    ``diff_defined_terms(old, new)`` pairs two versions (single documents
    pair with each other; larger rooms match by ``doc_id``, rooms shaped
    like :func:`diff_corpus_versions`). ``diff_defined_terms(docs)`` /
    ``diff_defined_terms(sequence=docs)`` diffs one ordered sequence
    consecutively; ordering follows temporal filed dates when every
    version carries one (``order_corrected`` reports the reorder).

    Only normalized atoms are compared -- numeric bounds (value, unit,
    scale, currency), operators (``>=``/``>``/``at least``/``greater of``
    ...), exclusion counts, enumerated-item counts, and cross-ref sets
    canonicalized through a section-title renumber map. Formatting-only
    churn (numbering style, punctuation, casing, typo fixes) yields zero
    drift and is recorded as ``SUPPRESS_FORMATTING`` evidence. A renamed
    term with identical atoms (at least one matched substantive atom --
    bound, formula, or non-boilerplate cross-ref; vacuous empty-equal and
    boilerplate-only pairs never certify a rename) yields one
    ``COSMETIC_RENAME`` producer record (``gate_confirmed`` is always
    ``False``; confirmation belongs to the downstream gate). Every mutation carries ``atoms_old`` /
    ``atoms_new`` as ``{bounds, operators, crossrefs}``, page-verified
    verbatims, and -- for money bounds -- ``impact_usd``. Definitions
    carry no headline denominator or period lengths, so
    ``headline_value`` / ``period_duration_*`` are not emitted; use
    ``rel_delta`` against the bound itself for materiality.
    """
    seq_obj = sequence if sequence is not None else docs
    if seq_obj is not None and old_docs is not None and new_docs is not None:
        raise ValueError("pass either (old_docs, new_docs) or one ordered sequence (docs=/sequence=)")
    if seq_obj is not None or new_docs is None:
        # One ordered sequence argument: sequential versions of one instrument.
        sequence_mode = True
        seq_source: Any = seq_obj if seq_obj is not None else old_docs
        if seq_source is None:
            raise ValueError("diff_defined_terms requires old_docs (and new_docs, or one ordered sequence)")
    else:
        sequence_mode = False
        seq_source = None

    date_cache: dict[tuple[str, int], str | None] = {}

    def _doc_date(doc_id: str, doc: Document) -> str | None:
        key = (doc_id, id(doc))
        if key not in date_cache:
            try:
                v = extract_validity(doc, doc_id)
                date_cache[key] = v.get("filed_at") or v.get("valid_from")
            except Exception:
                date_cache[key] = None
        return date_cache[key]

    order_corrected = False
    transitions: list[tuple[tuple[str, Document] | None, tuple[str, Document] | None]] = []
    if sequence_mode:
        entries = _dt_coerce_side(seq_source, "v1")
        if isinstance(seq_source, CorpusGraph):
            pass  # order_index order from coercion is authoritative
        else:
            dates = [_doc_date(did, doc) for did, doc in entries]
            if entries and all(dates):
                ordered = [e for _, e in sorted(zip(dates, entries), key=lambda p: p[0])]
                if [d for d, _ in ordered] != [d for d, _ in entries]:
                    entries = ordered
                    order_corrected = True
        transitions = [(entries[i], entries[i + 1]) for i in range(len(entries) - 1)]
    else:
        old_entries = _dt_coerce_side(old_docs, "v1")
        new_entries = _dt_coerce_side(new_docs, "v2")
        if len(old_entries) == 1 and len(new_entries) == 1:
            transitions = [(old_entries[0], new_entries[0])]
        else:
            omap = dict(old_entries)
            nmap = dict(new_entries)
            for did in sorted(set(omap) & set(nmap)):
                transitions.append(((did, omap[did]), (did, nmap[did])))
            for did in sorted(set(omap) - set(nmap)):
                transitions.append(((did, omap[did]), None))
            for did in sorted(set(nmap) - set(omap)):
                transitions.append((None, (did, nmap[did])))

    dropped = [0]
    mutations: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    cosmetic: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    unchanged: list[str] = []
    trans_summaries: list[dict[str, Any]] = []
    checked_total = 0
    for old_entry, new_entry in transitions:
        part = _dt_diff_pair(old_entry, new_entry, dropped)
        mutations.extend(part["mutations"])
        suppressed.extend(part["suppressed"])
        cosmetic.extend(part["cosmetic_renames"])
        candidates.extend(part["rename_candidates"])
        for tn in part["unchanged_terms"]:
            if tn not in unchanged:
                unchanged.append(tn)
        checked_total += part["definitions_checked"]
        by_kind: dict[str, int] = {}
        for m in part["mutations"]:
            by_kind[m["kind"]] = by_kind.get(m["kind"], 0) + 1
        trans_summaries.append({
            "old_doc_id": old_entry[0] if old_entry else None,
            "new_doc_id": new_entry[0] if new_entry else None,
            "old_date": _doc_date(*old_entry) if old_entry else None,
            "new_date": _doc_date(*new_entry) if new_entry else None,
            "mutations": len(part["mutations"]),
            "by_kind": by_kind,
            "definitions_checked": part["definitions_checked"],
        })

    by_kind_all: dict[str, int] = {}
    for m in mutations:
        by_kind_all[m["kind"]] = by_kind_all.get(m["kind"], 0) + 1
    return {
        "mutations": mutations,
        "suppressed": suppressed,
        "cosmetic_renames": cosmetic,
        "rename_candidates": candidates,
        "unchanged_terms": unchanged,
        "transitions": trans_summaries,
        "order_corrected": order_corrected,
        "definitions_checked": checked_total,
        "decision": "NEEDS_REVIEW" if mutations else "VERIFIED",
        "grounded": True,
        "false_grounds": 0,
        "ungrounded_dropped": dropped[0],
        "cost_usd": 0.0,
        "counts": {
            "mutations": len(mutations),
            "by_kind": by_kind_all,
            "suppressed": len(suppressed),
            "cosmetic_renames": len(cosmetic),
            "rename_candidates": len(candidates),
            "unchanged_terms": len(unchanged),
            "transitions": len(trans_summaries),
        },
    }


