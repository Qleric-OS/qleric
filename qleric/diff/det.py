"""Covenant capacity diff helpers (_dc_* pipeline stages)."""

from __future__ import annotations

import copy as _copy
import weakref as _weakref
from dataclasses import replace
import re
from typing import Any, Mapping, Sequence

from .. import grounding
from ..ingest.types import Document
from ..layout.graph import _canon_nid

from ..temporal.validity import _coerce_doc_map, _jaccard, _norm_text, _section_map, _sentences, _tok_set
from .clauses import _cov_split_long_text, _dc_struck_ranges, _dc_struck_texts, locate_covenant_deltas
from .terms import _dt_coerce_side

DIFF_COVENANT_VERSION = "1.0"

__all__ = ["DIFF_COVENANT_VERSION", "pair_covenant_deltas", "build_delta_mini_doc", "synthesize_delta_pair"]

_DC_SIGN = "delta = after - before (post minus pre)"
_DC_DEFAULT_QUERY = ("Maximum permitted debt capacity under all baskets "
                     "and exceptions, and the metric level at which the "
                     "stricter basket is breached")


def _dc_fail(code: str, reasons: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False, "verified": False,
        "status": "UNRESOLVED_CLAUSE_DIFF", "decision": "NEEDS_REVIEW",
        "code": code, "reasons": reasons,
        "capacity_before": None, "capacity_after": None,
        "max_capacity_before": None, "max_capacity_after": None,
        "delta_usd": None, "delta_pct": None, "capacity_delta": None,
        "delta": None,
        "tipping_point_before": None, "tipping_point_after": None,
        "tipping_delta": None, "tipping_delta_pct": None,
        "direction": None,
        "new_unbounded_loopholes": [], "closed_unbounded_loopholes": [],
        "new_temporal_arbitrage": [], "closed_temporal_arbitrage": [],
        "per_basket": [], "basket_diffs": [],
        "mutated_clauses": 0, "mutated_clause_ids": [],
        "llm_calls": 0, "proposer_calls_before": 0, "proposer_calls_after": 0,
        "pre_compilations": 0, "post_compilations": 0,
        "sign_convention": _DC_SIGN, "cost_usd": 0.0,
        "diff_covenant_version": DIFF_COVENANT_VERSION,
    }
    out.update(extra)
    return out


def _dc_is_program_like(obj: Any) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "program") and hasattr(obj, "status"):
        return True
    if isinstance(obj, Mapping):
        return any(k in obj for k in ("program_id", "baskets", "exceptions",
                                      "predicate")) and "pages" not in obj
    return type(obj).__name__ == "RuleProgram"


def _dc_unwrap_program(obj: Any) -> tuple[Any, dict[str, Any]]:
    prog = getattr(obj, "program", None)
    if prog is not None and hasattr(obj, "status"):
        facts = getattr(obj, "facts", None) or {}
        return prog, dict(facts) if isinstance(facts, Mapping) else {}
    if isinstance(obj, Mapping) and "program" in obj and "program_id" not in obj:
        facts = obj.get("facts") or {}
        return obj.get("program"), dict(facts) if isinstance(facts, Mapping) else {}
    return obj, {}


def _dc_locator_records(locator_res: Any) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """(records, dropped_ungrounded, raw) from a locator-shaped value."""
    dropped = 0
    if isinstance(locator_res, Mapping):
        dropped = int(locator_res.get("dropped_ungrounded")
                      or locator_res.get("ungrounded_dropped") or 0)
        for key in ("deltas", "records", "mutations", "clauses"):
            vals = locator_res.get(key)
            if isinstance(vals, (list, tuple)):
                return [dict(r) if isinstance(r, Mapping) else {"raw": r}
                        for r in vals], dropped, dict(locator_res)
        part = locator_res.get("partition")
        if isinstance(part, Mapping):
            recs: list[dict[str, Any]] = []
            for key in ("modified", "added", "deleted"):
                for entry in part.get(key) or []:
                    if isinstance(entry, Mapping):
                        recs.append(dict(entry))
                    elif isinstance(entry, str):
                        doc, _, sec = entry.partition("#")
                        recs.append({"kind": key, "doc_id": doc or None,
                                     "section_id": sec or entry})
            return recs, dropped, dict(locator_res)
        return [], dropped, dict(locator_res)
    if isinstance(locator_res, (list, tuple)):
        return [dict(r) if isinstance(r, Mapping) else {"raw": r}
                for r in locator_res], 0, {}
    return [], 0, {}


def _dc_fallback_records(old_docs: Any, new_docs: Any) -> tuple[list[dict[str, Any]], int]:
    """Section-level fallback diff when the locator yields no records."""
    m1, m2 = _coerce_doc_map(old_docs), _coerce_doc_map(new_docs)
    recs: list[dict[str, Any]] = []
    for did in sorted(set(m1) | set(m2)):
        s1 = _section_map(m1[did]) if did in m1 else {}
        s2 = _section_map(m2[did]) if did in m2 else {}
        for cn in sorted(set(s1) - set(s2)):
            e = s1[cn]
            recs.append({"kind": "deleted", "doc_id": did, "section_id": e["section_id"],
                         "old_verbatim": e["verbatim"]})
        for cn in sorted(set(s2) - set(s1)):
            e = s2[cn]
            recs.append({"kind": "added", "doc_id": did, "section_id": e["section_id"],
                         "new_verbatim": e["verbatim"]})
        for cn in sorted(set(s1) & set(s2)):
            if s1[cn]["norm"] != s2[cn]["norm"]:
                recs.append({"kind": "modified", "doc_id": did,
                             "section_id": s2[cn]["section_id"],
                             "old_verbatim": s1[cn]["verbatim"],
                             "new_verbatim": s2[cn]["verbatim"],
                             "new_text": s2[cn]["text"]})
    return recs, 0


def _dc_doc_map(side: Any, default_id: str) -> dict[str, Document]:
    return {did: doc for did, doc in _dt_coerce_side(side, default_id)}


# Per-Document _section_map memo: _section_map rebuilds the tree and
# re-locates every heading verbatim over all pages (~0.3s on a 116-page
# agreement). The guard-join stage resolves section text once per
# unchanged section, so a fresh map per call cost ~100s on pkg06.
# Weakref-guarded: identity-checked hit, evicted when the Document dies.
_DC_SECTION_MAP_CACHE: dict[int, tuple[Any, dict[str, dict[str, Any]]]] = {}


def _dc_section_map_cached(doc: Document) -> dict[str, dict[str, Any]]:
    key = id(doc)
    hit = _DC_SECTION_MAP_CACHE.get(key)
    if hit is not None and hit[0]() is doc:
        return hit[1]
    sm = _section_map(doc)
    try:
        ref = _weakref.ref(doc, lambda _r, k=key: _DC_SECTION_MAP_CACHE.pop(k, None))
    except TypeError:
        return sm
    _DC_SECTION_MAP_CACHE[key] = (ref, sm)
    return sm


def _dc_section_text(side_map: Mapping[str, Document], doc_id: Any,
                     section_id: Any) -> str | None:
    if not section_id:
        return None
    cn = _canon_nid(str(section_id))
    candidates: list[Document] = []
    if doc_id and str(doc_id) in side_map:
        candidates.append(side_map[str(doc_id)])
    for doc in side_map.values():
        if doc not in candidates:
            candidates.append(doc)
    cache: dict[int, dict[str, dict[str, Any]]] = {}
    for doc in candidates:
        sm = cache.setdefault(id(doc), _dc_section_map_cached(doc))
        entry = sm.get(cn)
        if entry:
            _txt = entry.get("text") or entry.get("verbatim") or ""
            if len(_txt) > 3000:
                _parts = _cov_split_long_text(_txt)
                if len(_parts) > 1:
                    return _parts[0][1]
            return _txt or None
    # Sub-segmented pseudo-sections (definition/item headings inside a
    # giant container node): scan split chunks of every section text.
    want = str(section_id).strip().lower()
    for doc in candidates:
        sm = cache.setdefault(id(doc), _dc_section_map_cached(doc))
        for entry in sm.values():
            for sub_id, sub_text in _cov_split_long_text(entry.get("text") or ""):
                if sub_id and (sub_id.strip().lower() == want
                               or _canon_nid(sub_id) == cn):
                    return sub_text
    return None


def _dc_resolve_text(rec: Mapping[str, Any], side_map: Mapping[str, Document],
                     *, new_side: bool) -> str | None:
    sec_text = _dc_section_text(
        side_map,
        rec.get("doc_id") or (rec.get("new_doc_id") if new_side
                              else rec.get("old_doc_id")),
        rec.get("section_id") or (rec.get("new_section_id") if new_side
                                  else rec.get("old_section_id")))
    if sec_text:
        return sec_text
    for key in (("new_text", "text_new", "new_verbatim", "verbatim_new")
                if new_side else
                ("old_text", "text_old", "old_verbatim", "verbatim_old")):
        v = rec.get(key)
        if isinstance(v, str) and v.strip():
            return v
    v = rec.get("text") or rec.get("verbatim")
    return v if isinstance(v, str) and v.strip() else None


def _dc_align_doc_ids(facts: Any, docs_arg: Any) -> dict[str, Any]:
    """Rewrite fact ``doc_id``s to the keys guard/solve will use for
    ``docs_arg``, by locating each verbatim (never inventing text)."""
    if not isinstance(facts, Mapping) or not facts:
        return dict(facts) if isinstance(facts, Mapping) else {}
    if isinstance(docs_arg, Mapping) and docs_arg:
        eff = dict(docs_arg)
    else:
        try:
            from ..program import _doc_map as _prog_doc_map
            eff = _prog_doc_map(docs_arg) or {}
        except Exception:
            eff = {}
    if not eff:
        return dict(facts)
    out: dict[str, Any] = {}
    for fn, rec in facts.items():
        if isinstance(rec, Mapping) and isinstance(rec.get("verbatim"), str):
            rec = dict(rec)
            _hit_did = None
            for did, doc in eff.items():
                if grounding.locate(str(rec["verbatim"]), doc.pages, exact=True):
                    _hit_did = did
                    break
            if _hit_did is None:
                _relocated = _dc_relocate_verbatim(str(rec["verbatim"]), eff)
                if _relocated != rec["verbatim"]:
                    for did, doc in eff.items():
                        if grounding.locate(_relocated, doc.pages, exact=True):
                            rec["verbatim"] = _relocated
                            _hit_did = did
                            break
            if _hit_did is not None:
                rec["doc_id"] = _hit_did
        out[fn] = rec
    return out


def _dc_relocate_verbatim(verb: str, side_map: Mapping[str, Document]) -> str:
    """Exact page substring for a whitespace-normalized verbatim.

    Partial-compile facts cite section texts whose internal joins can
    differ from page text; relocate by word-sequence regex and return
    the exact page span so side-doc grounding locates it verbatim.
    """
    if not verb:
        return verb
    for doc in side_map.values():
        if grounding.locate(verb, doc.pages, exact=True) is not None:
            return verb
    words = [re.escape(w) for w in str(verb).split() if w]
    if words:
        pat = re.compile(r"\s+".join(words))
        for doc in side_map.values():
            full = "\n".join(p.text or "" for p in doc.pages)
            m = pat.search(full)
            if m:
                return m.group(0)
    # Struck-stripped verbatims (batch compile sees clean text) do not
    # word-match the original page sentence (struck run interspersed):
    # relocate by the sentence carrying the same amount digits. The
    # full sentence contains the struck span, so the guard's unstuck
    # check rejects it; return a window around the inserted amount
    # that excludes the struck amount (pkg02 "$ 175,000,000
    # 200,000,000" redlines ground only as unstruck windows).
    _amounts = _DC_DET_AMOUNT_RE.findall(str(verb))
    if _amounts:
        _last = _amounts[-1]
        _comma_digits = _last[1] if len(_last) > 1 else ""
        _digits = re.sub(r"[$\s,]", "", _comma_digits)
        if _digits:
            for doc in side_map.values():
                full = "\n".join(p.text or "" for p in doc.pages)
                for sent in _sentences(full):
                    if _digits not in re.sub(r"[$\s,]", "", sent) \
                            or not grounding.locate(sent, doc.pages, exact=True):
                        continue
                    _win = _dc_unstuck_window(sent, _comma_digits, _digits)
                    if _win and grounding.locate(_win, doc.pages, exact=True):
                        try:
                            from ..struck import _span_is_struck
                            if _span_is_struck(doc, _win):
                                continue
                        except Exception:
                            pass
                        return _win
                    return sent
    return verb


def _dc_unstuck_window(sent: str, comma_digits: str, digits: str) -> str:
    """Window around the inserted amount in a redline sentence,
    excluding any struck amount digits before it."""
    pos = sent.find(comma_digits) if comma_digits else -1
    if pos < 0:
        pos = sent.find(digits)
    if pos < 0:
        return ""
    end = pos + (len(comma_digits) if comma_digits and sent.find(comma_digits) >= 0
                 else len(digits))
    start = max(0, pos - 60)
    # Exclude struck amounts: skip past any other comma-digit amount
    # before the inserted amount inside the window. (The amount regex
    # itself eats " 200" as a thousands group of the struck amount,
    # so match digit strings directly.)
    for _m in re.finditer(r"[\d][\d,]*(?:\.\d+)?", sent[:pos]):
        _md = re.sub(r"[$\s,]", "", _m.group(0))
        if _md and _md != digits and _m.end() > start:
            start = max(start, _m.end())
    while start < pos and not sent[start].isspace():
        start += 1
    while start < pos and sent[start].isspace():
        start += 1
    e = min(len(sent), end + 30)
    while e > end and not sent[e - 1].isspace():
        e -= 1
    out = sent[start:e].strip()
    return out if comma_digits in out or digits in out else ""


def _dc_verbatim_of(text: str, side_map: Mapping[str, Document]) -> str:
    """First $-bearing line of ``text`` that locates exactly, else first line."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    ordered = [ln for ln in lines if "$" in ln] + lines
    docs = list(side_map.values())
    for cand in ordered:
        if any(grounding.locate(cand, d.pages, exact=True) is not None for d in docs):
            return cand
    return ordered[0] if ordered else ""


_DC_DET_CUES = ("borrowing base", "total commitment", "revolving credit",
                "aggregate principal", "not to exceed", "commitment",
                "aggregate amount", "aggregate", "exceeding", "exceed",
                "amount equal", "principal amount", "tranche")
_DC_DET_AMOUNT_RE = re.compile(
    r"([$€])\s*([\d][\d,]*(?:[ ]\d{3})*(?:\.\d+)?)\s*(billion|million|thousand)?", re.I)
_DC_DET_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3}
# "from $A ... to $B" restatement: B is the operative endpoint, A the
# predecessor. Non-greedy bridge allows intervening words only.
_DC_DET_FROMTO_RE = re.compile(
    r"(?i)\bfrom\s+([$€][\d][\d,]*(?:\.\d+)?"
    r"(?:\s*(?:billion|million|thousand))?)\b[\s\S]{0,120}?"
    r"\bto\s+([$€][\d][\d,]*(?:\.\d+)?"
    r"(?:\s*(?:billion|million|thousand))?)\b")
# Enumeration boundaries inside giant sentences: ", (ii) ..." or
# " and (ii) ..." etc. (preamble sentences merge on the marker).
_DC_DET_ENUM_SPLIT_RE = re.compile(
    r"(?:\s*,\s*|\s+)\((?:[ivx]{1,4}|[a-z]{1,3}|\d{1,2})\)\s+")


def _dc_slugify(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")
    return slug[:64].strip("-") or ""


def _dc_label_slug(sent: str, pos: int | None = None) -> str | None:
    """Facility/defined-term label slug near an amount in ``sent``.

    With ``pos`` (amount offset), only text before the amount is
    considered and the LAST tranche/term mention before it wins (the
    label for that amount). Quoted defined term first, then
    tranche/base/commitment patterns, then the facility phrase ending
    at the amount cue. Returns None when unlabeled (never inherits a
    pre id by position/amount proximity alone).
    """
    # Eligible ONLY from a quoted defined-term heading pattern
    # ("X" means ...): sentence-fragment slugs are ineligible signals.
    body = (sent or "")[:pos] if pos is not None else (sent or "")
    qms = list(re.finditer(
        r"[“\"']([A-Z][A-Za-z0-9 /&\-]{2,60}?)[”\"']\s+"
        r"(?:means|shall\s+mean|has\s+the\s+meaning|refers\s+to)\b", body))
    if qms:
        slug = _dc_slugify(qms[-1].group(1))
        if slug:
            return slug
    return None


def _dc_det_proposer(docs_arg: Any = None, *, presence_exceptions: bool = False) -> Any:
    """Stateful deterministic proposer over captured document texts.

    Extraction runs on the full texts of ``docs_arg`` (not the ranked
    dossier excerpt, which can bury operative sentences on large
    packages); bindings cite per-doc ids. Repair rounds re-emit the
    same candidate (the synth loop aborts on fingerprint repeat rather
    than fabricating a variation).
    """
    cache: dict[str, Any] = {}

    def _candidate() -> dict[str, Any]:
        if "cand" in cache:
            return _copy.deepcopy(cache["cand"])
        texts: dict[str, str] = {}
        struck_by_doc: dict[str, list[tuple[int, int]]] = {}
        if docs_arg is not None:
            try:
                for did, doc in _dc_doc_map(docs_arg, "doc_0").items():
                    # Join wrapped lines 1:1 (offsets preserved for
                    # struck ranges): extraction sentences must not
                    # split at arbitrary line wraps, or a "from $A to"
                    # fragment severs from its "$B" endpoint on the
                    # next line (pkg01 Total Commitment $965M/$925M).
                    _full = "\n".join(
                        p.text or "" for p in (getattr(doc, "pages", None) or [])
                        ).replace("\n", " ")
                    texts[str(did)] = _full
                    _ranges = _dc_struck_ranges(_full, _dc_struck_texts(doc))
                    if _ranges:
                        struck_by_doc[str(did)] = _ranges
            except Exception:
                texts = {}
                struck_by_doc = {}
        baskets: list[dict[str, Any]] = []
        bindings: dict[str, Any] = {}
        exceptions: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        seen: set[tuple[str, float, str]] = set()
        presence: list[str] = []
        n = 0
        for doc_id, text in texts.items():
            _parts: list[tuple[int, int]] = []
            _start = 0
            for _sm in re.finditer(r"(?<=[.!?])\s+|\n+", text):
                _parts.append((_start, _sm.start()))
                _start = _sm.end()
            _parts.append((_start, len(text)))
            sent_items: list[tuple[int, str, str]] = []
            for _s0, _e0 in _parts:
                _raw = text[_s0:_e0]
                _sent = _raw.strip()
                if not _sent:
                    continue
                _off = _s0 + (len(_raw) - len(_raw.lstrip()))
                if len(_sent) > 600:
                    # Split giant sentences on ";" and on enumeration
                    # boundaries (", (ii) ..."): a 600+ char summary
                    # sentence otherwise hides every amount after the
                    # first clause (pkg03 Item 1.01 Euro tranche).
                    _subs: list[str] = []
                    for _piece in (_sent.split(";") if ";" in _sent
                                   else [_sent]):
                        _piece = _piece.strip()
                        if not _piece:
                            continue
                        if len(_piece) > 600:
                            _subs.extend(
                                s.strip() for s in
                                _DC_DET_ENUM_SPLIT_RE.split(_piece)
                                if s.strip())
                        else:
                            _subs.append(_piece)
                    _pos = 0
                    for _sub in _subs:
                        _idx = _sent.find(_sub, _pos)
                        sent_items.append(
                            (_off + (_idx if _idx >= 0 else 0), _sub, _sent))
                        if _idx >= 0:
                            _pos = _idx + len(_sub)
                else:
                    sent_items.append((_off, _sent, _sent))
            sentences = [s for _o, _x, s in sent_items]
            for sent in sentences:
                low0 = sent.lower()
                if len(sent) >= 40 and len(presence) < 6 and any(
                        c in low0 for c in ("supersedes", "set forth on schedule",
                                            "amended and restated", "hereby amended",
                                            "amended by amending", "shall apply",
                                            "notwithstanding")):
                    if sent not in presence:
                        presence.append(sent)
            for sent_off, sent, _full_sent in sent_items:
                if len(sent) > 600 or sent.count("|") >= 2 or "latest_value=" in sent:
                    continue
                low = sent.lower()
                cue = next((c for c in _DC_DET_CUES if c in low), None)
                if cue is None:
                    continue
                amounts = list(_DC_DET_AMOUNT_RE.finditer(sent))
                _ranges = struck_by_doc.get(doc_id) or []
                if _ranges:
                    amounts = [am for am in amounts
                               if not any(sent_off + am.start() < re_
                                          and rs < sent_off + am.end()
                                          for rs, re_ in _ranges)]
                if not amounts:
                    continue
                _parsed: list[tuple[Any, str, float]] = []
                for m in amounts:
                    _rawv = float(m.group(2).replace(",", "").replace(" ", ""))
                    _scale = _DC_DET_SCALE.get((m.group(3) or "").lower(), 1.0)
                    _parsed.append((m, m.group(1), _rawv * _scale))
                _ft = list(_DC_DET_FROMTO_RE.finditer(sent))
                if _ft:
                    # Endpoint-only: keep each "to" amount, drop the
                    # "from" predecessor and any other amount in the
                    # sub-clause (e.g. a concurrent prepayment leg in
                    # the same sentence is not a facility cap).
                    _to_starts = {mm.start(2) for mm in _ft}
                    _filtered = [p for p in _parsed
                                 if p[0].start() in _to_starts]
                    if _filtered:
                        _parsed = _filtered
                elif any(v == 0.0 for _m, _s, v in _parsed):
                    # "$0" trigger mechanics ("exceeds $0, ... shall not
                    # exceed $50M"): the sub-clause states a deduction
                    # condition, not a facility cap.
                    continue
                _seen_mv: set[tuple[str, float]] = set()
                for m, sym, value in _parsed:
                    _slug = _dc_label_slug(sent, m.start()) \
                        or _dc_label_slug(sent)
                    _mk = (_slug or "", sym, round(value, 6))
                    if _mk in _seen_mv:
                        continue
                    _seen_mv.add(_mk)
                    # Dedup by (label slug, value, currency): labeled
                    # facilities stay distinct even at equal amounts
                    # (pkg02 three $200M defined-term thresholds);
                    # unlabeled restatements of one facility merge
                    # (pkg01 $925M x3 under different cue words,
                    # pkg03 $2.65B x2). Cue keys let duplicates
                    # through whenever the restating sentence used
                    # different cue words.
                    key = (_slug or "", value, sym)
                    if key in seen or n >= 12:
                        continue
                    seen.add(key)
                    n += 1
                    # Sequential identity (pre-slug baseline): slug is a
                    # pairing signal only, never the basket id -- cached
                    # amendment-side sentences often carry no label near
                    # amounts, and slug identity destroyed det pairing.
                    bid = f"B{n}"
                    fname = f"cap{n}"
                    # Raw amount substring as the binding value: the guard
                    # requires the value to appear verbatim in its sentence
                    # ("$750 million" grounds; "$750,000,000" does not).
                    # Binding verbatim is the extraction sub-clause: a split
                    # sub-clause substring-locates exact and stays clean of
                    # struck sibling runs elsewhere in the full sentence
                    # (guard unstuck check); unsplit sentences are whole.
                    bindings[fname] = {
                        "value": m.group(0).strip(),
                        "verbatim": sent, "doc_id": doc_id}
                    # Basket label = binding sentence: pairing/attribution
                    # evidence must tie the basket to its facility sentence,
                    # not an index-assigned presence sentence.
                    _bentry = {"basket_id": bid, "cycle_mode": "pre_cap",
                               "aggregate_cap": {"field": fname},
                               "label": sent[:200]}
                    baskets.append(_bentry)
                    # label = binding verbatim: presence evidence tying the
                    # exception to its source clause for the synth verifier
                    exceptions.append({"exception_id": f"E{n}", "effect": "ALLOW",
                                       "conditions": ["C1"], "basket_id": bid,
                                       "label": sent[:200]})
                    items.append({"item_id": f"i{n}",
                                  "amount": f"{sym}1", "basket_id": bid})
        # Presence sentences beyond basket count ride as extra ALLOW
        # exceptions on the first basket -- PRE compile only: the post
        # program inherits them by splice carry-over, so they never
        # appear as mutations in the component partition.
        if presence_exceptions:
            for j, psent in enumerate(presence):
                if j < len(baskets):
                    continue
                exceptions.append({"exception_id": f"E{90 + j}", "effect": "ALLOW",
                                   "conditions": ["C1"],
                                   "basket_id": baskets[0]["basket_id"] if baskets else None,
                                   "label": psent[:200]})
        prog = {
            "program_id": "det1",
            "predicate": {"predicate_id": "det1",
                          "statement": "Maximum permitted debt capacity under extracted baskets"},
            "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": baskets,
            "exceptions": exceptions,
        }
        cache["cand"] = {"rule_program": prog, "bindings": bindings,
                         "items": items}
        return _copy.deepcopy(cache["cand"])

    def _propose(*args: Any, **kw: Any) -> dict[str, Any]:
        return _candidate()

    return _propose


def build_delta_mini_doc(text: str) -> Document:
    """One-page doc carrying mutated clause text(s) for a delta compile."""
    from ..ingest.types import Page
    return Document(format="text", pages=[Page(number=1, text=text)])


_dc_mini_doc = build_delta_mini_doc


def _dc_component_ids(prog: Any) -> dict[str, list[str]]:
    def _ids(specs: Any, attr: str) -> list[str]:
        return sorted(str(getattr(s, attr)) for s in specs or ()
                      if getattr(s, attr, None) is not None)

    exc_ids: list[str] = []

    def _walk_exc(specs: Any) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                exc_ids.append(str(e.exception_id))
            _walk_exc(getattr(e, "exceptions", ()) or ())

    _walk_exc(getattr(prog, "exceptions", ()) or ())
    return {
        "baskets": _ids(getattr(prog, "baskets", ()), "basket_id"),
        "exceptions": sorted(exc_ids),
        "conditions": _ids(getattr(prog, "conditions", ()), "condition_id"),
        "windows": _ids(getattr(prog, "temporal_windows", ()), "window_id"),
    }


def _dc_fact_num(rec: Any) -> float | None:
    v = rec.get("value") if isinstance(rec, Mapping) else rec
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = _DC_DET_AMOUNT_RE.search(v)
        if m:
            raw = float(m.group(2).replace(",", "").replace(" ", ""))
            return raw * _DC_DET_SCALE.get((m.group(3) or "").lower(), 1.0)
        try:
            return float(v.replace(",", "").replace("$", "").replace("€", ""))
        except ValueError:
            return None
    return None


def _dc_changed_ids(partial: Any, pre: Any,
                    partial_facts: Any = None, pre_facts: Any = None) -> list[str]:
    """Component ids the partial adds or changes vs the pre program.

    Identical components are excluded: the guard partition must only
    claim genuinely added/mutated components for a locator section.
    """
    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    groups = []
    for attr, idattr in (("baskets", "basket_id"), ("conditions", "condition_id"),
                         ("temporal_windows", "window_id")):
        groups.append((_by_id(getattr(partial, attr, ()), idattr),
                       _by_id(getattr(pre, attr, ()), idattr)))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    groups.append((p_exc, b_exc))
    changed: list[str] = []
    for p_map, b_map in groups:
        for cid, spec in p_map.items():
            prev = b_map.get(cid)
            if prev is None:
                changed.append(cid)
            else:
                try:
                    same = spec.to_dict() == prev.to_dict()
                except Exception:
                    same = spec is prev
                if not same:
                    changed.append(cid)
    # Binding-driven baskets: spec identical ({"field": name}) but the
    # bound cap value moved -- still a mutated component.
    if isinstance(partial_facts, Mapping) and isinstance(pre_facts, Mapping):
        for b in getattr(partial, "baskets", ()) or ():
            bid = str(getattr(b, "basket_id", "") or "")
            if not bid or bid in changed:
                continue
            for expr in (getattr(b, "aggregate_cap", None),
                         getattr(b, "per_item_cap", None)):
                if isinstance(expr, Mapping) and isinstance(expr.get("field"), str):
                    fname = expr["field"]
                    pv = _dc_fact_num(partial_facts.get(fname))
                    bv = _dc_fact_num(pre_facts.get(fname))
                    if pv is not None and bv is not None and pv != bv:
                        changed.append(bid)
                        break
    return sorted(set(changed))


def _dc_spec_equal(a: Any, b: Any) -> bool:
    try:
        return a.to_dict() == b.to_dict()
    except Exception:
        return a is b


def _dc_field_refs(node: Any) -> set[str]:
    """Fact field names referenced anywhere in a spec/expr mapping."""
    out: set[str] = set()
    if isinstance(node, Mapping):
        for k, v in node.items():
            if k == "field" and isinstance(v, str):
                out.add(v)
            else:
                out |= _dc_field_refs(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            out |= _dc_field_refs(v)
    return out


def _dc_fact_currency(rec: Any) -> str:
    v = rec.get("value") if isinstance(rec, Mapping) else rec
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("€"):
            return "EUR"
        if s.startswith("$"):
            return "USD"
    return ""


def _dc_basket_amount(spec: Any, facts: Mapping[str, Any]) -> tuple[float | None, str]:
    """Cap amount evidence for a basket spec: (value, currency)."""
    for expr in (getattr(spec, "aggregate_cap", None),
                 getattr(spec, "per_item_cap", None)):
        if expr is None:
            continue
        if isinstance(expr, (int, float)):
            return float(expr), ""
        refs = _dc_field_refs(expr)
        for fname in sorted(refs):
            rec = facts.get(fname) if isinstance(facts, Mapping) else None
            val = _dc_fact_num(rec)
            if val is not None:
                return val, _dc_fact_currency(rec)
        val = _dc_fact_num(expr.get("const")) if isinstance(expr, Mapping) else None
        if val is not None:
            return val, ""
    return None, ""


def _dc_component_evidence(
    kind: str, spec: Any, facts: Mapping[str, Any],
    basket_evidence: Mapping[str, list[str]] | None = None,
) -> list[str]:
    """Verbatim/label texts tying a component to its source clause."""
    texts: list[str] = []
    label = str(getattr(spec, "label", "") or "")
    if label:
        texts.append(label)
    refs: set[str] = set()
    if kind == "basket":
        for expr in (getattr(spec, "aggregate_cap", None),
                     getattr(spec, "per_item_cap", None)):
            refs |= _dc_field_refs(expr)
    elif kind == "condition":
        refs |= _dc_field_refs(getattr(spec, "expr", None))
    elif kind == "window":
        for attr in ("valid_from", "valid_to", "as_of", "filed_as_of"):
            v = getattr(spec, attr, None)
            if v:
                texts.append(str(v))
    for fname in sorted(refs):
        rec = facts.get(fname) if isinstance(facts, Mapping) else None
        if isinstance(rec, Mapping) and isinstance(rec.get("verbatim"), str):
            texts.append(rec["verbatim"])
    if kind == "exception" and basket_evidence:
        texts.extend(basket_evidence.get(str(getattr(spec, "basket_id", "") or ""), []))
    return texts


def _dc_rename_ids(prog: Any, renames: Mapping[str, str]) -> Any:
    """Copy of ``prog`` with component ids (and every reference) renamed."""
    if not renames:
        return prog
    import copy as _cp2

    raw = _cp2.deepcopy(prog.to_dict())

    def _ren_id(v: Any) -> Any:
        return renames.get(str(v), v) if isinstance(v, str) else v

    for b in raw.get("baskets") or []:
        b["basket_id"] = _ren_id(b.get("basket_id"))
        if b.get("sublimit_of"):
            b["sublimit_of"] = _ren_id(b["sublimit_of"])
        if b.get("temporal_window_id"):
            b["temporal_window_id"] = _ren_id(b["temporal_window_id"])
        if isinstance(b.get("conditions"), list):
            b["conditions"] = [_ren_id(c) for c in b["conditions"]]
    for c in raw.get("conditions") or []:
        c["condition_id"] = _ren_id(c.get("condition_id"))
        if c.get("temporal_window_id"):
            c["temporal_window_id"] = _ren_id(c["temporal_window_id"])
    for w in raw.get("temporal_windows") or []:
        w["window_id"] = _ren_id(w.get("window_id"))

    def _ren_exc(excs: Any) -> None:
        for e in excs or ():
            e["exception_id"] = _ren_id(e.get("exception_id"))
            if e.get("basket_id"):
                e["basket_id"] = _ren_id(e["basket_id"])
            if e.get("temporal_window_id"):
                e["temporal_window_id"] = _ren_id(e["temporal_window_id"])
            if isinstance(e.get("conditions"), list):
                e["conditions"] = [_ren_id(c) for c in e["conditions"]]
            _ren_exc(e.get("exceptions"))

    _ren_exc(raw.get("exceptions"))
    from ..program import compile_rule_program
    return compile_rule_program(raw)


def _dc_rename_fields(prog: Any, renames: Mapping[str, str]) -> Any:
    """Copy of ``prog`` with fact field references renamed everywhere.

    Added-renamed baskets keep their partial cap field name (``cap4``),
    which collides with the reused pre basket's field of the same name:
    ``facts_after`` is keyed by field name, so the partial value would
    silently overwrite the pre basket's cap (pkg01 B4 925M -> $0).
    Renaming the added component's fields keeps both values resolvable.
    """
    if not renames:
        return prog
    import copy as _cp4

    raw = _cp4.deepcopy(prog.to_dict())

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            v = node.get("field")
            if isinstance(v, str) and v in renames:
                node["field"] = renames[v]
            for c in node.values():
                _walk(c)
        elif isinstance(node, (list, tuple)):
            for c in node:
                _walk(c)

    _walk(raw)
    from ..program import compile_rule_program
    return compile_rule_program(raw)


def _dc_has_table_cap(prog: Any) -> bool:
    """True when any basket cap is a table-reconciliation reference.

    Table caps evaluate NEEDS_REVIEW without a reconciliation payload,
    which fails the guard solve witness; the deterministic field-cap
    proposer is the $0 fallback for such programs.
    """
    if prog is None:
        return False

    def _walk(node: Any) -> bool:
        if isinstance(node, dict):
            if "table" in node:
                return True
            return any(_walk(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(_walk(v) for v in node)
        return False

    try:
        raw = prog.to_dict()
    except Exception:
        return False
    for b in raw.get("baskets") or []:
        for k in ("aggregate_cap", "per_item_cap"):
            if _walk(b.get(k)):
                return True
    return False


def _dc_program_amounts(prog: Any, facts: Any) -> set[tuple[float, str]]:
    out: set[tuple[float, str]] = set()
    _f = facts if isinstance(facts, Mapping) else {}
    for b in getattr(prog, "baskets", ()) or ():
        v, c = _dc_basket_amount(b, _f)
        if v is not None:
            out.add((round(float(v), 6), c or ""))
    return out


def _dc_scaffold_program() -> Any:
    """Empty pre program used when doc-A compilation fails outright.

    Delta-first augmentation may still synthesize the before-state
    baskets from locator deltas (old amounts that live only in the
    new side's redline/from-to text); with none synthesized the
    caller fails COMPILE_NOT_CLEAN exactly as before.
    """
    from ..program import compile_rule_program
    return compile_rule_program({
        "program_id": "det1",
        "predicate": {"predicate_id": "det1",
                      "statement": "Maximum permitted debt capacity under extracted baskets"},
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [], "exceptions": []})


def _dc_delta_sentences(records: Any, clause_ids: Any,
                        old_map: Mapping[str, Any],
                        new_map: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Money deltas whose old amount is absent from the before docs.

    The operative before-value lives only in the new side's text:
    redline struck amounts (pkg02 $175M thresholds: doc A is itself
    Amendment #N with no such definitions) or from/to predecessors
    restated in doc B. Returns one entry per distinct new-side
    sentence carrying both old and new digit strings.
    """
    def _num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) else None

    def _digits(v: float) -> str:
        return f"{v:,.0f}"

    old_texts = [" ".join(p.text or "" for p in (getattr(d, "pages", None) or [])
                          ).replace("\xa0", " ")
                 for d in old_map.values()]

    def _in_old(v: float) -> bool:
        return any(_digits(v) in t or f"{v:.0f}" in t for t in old_texts)

    cands: list[tuple[float, float, str, str]] = []
    for rec, cid in zip(records or (), clause_ids or ()):
        if not isinstance(rec, Mapping):
            continue
        if str(rec.get("kind") or "").lower() != "modified":
            continue
        for nd in rec.get("numeric_deltas") or ():
            if not isinstance(nd, Mapping) or nd.get("unit") != "money":
                continue
            ov, nv = _num(nd.get("old_value")), _num(nd.get("new_value"))
            if ov is None or nv is None or _in_old(ov):
                continue
            cands.append((ov, nv,
                          str(nd.get("currency") or "USD").upper(),
                          str(cid)))
    if not cands:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc_id, doc in new_map.items():
        full = "\n".join(p.text or "" for p in (getattr(doc, "pages", None) or []))
        for sent in _sentences(full):
            if not sent.strip():
                continue
            ns = _norm_text(sent)
            if ns in seen:
                continue
            for ov, nv, cur, cid in cands:
                if _digits(ov) in sent and _digits(nv) in sent:
                    seen.add(ns)
                    out.append({"old": ov, "new": nv, "currency": cur,
                                "sentence": sent.strip(),
                                "doc_id": str(doc_id), "clause_id": cid})
                    break
    return out


def _dc_pair_baskets(
    partial: Any, pre: Any,
    partial_facts: Mapping[str, Any] | None = None,
    pre_facts: Mapping[str, Any] | None = None,
    only_ids: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Content pairing of partial baskets to pre baskets (F3).

    Score: exact cap amount + currency match primary (2.0), else
    binding-verbatim token Jaccard (accept >= 0.45). Greedy unique
    assignment; the partial is renamed to pre ids where paired so the
    splice merges by facility, never by positional B1..Bn order.
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    bf = pre_facts if isinstance(pre_facts, Mapping) else {}

    def _evidence(specs: Any, facts: Mapping[str, Any]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for s in specs or ():
            toks: set[str] = set()
            for t in _dc_component_evidence("basket", s, facts):
                toks |= _tok_set(t)
            out[str(getattr(s, "basket_id", "") or "")] = toks
        return out

    part_ev = _evidence(getattr(partial, "baskets", ()), pf)
    pre_ev = _evidence(getattr(pre, "baskets", ()), bf)

    def _slug_of(spec: Any, facts: Mapping[str, Any]) -> str | None:
        for _t in _dc_component_evidence("basket", spec, facts):
            _s = _dc_label_slug(_t)
            if _s:
                return _s
        return None

    cand: list[tuple[float, str, str]] = []
    _only = {str(x) for x in only_ids} if only_ids is not None else None
    for pb in getattr(partial, "baskets", ()) or ():
        pid = str(getattr(pb, "basket_id", "") or "")
        if _only is not None and pid not in _only:
            continue
        pa, pc = _dc_basket_amount(pb, pf)
        _pslug = _slug_of(pb, pf)
        for bb in getattr(pre, "baskets", ()) or ():
            bid = str(getattr(bb, "basket_id", "") or "")
            ba, bc = _dc_basket_amount(bb, bf)
            if pc and bc and pc != bc:
                continue
            ptoks, btoks = part_ev.get(pid, set()), pre_ev.get(bid, set())
            _bslug = _slug_of(bb, bf)
            # Slug is a tie-breaker ONLY: sequential amount/Jaccard
            # pairing stays primary; slug equality adds a small bonus
            # and, for partials with no base candidate, a low-score
            # slug-only candidate (restated-amount joins).
            _slug_bonus = 0.5 if (_pslug is not None and _pslug == _bslug) else 0.0
            if pa is not None and ba is not None \
                    and abs(pa - ba) <= 1e-9 * max(1.0, abs(pa), abs(ba)):
                _generic = {"aggregate", "principal", "amount", "total",
                            "not", "exceed", "exceeding", "shall", "may",
                            "incur", "indebtedness", "borrower", "company"}
                if ptoks and btoks and not ((ptoks & btoks) - _generic):
                    continue
                cand.append((2.0 + _slug_bonus, pid, bid))
                continue
            if ptoks and btoks:
                jac = _jaccard(ptoks, btoks)
                if jac >= 0.45:
                    cand.append((jac + _slug_bonus, pid, bid))
                    continue
                # Proximity pairing: same currency, amounts within 10%,
                # at least one non-generic shared token (restated
                # facility totals in summary sentences, pkg03 shape).
                _generic2 = {"aggregate", "principal", "amount", "total",
                             "not", "exceed", "exceeding", "shall", "may",
                             "incur", "indebtedness", "borrower", "company",
                             "commitments", "commitment", "facility"}
                if pa is not None and ba is not None and pa and ba \
                        and abs(pa - ba) <= 0.10 * max(abs(pa), abs(ba)) \
                        and ((ptoks & btoks) - _generic2):
                    cand.append((1.5 + _slug_bonus, pid, bid))
                    continue
                # Nearest same-currency facility: restated tranche
                # totals can move far beyond the 10% proximity band
                # (EUR 800M -> 596M) with only facility tokens in
                # common. Ratio guard keeps tiny legs ($50M deduction
                # sublimit vs $800M facility) from pairing.
                if pc and bc and pc == bc and pa is not None \
                        and ba is not None and pa > 0 and ba > 0 \
                        and min(pa, ba) / max(pa, ba) >= 0.5 \
                        and ((ptoks & btoks) - _generic2):
                    cand.append((0.35 + 0.1 * _jaccard(ptoks, btoks)
                                 + _slug_bonus, pid, bid))
                    continue
            if _slug_bonus:
                cand.append((0.4, pid, bid))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[str] = set()
    used_b: set[str] = set()
    paired: dict[str, str] = {}
    for _score, pid, bid in cand:
        if pid in used_p or bid in used_b:
            continue
        used_p.add(pid)
        used_b.add(bid)
        paired[pid] = bid
    renames = {p: b for p, b in paired.items() if p != b}
    # Paired baskets carry their exception with them: when exactly one
    # partial exception routes to the partial basket and exactly one
    # pre exception routes to the pre basket, rename it too -- otherwise
    # the guard sees a mutated-but-one-sided exception (pkg02 E2).
    _pre_exc_by_basket: dict[str, list[str]] = {}
    for _e in getattr(pre, "exceptions", ()) or ():
        _eb = str(getattr(_e, "basket_id", "") or "")
        if _eb:
            _pre_exc_by_basket.setdefault(_eb, []).append(
                str(getattr(_e, "exception_id", "") or ""))
    _part_exc_by_basket: dict[str, list[str]] = {}
    for _e in getattr(partial, "exceptions", ()) or ():
        _eb = str(getattr(_e, "basket_id", "") or "")
        if _eb:
            _part_exc_by_basket.setdefault(_eb, []).append(
                str(getattr(_e, "exception_id", "") or ""))
    _exc_renames: dict[str, str] = {}
    _part_exc_ids = {str(getattr(e, "exception_id", "") or "")
                     for e in getattr(partial, "exceptions", ()) or ()}
    for _pid2, _bid2 in sorted(paired.items()):
        if _pid2 == _bid2:
            continue
        _pe = _part_exc_by_basket.get(_pid2) or []
        _be = _pre_exc_by_basket.get(_bid2) or []
        # Skip when the target exception id is still held by a different
        # partial exception (renaming would duplicate ids at recompile).
        if len(_pe) == 1 and len(_be) == 1 and _pe[0] and _be[0] \
                and _pe[0] != _be[0] and _be[0] not in _part_exc_ids:
            _exc_renames[_pe[0]] = _be[0]
    renames = {**renames, **_exc_renames}
    # Collision safety: a rename target still held by an UNPAIRED partial
    # basket would duplicate ids at recompile (pkg01 B1 crash). Two-phase
    # via temp ids handles swaps; instead of silently skipping the pair
    # (splice then merges by the partial's own positional id -- the
    # pkg01 B4/B5 stealth replacements), stage the unpaired blocker
    # aside under "<id>__unpaired" so the paired rename can land. The
    # caller remaps attribution through ``blocked`` and then drops or
    # keeps the blocker under its staged id by the usual rules.
    _partial_ids = {str(getattr(b, "basket_id", "") or "")
                    for b in getattr(partial, "baskets", ()) or ()}
    _blocked: dict[str, str] = {}
    _taken_ids = set(_partial_ids) | set(renames.values())
    for _p, _b in sorted(renames.items()):
        if _b in _partial_ids and _b not in renames:
            _fresh = f"{_b}__unpaired"
            while _fresh in _taken_ids:
                _fresh += "_"
            _blocked[_b] = _fresh
            _taken_ids.add(_fresh)
    renames = {**renames, **_blocked}
    if renames:
        _tmp = {p: f"{p}__pairtmp{i}" for i, p in enumerate(sorted(renames))}
        try:
            staged = _dc_rename_ids(partial, _tmp)
            renamed = _dc_rename_ids(
                staged, {_tmp[p]: b for p, b in renames.items()})
        except Exception:
            renamed = partial
    else:
        renamed = partial
    info = {
        "paired": paired,
        "exc_renames": _exc_renames,
        "blocked": _blocked,
        "unpaired_partial": sorted(
            {str(getattr(b, "basket_id", "")) for b in getattr(partial, "baskets", ()) or ()}
            - used_p),
        "unpaired_pre": sorted(
            {str(getattr(b, "basket_id", "")) for b in getattr(pre, "baskets", ()) or ()}
            - used_b),
    }
    return renamed, info


def pair_covenant_deltas(
    partial: Any, pre: Any,
    partial_facts: Mapping[str, Any] | None = None,
    pre_facts: Mapping[str, Any] | None = None,
    only_ids: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Pipeline stage: pair partial (delta) baskets to pre baskets by content."""
    return _dc_pair_baskets(partial, pre, partial_facts, pre_facts, only_ids)


def _dc_drop_baskets(prog: Any, drop_ids: Any) -> Any:
    """Copy of ``prog`` without ``drop_ids`` baskets (and their exceptions)."""
    drop = {str(x) for x in drop_ids or () if x is not None}
    if not drop:
        return prog
    import copy as _cp3

    raw = _cp3.deepcopy(prog.to_dict())
    changed = True
    while changed:
        changed = False
        kept = []
        for b in raw.get("baskets") or []:
            if str(b.get("basket_id")) in drop or str(b.get("sublimit_of") or "") in drop:
                drop.add(str(b.get("basket_id")))
                changed = True
            else:
                kept.append(b)
        raw["baskets"] = kept

    def _filt(excs: Any) -> list[Any]:
        out = []
        for e in excs or ():
            if str(e.get("basket_id") or "") in drop:
                continue
            e["exceptions"] = _filt(e.get("exceptions"))
            out.append(e)
        return out

    raw["exceptions"] = _filt(raw.get("exceptions"))
    from ..program import compile_rule_program
    return compile_rule_program(raw)


def _dc_attribution(
    partial: Any, partial_facts: Mapping[str, Any],
    clause_texts: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map partial components to source clauses by verbatim evidence.

    Returns (attribution {component_id: clause_id}, provenance
    {component_id: how}). Unmapped components are provenance
    ``unmapped`` (guard fails closed unless a single compiled clause
    makes assignment unambiguous, recorded as such).
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    norm_clauses = {cid: _norm_text(t or "") for cid, t in clause_texts.items()}
    attr: dict[str, str] = {}
    prov: dict[str, str] = {}

    basket_ev: dict[str, list[str]] = {}
    for b in getattr(partial, "baskets", ()) or ():
        basket_ev[str(getattr(b, "basket_id", "") or "")] = \
            _dc_component_evidence("basket", b, pf)

    def _assign(cid: str, evidence: Sequence[str]) -> None:
        hits: list[str] = []
        for ev in evidence:
            nev = _norm_text(ev or "")
            if len(nev) < 10:
                continue
            for clause_id, nct in norm_clauses.items():
                if clause_id not in hits and nev in nct:
                    hits.append(clause_id)
        if hits:
            # Superset elimination: a giant container clause (cover/
            # exhibit full_body) textually contains its child clauses;
            # drop any hit whose text strictly contains another hit's
            # text, then first-hit among the survivors.
            _survivors = [
                c for c in hits
                if not any(o != c and norm_clauses.get(o, "")
                           and norm_clauses.get(o, "") in norm_clauses.get(c, "")
                           and len(norm_clauses.get(o, "")) < len(norm_clauses.get(c, ""))
                           for o in hits)
            ]
            chosen = _survivors[0] if _survivors else hits[0]
            attr[cid] = chosen
            prov[cid] = (f"evidence_ambiguous:{chosen}"
                         if len(hits) > 1 else f"evidence:{chosen}")
        elif len(clause_texts) == 1:
            only = next(iter(clause_texts))
            attr[cid] = only
            prov[cid] = "single_clause_fallback"
        else:
            prov[cid] = "unmapped"

    for b in getattr(partial, "baskets", ()) or ():
        _assign(str(getattr(b, "basket_id", "") or ""),
                basket_ev.get(str(getattr(b, "basket_id", "") or ""), []))

    def _walk_exc(excs: Any) -> None:
        for e in excs or ():
            _assign(str(getattr(e, "exception_id", "") or ""),
                    _dc_component_evidence("exception", e, pf, basket_ev))
            _walk_exc(getattr(e, "exceptions", ()) or ())

    _walk_exc(getattr(partial, "exceptions", ()) or ())
    for c in getattr(partial, "conditions", ()) or ():
        _assign(str(getattr(c, "condition_id", "") or ""),
                _dc_component_evidence("condition", c, pf))
    for w in getattr(partial, "temporal_windows", ()) or ():
        _assign(str(getattr(w, "window_id", "") or ""),
                _dc_component_evidence("window", w, pf))
    return attr, prov


def _dc_added_renames(
    partial: Any, pre: Any,
    partial_facts: Mapping[str, Any] | None = None,
    pre_facts: Mapping[str, Any] | None = None,
    added_comp_ids: Any = (),
) -> dict[str, str]:
    """Fresh-id renames for added-attributed components colliding with pre.

    Mirrors ``_dc_remap_added`` planning restricted to components
    attributed to locator-added clauses: colliding id + differing spec
    (or moved binding cap) -> ``<id>__added`` (uniquified).
    """
    pf = partial_facts if isinstance(partial_facts, Mapping) else {}
    bf = pre_facts if isinstance(pre_facts, Mapping) else {}
    wanted = {str(x) for x in added_comp_ids or ()}
    if not wanted:
        return {}

    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    renames: dict[str, str] = {}
    taken: set[str] = set()
    for specs, attr in ((getattr(partial, "baskets", ()), "basket_id"),
                        (getattr(pre, "baskets", ()), "basket_id"),
                        (getattr(partial, "conditions", ()), "condition_id"),
                        (getattr(pre, "conditions", ()), "condition_id"),
                        (getattr(partial, "temporal_windows", ()), "window_id"),
                        (getattr(pre, "temporal_windows", ()), "window_id")):
        taken.update(_by_id(specs, attr))

    def _plan(p_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> None:
        for cid, spec in p_map.items():
            if cid not in wanted or cid in renames:
                continue
            prev = b_map.get(cid)
            if prev is None:
                continue
            # Added verdict means after-only: ANY collision with a pre id
            # renames, even when the spec is byte-identical (identical-keep
            # applies only to reused/unchanged attribution).
            fresh = f"{cid}__added"
            while fresh in taken:
                fresh += "_"
            renames[cid] = fresh
            taken.add(fresh)

    _plan(_by_id(getattr(partial, "baskets", ()), "basket_id"),
          _by_id(getattr(pre, "baskets", ()), "basket_id"))
    for b in getattr(partial, "baskets", ()) or ():
        bid = str(getattr(b, "basket_id", "") or "")
        if bid not in wanted or bid in renames:
            continue
        if bid not in _by_id(getattr(pre, "baskets", ()), "basket_id"):
            continue
        for expr in (getattr(b, "aggregate_cap", None),
                     getattr(b, "per_item_cap", None)):
            for fname in _dc_field_refs(expr):
                pv = _dc_fact_num(pf.get(fname))
                bv = _dc_fact_num(bf.get(fname))
                if pv is not None and bv is not None and pv != bv:
                    fresh = f"{bid}__added"
                    while fresh in taken:
                        fresh += "_"
                    renames[bid] = fresh
                    taken.add(fresh)
                    break
            if bid in renames:
                break
    _plan(_by_id(getattr(partial, "conditions", ()), "condition_id"),
          _by_id(getattr(pre, "conditions", ()), "condition_id"))
    _plan(_by_id(getattr(partial, "temporal_windows", ()), "window_id"),
          _by_id(getattr(pre, "temporal_windows", ()), "window_id"))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    _plan(p_exc, b_exc)
    return renames


def _dc_remap_added(partial: Any, pre: Any,
                    partial_facts: Any = None, pre_facts: Any = None) -> Any:
    """Fresh ids for added-clause components colliding with pre ids.

    A locator-added section's components must be after-only (guard
    partition). When the partial reuses a pre id for a *different*
    definition, mint a fresh id (and rewrite every reference) so the
    splice adds it instead of silently replacing the pre component.
    Identical definitions keep their id (diff-aware registration then
    excludes them only when truly unchanged; spec-differs are remapped).
    """
    import copy as _cp

    def _by_id(specs: Any, attr: str) -> dict[str, Any]:
        return {str(getattr(s, attr)): s for s in specs or ()
                if getattr(s, attr, None) is not None}

    def _exc_by_id(specs: Any, out: dict[str, Any]) -> None:
        for e in specs or ():
            if getattr(e, "exception_id", None) is not None:
                out[str(e.exception_id)] = e
            _exc_by_id(getattr(e, "exceptions", ()) or (), out)

    renames: dict[str, str] = {}

    def _plan(p_map: Mapping[str, Any], b_map: Mapping[str, Any]) -> None:
        for cid, spec in p_map.items():
            prev = b_map.get(cid)
            if prev is None:
                continue
            try:
                same = spec.to_dict() == prev.to_dict()
            except Exception:
                same = spec is prev
            if not same:
                renames[cid] = f"{cid}__added"

    _plan(_by_id(getattr(partial, "baskets", ()), "basket_id"),
          _by_id(getattr(pre, "baskets", ()), "basket_id"))
    # Binding-driven baskets: identical spec, moved cap value -> the
    # partial basket is a different economic component under an
    # added-clause verdict, so it still needs a fresh id.
    if isinstance(partial_facts, Mapping) and isinstance(pre_facts, Mapping):
        for b in getattr(partial, "baskets", ()) or ():
            bid = str(getattr(b, "basket_id", "") or "")
            if not bid or bid in renames:
                continue
            for expr in (getattr(b, "aggregate_cap", None),
                         getattr(b, "per_item_cap", None)):
                if isinstance(expr, Mapping) and isinstance(expr.get("field"), str):
                    pv = _dc_fact_num(partial_facts.get(expr["field"]))
                    bv = _dc_fact_num(pre_facts.get(expr["field"]))
                    if pv is not None and bv is not None and pv != bv:
                        renames[bid] = f"{bid}__added"
                        break
    _plan(_by_id(getattr(partial, "conditions", ()), "condition_id"),
          _by_id(getattr(pre, "conditions", ()), "condition_id"))
    _plan(_by_id(getattr(partial, "temporal_windows", ()), "window_id"),
          _by_id(getattr(pre, "temporal_windows", ()), "window_id"))
    p_exc: dict[str, Any] = {}
    b_exc: dict[str, Any] = {}
    _exc_by_id(getattr(partial, "exceptions", ()), p_exc)
    _exc_by_id(getattr(pre, "exceptions", ()), b_exc)
    _plan(p_exc, b_exc)
    if not renames:
        return partial
    raw = _cp.deepcopy(partial.to_dict())

    def _ren_id(v: Any) -> Any:
        return renames.get(str(v), v) if isinstance(v, str) else v

    for b in raw.get("baskets") or []:
        b["basket_id"] = _ren_id(b.get("basket_id"))
        if b.get("sublimit_of"):
            b["sublimit_of"] = _ren_id(b["sublimit_of"])
        if b.get("temporal_window_id"):
            b["temporal_window_id"] = _ren_id(b["temporal_window_id"])
        if isinstance(b.get("conditions"), list):
            b["conditions"] = [_ren_id(c) for c in b["conditions"]]
    for c in raw.get("conditions") or []:
        c["condition_id"] = _ren_id(c.get("condition_id"))
        if c.get("temporal_window_id"):
            c["temporal_window_id"] = _ren_id(c["temporal_window_id"])
    for w in raw.get("temporal_windows") or []:
        w["window_id"] = _ren_id(w.get("window_id"))

    def _ren_exc(excs: Any) -> None:
        for e in excs or ():
            e["exception_id"] = _ren_id(e.get("exception_id"))
            if e.get("basket_id"):
                e["basket_id"] = _ren_id(e["basket_id"])
            if e.get("temporal_window_id"):
                e["temporal_window_id"] = _ren_id(e["temporal_window_id"])
            if isinstance(e.get("conditions"), list):
                e["conditions"] = [_ren_id(c) for c in e["conditions"]]
            _ren_exc(e.get("exceptions"))

    _ren_exc(raw.get("exceptions"))
    from ..program import compile_rule_program
    return compile_rule_program(raw)


def _dc_splice(pre_prog: Any, partials: Sequence[Any],
               deleted_records: Sequence[Mapping[str, Any]],
               old_texts: Sequence[str],
               pre_facts: Any = None) -> tuple[Any, dict[str, Any]]:
    """Post = pre with mutated-clause components replaced; rest shared."""
    from ..program import ExceptionSpec

    info: dict[str, Any] = {
        "reused_baskets": [], "replaced_baskets": [], "added_baskets": [],
        "removed_baskets": [], "reused_exceptions": [],
        "replaced_exceptions": [], "added_exceptions": [],
        "removed_exceptions": [], "reused_conditions": [],
        "replaced_conditions": [], "added_conditions": [],
        "removed_conditions": [], "reused_windows": [],
        "replaced_windows": [], "added_windows": [],
        "removed_windows": [], "shared_ast": "identity",
    }

    def _merge_group(pre_specs, post_by_id, id_attr, kind):
        pre_by_id = {str(getattr(s, id_attr)): s for s in pre_specs or ()}
        merged = []
        for pid in [str(getattr(s, id_attr)) for s in pre_specs or ()]:
            pre_spec = pre_by_id[pid]
            post_spec = post_by_id.get(pid)
            if post_spec is None:
                merged.append(pre_spec)
                info[f"reused_{kind}"].append(pid)
            elif _dc_spec_equal(pre_spec, post_spec):
                merged.append(pre_spec)
                info[f"reused_{kind}"].append(pid)
            else:
                merged.append(post_spec)
                info[f"replaced_{kind}"].append(pid)
        for pid, post_spec in post_by_id.items():
            if pid not in pre_by_id:
                merged.append(post_spec)
                info[f"added_{kind}"].append(pid)
        return merged

    def _merge_exceptions(pre_specs, post_specs, deleted_ids):
        post_by_id = {str(e.exception_id): e for e in post_specs or ()}
        merged = []
        for pre_e in pre_specs or ():
            eid = str(pre_e.exception_id)
            if eid in deleted_ids:
                info["removed_exceptions"].append(eid)
                continue
            post_e = post_by_id.pop(eid, None)
            if post_e is None:
                merged.append(pre_e)
                info["reused_exceptions"].append(eid)
                continue
            children = _merge_exceptions(pre_e.exceptions, post_e.exceptions,
                                         deleted_ids)
            same_fields = (
                pre_e.effect == post_e.effect
                and tuple(pre_e.condition_ids) == tuple(post_e.condition_ids)
                and pre_e.basket_id == post_e.basket_id
                and pre_e.temporal_window_id == post_e.temporal_window_id
                and (pre_e.label or "") == (post_e.label or ""))
            if same_fields and len(children) == len(pre_e.exceptions) and \
                    all(c is p for c, p in zip(children, pre_e.exceptions)):
                merged.append(pre_e)
                info["reused_exceptions"].append(eid)
            else:
                merged.append(ExceptionSpec(
                    exception_id=pre_e.exception_id,
                    effect=post_e.effect,
                    condition_ids=tuple(post_e.condition_ids),
                    basket_id=post_e.basket_id,
                    temporal_window_id=post_e.temporal_window_id,
                    exceptions=tuple(children),
                    label=post_e.label))
                info["replaced_exceptions"].append(eid)
        for eid, post_e in post_by_id.items():
            if eid in deleted_ids:
                info["removed_exceptions"].append(eid)
                continue
            merged.append(post_e)
            info["added_exceptions"].append(eid)
        return merged

    # Deleted-component matching: explicit ids, else id/label tokens in
    # the deleted clause's old text. Unmatched deletions keep components
    # (conservative carry-over; never a fabricated tightening).
    deleted_basket_ids: set[str] = set()
    deleted_window_ids: set[str] = set()
    deleted_condition_ids: set[str] = set()
    deleted_exc_ids: set[str] = set()
    pre_baskets = {str(b.basket_id): b for b in pre_prog.baskets or ()}
    pre_windows = {str(w.window_id): w for w in pre_prog.temporal_windows or ()}
    pre_conds = {str(c.condition_id): c for c in pre_prog.conditions or ()}
    pre_exc_ids = set(_dc_component_ids(pre_prog)["exceptions"])

    def _token_hits(text: str, by_id: Mapping[str, Any]) -> list[str]:
        # Whitespace-normalized matching: labels extracted from
        # line-joined texts carry spaces where the deleted clause
        # text carries line wraps; exact substring misses them.
        hits = []
        _ntext = _norm_text(text)
        for cid, spec in by_id.items():
            label = str(getattr(spec, "label", "") or "")
            id_hit = bool(cid and re.search(rf"\b{re.escape(cid)}\b", text))
            if id_hit or (len(label) >= 4 and _norm_text(label) in _ntext):
                hits.append(cid)
        return hits

    for rec, old_text in zip(deleted_records, old_texts):
        for key, sink in (("basket_id", deleted_basket_ids),
                          ("basket_ids", deleted_basket_ids),
                          ("condition_id", deleted_condition_ids),
                          ("window_id", deleted_window_ids),
                          ("exception_id", deleted_exc_ids)):
            v = rec.get(key)
            if isinstance(v, str) and v:
                sink.add(v)
            elif isinstance(v, (list, tuple)):
                sink.update(str(x) for x in v if isinstance(x, str))
        if old_text:
            deleted_basket_ids.update(_token_hits(old_text, pre_baskets))
            deleted_window_ids.update(_token_hits(old_text, pre_windows))
            deleted_condition_ids.update(_token_hits(old_text, pre_conds))
            if isinstance(pre_facts, Mapping):
                # Evidence matching: a basket whose binding verbatim
                # sits in the deleted clause text is deleted with it.
                # Presence labels alone are index-assigned noise and
                # flip between runs (pkg03 EUR basket reused vs
                # removed); the binding sentence is the facility's own.
                _nev = _norm_text(old_text)
                for _bid, _bspec in pre_baskets.items():
                    if _bid in deleted_basket_ids:
                        continue
                    for _ev in _dc_component_evidence(
                            "basket", _bspec, pre_facts):
                        _nev_ev = _norm_text(_ev)
                        if len(_nev_ev) >= 10 and _nev_ev in _nev:
                            deleted_basket_ids.add(_bid)
                            break
            for eid in sorted(pre_exc_ids):
                if eid and eid in old_text:
                    deleted_exc_ids.add(eid)

    baskets_post: dict[str, Any] = {}
    conds_post: dict[str, Any] = {}
    wins_post: dict[str, Any] = {}
    excs_post: list[Any] = []
    for partial in partials:
        for b in partial.baskets or ():
            baskets_post[str(b.basket_id)] = b
        for c in partial.conditions or ():
            conds_post[str(c.condition_id)] = c
        for w in partial.temporal_windows or ():
            wins_post[str(w.window_id)] = w
        excs_post.extend(partial.exceptions or ())

    baskets = _merge_group(pre_prog.baskets, baskets_post, "basket_id", "baskets")
    # A deleted-clause token hit must not kill a basket the partials
    # restated (paired replacement present in baskets_post): giant
    # deleted container texts contain presence labels of facilities
    # that were in fact amended in place (pkg01 Borrowing Base).
    _post_bid_set = set(baskets_post)
    baskets = [b for b in baskets
               if str(b.basket_id) not in deleted_basket_ids
               or str(b.basket_id) in _post_bid_set]
    # Cascade: exceptions routed to a removed basket die with it.
    if deleted_basket_ids:
        excs_post = [e for e in excs_post
                     if getattr(e, "basket_id", None) not in deleted_basket_ids
                     or getattr(e, "basket_id", None) in _post_bid_set]
        deleted_exc_ids.update(
            str(e.exception_id) for e in (pre_prog.exceptions or ())
            if getattr(e, "basket_id", None) in deleted_basket_ids
            and getattr(e, "basket_id", None) not in _post_bid_set)
    info["removed_baskets"] = sorted(
        (deleted_basket_ids & set(pre_baskets)) - _post_bid_set)
    conditions = _merge_group(pre_prog.conditions, conds_post,
                              "condition_id", "conditions")
    conditions = [c for c in conditions
                  if str(c.condition_id) not in deleted_condition_ids
                  or str(c.condition_id) in conds_post]
    info["removed_conditions"] = sorted(
        (deleted_condition_ids & set(pre_conds)) - set(conds_post))
    windows = _merge_group(pre_prog.temporal_windows, wins_post,
                           "window_id", "windows")
    windows = [w for w in windows
               if str(w.window_id) not in deleted_window_ids
               or str(w.window_id) in wins_post]
    info["removed_windows"] = sorted(
        (deleted_window_ids & set(pre_windows)) - set(wins_post))
    exceptions = _merge_exceptions(pre_prog.exceptions, excs_post,
                                   deleted_exc_ids)
    for kind in ("reused_baskets", "replaced_baskets", "added_baskets",
                 "reused_conditions", "replaced_conditions", "added_conditions",
                 "reused_windows", "replaced_windows", "added_windows",
                 "reused_exceptions", "replaced_exceptions",
                 "added_exceptions", "removed_exceptions"):
        info[kind] = sorted(set(info.get(kind) or []))

    try:
        post_prog = replace(
            pre_prog,
            baskets=tuple(baskets), conditions=tuple(conditions),
            exceptions=tuple(exceptions), temporal_windows=tuple(windows))
    except Exception:
        from ..program import compile_rule_program
        merged = pre_prog.to_dict()
        merged["baskets"] = [b.to_dict() for b in baskets]
        merged["conditions"] = [c.to_dict() for c in conditions]
        merged["exceptions"] = [e.to_dict() for e in exceptions]
        merged["temporal_windows"] = [w.to_dict() for w in windows]
        post_prog = compile_rule_program(merged)
        info["shared_ast"] = "equality"
    return post_prog, info


def synthesize_delta_pair(
    pre_prog: Any, partials: Sequence[Any],
    deleted_records: Sequence[Mapping[str, Any]],
    old_texts: Sequence[str],
    pre_facts: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Pipeline stage: synthesize post program = pre with delta components spliced in."""
    return _dc_splice(pre_prog, partials, deleted_records, old_texts, pre_facts)


def _dc_deltas_represented(res: Mapping[str, Any], explicit_locator: Any,
                           old_docs: Any, new_docs: Any) -> bool:
    """True when every locator money delta is represented in ``res``.

    Completeness gate for the deterministic-primary route: a VERIFIED
    deterministic result that silently dropped a locator delta (e.g.
    delta_usd=0.0 vacuous verify) must fall through to the LLM path.
    Representation = per-basket delta, same-entry cap pair, endpoint
    reached (an entry whose after-cap is ``new`` from some before-cap;
    locator pairs align first amounts, so from->to chains pair
    predecessor->endpoint while the operative before-cap is the
    prior endpoint, pkg01 1075->700 vs entry 925->700), or
    REMOVED+ADDED split pair matching (old, new) amounts.
    """
    def _num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) else None

    entries = [e for e in (res.get("per_basket") or []) if isinstance(e, dict)]
    if explicit_locator is not None:
        recs = _dc_locator_records(explicit_locator)[0]
    else:
        try:
            old_map = _dc_doc_map(old_docs, "v1")
            new_map = _dc_doc_map(new_docs, "v2")
            combined: dict[str, Document] = {}
            for did, doc in old_map.items():
                combined[did if did not in new_map else f"{did}__pre"] = doc
            for did, doc in new_map.items():
                combined[did] = doc
            recs = _dc_locator_records(locate_covenant_deltas(combined))[0]
        except Exception:
            return False
    pairs: set[tuple[float, float]] = set()
    for rec in recs or ():
        if not isinstance(rec, Mapping):
            continue
        for nd in rec.get("numeric_deltas") or ():
            if isinstance(nd, Mapping) and nd.get("unit") == "money":
                ov, nv = _num(nd.get("old_value")), _num(nd.get("new_value"))
                if ov is not None and nv is not None:
                    pairs.add((ov, nv))
    for ov, nv in pairs:
        found = False
        rem = add = False
        for e in entries:
            ba = _num(e.get("before_aggregate_cap_value"))
            aa = _num(e.get("after_aggregate_cap_value"))
            dv = _num(e.get("delta_usd"))
            if dv is not None and abs(dv - (nv - ov)) <= 1.0:
                found = True
                break
            if ba is not None and aa is not None \
                    and abs(ba - ov) <= 1.0 and abs(aa - nv) <= 1.0:
                found = True
                break
            if ba is not None and aa is not None and abs(aa - nv) <= 1.0:
                found = True
                break
            if ba is not None and aa is None and abs(ba - ov) <= 1.0:
                rem = True
            if aa is not None and ba is None and abs(aa - nv) <= 1.0:
                add = True
        if not found and rem and add:
            found = True
        if not found:
            return False
    return True


