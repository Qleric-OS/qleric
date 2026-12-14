"""Structural plus numeric row-stub alignment across sequential filings.

Stdlib only. Zero model calls, zero domain lists. Links renamed stubs
across filings via header-period overlap, numeric plus magnitude parity,
normalized stems, row-order proximity, inline concept tags when present,
and an optional caller-supplied label matcher. All evidence cites
verbatim strings already grounded in both sources.
"""
from __future__ import annotations

import functools as _functools
import math as _math
import re as _re
from typing import Any, Callable, Sequence

_SPACE_PUNCT_RE = _re.compile(r"[^a-z0-9]+")
_TOKEN_RE = _re.compile(r"[a-z0-9]+")
_QUAL_STRIP_RES = (
    _re.compile(r"(?i)\b(?:as\s+previously\s+reported|previously\s+reported|as\s+originally\s+reported|as\s+reported)\b"),
    _re.compile(r"(?i)\b(?:amended\s+and\s+restated|as\s+restated|as\s+revised|restated|revised)\b"),
    _re.compile(r"(?i)\b(?:unaudited|audited)\b"),
)
_FN_TRAIL_RE = _re.compile(r"(?:\s*(?:\(\s*[1-9a-h*†‡]\d?\s*\)|\[\s*[1-9a-h*†‡]\d?\s*\]|[*†‡¹²³⁴⁵⁶⁷⁸⁹]+))+$")
_WRAP_HYPHEN_RE = _re.compile(r"([A-Za-z])-\s+([a-z])")

@_functools.lru_cache(maxsize=8192)
def clean_wrapped_label(label: str) -> str:
    """Undo HTML cell wrapping in one stub label.

    Soft hyphens (``Accumu­lated``) vanish instead of splitting the token;
    a letter-hyphen space lowercase break (``defi- cit``) rejoins; runs of
    whitespace (incl. NBSP and ``<br>`` joins) collapse to one space.
    """
    s = label or ""
    if "\u00ad" not in s and "-" not in s and "\n" not in s and "\t" not in s and "\xa0" not in s and "  " not in s:
        return s.strip()
    if "\u00ad" in s:
        s = s.replace("\u00ad", "")
    if "-" in s:
        s = _WRAP_HYPHEN_RE.sub(r"\1\2", s)
    return " ".join(s.split())
_STOP_TOKS = frozenset({"and", "the", "of", "for", "with", "from", "into", "over", "under"})


_NON_GAAP_RE = _re.compile(
    r"(?i)\b(?:adjusted|non[-\s]?gaap|pro[-\s]?forma|non[-\s]?ifrs)\b")
_GAAP_RE = _re.compile(r"(?i)\bgaap\b")


@_functools.lru_cache(maxsize=4096)
def detect_basis(label: str) -> str:
    """Return gaap|non_gaap|unknown for one stub label (Leg 40 E5).

    Adjusted / Non-GAAP / pro-forma markers -> ``non_gaap``; an explicit
    GAAP marker -> ``gaap``; anything else -> ``unknown`` (no basis asserted).
    """
    s = label or ""
    if _NON_GAAP_RE.search(s):
        return "non_gaap"
    if _GAAP_RE.search(s):
        return "gaap"
    return "unknown"


def basis_compatible(basis_a: str, basis_b: str) -> bool:
    """Hard gate: cross-basis rows never alias (40.2 firewall relies on it).

    Compatible iff equal, or one side is ``unknown`` and neither side is
    ``non_gaap`` (an unmarked label may meet an explicit-GAAP label).
    """
    a = (basis_a or "unknown").strip().lower()
    b = (basis_b or "unknown").strip().lower()
    if a == b:
        return True
    return {a, b} <= {"gaap", "unknown"} and "unknown" in (a, b)

def _canon_label(label: str) -> str:
    s = clean_wrapped_label(label)
    s = _FN_TRAIL_RE.sub("", s).strip()
    for rx in _QUAL_STRIP_RES:
        s = rx.sub(" ", s)
    s = s.replace("&", " and ")
    return _SPACE_PUNCT_RE.sub(" ", s.lower()).strip()


def _stem_tok(tok: str) -> str:
    t = tok
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and t[-3] in ("s", "x", "z", "o"):
        return t[:-2]
    if len(t) > 5 and t.endswith("es") and t[-4:-2] in ("ch", "sh"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s"):
        return t[:-1]
    if len(t) > 6 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 5 and t.endswith("ed"):
        return t[:-2]
    return t


def normalize_stems(label: str) -> set[str]:
    """Lowercase alphanumeric stems for one stub label (generic suffix fold)."""
    toks = _TOKEN_RE.findall(clean_wrapped_label(label).lower())
    out: set[str] = set()
    for tok in toks:
        if len(tok) < 3 or tok in _STOP_TOKS or tok.isdigit():
            continue
        out.add(_stem_tok(tok))
    return out


def token_jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard overlap over stem sets (0.0 when either side is empty)."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def magnitude_class(scaled: float | None) -> int | None:
    """Order-of-magnitude bucket for scaled amounts (sign-free)."""
    if scaled is None:
        return None
    try:
        v = abs(float(scaled))
    except (TypeError, ValueError):
        return None
    if v == 0:
        return -99
    try:
        return int(_math.floor(_math.log10(v)))
    except (ValueError, OverflowError):
        return None


def _nums_close(a: float, b: float, tol: float, rel_tol: float) -> bool:
    limit = max(tol, rel_tol * max(abs(a), abs(b)))
    return abs(a - b) <= limit


def numeric_compatible(
    a: float,
    b: float,
    tol: float,
    rel_tol: float,
    *,
    loose_rel: float = 0.20,
) -> tuple[bool, bool, float]:
    """Return (tight, loose, rel_diff) for two scaled amounts."""
    tight = _nums_close(a, b, tol, rel_tol)
    denom = max(abs(a), abs(b))
    rel = abs(a - b) / denom if denom else (0.0 if a == b else 1.0)
    loose = bool(tight or rel <= loose_rel)
    return tight, loose, float(rel)


def extract_fact_tags(doc: Any) -> dict[str, str]:
    """Read inline concept-tag map from one parsed source (canon label -> tag).

    Accepts ``doc.meta["fact_tags"]`` as a dict or a list of small dicts
    with label plus tag keys. Returns {} when absent. Keys use the same
    generic canon as row stubs so lookups align across filings.
    """
    try:
        meta = getattr(doc, "meta", None)
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}
    raw = meta.get("fact_tags")
    if raw is None:
        raw = meta.get("concept_tags")
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            ck = _canon_label(str(k))
            tag = str(v or "").strip().lower()
            if ck and tag:
                out.setdefault(ck, tag)
        return out
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            lab = entry.get("label") or entry.get("row_label") or entry.get("row_key") or entry.get("stub")
            tag = entry.get("tag") or entry.get("concept") or entry.get("name")
            ck = _canon_label(str(lab or ""))
            tag_s = str(tag or "").strip().lower()
            if ck and tag_s:
                out.setdefault(ck, tag_s)
    return out


def _lookup_tag(tag_map: dict[str, str], row_key: str, row_label: str) -> str:
    if not tag_map:
        return ""
    for cand in (row_key, _canon_label(row_label), _canon_label(row_key)):
        if cand and cand in tag_map:
            return tag_map[cand]
    return ""


def _semantic_score(
    matcher: Callable[[str, str], Any] | None,
    label_a: str,
    label_b: str,
) -> float:
    if matcher is None:
        return 0.0
    try:
        raw = matcher(label_a, label_b)
    except Exception:
        return 0.0
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN guard
        return 0.0
    return max(0.0, min(1.0, v))


def alignment_score(
    label_a: str,
    label_b: str,
    *,
    values_a: Sequence[float] = (),
    values_b: Sequence[float] = (),
    shared_periods: Sequence[str] = (),
    pos_a: int = 0,
    pos_b: int = 0,
    span: int = 1,
    tag_a: str = "",
    tag_b: str = "",
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    semantic_matcher: Callable[[str, str], Any] | None = None,
    basis_a: str | None = None,
    basis_b: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Score one stub pair; returns (score, parts) with generic signals only.

    Cross-basis pairs (GAAP vs Non-GAAP, Leg 40 E5) are hard-capped below
    any alias threshold regardless of tags/semantic/numeric signals.
    """
    basis_a_eff = detect_basis(label_a) if basis_a is None else (basis_a or "unknown")
    basis_b_eff = detect_basis(label_b) if basis_b is None else (basis_b or "unknown")
    basis_match = basis_compatible(basis_a_eff, basis_b_eff)
    stems_a = normalize_stems(label_a)
    stems_b = normalize_stems(label_b)
    jac = token_jaccard(stems_a, stems_b)
    overlap_n = len(stems_a & stems_b)

    tag_match = bool(tag_a and tag_b and tag_a.strip().lower() == tag_b.strip().lower())

    n = min(len(values_a), len(values_b))
    tight_n = loose_n = mag_n = 0
    if n > 0:
        for va, vb in zip(values_a[:n], values_b[:n]):
            try:
                tight, loose, _ = numeric_compatible(float(va), float(vb), tol, rel_tol)
            except (TypeError, ValueError):
                continue
            if tight:
                tight_n += 1
            if loose:
                loose_n += 1
            try:
                fa, fb = abs(float(va)), abs(float(vb))
            except (TypeError, ValueError):
                continue
            if fa == 0 and fb == 0:
                mag_n += 1
            elif fa > 0 and fb > 0 and max(fa, fb) / min(fa, fb) < 10.0:
                mag_n += 1
    tight_frac = tight_n / n if n else 0.0
    loose_frac = loose_n / n if n else 0.0
    mag_frac = mag_n / n if n else 0.0
    if tight_frac >= 1.0:
        numeric_score = 1.0
    elif loose_frac >= 1.0:
        numeric_score = 0.6
    elif tight_frac > 0:
        numeric_score = 0.5 + 0.5 * tight_frac
    elif loose_frac > 0:
        numeric_score = 0.3 + 0.3 * loose_frac
    else:
        numeric_score = 0.0

    width = max(int(span or 1), 1)
    gap = abs(int(pos_a) - int(pos_b))
    tol_gap = max(2, int(0.25 * width))
    if gap <= 1:
        struct_score = 1.0
    elif gap <= tol_gap:
        struct_score = 0.6
    else:
        struct_score = max(0.0, 1.0 - (gap / max(width, 1)))

    sem = _semantic_score(semantic_matcher, label_a, label_b)
    # Leg 30 kill-switch: every non-tag branch needs label AND numeric continuity.
    numeric_ok = bool(tight_frac >= 1.0 or loose_frac >= 1.0 or mag_frac >= 1.0)
    if tag_match:
        if not numeric_ok:
            # Same tag but divergent scale/sign: abstain, never auto-alias.
            score = 0.40
        elif numeric_score >= 0.6:
            score = 1.0
        elif numeric_score > 0:
            score = 0.97
        else:
            score = 0.95
    elif semantic_matcher is not None:
        score = 0.25 * jac + 0.25 * numeric_score + 0.10 * mag_frac + 0.10 * struct_score + 0.30 * sem
        if numeric_ok:
            if sem >= 0.70:
                score = max(score, 0.70)
            elif sem >= 0.50 and struct_score >= 0.6:
                score = max(score, 0.60)
    else:
        score = 0.35 * jac + 0.30 * numeric_score + 0.15 * mag_frac + 0.20 * struct_score
    if not tag_match:
        if mag_frac >= 1.0 and jac >= 0.20 and struct_score >= 1.0:
            score = max(score, 0.60)
    if not basis_match:
        score = min(float(score), 0.40)

    parts: dict[str, Any] = {
        "stem_jaccard": round(jac, 4),
        "stem_overlap": overlap_n,
        "numeric_tight_frac": round(tight_frac, 4),
        "numeric_loose_frac": round(loose_frac, 4),
        "numeric_score": round(numeric_score, 4),
        "magnitude_frac": round(mag_frac, 4),
        "structural_score": round(struct_score, 4),
        "row_gap": gap,
        "semantic_score": round(sem, 4),
        "fact_tag_match": bool(tag_match),
        "shared_periods": list(shared_periods),
        "basis_a": basis_a_eff,
        "basis_b": basis_b_eff,
        "basis_match": bool(basis_match),
    }
    return float(score), parts


def _claim_rows(claims: Sequence[Any]) -> tuple[
    dict[int, list[str]],
    dict[tuple[int, str], str],
    dict[tuple[int, str], str],
    dict[tuple[int, str], int],
    dict[tuple[int, str], set[str]],
    dict[tuple[int, str, str], float],
    dict[tuple[int, str], int],
]:
    order: dict[int, list[str]] = {}
    labels: dict[tuple[int, str], str] = {}
    verbs: dict[tuple[int, str], str] = {}
    pages: dict[tuple[int, str], int] = {}
    periods: dict[tuple[int, str], set[str]] = {}
    values: dict[tuple[int, str, str], float] = {}
    pos: dict[tuple[int, str], int] = {}
    for c in claims:
        try:
            di = int(getattr(c, "doc_index", 0))
            rk = str(getattr(c, "row_key", "") or "")
            pk = str(getattr(c, "period_key", "") or "")
            sv = float(getattr(c, "scaled_value", 0.0))
        except (TypeError, ValueError):
            continue
        if not rk or not pk:
            continue
        key = (di, rk)
        if key not in pos:
            order.setdefault(di, [])
            if rk not in order[di]:
                order[di].append(rk)
            pos[key] = order[di].index(rk)
            labels[key] = str(getattr(c, "row_label", "") or rk)
            verbs[key] = str(getattr(c, "verbatim", "") or "")
            try:
                pages[key] = int(getattr(c, "page_number", 1) or 1)
            except (TypeError, ValueError):
                pages[key] = 1
            periods[key] = set()
        periods[key].add(pk)
        values[(di, rk, pk)] = sv
    return order, labels, verbs, pages, periods, values, pos


def align_renamed_rows(
    claims: Sequence[Any],
    *,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    semantic_matcher: Callable[[str, str], Any] | None = None,
    threshold: float = 0.55,
    doc_ids: Sequence[str] | None = None,
    fact_tags_by_doc: Sequence[dict[str, str] | None] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Link renamed stubs across filings; returns (alias_map, evidence_map).

    ``alias_map`` maps alias row_key -> canonical row_key (earliest filing
    wins). ``evidence_map`` maps alias row_key -> alignment_evidence dict
    grounded in both filings via stored verbatims. Empty maps when no
    header-period overlap supports a link.
    """
    order, labels, verbs, pages, periods, values, pos = _claim_rows(claims)
    doc_list = sorted(order.keys())
    if len(doc_list) < 2:
        return {}, {}

    tags: dict[int, dict[str, str]] = {}
    if fact_tags_by_doc is not None:
        for di in doc_list:
            mp: dict[str, str] = {}
            if 0 <= di < len(fact_tags_by_doc) and isinstance(fact_tags_by_doc[di], dict):
                for k, v in (fact_tags_by_doc[di] or {}).items():
                    ck = _canon_label(str(k))
                    tv = str(v or "").strip().lower()
                    if ck and tv:
                        mp.setdefault(ck, tv)
            tags[di] = mp
    else:
        for di in doc_list:
            tags[di] = {}

    keys_by_doc: dict[int, set[str]] = {di: set(order.get(di, [])) for di in doc_list}
    basis_by_key: dict[tuple[int, str], str] = {}
    for _c in claims:
        try:
            _k = (int(getattr(_c, "doc_index", 0)), str(getattr(_c, "row_key", "") or ""))
            _b = str(getattr(_c, "basis", "") or "").strip().lower()
        except (TypeError, ValueError):
            continue
        if _k[1] and _b and _k not in basis_by_key:
            basis_by_key[_k] = _b

    scored: list[tuple[float, int, str, int, str, dict[str, Any]]] = []
    for ii in range(len(doc_list)):
        for jj in range(ii + 1, len(doc_list)):
            di, dj = doc_list[ii], doc_list[jj]
            only_i = keys_by_doc[di] - keys_by_doc[dj]
            only_j = keys_by_doc[dj] - keys_by_doc[di]
            if not only_i or not only_j:
                continue
            span = max(len(order.get(di, ())), len(order.get(dj, ())), 1)
            for ka in sorted(only_i):
                for kb in sorted(only_j):
                    shared = sorted(periods[(di, ka)] & periods[(dj, kb)])
                    if not shared:
                        continue
                    va = [values[(di, ka, p)] for p in shared]
                    vb = [values[(dj, kb, p)] for p in shared]
                    la = labels.get((di, ka), ka)
                    lb = labels.get((dj, kb), kb)
                    # Leg 40 E5 hard gate: basis from claim if carried, else
                    # label-derived. Cross-basis never aliases, fact tags
                    # and semantic matchers cannot override.
                    _ba = basis_by_key.get((di, ka)) or ""
                    _bb = basis_by_key.get((dj, kb)) or ""
                    basis_a = _ba if _ba not in ("", "unknown") else detect_basis(la)
                    basis_b = _bb if _bb not in ("", "unknown") else detect_basis(lb)
                    if not basis_compatible(basis_a, basis_b):
                        continue
                    ta = _lookup_tag(tags.get(di, {}), ka, la)
                    tb = _lookup_tag(tags.get(dj, {}), kb, lb)
                    score, parts = alignment_score(
                        la, lb, values_a=va, values_b=vb, shared_periods=shared,
                        pos_a=pos.get((di, ka), 0), pos_b=pos.get((dj, kb), 0),
                        span=span, tag_a=ta, tag_b=tb, tol=tol, rel_tol=rel_tol,
                        semantic_matcher=semantic_matcher,
                        basis_a=basis_a, basis_b=basis_b,
                    )
                    numeric_ok = bool(
                        parts["numeric_tight_frac"] >= 1.0
                        or parts["numeric_loose_frac"] >= 1.0
                        or parts["magnitude_frac"] >= 1.0
                    )
                    gate_ok = bool(
                        numeric_ok
                        and (
                            parts["fact_tag_match"]
                            or (
                                parts["numeric_tight_frac"] >= 1.0
                                and (
                                    parts["stem_overlap"] >= 1
                                    or parts["semantic_score"] >= 0.5
                                )
                            )
                            or (
                                parts["numeric_loose_frac"] >= 1.0
                                and (
                                    parts["stem_overlap"] >= 1
                                    or parts["semantic_score"] >= 0.5
                                )
                            )
                            or (
                                parts["magnitude_frac"] >= 1.0
                                and (
                                    parts["stem_jaccard"] >= 0.20
                                    or parts["semantic_score"] >= 0.5
                                )
                            )
                            or (
                                parts["magnitude_frac"] >= 1.0
                                and parts["stem_overlap"] >= 1
                                and parts["structural_score"] >= 0.6
                            )
                            or (
                                parts["stem_jaccard"] >= 0.33
                                and parts["structural_score"] >= 0.6
                            )
                            or (
                                semantic_matcher is not None
                                and parts["semantic_score"] >= 0.70
                            )
                            or (
                                semantic_matcher is not None
                                and parts["semantic_score"] >= 0.50
                                and parts["structural_score"] >= 0.6
                            )
                        )
                    )
                    if not gate_ok or score < threshold:
                        continue
                    scored.append((score, di, ka, dj, kb, parts))
    scored.sort(key=lambda t: (-t[0], t[1], t[3], t[2], t[4]))

    alias: dict[str, str] = {}
    evidence: dict[str, dict[str, Any]] = {}

    def _root(k: str) -> str:
        seen = {k}
        cur = k
        while cur in alias and alias[cur] not in seen:
            seen.add(alias[cur])
            cur = alias[cur]
        return cur

    used_canon: dict[tuple[int, int], set[str]] = {}
    used_alias: dict[tuple[int, int], set[str]] = {}
    for score, di, ka, dj, kb, parts in scored:
        canon = _root(ka)
        if kb in alias or kb == canon:
            continue
        # 1-to-1 per (di, dj) pair: two distinct rows in one filing cannot
        # both be the same row in another filing. Cross-pair sharing stays
        # legal so rename chains collapse to the earliest filing.
        pair = (di, dj)
        taken_canon = used_canon.setdefault(pair, set())
        taken_alias = used_alias.setdefault(pair, set())
        if canon in taken_canon or kb in taken_alias:
            continue
        taken_canon.add(canon)
        taken_alias.add(kb)
        alias[kb] = canon
        la = labels.get((di, ka), ka)
        lb = labels.get((dj, kb), kb)
        tag_a = _lookup_tag(tags.get(di, {}), ka, la)
        tag_b = _lookup_tag(tags.get(dj, {}), kb, lb)
        did_a = doc_ids[di] if doc_ids is not None and 0 <= di < len(doc_ids) else f"doc_{di}"
        did_b = doc_ids[dj] if doc_ids is not None and 0 <= dj < len(doc_ids) else f"doc_{dj}"
        methods: list[str] = []
        if parts["fact_tag_match"]:
            methods.append("fact_tag")
        if parts["numeric_tight_frac"] >= 1.0:
            methods.append("numeric_tight")
        elif parts["numeric_loose_frac"] >= 1.0:
            methods.append("numeric_loose")
        if parts["magnitude_frac"] >= 1.0:
            methods.append("magnitude")
        if parts["stem_jaccard"] >= 0.20:
            methods.append("stem")
        if parts["structural_score"] >= 0.6:
            methods.append("structural")
        if parts["semantic_score"] >= 0.5:
            methods.append("semantic_matcher")
        methods.append("header_period")
        evidence[kb] = {
            "alias_row_key": kb,
            "canonical_row_key": canon,
            "label_a": la,
            "label_b": lb,
            "verbatim_a": verbs.get((di, ka), ""),
            "verbatim_b": verbs.get((dj, kb), ""),
            "page_a": pages.get((di, ka), 1),
            "page_b": pages.get((dj, kb), 1),
            "doc_a": did_a,
            "doc_b": did_b,
            "doc_index_a": di,
            "doc_index_b": dj,
            "shared_periods": list(parts["shared_periods"]),
            "score": round(float(score), 4),
            "methods": methods,
            "stem_jaccard": parts["stem_jaccard"],
            "stem_overlap": parts["stem_overlap"],
            "numeric_tight_frac": parts["numeric_tight_frac"],
            "numeric_loose_frac": parts["numeric_loose_frac"],
            "magnitude_frac": parts["magnitude_frac"],
            "structural_score": parts["structural_score"],
            "semantic_score": parts["semantic_score"],
            "fact_tag_a": tag_a,
            "fact_tag_b": tag_b,
            "fact_tag_match": bool(parts["fact_tag_match"]),
            "basis_a": parts.get("basis_a", ""),
            "basis_b": parts.get("basis_b", ""),
            "basis_match": bool(parts.get("basis_match")),
        }
    return alias, evidence


# Alias kept for callers using the longer mechanism name.
compute_aliases = align_renamed_rows
