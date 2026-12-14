"""Thin zero-query discovery ranking (Leg 44 slice 3): precision-first suppression + materiality.

Ranking/orchestration only — scanners in ``qleric/tables/`` produce candidates; this module
decides which ones a human sees first. Pure stdlib, $0, one pass, no re-derivation.
Candidate interface (dict/dataclass/object; alias tables below are the interface — producers MUST
supply evidence): kind genuine ``SILENT_DRIFT``/``TABLE_PROSE_CONFLICT``/``SUBTOTAL_MATH_BREAK``/
``FOOTNOTE_ROLLUP_BREAK``; ``EXPLAINED_*`` suppress at any magnitude. Precision (full trust):
half-ULP intervals, ``*_ulp``, ``half_ulp_tol``, or producer ``materiality_usd``/``rel_delta``;
materiality = disjoint gap, overlap ⇒ ``ROUNDING_HALF_ULP``; point-only ⇒ low-trust (×0.5, LOW
cap). Scope: verdict/``table_scope``/``scope_a``/``scope_b`` (dicts by ``scope_id``)/jaccard;
explicit incompatibility ⇒ ``SEGMENT_COLLISION``, assertion beats raw Jaccard. Magnitude: gap
⇒ producer USD ⇒ ``|new-old|`` − tol; sign-normalized wins.
``silence_score`` derived when absent; duplicates merge + corroborate. Order: ``UNGROUNDED``, ``NO_DRIFT``, ``ROUNDING_HALF_ULP``, ``SEGMENT_COLLISION``, ``SIGN_CONVENTION``, ``SCALE_PRESENTATION``, ``EXPLAINED_DISCLOSURE``, ``IMMATERIAL``.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

__all__ = ["Finding", "RankConfig", "rank_findings", "rank_findings_report", "score_finding", "discover_internal_breaks"]

# --- alias tables (single source; every accepted field name lives here) ---
_KIND_F = ("kind", "finding_kind", "finding_type", "type", "category", "status", "classification")
_ROW_F, _PERIOD_F = ("row_key", "row_label", "label"), ("period_key", "period")
_DOC_F, _ISSUER_F = ("doc_id", "issuer", "ticker"), ("issuer", "ticker", "company_id", "issuer_id")
_OLD_F = ("normalized_old_value", "old_value_signed", "sign_normalized_old_value", "old_value", "previous_value", "prior_value", "value_before", "from_value", "baseline_value", "before_value")
_NEW_F = ("normalized_new_value", "new_value_signed", "sign_normalized_new_value", "new_value", "current_value", "value_after", "to_value", "reported_value", "after_value", "value")
_TOL_F = ("half_ulp_tol", "ulp_tol", "rounding_tol", "tolerance_usd", "printed_precision_tol")
_USD_F, _DELTA_F = ("materiality_usd", "abs_delta_usd", "impact_usd"), ("delta_usd", "absolute_delta_usd", "delta", "change_usd")
_REL_F = ("rel_delta", "relative_delta", "rel_change", "relative_change", "pct_change_fraction")
_PCT_F = ("rel_delta_pct", "pct_delta", "percent_delta", "change_pct", "delta_pct", "pct_change")
_SILENCE_F = ("silence_score", "silence", "unexplained_score")
_DISCLOSED_F = ("disclosed", "has_disclosure", "is_disclosed", "explained", "is_explained")
_DISCLOSURE_TXT_F = ("explanation", "explanation_verbatim", "disclosure", "disclosure_verbatim", "restatement_verbatim", "nearby_disclosure")
_SCOPE_VERDICT_F = ("scope_match", "table_scope_match", "same_scope", "scope_compatible", "scope_verified", "fingerprint_match")
_SCOPE_PRESENT_F = ("table_scope", "scope", "fingerprint", "scope_fingerprint", "table_scope_id")
_SCOPE_A_F, _SCOPE_B_F = ("scope_a", "fingerprint_a", "table_scope_a", "scope_before"), ("scope_b", "fingerprint_b", "table_scope_b", "scope_after")
_JACCARD_F = ("scope_jaccard", "row_set_jaccard", "jaccard", "fingerprint_jaccard")
_CORR_COUNT_F = ("corroborating_count", "corroboration_count", "corroborating_sources_count", "n_sources", "source_count", "evidence_count", "corroborating_docs_count")
_SOURCE_F = ("doc_id", "doc", "source_id", "accession")  # issuer identity is not a source
_SOURCE_LIST_F = ("corroborating_docs", "corroborating_sources", "docs", "doc_ids", "sources")
_OLD_INT_F, _NEW_INT_F = ("old_interval", "interval_old", "prior_interval", "a_interval", "interval_a", "before_interval", "old_range"), ("new_interval", "interval_new", "current_interval", "b_interval", "interval_b", "after_interval", "new_range")
_OLD_ULP_F, _NEW_ULP_F = ("old_ulp", "old_ulp_usd", "ulp_old", "ulp_usd", "ulp"), ("new_ulp", "new_ulp_usd", "ulp_new", "ulp_usd", "ulp")
_NOISE = (  # (reason, kind set, flag fields); evaluation order = table order
    ("ROUNDING_HALF_ULP", {"ROUNDING", "ROUNDING_ONLY", "HALF_ULP_ROUNDING", "PRINTED_PRECISION_ROUNDING"}, ("within_rounding", "rounding_only", "is_rounding", "half_ulp_overlap", "intervals_overlap")),
    ("SEGMENT_COLLISION", {"SEGMENT_COLLISION", "SEGMENT_VS_CONSOLIDATED", "SCOPE_COLLISION"}, ("segment_collision", "scope_collision", "is_segment_collision")),
    ("SIGN_CONVENTION", {"SIGN_CONVENTION", "PRESENTATION_SIGN_FLIP"}, ("sign_convention", "sign_flip_only", "presentation_sign_flip", "is_sign_convention")),
    ("SCALE_PRESENTATION", {"SCALE_PRESENTATION", "PURE_SCALE", "SCALE_ONLY"}, ("pure_scale", "pure_scale_same", "scale_presentation", "scale_only")),
)
_MATH_KINDS = frozenset({"SUBTOTAL_MATH_BREAK", "SUBTOTAL_BREAK", "MATH_BREAK", "FOOTNOTE_ROLLUP_BREAK", "FOOTNOTE_BREAK", "ROLLUP_BREAK"})
# Producer structural/bound drift kinds: their intervals describe component
# values, so overlap is not rounding evidence for the drifted quantity.
_STRUCTURAL_KINDS = frozenset({"CAP_WIDENED", "ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT", "SIGN_FLIP", "ADJUSTMENT_MAGNITUDE_SURGE"})
_EXPLAINED_KINDS = frozenset({"EXPLAINED_RESTATEMENT", "EXPLAINED_RECLASS", "EXPLAINED_SPLIT", "DISCONTINUED_OPS", "DISCONTINUED_OPERATIONS"})
_UNCHANGED_KINDS = frozenset({"UNCHANGED", "NO_DRIFT", "NO_CHANGE", "NO_DELTA"})
_NONCURRENCY = frozenset({"per_share", "percent", "pct", "percentage", "ratio", "shares", "bps"})
_KIND_ALIASES = {"UNMOTIVATED_DRIFT": "SILENT_DRIFT", "PRIOR_BASELINE_MISMATCH": "SILENT_DRIFT", "RECLASSIFIED": "EXPLAINED_RECLASS", "RECLASSIFICATION": "EXPLAINED_RECLASS", "RESTATED": "EXPLAINED_RESTATEMENT", "SPLIT_ADJUSTED": "EXPLAINED_SPLIT", "TABLE_PROSE_BREAK": "TABLE_PROSE_CONFLICT"}
_STR_FLAG = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False, "": False}
_PER_SHARE_RE = re.compile(r"(?i)\b(?:per[-\s]share|eps|diluted|weighted[-\s]average\s+shares?)\b")
_PERCENT_RE = re.compile(r"(?i)%|\bpercent(?:age)?\b|\bmargin\b|\brate\b")
_SHARES_RE = re.compile(r"(?i)\bshares?\s+outstanding\b")

@dataclass(frozen=True)
class RankConfig:
    """Floors, score anchors, weights — one global config, never per-case tuned."""

    min_abs_usd: float = 100_000.0
    min_rel_delta: float = 0.001
    min_silence: float = 0.20
    min_scope_jaccard: float = 0.5
    materiality_ref_usd: float = 1_000_000.0
    rel_ref: float = 0.02
    w_materiality: float = 0.35
    w_rel: float = 0.25
    w_silence: float = 0.25
    w_corroboration: float = 0.15
    top_k: int | None = None

    def __post_init__(self) -> None:
        w = (self.w_materiality, self.w_rel, self.w_silence, self.w_corroboration)
        for bad, msg in [(any(x < 0 for x in w) or sum(w) <= 0, "rank weights must be >= 0 and sum to > 0"),
                         (self.materiality_ref_usd <= 0 or self.rel_ref <= 0, "materiality_ref_usd and rel_ref must be > 0"),
                         (self.min_abs_usd < 0 or self.min_rel_delta < 0 or not 0.0 <= self.min_silence <= 1.0, "floors must be >= 0 and min_silence within [0, 1]"),
                         (not 0.0 <= self.min_scope_jaccard <= 1.0, "min_scope_jaccard must be within [0, 1]"),
                         (self.top_k is not None and self.top_k < 0, "top_k must be >= 0 or None")]:
            if bad:
                raise ValueError(msg)

class Finding(dict):
    """Convenience candidate type (dict with defaults dropped); plain dicts accepted too."""

    def __init__(self, extras: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__({k: v for k, v in kw.items() if v not in (None, "")})
        if extras:
            self.update(extras)

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

def _map(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj
    td = getattr(obj, "to_dict", None)
    if callable(td):
        try:
            out = td()
        except Exception:
            out = None
        if isinstance(out, Mapping):
            return out  # producer dataclass/dict candidates
    return vars(obj) if hasattr(obj, "__dict__") else {}

def _get(m: Mapping[str, Any], *names: str) -> Any:
    return next((m[n] for n in names if m.get(n) is not None), None)

def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None

def _fnum(m: Mapping[str, Any], names: Sequence[str]) -> float | None:
    return next((f for n in names if (f := _num(m.get(n))) is not None), None)

def _flag(m: Mapping[str, Any], names: Sequence[str]) -> bool | None:
    for n in names:
        if n not in m or m[n] is None:
            continue
        v = m[n]
        if isinstance(v, (bool, int, float)):
            return bool(v)
        if isinstance(v, str):
            return _STR_FLAG.get(v.strip().lower(), bool(v))
        return bool(v)
    return None

def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x

def _canon_kind(raw: Any) -> str:
    s = re.sub(r"_+", "_", re.sub(r"[\s\-]+", "_", str(raw or "").strip().upper())).strip("_")
    return _KIND_ALIASES.get(s, s)

def _unit_kind(m: Mapping[str, Any], canon_kind: str) -> str:
    explicit = str(_get(m, "unit_kind", "unit") or "").strip().lower()
    if explicit:
        return explicit
    label = str(_get(m, *_ROW_F) or "")
    for rx, unit in ((_PER_SHARE_RE, "per_share"), (_SHARES_RE, "shares"), (_PERCENT_RE, "percent")):
        if rx.search(label):
            return unit
    return "currency" if canon_kind else "unknown"

def _source_ids(m: Mapping[str, Any]) -> set[str]:
    ids = {str(m[n]) for n in _SOURCE_F if m.get(n) is not None and str(m[n]) != ""}
    for n in _SOURCE_LIST_F:
        v = m.get(n)
        if isinstance(v, (list, tuple, set)):
            ids.update(str(x) for x in v if str(x) != "")
    return ids

def _corroboration(m: Mapping[str, Any]) -> tuple[float, int]:
    count = max(int(_fnum(m, _CORR_COUNT_F) or 0), len(_source_ids(m)))
    raw = m.get("corroboration", m.get("corroboration_score", m.get("corroborated")))
    if isinstance(raw, bool):
        return (0.5 if raw else 0.0), max(count, 1 if raw else 0)
    f = _num(raw)
    if f is None or f >= 1.0:
        if f is not None:
            count = max(count, int(f))
        return (_clamp01(1.0 - 1.0 / count) if count >= 1 else 0.0), count
    return _clamp01(f), max(count, 1 if f > 0 else 0)

def _pair(v: Any) -> tuple[float, float] | None:
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        a, b = _num(v[0]), _num(v[1])
        if a is not None and b is not None:
            return (min(a, b), max(a, b))
    return None

def _intervals(m: Mapping[str, Any], old: float | None,
               new: float | None) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Producer half-ULP intervals: explicit pairs, lo/hi fields, or ulp widths."""
    def lohi(p: str, q: str) -> tuple[float, float] | None:
        lo = _fnum(m, (f"{p}_lo", f"{p}_low", f"{p}_min", f"{q}_lo", f"{q}_low"))
        hi = _fnum(m, (f"{p}_hi", f"{p}_high", f"{p}_max", f"{q}_hi", f"{q}_high"))
        return (min(lo, hi), max(lo, hi)) if lo is not None and hi is not None else None

    def one(pair_f: Sequence[str], lh: tuple[str, str], ulp_f: Sequence[str],
            val: float | None) -> tuple[float, float] | None:
        iv = _pair(_get(m, *pair_f)) or lohi(*lh)
        if iv is None and val is not None and (ulp := _fnum(m, ulp_f)) is not None and ulp > 0:
            iv = (val - ulp / 2.0, val + ulp / 2.0)
        return iv

    return one(_OLD_INT_F, ("old", "a"), _OLD_ULP_F, old), one(_NEW_INT_F, ("new", "b"), _NEW_ULP_F, new)

def _fp_key(v: Any) -> str:
    """Fingerprint identity: dict fingerprints compare by scope_id, not whole dict."""
    if isinstance(v, Mapping):
        sid = v.get("scope_id")
        return str(sid) if sid is not None else repr(sorted((str(k), repr(x)) for k, x in v.items()))
    return str(v)

def _scope_state(m: Mapping[str, Any], cfg: RankConfig) -> bool | None:
    """True=verified, False=explicit incompatibility, None=unverified (assertion > Jaccard)."""
    verdict = _flag(m, _SCOPE_VERDICT_F)
    if verdict is False:
        return False
    fa, fb = _get(m, *_SCOPE_A_F), _get(m, *_SCOPE_B_F)
    both = fa is not None and fb is not None and str(fa) != "" and str(fb) != ""
    if both and _fp_key(fa) != _fp_key(fb):
        # Dict fingerprints hash title+row_keys (legitimately differ across
        # filings): the producer pairing verdict governs. Plain string
        # match-keys contradicting each other gate regardless of verdict.
        if isinstance(fa, Mapping) or isinstance(fb, Mapping):
            return True if verdict is True else False
        return False
    jac = _fnum(m, _JACCARD_F)
    if verdict is True or both or (jac is not None and jac >= cfg.min_scope_jaccard) \
            or _get(m, *_SCOPE_PRESENT_F) is not None:
        return True
    return None

class _Cand:
    __slots__ = ("index", "data", "kind", "unit_kind", "materiality_usd", "rel_delta", "zero_base",
                 "silence_score", "corroboration", "corroboration_count", "source_ids",
                 "interval_gap_usd", "intervals_overlap", "low_trust", "scope_verified",
                 "suppression_reason", "score", "merged_count")

    def __init__(self, **kw: Any) -> None:
        self.interval_gap_usd = self.suppression_reason = self.scope_verified = None
        self.intervals_overlap = self.low_trust = self.zero_base = False
        self.score = 0.0
        self.merged_count = 1
        for k, v in kw.items():
            setattr(self, k, v)

def _normalize(index: int, obj: Any, cfg: RankConfig) -> _Cand:
    m = _map(obj)
    kind, unit = _canon_kind(_get(m, *_KIND_F)), None
    unit = _unit_kind(m, kind)
    old, new = _fnum(m, _OLD_F), _fnum(m, _NEW_F)  # sign-normalized producer values win
    oi, ni = _intervals(m, old, new)
    gap = max(oi[0] - ni[1], ni[0] - oi[1], 0.0) if (oi is not None and ni is not None) else None
    tol, explicit_usd = _fnum(m, _TOL_F), _fnum(m, _USD_F)
    derived = abs(new - old) if (old is not None and new is not None) else None
    tol_adj = max(0.0, derived - tol) if (tol is not None and derived is not None) else None
    delta_abs = _fnum(m, _DELTA_F)
    materiality = next((v for cond, v in ((kind == "CAP_WIDENED" and explicit_usd is not None, explicit_usd), (gap == 0.0, 0.0), (gap is not None, gap), (explicit_usd is not None, explicit_usd),
                                         (unit in _NONCURRENCY, None), (tol_adj is not None, tol_adj)) if cond),
                       derived if derived is not None else (abs(delta_abs) if delta_abs is not None else None))
    rel, zero_base = _fnum(m, _REL_F), False
    if rel is None and (pct := _fnum(m, _PCT_F)) is not None:
        rel = pct / 100.0
    if rel is None and gap is not None:
        mid = max(abs((oi[0] + oi[1]) / 2.0), abs((ni[0] + ni[1]) / 2.0)) \
            if (oi is not None and ni is not None) else 0.0
        rel = gap / mid if mid > 0 else 0.0
    elif rel is None and derived is not None:
        d = max(abs(old), abs(new))  # type: ignore[arg-type]
        rel = derived / d if d > 0 else 0.0
    if old == 0 and new not in (None, 0) and gap is None:
        rel, zero_base = None, True
    scope = _scope_state(m, cfg)
    precision = gap is not None or tol is not None or explicit_usd is not None \
        or _fnum(m, ("rel_delta", "relative_delta", "rel_delta_pct", "pct_delta")) is not None
    disclosed, txt = _flag(m, _DISCLOSED_F), _get(m, *_DISCLOSURE_TXT_F)
    silence = _fnum(m, _SILENCE_F)
    if silence is None:
        silence = 0.1 if (kind in _EXPLAINED_KINDS or kind.startswith("EXPLAINED_") or disclosed is True
                          or (txt and str(txt).strip())) else 1.0 if disclosed is False else 0.85
    corr, corr_count = _corroboration(m)
    cand = _Cand(index=index, data=dict(m), kind=kind, unit_kind=unit,
                 materiality_usd=(abs(materiality) if materiality is not None else None),
                 rel_delta=(abs(rel) if rel is not None else None), zero_base=zero_base,
                 silence_score=_clamp01(silence), corroboration=corr, corroboration_count=corr_count,
                 source_ids=_source_ids(m), interval_gap_usd=gap, intervals_overlap=(gap == 0.0),
                 low_trust=(not precision or scope is None), scope_verified=scope)
    cand.suppression_reason = _suppression(cand, m, cfg)
    cand.score = _score(cand, cfg)
    return cand

_GATE_SUPPRESS = {"SUPPRESS_COSMETIC": "COSMETIC_RENAME", "CONFIRMED_COSMETIC_RENAME": "COSMETIC_RENAME",
                  "SUPPRESS_FORMATTING": "FORMATTING_ONLY", "SUPPRESS_IMMATERIAL": "IMMATERIAL",
                  "BLOCK_PERIOD_MISMATCH_MAGNITUDE": "PERIOD_MISMATCH_MAGNITUDE"}

def _suppression(c: _Cand, m: Mapping[str, Any], cfg: RankConfig) -> str | None:
    if _flag(m, ("grounded", "is_grounded")) is False:
        return "UNGROUNDED"
    if c.kind in _UNCHANGED_KINDS:
        return "NO_DRIFT"
    _conf = m.get("confirmation") if isinstance(m.get("confirmation"), Mapping) else {}
    _gate = _canon_kind(_get(m, "gate_outcome") or _conf.get("outcome"))
    if _gate in _GATE_SUPPRESS:
        return _GATE_SUPPRESS[_gate]
    if _canon_kind(_conf.get("verdict")) == "COSMETIC_RENAME" and str(_conf.get("status") or "") == "CONFIRMED":
        return "COSMETIC_RENAME"
    tol = _fnum(m, _TOL_F)
    for reason, kinds, flags in _NOISE:  # evaluation order = table order
        hit = c.kind in kinds or _flag(m, flags) is True
        if reason == "ROUNDING_HALF_ULP":
            structural = c.kind in _STRUCTURAL_KINDS or _flag(m, ("cap_removed",)) is True
            hit = hit or (not structural and (c.intervals_overlap or (
                tol is not None and c.materiality_usd is not None and c.materiality_usd <= 0.0)))
        elif reason == "SEGMENT_COLLISION":
            hit = hit or c.scope_verified is False
        if hit:
            return reason
    if c.kind not in _MATH_KINDS and (
            c.kind in _EXPLAINED_KINDS or c.kind.startswith("EXPLAINED_")
            or _flag(m, ("explained", "is_explained")) is True or c.silence_score < cfg.min_silence):
        return "EXPLAINED_DISCLOSURE"
    if c.zero_base:
        return None
    if c.kind == "CAP_WIDENED" and str(_get(m, "status") or "").upper() != "SUPPRESSED" \
            and _canon_kind(_get(m, "decision")) != "SUPPRESSED":
        # Producer-floored bound drift; a dropped bound has no computable impact.
        # Gate-mapped suppressions returned above; producer-suppressed records
        # (status/decision SUPPRESSED) still face the floors below.
        # Deliberate breadth (EDGE/DRIFT-logged): producer floors run first, so
        # this backstop only ever sees producer-emitted CAP_WIDENED findings.
        return None
    mat, rel = c.materiality_usd, c.rel_delta
    if c.unit_kind in _NONCURRENCY:
        if rel is not None and rel < cfg.min_rel_delta:
            return "IMMATERIAL"
    elif (mat is not None and mat < cfg.min_abs_usd and (rel is None or rel < cfg.min_rel_delta)) \
            or (mat is None and rel is not None and rel < cfg.min_rel_delta):
        return "IMMATERIAL"
    return None

def _score(c: _Cand, cfg: RankConfig) -> float:
    rel_c = 1.0 if c.zero_base else (
        c.rel_delta / (c.rel_delta + cfg.rel_ref) if c.rel_delta is not None else None)
    parts = ([(cfg.w_materiality, c.materiality_usd / (c.materiality_usd + cfg.materiality_ref_usd))] if c.materiality_usd is not None else []) \
        + ([(cfg.w_rel, rel_c)] if rel_c is not None else []) + [(cfg.w_silence, c.silence_score), (cfg.w_corroboration, c.corroboration)]
    tw = sum(w for w, _ in parts)
    score = sum(w * v for w, v in parts) / tw if tw > 0 else 0.0
    return score * 0.5 if c.low_trust else score

def _group_key(c: _Cand) -> tuple[str, ...] | None:
    row = str(_get(c.data, *_ROW_F) or "").strip().lower()
    if not row:
        return None
    return (str(_get(c.data, *_ISSUER_F) or "").strip().lower(), c.kind, row, str(_get(c.data, *_PERIOD_F) or "").strip().lower(), str(_get(c.data, "table_scope", "scope", "table_id") or "").strip().lower())  # issuer-level: same cell, one finding

def _merge_duplicates(cands: list[_Cand], cfg: RankConfig) -> tuple[list[_Cand], int]:
    groups: dict[tuple[str, ...], list[_Cand]] = defaultdict(list)
    out: list[_Cand] = []
    for c in cands:
        key = _group_key(c)
        if key is None:
            out.append(c)
        else:
            groups[key].append(c)
    merged = 0
    for members in groups.values():
        if len(members) == 1:
            out.append(members[0])
            continue
        merged += len(members) - 1
        pool = [c for c in members if c.suppression_reason is None] or members
        rep = max(pool, key=lambda c: (c.materiality_usd if c.materiality_usd is not None else -1.0, c.rel_delta if c.rel_delta is not None else -1.0, c.silence_score, c.corroboration_count, -c.index))
        ids = set().union(*(c.source_ids for c in members))
        count = max(len(ids), len(members), max(c.corroboration_count for c in members))
        rep.merged_count, rep.corroboration_count = len(members), count
        rep.corroboration = _clamp01(1.0 - 1.0 / count) if count >= 1 else rep.corroboration
        rep.source_ids, rep.score = ids, _score(rep, cfg)
        out.append(rep)
    return out, merged

def _sort_key(c: _Cand) -> tuple[Any, ...]:
    return (-c.score, -(c.materiality_usd if c.materiality_usd is not None else -1.0), -(c.rel_delta if c.rel_delta is not None else -1.0), c.kind, str(_get(c.data, *_ROW_F) or ""), str(_get(c.data, *_PERIOD_F) or ""), str(_get(c.data, *_DOC_F) or ""), c.index)

def _emit(c: _Cand, rank: int | None) -> dict[str, Any]:
    out = dict(c.data)
    if c.kind and not _get(c.data, "kind"):
        out["kind"] = c.kind
    tier = "LOW" if c.low_trust else "HIGH" if c.score >= 0.65 else "MEDIUM" if c.score >= 0.40 else "LOW"
    keys = ("canonical_kind", "unit_kind", "materiality_usd", "rel_delta", "silence_score", "corroboration", "corroboration_count", "merged_count", "score", "tier", "interval_gap_usd", "intervals_overlap", "low_trust", "scope_verified", "suppressed", "suppression_reason", "rank")
    vals = (c.kind, c.unit_kind, c.materiality_usd, c.rel_delta, round(c.silence_score, 6), round(c.corroboration, 6), c.corroboration_count, c.merged_count, round(c.score, 6), tier, c.interval_gap_usd, c.intervals_overlap, c.low_trust, c.scope_verified, c.suppression_reason is not None, c.suppression_reason, rank)
    out.update(dict(zip(keys, vals)))
    return out

def _cfg(top_k: int | None, config: RankConfig | None, overrides: dict[str, Any]) -> RankConfig:
    if top_k is not None and "top_k" in overrides:
        raise TypeError("pass top_k either as argument or config override, not both")
    base = config or RankConfig()
    merged = {**overrides, **({"top_k": top_k} if top_k is not None else {})}
    if not merged:
        return base
    unknown = set(merged) - set(RankConfig.__dataclass_fields__)
    if unknown:
        raise TypeError(f"unknown rank config field(s): {sorted(unknown)}")
    return RankConfig(**{**asdict(base), **merged})

def _run(findings: Sequence[Any], top_k: int | None, config: RankConfig | None,
         overrides: dict[str, Any]) -> tuple[RankConfig, list[_Cand], list[_Cand], list[_Cand], int, int]:
    cfg = _cfg(top_k, config, overrides)
    cands, merged = _merge_duplicates([_normalize(i, f, cfg) for i, f in enumerate(findings)], cfg)
    kept = sorted((c for c in cands if c.suppression_reason is None), key=_sort_key)
    suppressed = sorted((c for c in cands if c.suppression_reason is not None), key=_sort_key)
    return cfg, kept, (kept if cfg.top_k is None else kept[:cfg.top_k]), suppressed, merged, len(cands)

def score_finding(finding: Any, *, config: RankConfig | None = None, **overrides: Any) -> dict[str, Any]:
    """Score one candidate (no dedupe/top-K); suppressed ones carry their reason."""
    c = _normalize(0, finding, _cfg(None, config, overrides))
    return _emit(c, rank=None if c.suppression_reason else 1)

def rank_findings(findings: Sequence[Any], *, top_k: int | None = None,
                  config: RankConfig | None = None, include_suppressed: bool = False,
                  **overrides: Any) -> list[dict[str, Any]]:
    """Rank score-descending; suppressed noise excluded unless ``include_suppressed``."""
    _c, _a, shown, suppressed, _m, _n = _run(findings, top_k, config, overrides)
    out = [_emit(c, rank=i + 1) for i, c in enumerate(shown)]
    if include_suppressed:
        out.extend(_emit(c, rank=None) for c in suppressed)
    return out

def rank_findings_report(findings: Sequence[Any], *, top_k: int | None = None,
                         config: RankConfig | None = None, **overrides: Any) -> dict[str, Any]:
    """``rank_findings`` plus audit counts: kept, suppressed (by reason), merged, low-trust."""
    cfg, kept_all, shown, suppressed, merged, n = _run(findings, top_k, config, overrides)
    return {"findings": [_emit(c, rank=i + 1) for i, c in enumerate(shown)],
            "suppressed": [_emit(c, rank=None) for c in suppressed],
            "counts": {"raw": len(findings), "unique": n, "duplicates_merged": merged,
                       "kept": len(kept_all), "suppressed": len(suppressed), "returned": len(shown),
                       "low_trust": sum(1 for c in kept_all + suppressed if c.low_trust)},
            "suppressed_by_reason": dict(Counter(c.suppression_reason for c in suppressed)),
            "config": asdict(cfg)}

def discover_internal_breaks(docs: Any, **kw: Any) -> dict[str, Any]:
    """Fan the intra-filing scanner over filings; impl lives spine-side."""
    from .tables.reconcile import discover_internal_breaks as _impl
    return _impl(docs, **kw)
