"""Leg 36.2: stratified ``RESIDUAL_BOUNDARY`` audit & calibrated bound.

The $0 partitioner (Leg 34.2) compacts a corpus to an exact residual queue.
Reading every residual unit with a frontier model (or humans) is the brute
force this module avoids. Instead the residual queue is partitioned into
risk strata, a budgeted sample is adjudicated by a frontier-VLM/LLM or
human reviewer (any ``fn(unit) -> operative`` callable), and the result is
reported as:

* a Clopper-Pearson upper bound on the operative proportion hiding in the
  residual queue (``upper_bound_95``, a.k.a. U-bar 95%), simultaneously
  valid across sampled strata via a Bonferroni split of alpha, then
  clamped below at ``epsilon_human`` -- no certificate may claim a tighter
  bound than the predicate's human-agreement floor
  (``1 - human_kappa_floor`` unless an explicit epsilon is supplied);
* a Horvitz-Thompson plug-in estimate of the total operative units in the
  residual queue (and of the still-unseen ones). HT is a point estimate
  only: for absence predicates (``N = 0``) no capture-recapture /
  Lincoln-Petersen / Chao machinery is used anywhere in this module;
* ``audit_reduction_x`` -- total corpus units over residual units: the
  exact factor by which $0 elimination shrinks the surface a flat,
  unstratified elusion over all pages would have to review to cover the
  same boundary queue (e.g. 10415 pages -> 372 residual spans = 28x);
* ``cost_ratio`` -- ``total_cert_cost / brute_force_frontier_full_read_cost``
  where the numerator is the local $0 pass over all units plus the
  budgeted adjudication, and the denominator is frontier-priced reading
  of every unit.

Strata (deterministic, from partition evidence only):

* ``S1`` -- near-topic unconfirmed semantics: table units, or
  operative-grade salience (``>= OPERATIVE_FLOOR``);
* ``S2`` -- mid-salience cross-reference neighbourhood: salience
  ``>= S2_SALIENCE`` or a section/exhibit/schedule reference in the unit;
* ``S3`` -- low-risk residual background (everything else).

``S1`` is exhaustively adjudicated when it is small relative to the
budget (``|S1| <= budget // 2``); the remainder is allocated
risk-weighted (sampling fractions proportional to 3:2:1 across strata),
capped per stratum, with a one-per-nonempty-stratum floor whenever the
budget affords it. Sampling itself is seeded and without replacement.
Pure stdlib; deterministic for a given ``seed``.
"""
import math
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from .eliminate import RESIDUAL_BOUNDARY
from .predicate import PredicateSpec, compile_predicate
from .readers import OPERATIVE_FLOOR

__all__ = [
    "CALIBRATE_VERSION",
    "S1", "S2", "S3", "STRATA", "STRATUM_WEIGHTS", "S2_SALIENCE",
    "DEFAULT_CONFIDENCE",
    "StratumResult", "ResidualAuditReport",
    "assign_stratum", "stratify_residual",
    "allocate_budget", "allocate_stratified_budget",
    "clopper_pearson_upper", "clopper_pearson_interval",
    "audit_residual_boundary", "stratified_residual_audit", "run_residual_audit",
    "CHAO_MIN_UNIQUE", "ENUMERATION_CHAO1", "CalibrationError",
    "MissCorrelationReport", "analyze_miss_correlation", "chao_lower_bound", "check_reliability",
    "natural_detections", "phi_correlation", "planted_detections",
]

CALIBRATE_VERSION = "1.0"

S1 = "S1"
S2 = "S2"
S3 = "S3"
STRATA = (S1, S2, S3)
#: Risk weights for proportional allocation across strata.
STRATUM_WEIGHTS = {S1: 3.0, S2: 2.0, S3: 1.0}
#: Salience at/above which a residual unit joins the S2 cross-ref band.
S2_SALIENCE = 0.35
DEFAULT_CONFIDENCE = 0.95

_CROSS_REF_RE = re.compile(
    r"(?i)\b(?:section|sections|sec\.?|article|articles|clause|clauses|"
    r"exhibit|exhibits|schedule|schedules|appendix|appendices|annex|annexes|"
    r"addendum|attachment|item|items|chapter|paragraph)\s+"
    r"(?:no\.?\s+)?[A-Za-z0-9]")
_OPERATIVE_WORDS = frozenset({
    "OPERATIVE_POSITIVE", "OPERATIVE", "POSITIVE", "MISS", "OPERATIVE_MISS",
    "TRUE", "YES", "Y", "1",
})


def _norm_ws(s: Any) -> str:
    return " ".join(str(s or "").split())


# ---------------------------------------------------------------------------
# Slice 36.1: natural vs planted miss correlation (phi) + Chao1 guard
# ---------------------------------------------------------------------------

CHAO_MIN_UNIQUE = 10
ENUMERATION_CHAO1 = "ENUMERATION_CHAO1"


class CalibrationError(ValueError):
    """Fail-closed calibration guard (e.g. Chao on absence/small-N)."""

    def __init__(self, code: str, reason: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {reason}" if reason else code)


def phi_correlation(a: Any, b: Any, universe: Any) -> float:
    """Phi coefficient of two detection sets over a shared universe.

    Membership vectors over ``universe``; ``0.0`` on zero variance or an
    empty universe (never NaN).
    """
    u = list(universe or [])
    if not u:
        return 0.0
    sa, sb = set(a or ()), set(b or ())
    a11 = a10 = a01 = a00 = 0
    for item in u:
        ina, inb = item in sa, item in sb
        if ina and inb:
            a11 += 1
        elif ina:
            a10 += 1
        elif inb:
            a01 += 1
        else:
            a00 += 1
    denom = math.sqrt((a11 + a10) * (a01 + a00) * (a11 + a01) * (a10 + a00))
    return (a11 * a00 - a10 * a01) / denom if denom > 0 else 0.0


def _is_absence_mode(mode: Any) -> bool:
    return str(mode or "").strip().lower() in {"absence", "absent", "n=0", "n0", "zero"}


def _detection_counts(detections: Any) -> dict[Any, int]:
    counts: dict[Any, int] = {}
    for items in (detections or {}).values():
        for item in set(items or ()):
            counts[item] = counts.get(item, 0) + 1
    return counts


def chao_lower_bound(detections: Any, *, mode: Any = None, **kwargs: Any) -> float:
    """Bias-corrected Chao1 lower bound on unique detections.

    ``S_obs + f1(f1-1) / (2(f2+1))`` where ``f1``/``f2`` count items seen
    by exactly one / two readers. Diagnostic only, enumeration predicates
    with ``>= CHAO_MIN_UNIQUE`` unique detections: raises
    :class:`CalibrationError` (``CALIBRATION_ABSENT_MODE``) in absence
    mode and (``CALIBRATION_N_TOO_SMALL``) below the floor -- never
    capture-recapture on an absence claim.
    """
    if mode is None:
        mode = kwargs.pop("polarity_mode", None)
    if kwargs:
        raise TypeError(f"unexpected keyword argument(s): {sorted(kwargs)}")
    if _is_absence_mode(mode):
        raise CalibrationError(
            "CALIBRATION_ABSENT_MODE",
            "Chao/capture-recapture is forbidden for absence (N=0) bounds")
    counts = _detection_counts(detections)
    s_obs = len(counts)
    if s_obs < CHAO_MIN_UNIQUE:
        raise CalibrationError(
            "CALIBRATION_N_TOO_SMALL",
            f"unique detections {s_obs} < {CHAO_MIN_UNIQUE}")
    f1 = sum(1 for c in counts.values() if c == 1)
    f2 = sum(1 for c in counts.values() if c == 2)
    return s_obs + f1 * (f1 - 1) / (2.0 * (f2 + 1))


def _chao_block(detections: Any, mode: Any) -> dict[str, Any]:
    unique = len(_detection_counts(detections))
    try:
        value = chao_lower_bound(detections, mode=mode)
    except CalibrationError as exc:
        return {"status": "SUPPRESSED", "value": None, "code": exc.code,
                "unique": unique}
    return {"status": "OK", "value": float(value), "code": ENUMERATION_CHAO1,
            "unique": unique}


@dataclass(frozen=True)
class MissCorrelationReport:
    """Pairwise miss-correlation for natural vs planted detections + Δρ gap."""

    natural_rho: dict[tuple[str, str], float] = field(default_factory=dict)
    planted_rho: dict[tuple[str, str], float] = field(default_factory=dict)
    blind_spot_gap: dict[tuple[str, str], float] = field(default_factory=dict)
    natural_chao: dict[str, Any] = field(default_factory=dict)
    planted_chao: dict[str, Any] = field(default_factory=dict)
    natural_universe_size: int = 0
    planted_universe_size: int = 0

    @property
    def delta_rho(self) -> dict[tuple[str, str], float]:
        return self.blind_spot_gap

    @property
    def blind_spot_warning(self) -> bool:
        """F2 flag: any natural-vs-planted blind-spot gap exceeds 0.20."""
        return bool(self.blind_spot_gap) and max(self.blind_spot_gap.values()) > 0.20

    def to_dict(self) -> dict[str, Any]:
        def _pairs(d: dict[tuple[str, str], float]) -> dict[str, float]:
            return {f"{a}|{b}": round(float(v), 6) for (a, b), v in sorted(d.items())}

        return {
            "natural_rho": _pairs(self.natural_rho),
            "planted_rho": _pairs(self.planted_rho),
            "blind_spot_gap": _pairs(self.blind_spot_gap),
            "delta_rho": _pairs(self.blind_spot_gap),
            "blind_spot_warning": self.blind_spot_warning,
            "natural_chao": dict(self.natural_chao),
            "planted_chao": dict(self.planted_chao),
            "natural_universe_size": self.natural_universe_size,
            "planted_universe_size": self.planted_universe_size,
        }


def analyze_miss_correlation(natural: Any, planted: Any, *,
                             natural_universe: Any = None,
                             planted_universe: Any = None,
                             mode: Any = None, **kwargs: Any) -> MissCorrelationReport:
    """Pairwise phi correlation of reader detections, natural vs planted.

    ``natural``/``planted`` map reader_id -> detected item ids. Universes
    default to the union of detections; pass explicit universes to count
    items detected by no reader. Chao blocks are suppressed (never
    raised) below the enumeration floor / in absence mode.
    """
    if mode is None and "polarity_mode" in kwargs:
        mode = kwargs.pop("polarity_mode")
    if kwargs:
        raise TypeError(f"unexpected keyword argument(s): {sorted(kwargs)}")
    natural = natural or {}
    planted = planted or {}
    nat_u = (set(natural_universe) if natural_universe is not None
             else set().union(*[set(v) for v in natural.values()]) if natural else set())
    plt_u = (set(planted_universe) if planted_universe is not None
             else set().union(*[set(v) for v in planted.values()]) if planted else set())

    def _rho(det: dict[str, Any], universe: set[Any]) -> dict[tuple[str, str], float]:
        return {(a, b): phi_correlation(det.get(a, set()), det.get(b, set()), universe)
                for a, b in combinations(sorted(det.keys()), 2)}

    natural_rho = _rho(natural, nat_u)
    planted_rho = _rho(planted, plt_u)
    gap = {pair: natural_rho[pair] - planted_rho[pair]
           for pair in sorted(set(natural_rho) & set(planted_rho))}
    return MissCorrelationReport(
        natural_rho=natural_rho,
        planted_rho=planted_rho,
        blind_spot_gap=gap,
        natural_chao=_chao_block(natural, mode),
        planted_chao=_chao_block(planted, mode),
        natural_universe_size=len(nat_u),
        planted_universe_size=len(plt_u),
    )


def check_reliability(observations: Any, *, confidence: float = 0.95) -> dict[str, Any]:
    """Empirical violation rate of claimed upper bounds on held-out pairs (F1).

    ``observations`` is an iterable of ``(claimed_upper, observed_miss_rate)``
    pairs; a pair violates when the observed rate exceeds the claimed upper
    bound. The result is certificate-ready: ``reliable`` holds when the
    empirical ``violation_rate`` is at or below the nominal
    ``expected_violation_rate`` (``1 - confidence``). Empty input rates 0.0.
    """
    conf = float(confidence)
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    pairs = list(observations or [])
    violations = 0
    for claimed_upper, observed_miss_rate in pairs:
        claimed = float(claimed_upper)
        observed = float(observed_miss_rate)
        if not (math.isfinite(claimed) and math.isfinite(observed)):
            raise ValueError(
                "observations must be finite (claimed_upper, observed_miss_rate) pairs")
        violations += int(observed > claimed)
    expected = 1.0 - conf
    rate = violations / len(pairs) if pairs else 0.0
    return {
        "confidence": conf,
        "n": len(pairs),
        "violations": violations,
        "violation_rate": rate,
        "expected_violation_rate": expected,
        "reliable": rate <= expected,
    }


def _compiled_spec(spec: Any) -> Any:
    return spec if isinstance(spec, PredicateSpec) else compile_predicate(spec)


def _reader_candidates(reader: Any, docs: Any, spec: Any) -> list[Any]:
    compiled = _compiled_spec(spec)
    try:
        return list(reader.read(docs, compiled) or [])
    except TypeError:
        return list(reader.read(docs, spec) or [])


def _span_hit(candidate_span: Any, target_span: Any) -> bool:
    cand = _norm_ws(candidate_span).lower()
    tgt = _norm_ws(target_span).lower()
    return bool(cand and tgt and (tgt in cand or cand in tgt))


def _labeled_fields(item: Any) -> tuple[str, str, int, str]:
    if isinstance(item, Mapping):
        item_id = item.get("item_id", item.get("id", ""))
        doc_id = item.get("doc_id", "")
        page = item.get("page_number", item.get("page", 0))
        span = item.get("span", item.get("text", item.get("gold_span", "")))
    else:
        seq = list(item)
        item_id, doc_id, page, span = (seq + ["", "", 0, ""])[:4]
    return str(item_id), str(doc_id or ""), int(page or 0), str(span or "")


def natural_detections(labeled: Any, docs: Any, spec: Any, readers: Any) -> dict[str, set[str]]:
    """Reader detections over human-labeled items ``(item_id, doc_id, page, span)``.

    A reader detects an item when a candidate on the same doc/page has a
    span containing (or contained by) the labeled span.
    """
    items = [_labeled_fields(it) for it in (labeled or [])]
    out: dict[str, set[str]] = {}
    for reader in readers or []:
        rid = str(getattr(reader, "reader_id", type(reader).__name__))
        hits: set[str] = set()
        for cand in _reader_candidates(reader, docs, spec):
            c_doc = str(_get(cand, "doc_id", "") or "")
            c_page = int(_get(cand, "page_number", 0) or 0)
            c_span = _get(cand, "span", "")
            for item_id, doc_id, page, span in items:
                if doc_id and c_doc and doc_id != c_doc:
                    continue
                if page and c_page and int(page) != c_page:
                    continue
                if _span_hit(c_span, span):
                    hits.add(item_id)
        out[rid] = hits
    return out


def planted_detections(run: Any, spec: Any, readers: Any) -> dict[str, set[str]]:
    """Reader detections over planted mutation needles in a ``MutationRun``."""
    needles = list(_get(run, "needles", []) or [])
    corpus_fn = getattr(run, "corpus_tuples", None)
    docs = corpus_fn() if callable(corpus_fn) else _get(run, "docs", [])
    out: dict[str, set[str]] = {}
    for reader in readers or []:
        rid = str(getattr(reader, "reader_id", type(reader).__name__))
        hits: set[str] = set()
        for cand in _reader_candidates(reader, docs, spec):
            c_doc = str(_get(cand, "doc_id", "") or "")
            c_page = int(_get(cand, "page_number", 0) or 0)
            c_span = _get(cand, "span", "")
            for needle in needles:
                if str(_get(needle, "doc_id", "")) != c_doc:
                    continue
                if int(_get(needle, "page_number", 0) or 0) != c_page:
                    continue
                if _span_hit(c_span, _get(needle, "span", "")):
                    hits.add(str(_get(needle, "needle_id", "")))
        out[rid] = hits
    return out

# ---------------------------------------------------------------------------
# Clopper-Pearson (exact beta-binomial) via the regularized incomplete beta
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    max_iter, eps, fpmin = 200, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b), exact in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    """Beta quantile by bisection on the regularized incomplete beta."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _regularized_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _check_xn(x: Any, n: Any) -> tuple[int, int]:
    if isinstance(x, bool) or isinstance(n, bool):
        raise ValueError("x and n must be counts, got bool")
    xi, ni = int(x), int(n)
    if ni < 0 or xi < 0 or xi > ni:
        raise ValueError(f"require 0 <= x <= n, got x={x!r} n={n!r}")
    return xi, ni


def clopper_pearson_upper(x: Any, n: Any, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """One-sided exact Clopper-Pearson upper bound on a binomial proportion.

    ``qbeta(confidence; x+1, n-x)``: the largest p not rejected at level
    ``1-confidence`` after ``x`` hits in ``n`` trials. ``x = 0`` uses the
    closed form ``1 - (1-confidence)**(1/n)``; ``n = 0`` (no evidence)
    returns the vacuous ``1.0``.
    """
    xi, ni = _check_xn(x, n)
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    if ni == 0 or xi >= ni:
        return 1.0
    if xi == 0:
        return 1.0 - (1.0 - float(confidence)) ** (1.0 / ni)
    return _beta_ppf(float(confidence), xi + 1.0, ni - xi)


def clopper_pearson_interval(
        x: Any, n: Any, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Two-sided exact Clopper-Pearson interval (lower, upper)."""
    xi, ni = _check_xn(x, n)
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    if ni == 0:
        return (0.0, 1.0)
    alpha = 1.0 - float(confidence)
    lower = 0.0 if xi == 0 else _beta_ppf(alpha / 2.0, float(xi), ni - xi + 1.0)
    upper = 1.0 if xi >= ni else _beta_ppf(1.0 - alpha / 2.0, xi + 1.0, ni - xi)
    return (lower, upper)


# ---------------------------------------------------------------------------
# Unit coercion (PartitionedUnit | CorpusUnit | dict | duck-typed objects)
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _unit_fields(unit: Any) -> dict[str, Any]:
    """Flatten a partitioned/corpus/dict unit to the fields stratification needs."""
    inner = _get(unit, "unit", None)
    src = inner if inner is not None else unit
    match = _get(unit, "match", None)
    salience = _get(unit, "salience", None)
    if salience is None and match is not None:
        salience = _get(match, "salience", None)
    if salience is None:
        salience = _get(src, "salience", 0.0)
    try:
        salience_f = float(salience or 0.0)
    except (TypeError, ValueError):
        salience_f = 0.0
    return {
        "doc_id": str(_get(src, "doc_id", "") or ""),
        "kind": str(_get(src, "kind", "") or ""),
        "unit_id": str(_get(src, "unit_id", "") or ""),
        "page_number": int(_get(src, "page_number", 0) or 0),
        "page_end": int(_get(src, "page_end", 0) or _get(src, "page_number", 0) or 0),
        "text": str(_get(src, "text", "") or ""),
        "title": str(_get(src, "title", "") or ""),
        "salience": salience_f,
        "classification": str(_get(unit, "classification", "") or ""),
        "evidence": _get(unit, "evidence", None) or {},
        "match": match,
    }


def assign_stratum(unit: Any) -> str:
    """Risk stratum (``S1``/``S2``/``S3``) of one residual unit. Deterministic."""
    f = _unit_fields(unit)
    match = f["match"]
    operative_grade = bool(_get(match, "operative_grade", False)) if match is not None else False
    if f["kind"] == "table" or operative_grade or f["salience"] >= OPERATIVE_FLOOR:
        return S1
    haystack = f"{f['title']}\n{f['text']}"
    if f["salience"] >= S2_SALIENCE or _CROSS_REF_RE.search(haystack):
        return S2
    return S3


#: Alias matching the per-unit verb.
stratum_of = assign_stratum


def stratify_residual(units: Any, primary_only: bool = True) -> dict[str, list[Any]]:
    """Partition residual units into ``{S1: [...], S2: [...], S3: [...]}`` (corpus order).

    ``primary_only=True`` first drops section units overlapping a same-doc
    page unit (see :func:`_primary_units`).
    """
    out: dict[str, list[Any]] = {s: [] for s in STRATA}
    for u in _residual_units(units, primary_only=primary_only):
        out[assign_stratum(u)].append(u)
    return out


def _primary_units(units: list[Any]) -> list[Any]:
    """Drop section units that double-count a same-doc page unit.

    Page units tile the corpus without overlap (``shrinkage_ratio`` in
    ``eliminate.py`` counts pages only; sections sit inside pages), so a
    residual section overlapping a residual page -- by page range, or by
    identical text -- would audit the same clause twice and break sampling
    independence. Sections with no overlapping page survive, as do
    table/visual_region units (distinct modalities). Exact duplicates by
    ``(doc_id, kind, unit_id)`` are also collapsed.
    """
    fields = [_unit_fields(u) for u in units]
    pages_by_doc: dict[str, list[tuple[int, int]]] = {}
    page_texts: set[tuple[str, str]] = set()
    for f in fields:
        if f["kind"] == "page":
            pages_by_doc.setdefault(f["doc_id"], []).append(
                (f["page_number"], f["page_end"]))
            text = _norm_ws(f["text"])
            if text:
                page_texts.add((f["doc_id"], text))
    out: list[Any] = []
    seen: set[tuple[str, str, str]] = set()
    for u, f in zip(units, fields):
        if f["unit_id"]:
            key = (f["doc_id"], f["kind"], f["unit_id"])
            if key in seen:
                continue
            seen.add(key)
        if f["kind"] == "section":
            lo = min(f["page_number"], f["page_end"])
            hi = max(f["page_number"], f["page_end"])
            overlaps = any(start <= hi and lo <= end
                           for start, end in pages_by_doc.get(f["doc_id"], ()))
            text = _norm_ws(f["text"])
            if overlaps or (text and (f["doc_id"], text) in page_texts):
                continue
        out.append(u)
    return out


def _residual_units(partition: Any, primary_only: bool = True) -> list[Any]:
    """Exact residual queue from a PartitionResult / result dict / unit sequence."""
    queue = getattr(partition, "residual_queue", None)
    if isinstance(queue, (list, tuple)):
        units = list(queue)
    else:
        raw = partition.get("units") if isinstance(partition, Mapping) \
            else getattr(partition, "units", None)
        if isinstance(raw, (list, tuple)):
            units = [u for u in raw
                     if _unit_fields(u)["classification"] == RESIDUAL_BOUNDARY]
        elif isinstance(partition, Mapping) \
                and isinstance(partition.get("residual_queue"), (list, tuple)):
            units = list(partition["residual_queue"])
        elif isinstance(partition, (list, tuple)):
            typed = [u for u in partition if _unit_fields(u)["classification"]]
            if typed:
                units = [u for u in typed
                         if _unit_fields(u)["classification"] == RESIDUAL_BOUNDARY]
            else:
                units = list(partition)
        else:
            raise TypeError(
                "partition must be a PartitionResult, result dict, or sequence of units; "
                f"got {type(partition).__name__}")
    return _primary_units(units) if primary_only else units


def _total_units(partition: Any, residual: list[Any], explicit: Any) -> tuple[int, int]:
    """(total_units, total_page_units), never 0/0."""
    if explicit is not None:
        total = max(0, int(explicit))
        return total, total
    units = partition.get("units") if isinstance(partition, Mapping) else getattr(partition, "units", None)
    if isinstance(units, (list, tuple)):
        total = len(units)
        pages = sum(1 for u in units if _unit_fields(u)["kind"] == "page")
        return total, (pages or total)
    return len(residual), len(residual)


# ---------------------------------------------------------------------------
# Budget allocation
# ---------------------------------------------------------------------------

def _fill(alloc: dict[str, int], counts: dict[str, int], amount: int,
          candidates: tuple[str, ...]) -> None:
    """Risk-weighted proportional fill of ``amount`` over ``candidates`` (in place)."""
    order = {s: i for i, s in enumerate(STRATA)}
    while amount > 0:
        active = [s for s in candidates if alloc[s] < counts[s]]
        if not active:
            return
        wsum = sum(counts[s] * STRATUM_WEIGHTS[s] for s in active)
        if wsum <= 0:
            return
        ideal = {s: amount * counts[s] * STRATUM_WEIGHTS[s] / wsum for s in active}
        gains = {s: min(counts[s] - alloc[s], int(ideal[s])) for s in active}
        remainder = amount - sum(gains.values())
        ranked = sorted(active, key=lambda s: (-(ideal[s] - int(ideal[s])), order[s]))
        while remainder > 0:
            progressed = False
            for s in ranked:
                if remainder <= 0:
                    break
                if alloc[s] + gains[s] < counts[s]:
                    gains[s] += 1
                    remainder -= 1
                    progressed = True
            if not progressed:
                break
        for s in active:
            alloc[s] += gains[s]
        amount -= sum(gains.values())
        if sum(gains.values()) == 0:
            return


def allocate_budget(counts: Any, budget: Any = None) -> dict[str, int]:
    """Allocate an adjudication budget across strata populations.

    ``counts`` maps stratum -> population (missing strata are 0). Returns
    ``{S1: n1, S2: n2, S3: n3}`` with ``sum == min(budget, population)``.
    ``S1`` is exhausted when ``|S1| <= budget // 2``; otherwise the budget
    is distributed risk-weighted (3:2:1 per capita), capped at each
    stratum's population, with a floor of 1 per nonempty stratum whenever
    the budget affords it. ``budget=None`` allocates the full population.
    """
    pop = {s: max(0, int(_get(counts, s, 0) or 0)) for s in STRATA}
    total = sum(pop.values())
    if budget is None:
        return dict(pop)
    if isinstance(budget, bool) or int(budget) < 0:
        raise ValueError(f"budget must be a non-negative int or None, got {budget!r}")
    budget_i = int(budget)
    if budget_i >= total:
        return dict(pop)
    alloc = {s: 0 for s in STRATA}
    if budget_i == 0 or total == 0:
        return alloc
    if pop[S1] and pop[S1] <= budget_i // 2:
        alloc[S1] = pop[S1]
        _fill(alloc, pop, budget_i - alloc[S1], (S2, S3))
    else:
        _fill(alloc, pop, budget_i, STRATA)
    # Priority floor: every nonempty stratum in S1->S3 order gets >= 1
    # when the budget affords it (stealing a single unit from the
    # lowest-priority donor with a surplus, or -- for a higher-priority
    # target -- from a lower-priority stratum's lone unit).
    order = {s: i for i, s in enumerate(STRATA)}
    for target in STRATA:
        if pop[target] == 0 or alloc[target] > 0 or sum(alloc.values()) == 0:
            continue
        donors = [d for d in reversed(STRATA)
                  if d != target and alloc[d] > 0
                  and (alloc[d] > 1 or order[d] > order[target])]
        if donors:
            alloc[donors[0]] -= 1
            alloc[target] = 1
    return alloc


allocate_stratified_budget = allocate_budget


# ---------------------------------------------------------------------------
# Report types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StratumResult:
    """Per-stratum population, sample, hits, and Clopper-Pearson contribution."""

    stratum: str
    population: int
    planned: int = 0
    sampled: int = 0
    hits: int = 0
    cp_upper: float = 1.0
    census: bool = False

    @property
    def sample_fraction(self) -> float:
        return self.sampled / self.population if self.population else 0.0

    @property
    def weight(self) -> float:
        return self._weight

    _weight: float = field(default=0.0, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stratum": self.stratum,
            "population": self.population,
            "planned": self.planned,
            "sampled": self.sampled,
            "hits": self.hits,
            "cp_upper_95": round(float(self.cp_upper), 6),
            "sample_fraction": round(float(self.sample_fraction), 6),
            "weight": round(float(self.weight), 6),
            "census": bool(self.census),
        }


@dataclass(frozen=True)
class ResidualAuditReport:
    """Calibrated bound on unseen operative misses in the residual queue."""

    predicate_id: str = ""
    confidence: float = DEFAULT_CONFIDENCE
    epsilon_human: float = 0.0
    total_units: int = 0
    total_pages: int = 0
    residual_total: int = 0
    budget: int | None = None
    audited_total: int = 0
    hits_total: int = 0
    upper_bound_95_raw: float = 0.0
    upper_bound_95: float = 0.0
    unseen_miss_upper_count_raw: float = 0.0
    unseen_miss_upper_count: float = 0.0
    ht_operative_estimate: float = 0.0
    ht_unseen_estimate: float = 0.0
    audit_reduction_x: float = 1.0
    sampled_reduction_x: float = 1.0
    flat_random_equivalent_n: float = 0.0
    total_cert_cost: float = 0.0
    brute_force_frontier_full_read_cost: float = 0.0
    cost_ratio: float = 0.0
    seed: int = 0
    strata: tuple[StratumResult, ...] = ()
    sampled_units: tuple[dict[str, Any], ...] = ()
    planned_units: tuple[dict[str, Any], ...] = ()
    primary_only: bool = True

    # Aliases for the headline bound (Ū_95%).
    @property
    def u95(self) -> float:
        return self.upper_bound_95

    @property
    def unseen_upper_95(self) -> float:
        return self.upper_bound_95

    @property
    def unseen_miss_upper_rate(self) -> float:
        return self.upper_bound_95

    @property
    def cost_ratio_x(self) -> float:
        return self.cost_ratio

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate_id": self.predicate_id,
            "confidence": round(float(self.confidence), 6),
            "epsilon_human": round(float(self.epsilon_human), 6),
            "total_units": self.total_units,
            "total_pages": self.total_pages,
            "residual_total": self.residual_total,
            "budget": self.budget,
            "primary_only": bool(self.primary_only),
            "audited_total": self.audited_total,
            "hits_total": self.hits_total,
            "upper_bound_95": round(float(self.upper_bound_95), 6),
            "u95": round(float(self.upper_bound_95), 6),
            "unseen_upper_95": round(float(self.upper_bound_95), 6),
            "unseen_miss_upper_rate": round(float(self.upper_bound_95), 6),
            "upper_bound_95_raw": round(float(self.upper_bound_95_raw), 6),
            "unseen_miss_upper_count": round(float(self.unseen_miss_upper_count), 6),
            "unseen_miss_upper_count_raw": round(float(self.unseen_miss_upper_count_raw), 6),
            "ht_operative_estimate": round(float(self.ht_operative_estimate), 6),
            "ht_unseen_estimate": round(float(self.ht_unseen_estimate), 6),
            "audit_reduction_x": round(float(self.audit_reduction_x), 6),
            "residual_reduction_x": round(float(self.audit_reduction_x), 6),
            "sampled_reduction_x": round(float(self.sampled_reduction_x), 6),
            "flat_random_equivalent_n": round(float(self.flat_random_equivalent_n), 6),
            "total_cert_cost": round(float(self.total_cert_cost), 6),
            "brute_force_frontier_full_read_cost": round(
                float(self.brute_force_frontier_full_read_cost), 6),
            "cost_ratio": round(float(self.cost_ratio), 6),
            "seed": self.seed,
            "strata": [s.to_dict() for s in self.strata],
            "sampled_units": [dict(u) for u in self.sampled_units],
            "planned_units": [dict(u) for u in self.planned_units],
        }


# ---------------------------------------------------------------------------
# Adjudication
# ---------------------------------------------------------------------------

def _verdict_operative(verdict: Any) -> bool:
    if isinstance(verdict, bool):
        return verdict
    if isinstance(verdict, Mapping):
        for key in ("operative", "is_operative", "positive", "miss", "hit"):
            if key in verdict:
                return bool(verdict[key])
        for key in ("classification", "status", "verdict", "label"):
            if key in verdict:
                return _verdict_operative(str(verdict[key]))
        return bool(verdict.get("span"))
    if isinstance(verdict, str):
        return _norm_ws(verdict).upper().replace(" ", "_") in _OPERATIVE_WORDS
    if isinstance(verdict, (list, tuple)):
        return len(verdict) > 0
    return bool(verdict)


def _adjudicate_one(adjudicator: Any, unit: Any, fields: dict[str, Any]) -> bool:
    if isinstance(adjudicator, Mapping):
        for key in (fields["unit_id"],
                    (fields["doc_id"], fields["unit_id"]),
                    f"{fields['doc_id']}:{fields['unit_id']}"):
            if key in adjudicator:
                return _verdict_operative(adjudicator[key])
        return False
    fn = adjudicator if callable(adjudicator) else None
    if fn is None:
        for name in ("adjudicate", "review", "judge"):
            cand = getattr(adjudicator, name, None)
            if callable(cand):
                fn = cand
                break
    if fn is None:
        raise TypeError(
            "adjudicator must be a callable fn(unit) -> operative, a mapping "
            f"unit_id -> verdict, or an object with adjudicate/review; got {adjudicator!r}")
    try:
        return _verdict_operative(fn(unit))
    except TypeError:
        # A fields-dict shaped reviewer: retry once with the flattened unit.
        return _verdict_operative(fn(fields))


def _resolve_epsilon(spec: Any, explicit: Any) -> float:
    if explicit is not None:
        eps = float(explicit)
    else:
        raw_eps = spec.get("epsilon_human") if isinstance(spec, Mapping) else getattr(spec, "epsilon_human", None)
        if raw_eps is not None:
            eps = float(raw_eps)
        else:
            kappa = (spec.get("human_kappa_floor") if isinstance(spec, Mapping)
                     else getattr(spec, "human_kappa_floor", None))
            eps = 1.0 - float(kappa) if kappa is not None else 0.0
    if isinstance(eps, bool) or not math.isfinite(eps) or not (0.0 <= eps <= 1.0):
        raise ValueError(f"epsilon_human must be a float in [0, 1], got {explicit!r}")
    return float(eps)


def _resolve_spec(spec: Any) -> tuple[str, Any]:
    """(predicate_id, spec-as-given) without forcing compilation on a raw dict."""
    if spec is None:
        return "", None
    if isinstance(spec, Mapping):
        return str(spec.get("predicate_id") or ""), spec
    return str(getattr(spec, "predicate_id", "") or ""), spec


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def audit_residual_boundary(
        partition: Any = None,
        spec: Any = None,
        adjudicator: Any = None,
        *,
        budget: Any = None,
        confidence: float = DEFAULT_CONFIDENCE,
        epsilon_human: Any = None,
        seed: int = 0,
        frontier_cost_per_unit: float = 1.0,
        local_cost_per_unit: float = 0.0,
        total_units: Any = None,
        primary_only: bool = True,
        **kwargs: Any,
) -> ResidualAuditReport:
    """Stratified audit of the residual queue with a calibrated upper bound.

    ``partition`` is a :class:`~.eliminate.PartitionResult` (or its dict /
    plain unit sequence); only its ``RESIDUAL_BOUNDARY`` queue is audited.
    ``adjudicator`` is ``fn(partitioned_unit) -> operative`` (frontier LLM/
    VLM or human), an object with ``adjudicate``/``review``, or a
    ``unit_id -> verdict`` mapping. ``None`` adjudicates nothing (plan
    only): the bound then falls back to the vacuous per-stratum CP upper
    of 1.0, i.e. the whole residual queue. ``budget`` caps adjudications
    (``None`` = exhaustive). ``spec`` may be a ``PredicateSpec``, a raw
    spec dict (``epsilon_human`` is read before compilation would drop
    it), or ``None``. ``epsilon_human`` resolves explicit arg > spec
    ``epsilon_human`` > ``1 - human_kappa_floor`` > 0.
    ``primary_only=True`` (default) drops section units overlapping a
    same-doc page unit in the residual queue (page+section
    double-counting); pass ``primary_only=False`` to audit the queue
    exactly as partitioned.
    """
    # Unknown kwargs fail closed: canonical parameter names only.
    if kwargs:
        raise TypeError(f"unexpected keyword argument(s): {sorted(kwargs)}")
    if partition is None:
        raise TypeError("audit_residual_boundary requires a partition/result argument")

    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    eps = _resolve_epsilon(spec, epsilon_human)
    predicate_id, _spec_raw = _resolve_spec(spec)
    if not predicate_id:
        predicate_id = str(_get(partition, "predicate_id", "") or
                           (partition.get("predicate_id", "") if isinstance(partition, Mapping) else "") or "")

    residual = _residual_units(partition, primary_only=primary_only)
    total, total_pages = _total_units(partition, residual, total_units)
    strata_units = stratify_residual(residual, primary_only=primary_only)
    counts = {s: len(strata_units[s]) for s in STRATA}
    residual_total = sum(counts.values())
    alloc = allocate_budget(counts, budget)

    rng = random.Random(seed)
    planned: list[tuple[str, Any]] = []
    planned_by_stratum: dict[str, list[Any]] = {}
    for s in STRATA:
        pop = strata_units[s]
        k = alloc[s]
        picked: list[Any] = []
        if k and pop:
            idx = sorted(rng.sample(range(len(pop)), min(k, len(pop))))
            picked = [pop[i] for i in idx]
        planned_by_stratum[s] = picked
        planned.extend((s, u) for u in picked)

    def _ref(stratum: str, unit: Any, operative: bool | None) -> dict[str, Any]:
        f = _unit_fields(unit)
        ref = {"stratum": stratum, "doc_id": f["doc_id"], "kind": f["kind"],
               "unit_id": f["unit_id"], "page_number": f["page_number"]}
        if operative is not None:
            ref["operative"] = bool(operative)
        return ref

    sampled_refs: list[dict[str, Any]] = []
    hits_by_stratum: dict[str, int] = {s: 0 for s in STRATA}
    sampled_by_stratum: dict[str, int] = {s: 0 for s in STRATA}
    if adjudicator is not None:
        for s in STRATA:
            for unit in planned_by_stratum[s]:
                operative = _adjudicate_one(adjudicator, unit, _unit_fields(unit))
                sampled_by_stratum[s] += 1
                hits_by_stratum[s] += int(operative)
                sampled_refs.append(_ref(s, unit, operative))

    # Bonferroni: simultaneous confidence across non-census strata.
    uncertain = [s for s in STRATA
                 if counts[s] > 0 and sampled_by_stratum[s] < counts[s]]
    alpha = 1.0 - float(confidence)
    alpha_h = alpha / len(uncertain) if uncertain else alpha

    stratum_results: list[StratumResult] = []
    bound_raw = 0.0
    ht_operative = 0.0
    ht_unseen = 0.0
    unseen_raw = 0.0
    for s in STRATA:
        n_pop, n_samp, x = counts[s], sampled_by_stratum[s], hits_by_stratum[s]
        weight = n_pop / residual_total if residual_total else 0.0
        census = n_pop > 0 and n_samp >= n_pop
        if n_pop == 0:
            cp = 0.0
        elif census:
            cp = x / n_pop
        elif n_samp == 0:
            cp = 1.0
        else:
            cp = clopper_pearson_upper(x, n_samp, 1.0 - alpha_h)
        # Finite-population ceiling: at most x + unsampled hits can exist.
        unsampled = max(0, n_pop - n_samp)
        cp_eff = min(cp, (x + unsampled) / n_pop) if n_pop and not census else cp
        bound_raw += weight * cp_eff
        unseen_raw += min(float(unsampled), max(0.0, cp_eff * n_pop - x))
        if n_samp > 0:
            ht_operative += n_pop * x / n_samp
            ht_unseen += (n_pop - n_samp) * x / n_samp
        stratum_results.append(StratumResult(
            stratum=s, population=n_pop, planned=len(planned_by_stratum[s]),
            sampled=n_samp, hits=x, cp_upper=cp, census=census, _weight=weight))

    hits_total = sum(hits_by_stratum.values())
    audited_total = sum(sampled_by_stratum.values())
    bound_raw = min(1.0, max(0.0, bound_raw))
    upper = max(bound_raw, eps)
    unseen_raw = min(max(0.0, unseen_raw), float(max(0, residual_total - audited_total)))
    unseen = max(0.0, upper * residual_total - hits_total)

    frontier = float(frontier_cost_per_unit)
    local = float(local_cost_per_unit)
    if frontier < 0 or local < 0 or not (math.isfinite(frontier) and math.isfinite(local)):
        raise ValueError("costs must be finite and >= 0, got "
                         f"frontier={frontier_cost_per_unit!r} local={local_cost_per_unit!r}")
    brute = frontier * total
    total_cert = local * total + frontier * audited_total
    cost_ratio = (total_cert / brute) if brute > 0 else 0.0

    return ResidualAuditReport(
        predicate_id=predicate_id,
        confidence=float(confidence),
        epsilon_human=eps,
        total_units=total,
        total_pages=total_pages,
        residual_total=residual_total,
        budget=(None if budget is None else int(budget)),
        audited_total=audited_total,
        hits_total=hits_total,
        upper_bound_95_raw=bound_raw,
        upper_bound_95=upper,
        unseen_miss_upper_count_raw=unseen_raw,
        unseen_miss_upper_count=unseen,
        ht_operative_estimate=ht_operative,
        ht_unseen_estimate=ht_unseen,
        audit_reduction_x=(total / max(1, residual_total)) if total else 1.0,
        sampled_reduction_x=(total / audited_total) if (total and audited_total) else 1.0,
        flat_random_equivalent_n=(audited_total * total / residual_total
                                  if residual_total else 0.0),
        total_cert_cost=total_cert,
        brute_force_frontier_full_read_cost=brute,
        cost_ratio=cost_ratio,
        seed=int(seed),
        strata=tuple(stratum_results),
        sampled_units=tuple(sampled_refs),
        planned_units=tuple(_ref(s, u, None) for s, u in planned),
        primary_only=bool(primary_only),
    )


#: Aliases for the main entry point.
stratified_residual_audit = audit_residual_boundary
run_residual_audit = audit_residual_boundary
