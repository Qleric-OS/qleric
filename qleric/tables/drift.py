"""Cross-filing reconciliation and comparative-drift scanning.

Owns ``reconcile_tables`` and ``scan_comparative_drift`` plus the shared
filing-sequence plumbing (``_normalize_doc_inputs``, ``_collect_filing_claims``,
``_apply_row_aliases``). Claim extraction lives in ``claims``.
"""
import re
from dataclasses import replace
from typing import Any, Mapping, Sequence

from ..documents import Document
from .align import (align_renamed_rows, basis_compatible, extract_fact_tags,
                    magnitude_class, normalize_stems, token_jaccard)
from .claims import (
    TableCellClaim, _DRIFT_DISCONTINUED_PAGE_RE, _DRIFT_DISCONTINUED_RE,
    _DRIFT_RECLASS_PAGE_RE, _DRIFT_RECLASS_RE, _DRIFT_SPLIT_RE, _cue_conflict,
    _extract_table_claims_report, _find_page_cue, _interval_gap, _nums_close,
    _printed_half_ulp, _scope_id,
)
from .hierarchy import _SCOPE_CUE_WORDS, _scope_tokens

def _normalize_doc_inputs(
    docs: dict[str, Document] | Sequence[Any],
    doc_ids: Sequence[str] | None,
    roles: Sequence[str | None] | None,
) -> list[tuple[str, Document, str]]:
    out: list[tuple[str, Document, str]] = []
    if isinstance(docs, dict):
        items = list(docs.items())
        for i, (did, doc) in enumerate(items):
            rl = roles[i] if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
            out.append((str(did), doc, str(rl)))
        return out

    for i, entry in enumerate(docs):
        _rl = str(roles[i]) if (roles and i < len(roles) and roles[i]) else ("base" if i == 0 else "filing")
        if isinstance(entry, tuple):
            out.append((str(entry[0]), entry[1],
                        str(entry[2]) if len(entry) >= 3 and entry[2] else _rl))
        else:
            did = str(doc_ids[i]) if (doc_ids and i < len(doc_ids)) else f"doc_{i}"
            out.append((did, entry, _rl))
    return out

def _pure_scale_same(a: Any, b: Any, tol: float, rel_tol: float) -> bool:
    """Identical digits differing only by presentation scale (not a restatement)."""
    am, bm = float(getattr(a, "scale_multiplier", 1.0) or 1.0), float(getattr(b, "scale_multiplier", 1.0) or 1.0)
    if am <= 0 or bm <= 0 or am == bm:
        return False
    if not _nums_close(float(a.numeric_value), float(b.numeric_value), tol, rel_tol):
        return False
    return _nums_close(float(a.scaled_value) * (bm / am), float(b.scaled_value), tol, rel_tol)

def _doc_filed_as_of(doc: Any, override: Any) -> str:
    if override:
        return str(override).strip()
    meta = getattr(doc, "meta", None)
    if isinstance(meta, dict):
        for k in ("filed_as_of", "filed_date", "filing_date"):
            if meta.get(k):
                return str(meta[k]).strip()
    return ""

def _order_entries(entries: list[tuple[str, Document, str]],
                     filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None,
                     ) -> tuple[list[tuple[str, Document, str]], list[str], bool]:
    """Per-doc filed dates + stable E2 correction when caller order contradicts them."""
    def _filed_override(idx: int, did: str) -> str | None:
        if filed_as_of is None:
            return None
        if isinstance(filed_as_of, Mapping):
            v = filed_as_of.get(did)
            return str(v) if v else None
        return filed_as_of[idx] if idx < len(filed_as_of) else None

    filed_list = [_doc_filed_as_of(doc, _filed_override(i, did))
                  for i, (did, doc, _rl) in enumerate(entries)]
    dated = [d for d in filed_list if d]
    if len(dated) >= 2 and dated != sorted(dated):
        paired = sorted(enumerate(entries), key=lambda p: (filed_list[p[0]] or "9999", p[0]))
        return [e for _i, e in paired], [filed_list[i] for i, _e in paired], True
    return entries, filed_list, False

def _collect_filing_claims(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
    fast_verbatim: bool = False,
) -> tuple[list[tuple[str, Document, str]], list[str], bool, list[TableCellClaim], list[dict[str, Any]], int]:
    """Normalize sequence, correct order by filed date (E2), extract claims.

    Returns (entries, filed_list, order_corrected, claims, ambiguous, dup_count).
    ``tbls_by_id`` maps id(doc) to precomputed tables (caller-owned, read-only).
    """
    entries, filed_list, order_corrected = _order_entries(
        _normalize_doc_inputs(docs, doc_ids, roles), filed_as_of)
    all_claims: list[TableCellClaim] = []
    unit_ambiguous_items: list[dict[str, Any]] = []
    duplicate_claim_count = 0
    for idx, (did, doc, rl) in enumerate(entries):
        _claims, _amb, _dup = _extract_table_claims_report(
            doc, did, doc_index=idx, role=rl, filed_as_of=filed_list[idx],
            tbls=(tbls_by_id.get(id(doc)) if tbls_by_id else None),
            fast_verbatim=fast_verbatim)
        all_claims.extend(_claims)
        unit_ambiguous_items.extend(_amb)
        duplicate_claim_count += int(_dup)
    return entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count

def _apply_row_aliases(
    all_claims: list[TableCellClaim],
    entries: list[tuple[str, Document, str]],
    ordered_ids: list[str],
    *,
    tol: float,
    rel_tol: float,
    semantic_matcher: Any,
    align_threshold: float,
) -> tuple[list[TableCellClaim], dict[str, str], dict[str, dict[str, Any]]]:
    """Rewrite renamed row_keys to canonical keys via align.py (fail-open to identity)."""
    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    try:
        tag_by_doc = [extract_fact_tags(doc) for _, doc, _ in entries]
    except Exception:
        tag_by_doc = [{} for _ in entries]
    try:
        alias_map, align_evidence = align_renamed_rows(
            all_claims, tol=tol, rel_tol=rel_tol, semantic_matcher=semantic_matcher,
            threshold=float(align_threshold), doc_ids=ordered_ids, fact_tags_by_doc=tag_by_doc,
        )
    except Exception:
        alias_map, align_evidence = {}, {}
    if alias_map:
        rewritten: list[TableCellClaim] = []
        for c in all_claims:
            new_keys = tuple(sorted({alias_map.get(k, k) for k in (c.scope_row_keys or ())}))
            new_row_key = alias_map.get(c.row_key, c.row_key)
            if new_row_key != c.row_key or new_keys != tuple(c.scope_row_keys or ()):
                rewritten.append(replace(
                    c, row_key=new_row_key, scope_row_keys=new_keys,
                    scope_id=_scope_id(c.table_title, new_keys) if new_keys else c.scope_id))
            else:
                rewritten.append(c)
        all_claims = rewritten
    return all_claims, alias_map, align_evidence

def reconcile_tables(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    align_renamed: bool = False,
    semantic_matcher: Any = None,
    align_threshold: float = 0.55,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Reconcile row-key+period values across ordered filings at $0 (E2 order)."""
    entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count = _collect_filing_claims(
        docs, doc_ids=doc_ids, roles=roles, filed_as_of=filed_as_of, tbls_by_id=tbls_by_id,
        fast_verbatim=True)
    ordered_ids = [did for did, _, _ in entries]

    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
        all_claims, alias_map, align_evidence = _apply_row_aliases(
            all_claims, entries, ordered_ids, tol=tol, rel_tol=rel_tol,
            semantic_matcher=semantic_matcher, align_threshold=align_threshold)

    by_pair: dict[tuple[str, str], list[TableCellClaim]] = {}
    for c in all_claims:
        by_pair.setdefault((c.row_key, c.period_key), []).append(c)
    items: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    restated_n = unchanged_n = drift_n = mismatch_n = 0

    for (rkey, pkey), clist in sorted(by_pair.items()):
        if not _REAL_PERIOD_RE.match(pkey or ""):
            continue  # non-date column header, never a comparative period
        clist_ord = sorted(clist, key=lambda c: c.doc_index)
        prior_cols = [c for c in clist_ord if c.col_qualifier == "prior_reported"]
        primary_cols = [c for c in clist_ord if c.col_qualifier != "prior_reported"]

        # Keep latest claim per doc_index for primary series (prefer explicit "restated" col if both appear)
        by_doc_primary: dict[int, TableCellClaim] = {}
        for c in primary_cols:
            prev_c = by_doc_primary.get(c.doc_index)
            if prev_c is None or c.col_qualifier == "restated":
                by_doc_primary[c.doc_index] = c
        series = [by_doc_primary[di] for di in sorted(by_doc_primary)]
        if not series and prior_cols:
            series = [prior_cols[-1]]

        # Check whether any side-by-side "As Previously Reported" disagrees with earlier filing's reported number
        baseline_mismatch = None
        for pc in prior_cols:
            earlier = [c for c in series if c.doc_index < pc.doc_index]
            if not earlier: continue
            base_c = earlier[-1]
            if not _nums_close(base_c.scaled_value, pc.scaled_value, tol, rel_tol) \
                    and not _pure_scale_same(base_c, pc, tol, rel_tol):
                baseline_mismatch = (base_c, pc)
                break

        if baseline_mismatch is not None:
            mismatch_n += 1
            c_old, c_rep = baseline_mismatch
            item = {"row_key": rkey, "period_key": pkey, "status": "PRIOR_BASELINE_MISMATCH",
                    "decision": "NEEDS_REVIEW", "contradiction": True, "grounded": False, "value": None,
                    "alternatives": [c_old.to_dict(), c_rep.to_dict()], "superseded": [], "chain": []}
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        prior_docs_seen = {pc.doc_index for pc in prior_cols}

        # Deduplicate unchanged consecutive scaled values across filings
        transitions_ok = True
        changed_any = False
        unmotivated_pair: tuple[TableCellClaim, TableCellClaim] | None = None
        superseded: list[float] = []
        restatement_bases: list[str] = []

        unique_series: list[TableCellClaim] = [series[0]]
        for idx_s in range(1, len(series)):
            prev_c, cur_c = unique_series[-1], series[idx_s]
            if _nums_close(prev_c.scaled_value, cur_c.scaled_value, tol, rel_tol) \
                    or _pure_scale_same(prev_c, cur_c, tol, rel_tol):
                # Keep latest occurrence so provenance tracks most recent filing
                unique_series[-1] = cur_c
                continue
            changed_any = True
            # Leg 40 E1: authority is per-line only — As-Restated column,
            # restated row qualifier, statement-scoped cue grounded on the
            # replacement's own statement pages, or a prior-reported
            # pairing for this (row, period). Filing role alone (e.g.
            # governance-only amendment) never supersedes.
            has_auth = bool(cur_c.col_qualifier == "restated" or cur_c.row_qualifier == "restated"
                            or cur_c.restatement_verbatim or cur_c.doc_index in prior_docs_seen)
            if not has_auth:
                transitions_ok = False
                unmotivated_pair = (prev_c, cur_c)
                break
            superseded.append(prev_c.scaled_value)
            if cur_c.restatement_verbatim:
                restatement_bases.append(cur_c.restatement_verbatim)
            unique_series.append(cur_c)

        if not transitions_ok and unmotivated_pair is not None:
            drift_n += 1
            c_a, c_b = unmotivated_pair
            item = {"row_key": rkey, "period_key": pkey, "status": "UNMOTIVATED_DRIFT",
                    "decision": "NEEDS_REVIEW", "contradiction": True, "grounded": False, "value": None,
                    "alternatives": [c_a.to_dict(), c_b.to_dict()], "superseded": superseded, "chain": [],
                    "superseded_values": list(superseded), "raw": c_b.raw_value, "basis": c_b.basis,
                    "unit_kind": c_b.unit_kind, "filed_as_of": c_b.filed_as_of}
            items.append(item)
            by_key[(rkey, pkey)] = item
            continue

        latest = unique_series[-1]
        if changed_any:
            restated_n += 1
            status = "RESTATED"
            delta = latest.scaled_value - unique_series[0].scaled_value
        else:
            unchanged_n += 1
            status = "UNCHANGED"
            delta = 0.0

        item = {"row_key": rkey, "period_key": pkey, "status": status, "decision": "VERIFIED",
                "contradiction": False, "grounded": True, "value": latest.scaled_value,
                "raw_value": latest.raw_value, "scale_multiplier": latest.scale_multiplier,
                "doc": latest.doc_index, "doc_id": latest.doc_id, "role": latest.role,
                "page_number": latest.page_number, "verbatim": latest.verbatim, "bbox": list(latest.bbox),
                "basis": latest.basis, "unit_kind": latest.unit_kind, "filed_as_of": latest.filed_as_of,
                "delta": delta, "restatement_basis": restatement_bases, "superseded": superseded,
                "chain": [c.to_dict() for c in unique_series], "superseded_values": list(superseded),
                "raw": latest.raw_value}
        items.append(item)
        by_key[(rkey, pkey)] = item

    doc_decision = "VERIFIED" if (drift_n == 0 and mismatch_n == 0 and items) else "NEEDS_REVIEW"
    if not items:
        doc_decision = "NEEDS_REVIEW"
    if align_evidence:
        by_canon: dict[str, list[dict[str, Any]]] = {}
        for ak, ev in align_evidence.items():
            by_canon.setdefault(str(ev.get("canonical_row_key") or ""), []).append(ev)
        for item in items:
            evs = by_canon.get(str(item.get("row_key") or ""))
            if evs:
                evs_sorted = sorted(evs, key=lambda e: str(e.get("alias_row_key") or ""))
                item["alignment_evidence"] = evs_sorted[0] if len(evs_sorted) == 1 else evs_sorted
                item["alias_row_keys"] = sorted(str(e.get("alias_row_key") or "") for e in evs_sorted)
    return {"decision": doc_decision, "doc_ids": ordered_ids, "items": items, "by_key": by_key,
            "restated_count": restated_n, "unchanged_count": unchanged_n, "drift_count": drift_n,
            "baseline_mismatch_count": mismatch_n, "alias_map": dict(alias_map),
            "filed_as_of": list(filed_list), "order_corrected_by_filed_as_of": bool(order_corrected),
            "unit_ambiguous_count": len(unit_ambiguous_items), "unit_ambiguous_items": unit_ambiguous_items,
            "duplicate_claim_count": duplicate_claim_count, "alignment_evidence": dict(align_evidence),
            "aligned_count": len(alias_map)}

# ---------------------------------------------------------------------------
# Leg 44.1: cross-filing comparative-column drift scanner.
# ---------------------------------------------------------------------------
_DRIFT_PRECEDENCE = ("EXPLAINED_SPLIT", "DISCONTINUED_OPS", "EXPLAINED_RECLASS", "EXPLAINED_RESTATEMENT")
_DRIFT_HEADER_RES = (
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_RE),
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_RE),
)
_DRIFT_PAGE_RES = (
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_PAGE_RE),
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_PAGE_RE),
)

def _claim_half_ulp(c: Any) -> float:
    """Half-ULP preserved on the claim at extraction; recomputed if absent."""
    hu = getattr(c, "half_ulp", 0.0)
    try:
        if hu and float(hu) > 0:
            return float(hu)
    except (TypeError, ValueError):
        pass
    return _printed_half_ulp(getattr(c, "raw_value", ""), getattr(c, "scale_multiplier", 1.0))

def _normalized_value(c: Any) -> float:
    """Producer sign-normalized value: unanimous-negative section rows flip sign."""
    v = float(getattr(c, "scaled_value", 0.0) or 0.0)
    try:
        return -v if int(getattr(c, "section_sign", 1) or 1) < 0 else v
    except (TypeError, ValueError):
        return v

def _scope_evidence(c: Any) -> dict[str, Any]:
    return {"scope_id": str(getattr(c, "scope_id", "") or ""), "title": str(getattr(c, "table_title", "") or ""),
            "row_keys": list(getattr(c, "scope_row_keys", ()) or ()),
            "magnitude_class": magnitude_class(getattr(c, "scaled_value", None)),
            "statement_type": str(getattr(c, "statement_type", "") or "other"),
            "section_path": str(getattr(c, "section_path", "") or "")}

_SUBSET_CONTAINMENT_MIN = 0.8
_GENERIC_ROW_KEYS = frozenset({"total", "subtotal", "other", "net", "amount", "balance"})
# Real comparative periods only (leg47): claims-parser fallback turns junk
# column headers ("total equity", "increase decrease") into period_keys —
# those are balance/change columns, never historical comparatives.
_REAL_PERIOD_RE = re.compile(r"^(?:(?:19|20)\d{2}|(?:19|20)\d{2}-\d{2}-\d{2}|q[1-4] (?:19|20)\d{2}|col \d+)$")
_BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_POSITIONAL_RE = re.compile(r"^col \d+$")
_PERIOD_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_DUR_9M_RE = re.compile(r"(?i)\b(?:nine|9)\s*months?\b")
_DUR_6M_RE = re.compile(r"(?i)\b(?:six|6)\s*months?\b")
_DUR_3M_RE = re.compile(r"(?i)\b(?:three|3)\s*months?\b")
_DUR_FY_RE = re.compile(r"(?i)\b(?:twelve|12)\s*months?\b|\byears?\b|\bfiscal\b|\bfull\s+year\b|\bannual\b")

def _header_duration(header: str) -> str | None:
    h = header or ""
    if _DUR_9M_RE.search(h): return "9M"
    if _DUR_6M_RE.search(h): return "6M"
    if _DUR_3M_RE.search(h): return "3M"
    if _DUR_FY_RE.search(h): return "FY"
    return None

def _filed_year(c: Any, filed_list: Sequence[Any]) -> int | None:
    for src in (str(getattr(c, "filed_as_of", "") or ""), str(filed_list[c.doc_index]) if 0 <= c.doc_index < len(filed_list) else ""):
        m = _PERIOD_YEAR_RE.match(src)
        if m: return int(m.group())
    return None

def _drift_pair_blocked(old_c: Any, new_c: Any, pkey: str,
                        doc_dur: dict[tuple[int, int], str],
                        filed_list: Sequence[Any],
                        table_dur: Mapping[tuple[int, str, int], str] | None = None,
                        doc_asof: Mapping[int, str] | None = None,
                        iso_vals: Mapping[tuple[int, str, str, int], Any] | None = None,
                        iso_by_row: Mapping[tuple[int, str], Any] | None = None,
                        tbl_iso: Mapping[tuple[int, str], bool] | None = None) -> bool:
    """Leg47 transition identity guards: bare-generic row, bare-year duration
    collision, future maturity bucket. True -> never pair as drift."""
    # Seam-1 identity guard (Leg 48.2): canonical statement types must
    # match; a known type never pairs against a different known type or
    # against "other" (both-other falls through to the scope guards).
    _ta = str(getattr(old_c, "statement_type", "") or "other")
    _tb = str(getattr(new_c, "statement_type", "") or "other")
    if _ta != _tb:
        return True
    rkey = str(getattr(old_c, "row_key", "") or "")
    if rkey in _GENERIC_ROW_KEYS:
        _ta = str(getattr(old_c, "table_title", "") or ""); _tb = str(getattr(new_c, "table_title", "") or "")
        _sa = str(getattr(old_c, "section_path", "") or ""); _sb = str(getattr(new_c, "section_path", "") or "")
        _title_ok = bool(_ta and _tb and token_jaccard(normalize_stems(_ta), normalize_stems(_tb)) >= 0.5)
        if not _title_ok and not (_sa and _sb and _sa == _sb):
            return True
    # Cross-table collision (leg47): same row label in different sections
    # (both section paths present but stem-disjoint) is a different row.
    _sa2 = str(getattr(old_c, "section_path", "") or ""); _sb2 = str(getattr(new_c, "section_path", "") or "")
    if _sa2 and _sb2 and set(normalize_stems(_sa2)) != set(normalize_stems(_sb2)):
        return True
    # Positional columns (leg47): 'col N' keys name a column position, not
    # a period — filings insert/drop columns, so position N in one filing
    # is a different period in the next (column shift). Pair only when
    # alignment is proven: both headers carry shared non-positional
    # tokens, or both tables also contain full-date claims anchoring them.
    if _POSITIONAL_RE.match(pkey or ""):
        def _pos_toks(c: Any) -> set[str]:
            return {t for t in normalize_stems(str(getattr(c, "col_header", "") or ""))
                    if t != "col" and not t.isdigit()}

        _to, _tn = _pos_toks(old_c), _pos_toks(new_c)
        _hdr_ok = bool(_to and _tn and token_jaccard(_to, _tn) >= 0.5)
        _anchored = bool(tbl_iso and tbl_iso.get(
            (old_c.doc_index, str(getattr(old_c, "scope_id", "") or getattr(old_c, "table_title", "") or "")))
            and tbl_iso.get(
            (new_c.doc_index, str(getattr(new_c, "scope_id", "") or getattr(new_c, "table_title", "") or ""))))
        if not (_hdr_ok or _anchored):
            return True
    _ho = _header_duration(str(getattr(old_c, "col_header", "") or ""))
    _hn = _header_duration(str(getattr(new_c, "col_header", "") or ""))
    _ym2 = _PERIOD_YEAR_RE.search(pkey or "")

    def _tbl_key(c: Any) -> tuple[int, str, int]:
        return (c.doc_index,
                str(getattr(c, "scope_id", "") or getattr(c, "table_title", "") or ""),
                int(_ym2.group())) if _ym2 else (c.doc_index, "", -1)

    def _resolve(c: Any, h: str | None) -> str | None:
        # Duration evidence chain: own header cue -> same-table vote ->
        # whole-doc vote (doc vote drops out when a doc mixes durations
        # for one year, which is exactly the collision shape).
        if h:
            return h
        if table_dur and _ym2:
            v = table_dur.get(_tbl_key(c))
            if v:
                return v
        return doc_dur.get((c.doc_index, int(_ym2.group()))) if _ym2 else None

    if _ym2:
        _do = _resolve(old_c, _ho)
        _dn = _resolve(new_c, _hn)
        if _do and _dn and _do != _dn:
            return True  # duration collision (FY vs quarter), any pkey form
    if _BARE_YEAR_RE.match(pkey or ""):
        # As-of identity (leg47): a bare year names no as-of date by itself
        # (full-year 2024 column vs six-months-2025 column both read '2025').
        # Block when proven durations differ, or when the unproven side's
        # own doc contradicts the proven duration: a same-row/scope/year
        # full-date claim at that duration with a disjoint value proves
        # the bare column is a different as-of period (e.g. YTD vs quarter).
        def _proven(c: Any, h: str | None) -> str | None:
            if h:
                return h
            if table_dur and _ym2:
                return table_dur.get(_tbl_key(c))
            return None

        def _contradicts(c: Any, proven_dur: str) -> bool:
            if not iso_vals or not _ym2:
                return False
            _key = (c.doc_index,
                    str(getattr(c, "scope_id", "") or getattr(c, "table_title", "") or ""),
                    str(getattr(c, "row_key", "") or ""), int(_ym2.group()))
            _bv = _normalized_value(c)
            _bhu = _claim_half_ulp(c)
            for _dur, _val, _hu in iso_vals.get(_key, ()):
                if _dur == proven_dur and _interval_gap(
                        _bv - _bhu, _bv + _bhu, _val - _hu, _val + _hu) > 0.0:
                    return True
            return False

        _ao, _an = _proven(old_c, _ho), _proven(new_c, _hn)
        # Implied as-of date: a bare-year claim whose value interval-matches
        # exactly one full-date claim for the same row in its own doc takes
        # that claim's period-end date (the same quantity printed twice).
        # Different implied dates = different as-of periods, whatever the
        # durations (Q2-2025 vs Q3-2025 both read bare '2025', both 3M).
        def _implied_date(c: Any) -> str | None:
            if not iso_by_row:
                return None
            _bv = _normalized_value(c)
            _bhu = _claim_half_ulp(c)
            _dates = {pk for pk, _val, _hu in iso_by_row.get(
                (c.doc_index, str(getattr(c, "row_key", "") or "")), ())
                if _interval_gap(_bv - _bhu, _bv + _bhu, _val - _hu, _val + _hu) == 0.0}
            return _dates.pop() if len(_dates) == 1 else None

        _io, _in = _implied_date(old_c), _implied_date(new_c)
        if _io and _in and _io != _in:
            return True
        _do_asof = (doc_asof or {}).get(old_c.doc_index)
        _dn_asof = (doc_asof or {}).get(new_c.doc_index)
        if _ao and _an:
            if _ao != _an:
                return True
        elif _ao or _an:
            _unproven_c, _proven_dur = (new_c, _ao) if _ao else (old_c, _an)
            _unproven_asof = _dn_asof if _ao else _do_asof
            if _contradicts(_unproven_c, _proven_dur):  # type: ignore[arg-type]
                return True
            if _unproven_asof and _unproven_asof != _proven_dur:
                return True
        elif _do_asof and _dn_asof and _do_asof != _dn_asof:
            return True
        if not (_ho and _hn and _ho == _hn) and old_c.scaled_value and new_c.scaled_value:
            if max(abs(old_c.scaled_value), abs(new_c.scaled_value)) >= 2.5 * min(abs(old_c.scaled_value), abs(new_c.scaled_value)):
                return True
    _ym = _PERIOD_YEAR_RE.search(pkey or "")
    if _ym:
        _fyrs = [y for y in (_filed_year(old_c, filed_list), _filed_year(new_c, filed_list)) if y]
        if _fyrs and int(_ym.group()) > min(_fyrs):
            return True
        # Current-year maturity bucket: schedule for the year still in
        # progress legitimately decays between filings (never a comparative).
        if _fyrs and int(_ym.group()) == min(_fyrs):
            _ctx = " ".join(str(getattr(c, f, "") or "") for c in (old_c, new_c)
                            for f in ("col_header", "table_title", "section_path")).lower()
            _is_maturity = "maturit" in _ctx or _ta == "debt_maturity" or _tb == "debt_maturity"
            if _is_maturity:
                return True
    return False

def _scope_containment(a: Any, b: Any) -> float | None:
    """Subset containment |A∩B|/min(|A|,|B|) (1.0 = smaller wholly contained)."""
    ra = set(getattr(a, "scope_row_keys", ()) or ())
    rb = set(getattr(b, "scope_row_keys", ()) or ())
    if not ra or not rb:
        return None
    return len(ra & rb) / min(len(ra), len(rb))

def _claim_scope_cues(c: Any) -> set[str]:
    toks = set(_scope_tokens(str(getattr(c, "table_title", "") or "")))
    toks |= set(_scope_tokens(str(getattr(c, "section_path", "") or "")))
    return toks & _SCOPE_CUE_WORDS

def _scope_match(a: Any, b: Any, compatible: bool, reason: str) -> bool:
    """True on equal scope ids, or compatible + any fingerprint evidence."""
    sa = str(getattr(a, "scope_id", "") or "")
    sb = str(getattr(b, "scope_id", "") or "")
    if sa and sa == sb:
        return True
    if not compatible:
        return False
    return bool(getattr(a, "scope_row_keys", ()) or getattr(b, "scope_row_keys", ())
                or getattr(a, "table_title", "") or getattr(b, "table_title", ""))

def _scope_aux(c: Any, cache: dict[int, tuple[frozenset[str], frozenset[str]]] | None
               ) -> tuple[frozenset[str], frozenset[str]]:
    """(row-key set, cue set) for one claim, optionally memoised by id(claim)."""
    if cache is not None:
        hit = cache.get(id(c))
        if hit is not None:
            return hit
    aux = (frozenset(getattr(c, "scope_row_keys", ()) or ()),
           frozenset(_claim_scope_cues(c)))
    if cache is not None:
        cache[id(c)] = aux
    return aux

def _scope_compatible(a: Any, b: Any, min_jaccard: float,
                      aux_cache: dict[int, tuple[frozenset[str], frozenset[str]]] | None = None
                      ) -> tuple[bool, float | None, str]:
    """Fingerprint gate: cue conflict > heading match > subset > Jaccard.

    Heading match stands even if row Jaccard is lower (evidence only);
    subset fallback also needs magnitude continuity (|Δclass| ≤ 1).
    Without headings/row-sets, magnitude is the discontinuity gate.
    """
    ra, ca = _scope_aux(a, aux_cache)
    rb, cb = _scope_aux(b, aux_cache)
    jac = (len(ra & rb) / len(ra | rb)) if ra and rb else None
    containment = (len(ra & rb) / min(len(ra), len(rb))) if ra and rb else None
    _ma = magnitude_class(getattr(a, "scaled_value", None))
    _mb = magnitude_class(getattr(b, "scaled_value", None))
    _mag_ok = _ma is not None and _mb is not None and abs(_ma - _mb) <= 1
    if _cue_conflict({"scope_cues": ca}, {"scope_cues": cb}):
        return False, jac, "cue_conflict"
    ta = str(getattr(a, "table_title", "") or "")
    tb = str(getattr(b, "table_title", "") or "")
    tjac = token_jaccard(normalize_stems(ta), normalize_stems(tb)) if ta and tb else None
    if tjac is not None:
        if tjac >= min_jaccard:
            return True, jac, "heading_match"
        if jac is not None and jac >= 0.8:
            return True, jac, "compatible"
        if containment is not None and containment >= _SUBSET_CONTAINMENT_MIN and _mag_ok:
            return True, jac, "subset_containment"
        return False, jac, "heading_mismatch"
    if jac is not None:
        if jac >= min_jaccard:
            return True, jac, "compatible"
        if containment is not None and containment >= _SUBSET_CONTAINMENT_MIN and _mag_ok:
            return True, jac, "subset_containment"
        return False, jac, "row_set_mismatch"
    if _ma is not None and _mb is not None and abs(_ma - _mb) >= 2:
        return False, jac, "magnitude_discontinuity"
    return True, jac, "compatible"

def _drift_signals(new_c: Any, *, prior_c: Any, doc: Any,
                   cue_cache: dict[tuple[Any, ...], str]) -> list[dict[str, Any]]:
    """Disclosed explanations in the NEW filing (fail-closed); page cues are
    searched on the new claim's own page near its row anchor (Leg 40 E1)."""
    signals: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, source: str, verbatim: str) -> None:
        if (kind, source) in seen or not verbatim:
            return
        seen.add((kind, source))
        signals.append({"kind": kind, "source": source, "verbatim": verbatim})

    for kind, rx in _DRIFT_HEADER_RES:
        for text, source in ((new_c.col_header, "col_header"), (new_c.row_label, "row_label")):
            if text and rx.search(str(text)):
                _add(kind, source, str(text)); break
    if new_c.col_qualifier == "restated" or new_c.row_qualifier == "restated":
        _add("EXPLAINED_RESTATEMENT", "qualifier", str(new_c.col_header or new_c.row_label))
    if new_c.restatement_verbatim:
        _add("EXPLAINED_RESTATEMENT", "restatement_verbatim", str(new_c.restatement_verbatim))
    if prior_c is not None:
        _add("EXPLAINED_RESTATEMENT", "prior_reported_column",
             str(prior_c.col_header or prior_c.verbatim or new_c.col_header))
    if doc is not None:
        for kind, rx in _DRIFT_PAGE_RES:
            key = (new_c.doc_index, new_c.page_number, new_c.row_label, kind)
            if key not in cue_cache:
                cue_cache[key] = _find_page_cue(doc, [new_c.page_number], rx, anchor=new_c.row_label)
            if cue_cache[key]:
                _add(kind, "page_cue", cue_cache[key])
    return signals

def _classify_drift(signals: Sequence[dict[str, Any]]) -> str:
    kinds = {str(s.get("kind") or "") for s in signals}
    for kind in _DRIFT_PRECEDENCE:
        if kind in kinds:
            return kind
    return "SILENT_DRIFT"

def _drift_duration_indexes(all_claims: Sequence[Any]):
    """Duration/as-of evidence indexes over all claims (leg47 guards).

    Returns (doc_dur, tbl_dur, doc_asof, iso_vals, iso_by_row, tbl_iso): unanimous
    duration votes per doc-year and per table-year, the doc as-of anchor
    (duration cue(s) at the doc's latest full-date period; mixed cues at
    one period-end -> "AMBIG"), and full-date claim values keyed by
    doc/scope/row/year and by doc/row for implied-date resolution.
    """
    _doc_dur_sets: dict[tuple[int, int], set[str]] = {}
    _tbl_dur_sets: dict[tuple[int, str, int], set[str]] = {}
    _asof_cands: dict[int, list[tuple[str, str]]] = {}
    _iso_vals: dict[tuple[int, str, str, int], list[tuple[str | None, float, float]]] = {}
    _iso_by_row: dict[tuple[int, str], list[tuple[str, float, float]]] = {}
    _tbl_iso: dict[tuple[int, str], bool] = {}
    for c in all_claims:
        _ym = _PERIOD_YEAR_RE.search(c.period_key or "")
        _du = _header_duration(str(getattr(c, "col_header", "") or ""))
        _iso = bool(_ym and re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", c.period_key or ""))
        if _ym and _du:
            _doc_dur_sets.setdefault((c.doc_index, int(_ym.group())), set()).add(_du)
            _scope_key = str(getattr(c, "scope_id", "") or getattr(c, "table_title", "") or "")
            _tbl_dur_sets.setdefault((c.doc_index, _scope_key, int(_ym.group())), set()).add(_du)
            if _iso:
                _asof_cands.setdefault(c.doc_index, []).append((c.period_key, _du))
        if _iso:
            _iso_key = (c.doc_index,
                        str(getattr(c, "scope_id", "") or getattr(c, "table_title", "") or ""),
                        str(getattr(c, "row_key", "") or ""), int(_ym.group()))
            _iso_vals.setdefault(_iso_key, []).append(
                (_du, float(_normalized_value(c)), float(_claim_half_ulp(c))))
            _iso_by_row.setdefault(
                (c.doc_index, str(getattr(c, "row_key", "") or "")), []).append(
                (c.period_key, float(_normalized_value(c)), float(_claim_half_ulp(c))))
            _tbl_iso[(c.doc_index, _iso_key[1])] = True
    _doc_dur = {k: next(iter(v)) for k, v in _doc_dur_sets.items() if len(v) == 1}
    _tbl_dur = {k: next(iter(v)) for k, v in _tbl_dur_sets.items() if len(v) == 1}
    _doc_asof: dict[int, str] = {}
    for _di, _cands in _asof_cands.items():
        _max_pk = max(pk for pk, _d in _cands)
        _at_max = {d for pk, d in _cands if pk == _max_pk}
        _doc_asof[_di] = next(iter(_at_max)) if len(_at_max) == 1 else "AMBIG"
    return _doc_dur, _tbl_dur, _doc_asof, _iso_vals, _iso_by_row, _tbl_iso


def scan_comparative_drift(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    align_renamed: bool = False,
    semantic_matcher: Any = None,
    align_threshold: float = 0.55,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    half_ulp_tol: float | None = None,
    min_scope_jaccard: float = 0.5,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Flag silent comparative-column drift across an ordered filing sequence.

    Emits one finding per transition whose sign-normalized half-ULP intervals
    are disjoint; scope-incompatible pairings go to ``unpaired`` and sign-only
    flips to ``sign_flip_suppressed``. Classification precedence (NEW filing):
    EXPLAINED_SPLIT > DISCONTINUED_OPS > EXPLAINED_RECLASS >
    EXPLAINED_RESTATEMENT > SILENT_DRIFT. Order follows filed dates as E2.
    """
    if half_ulp_tol is not None and float(half_ulp_tol) < 0:
        raise ValueError("half_ulp_tol must be >= 0")
    if not (0.0 <= float(min_scope_jaccard) <= 1.0):
        raise ValueError("min_scope_jaccard must be in [0, 1]")
    entries, filed_list, order_corrected, all_claims, unit_ambiguous_items, duplicate_claim_count = _collect_filing_claims(
        docs, doc_ids=doc_ids, roles=roles, filed_as_of=filed_as_of, tbls_by_id=tbls_by_id,
        fast_verbatim=True)
    ordered_ids = [did for did, _, _ in entries]
    doc_by_index = {idx: doc for idx, (_did, doc, _rl) in enumerate(entries)}
    alias_map: dict[str, str] = {}
    align_evidence: dict[str, dict[str, Any]] = {}
    if align_renamed and all_claims:
        all_claims, alias_map, align_evidence = _apply_row_aliases(
            all_claims, entries, ordered_ids, tol=tol, rel_tol=rel_tol,
            semantic_matcher=semantic_matcher, align_threshold=align_threshold)

    by_pair: dict[tuple[str, str], list[TableCellClaim]] = {}
    prior_by_doc_key: dict[tuple[int, str, str], TableCellClaim] = {}
    for c in all_claims:
        by_pair.setdefault((c.row_key, c.period_key), []).append(c)
        if c.col_qualifier == "prior_reported":
            prior_by_doc_key.setdefault((c.doc_index, c.row_key, c.period_key), c)
    (_doc_dur, _tbl_dur, _doc_asof,
     _iso_vals, _iso_by_row, _tbl_iso) = _drift_duration_indexes(all_claims)

    findings: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    unpaired: list[dict[str, Any]] = []
    sign_flip_suppressed: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}
    compared_n = unchanged_n = 0
    cue_cache: dict[tuple[Any, ...], str] = {}
    _scope_aux_cache: dict[int, tuple[frozenset[str], frozenset[str]]] = {}

    for (rkey, pkey), clist in sorted(by_pair.items()):
        if not _REAL_PERIOD_RE.match(pkey or ""):
            continue  # non-date column header, never a comparative period
        clist_ord = sorted(clist, key=lambda c: c.doc_index)
        # One primary per filing/scope (restated column wins); priors are evidence only.
        # Ambiguous identity (leg47): >=2 same-scope claims in one filing whose
        # intervals are disjoint (distinct tables sharing a row-set scope id)
        # cannot establish which physical row the key names -> drop the bucket.
        _buckets: dict[tuple[int, str], list[Any]] = {}
        for c in clist_ord:
            if c.col_qualifier == "prior_reported":
                continue
            _buckets.setdefault((c.doc_index, str(getattr(c, "scope_id", "") or "")), []).append(c)
        _primary: dict[tuple[int, str], TableCellClaim] = {}
        for _pk, _bucket in _buckets.items():
            _rest = [c for c in _bucket if c.col_qualifier == "restated"]
            if _rest:
                _primary[_pk] = _rest[-1]
                continue
            _ambig = False
            for _i in range(len(_bucket)):
                for _j in range(_i + 1, len(_bucket)):
                    _a, _b = _bucket[_i], _bucket[_j]
                    _va, _vb = _normalized_value(_a), _normalized_value(_b)
                    if _interval_gap(_va - _claim_half_ulp(_a), _va + _claim_half_ulp(_a),
                                     _vb - _claim_half_ulp(_b), _vb + _claim_half_ulp(_b)) > 0.0:
                        _ambig = True
                        break
                if _ambig:
                    break
            if not _ambig:
                _primary[_pk] = _bucket[0]
        series_all = sorted(_primary.values(),
                            key=lambda c: (c.doc_index, c.page_number, c.scope_id or ""))
        # Joint basis+scope clustering (explicit bases never merge).
        clusters: list[dict[str, Any]] = []
        for c in series_all:
            _basis_c = str(getattr(c, "basis", "") or "unknown").strip().lower() or "unknown"
            _placed: dict[str, Any] | None = None
            _best: tuple[dict[str, Any], float | None, str] | None = None
            for _cl in clusters:
                if not basis_compatible(str(_cl["basis"]), _basis_c):
                    continue
                _compat, _jac, _reason = _scope_compatible(_cl["rep"], c, float(min_scope_jaccard),
                                                           aux_cache=_scope_aux_cache)
                if _compat:
                    _placed = _cl
                    break
                if _best is None or (_jac or -1.0) > (_best[1] or -1.0):
                    _best = (_cl, _jac, _reason)
            if _placed is not None:
                _placed["claims"].append(c)
                if _placed["basis"] == "unknown" and _basis_c != "unknown":
                    _placed["basis"] = _basis_c
                continue
            if _best is not None and int(_best[0]["rep"].doc_index) < int(c.doc_index):
                _rep_c = _best[0]["rep"]
                unpaired.append({"row_key": rkey, "period_key": pkey, "basis": _basis_c, "reason": _best[2],
                                 "scope_jaccard": _best[1], "scope_containment": _scope_containment(_rep_c, c),
                                 "scope_match": False, "scope_compatible": False,
                                 "scope_a": _scope_evidence(_rep_c), "scope_b": _scope_evidence(c),
                                 "old": _rep_c.to_dict(), "new": c.to_dict()})
            clusters.append({"basis": _basis_c, "claims": [c], "rep": c})
        for _cl in clusters:
            basis_label = str(_cl["basis"])
            series = sorted(_cl["claims"], key=lambda c: c.doc_index)
            for old_c, new_c in zip(series, series[1:]):
                if old_c.doc_id == new_c.doc_id:
                    continue  # cross-filing comparisons only (same-entry pairs never drift)
                if _drift_pair_blocked(old_c, new_c, pkey, _doc_dur, filed_list,
                                       table_dur=_tbl_dur, doc_asof=_doc_asof,
                                       iso_vals=_iso_vals, iso_by_row=_iso_by_row,
                                       tbl_iso=_tbl_iso):
                    continue  # identity guard: generic row / duration / future bucket
                compared_n += 1
                if half_ulp_tol is not None:
                    h_old = h_new = float(half_ulp_tol) / 2.0
                else:
                    h_old, h_new = _claim_half_ulp(old_c), _claim_half_ulp(new_c)
                norm_old, norm_new = _normalized_value(old_c), _normalized_value(new_c)
                lo_old, hi_old = norm_old - h_old, norm_old + h_old
                lo_new, hi_new = norm_new - h_new, norm_new + h_new
                gap = _interval_gap(lo_old, hi_old, lo_new, hi_new)
                unit_changed = bool(
                    old_c.unit_kind and new_c.unit_kind
                    and old_c.unit_kind != "unknown" and new_c.unit_kind != "unknown"
                    and old_c.unit_kind != new_c.unit_kind)
                if not unit_changed and gap <= 0.0:
                    unchanged_n += 1
                    if float(old_c.scaled_value) * float(new_c.scaled_value) < 0:
                        _raw_gap = _interval_gap(
                            float(old_c.scaled_value) - h_old, float(old_c.scaled_value) + h_old,
                            float(new_c.scaled_value) - h_new, float(new_c.scaled_value) + h_new)
                        if _raw_gap > 0.0:
                            _compat_s, _jac_s, _rs = _scope_compatible(
                                old_c, new_c, float(min_scope_jaccard), aux_cache=_scope_aux_cache)
                            sign_flip_suppressed.append({
                                "row_key": rkey, "period_key": pkey, "basis": basis_label, "reason": "SIGN_FLIP_ONLY",
                                "old_value": float(old_c.scaled_value), "new_value": float(new_c.scaled_value),
                                "normalized_old_value": norm_old, "normalized_new_value": norm_new,
                                "old_interval": [lo_old, hi_old], "new_interval": [lo_new, hi_new],
                                "scope_a": _scope_evidence(old_c), "scope_b": _scope_evidence(new_c),
                                "scope_match": _scope_match(old_c, new_c, bool(_compat_s), _rs),
                                "scope_compatible": bool(_compat_s), "scope_jaccard": _jac_s,
                                "scope_containment": _scope_containment(old_c, new_c), "scope_match_kind": _rs,
                                "old": old_c.to_dict(), "new": new_c.to_dict()})
                    continue
                # Sign-convention mirror (leg47): exact magnitude with
                # opposite signs is presentation flip, not drift.
                if float(old_c.scaled_value) * float(new_c.scaled_value) < 0.0 and _interval_gap(
                        abs(float(old_c.scaled_value)) - h_old, abs(float(old_c.scaled_value)) + h_old,
                        abs(float(new_c.scaled_value)) - h_new, abs(float(new_c.scaled_value)) + h_new) == 0.0:
                    sign_flip_suppressed.append({
                        "row_key": rkey, "period_key": pkey, "basis": basis_label, "reason": "SIGN_FLIP_ONLY",
                        "old_value": float(old_c.scaled_value), "new_value": float(new_c.scaled_value),
                        "normalized_old_value": norm_old, "normalized_new_value": norm_new,
                        "old_interval": [lo_old, hi_old], "new_interval": [lo_new, hi_new],
                        "scope_a": _scope_evidence(old_c), "scope_b": _scope_evidence(new_c),
                        "scope_match": False, "scope_compatible": False,
                        "old": old_c.to_dict(), "new": new_c.to_dict()})
                    continue
                # Scale-collapse suspect (leg47): >=100x jump between
                # comparatives is a missed "(in millions)" on one side, not
                # a silent restatement — park in unpaired for audit.
                if norm_old and norm_new and max(abs(norm_old), abs(norm_new)) >= 100.0 * min(abs(norm_old), abs(norm_new)):
                    unpaired.append({
                        "row_key": rkey, "period_key": pkey, "basis": basis_label, "reason": "SCALE_JUMP",
                        "old_value": float(old_c.scaled_value), "new_value": float(new_c.scaled_value),
                        "normalized_old_value": norm_old, "normalized_new_value": norm_new,
                        "old_interval": [lo_old, hi_old], "new_interval": [lo_new, hi_new],
                        "scope_a": _scope_evidence(old_c), "scope_b": _scope_evidence(new_c),
                        "scope_match": False, "scope_compatible": False,
                        "old": old_c.to_dict(), "new": new_c.to_dict()})
                    continue
                prior_c = prior_by_doc_key.get((new_c.doc_index, rkey, pkey))
                signals = _drift_signals(new_c, prior_c=prior_c,
                                         doc=doc_by_index.get(new_c.doc_index), cue_cache=cue_cache)
                classification = _classify_drift(signals)
                class_counts[classification] = class_counts.get(classification, 0) + 1
                silent = classification == "SILENT_DRIFT"
                explanation = next((s for s in signals if s["kind"] == classification), None)
                _compat_f, _jac_f, _rf = _scope_compatible(old_c, new_c, float(min_scope_jaccard),
                                                           aux_cache=_scope_aux_cache)
                _denom = max(abs(norm_old), abs(norm_new))
                finding = {
                    "row_key": rkey, "period_key": pkey, "basis": basis_label, "unit_kind": new_c.unit_kind,
                    "statement_type": str(getattr(new_c, "statement_type", "") or "other"),
                    "unit_kind_changed": unit_changed, "status": classification, "classification": classification,
                    "decision": "NEEDS_REVIEW" if silent else "VERIFIED", "contradiction": silent,
                    "explained": not silent, "explanations": signals, "explanation": explanation,
                    "old_value": float(old_c.scaled_value), "new_value": float(new_c.scaled_value),
                    "normalized_old_value": norm_old, "normalized_new_value": norm_new,
                    "delta": norm_new - norm_old, "raw_delta": float(new_c.scaled_value) - float(old_c.scaled_value),
                    "abs_delta": abs(norm_new - norm_old), "old_interval": [lo_old, hi_old],
                    "new_interval": [lo_new, hi_new], "old_lo": lo_old, "old_hi": hi_old,
                    "new_lo": lo_new, "new_hi": hi_new,
                    "raw_old_interval": [float(old_c.scaled_value) - h_old, float(old_c.scaled_value) + h_old],
                    "raw_new_interval": [float(new_c.scaled_value) - h_new, float(new_c.scaled_value) + h_new],
                    "old_ulp": 2.0 * h_old, "new_ulp": 2.0 * h_new, "old_half_ulp": h_old, "new_half_ulp": h_new,
                    "half_ulp_tol": h_old + h_new, "interval_gap": gap, "materiality": gap,
                    "materiality_usd": (gap if (new_c.unit_kind == "currency" and not unit_changed) else None),
                    "rel_delta": (gap / _denom if _denom else None), "sign_flip_only": False,
                    "value_ratio": (norm_new / norm_old if norm_old != 0.0 else None),
                    "scope_a": _scope_evidence(old_c), "scope_b": _scope_evidence(new_c),
                    "scope_match": _scope_match(old_c, new_c, bool(_compat_f), _rf),
                    "scope_compatible": bool(_compat_f), "scope_jaccard": _jac_f,
                    "scope_containment": _scope_containment(old_c, new_c), "scope_match_kind": _rf,
                    "old": old_c.to_dict(), "new": new_c.to_dict(),
                }
                findings.append(finding)
                by_key.setdefault((rkey, pkey, basis_label), []).append(finding)

    silent_n = class_counts.get("SILENT_DRIFT", 0)
    decision = "VERIFIED" if (silent_n == 0 and compared_n > 0) else "NEEDS_REVIEW"
    return {"decision": decision, "findings": findings, "items": findings, "by_key": by_key,
            "doc_ids": ordered_ids, "filed_as_of": list(filed_list),
            "order_corrected_by_filed_as_of": bool(order_corrected), "compared_count": compared_n,
            "unchanged_count": unchanged_n, "unpaired": unpaired, "unpaired_count": len(unpaired),
            "sign_flip_suppressed": sign_flip_suppressed, "sign_flip_count": len(sign_flip_suppressed),
            "suppressed": unpaired + sign_flip_suppressed,
            "suppressed_count": len(unpaired) + len(sign_flip_suppressed), "changed_count": len(findings),
            "silent_drift_count": silent_n, "drift_count": silent_n,
            "explained_count": len(findings) - silent_n, "classification_counts": dict(class_counts),
            "alias_map": dict(alias_map), "alignment_evidence": dict(align_evidence),
            "aligned_count": len(alias_map), "unit_ambiguous_count": len(unit_ambiguous_items),
            "unit_ambiguous_items": unit_ambiguous_items, "duplicate_claim_count": duplicate_claim_count}

