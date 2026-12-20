"""Content-driven debt-schedule extraction (deterministic, $0).

``extract_capital_structure`` reads only already-parsed tables (and,
optionally, their cell claims) and returns tranche / adjustment /
finance-lease / meta rows for tables that pass the content rule in
``qleric/identity.py``: >=2 instrument data rows (meta, lease,
adjustment and total rows do not count) with numeric cells in a
non-bucket principal/carrying column, where maturity waterfalls
(bare-year / "Thereafter" columns, or a maturity heading) stay
``debt_maturity``. Prose is never consulted: with no qualifying table
the result is the honest ``no_table_detected`` empty payload.

Column choice (real iXBRL shape): logical columns are duplicated as
``... Amount`` / ``... Amount (2)`` / ``(3)`` where the first copy often
holds only ``$``/empty and a later copy the numbers. Columns are
grouped by (period, logical header stripped of the duplicate suffix);
within a group the column with the most numeric cells wins, and a
Carrying Amount group beats a Fair Value group for the native slot
(fair-value-only tables use fair value as native — documented choice).

FX honesty: native amounts are reported in their printed currency and
scaled as printed (iXBRL cell ``scale`` first, then a consistency-
guarded claim ``scaled_value``, then raw x table multiplier).
``carrying_usd`` is set only when the table itself prints a USD column
(a literal USD / U.S. dollars header, or a ``$`` header on a
USD/uncaptioned-currency table); no exchange rate is ever applied.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .identity import (
    _ADJUST_ROW_RE,
    _DEBT_TOTAL_ROW_RE,
    _LEASE_ROW_RE,
    _META_LABEL_RE,
    _PRINCIPALISH_RE,
    _PRINCIPAL_WORD_RE,
    _TOTAL_ROW_RE,
    _cell_numeric,
    _is_discount_comp,
    _is_instrument_label,
    _is_period_col,
    _joined_columns,
    _norm,
    _row0_year_headers,
    classify_table,
)
from .debt_recon import reconcile_capital_structure

__all__ = [
    "extract_capital_structure",
    "classify_debt_row_kind",
    "secured_hint_for",
    "entity_group_for",
]

try:  # claims module is the canonical numeric/period parser home
    from .tables.claims import _canon_row_key, _parse_col_period_and_qual, _parse_table_number
except Exception:  # pragma: no cover - import cycle guard
    _canon_row_key = None  # type: ignore[assignment]
    _parse_col_period_and_qual = None  # type: ignore[assignment]
    _parse_table_number = None  # type: ignore[assignment]

_DUE_YEAR_RE = re.compile(
    r"(?i)\bdue\s+(?:(?:[a-z]+\.?\s+)?(?:\d{1,2},?\s+)?)?((?:19|20)\d{2})\b"
)
_CARRYING_TOTAL_RE = re.compile(
    r"(?i)carrying|\bnet\b[^\n]{0,40}(?:discount|premium|issuance|carrying)|,\s*net\s*$")
_NET_SUFFIX_RE = re.compile(r"(?i),\s*net\s*$")
_SECURED_RE = re.compile(r"(?i)\bsecured\b|first lien|second lien|mortgage|collateral")
_UNSECURED_RE = re.compile(r"(?i)\bunsecured\b")
_NOTES_PROV_RE = re.compile(
    r"(?i)notes to (?:the )?consolidated financial statements"
    r"|financial statement notes|notes to financial statements|\bnote\s+\d+\s*:")
_MDA_PROV_RE = re.compile(
    r"(?i)management'?s discussion|liquidity and capital resources|\bmd&a\b")
_CUR_WORD_RE = re.compile(
    r"(?i)\b(USD|EUR|GBP|JPY|CHF|CAD|AUD)\b|u\.s\. dollars|\beuros?\b|\bpounds?\b|\bdollars?\b")
_CUR_SYMBOL = (("€", "EUR"), ("£", "GBP"), ("¥", "JPY"), ("$", "USD"))
_CUR_WORD_CODE = {"euro": "EUR", "euros": "EUR", "pound": "GBP", "pounds": "GBP",
                  "dollar": "USD", "dollars": "USD"}
_DUP_SUFFIX_RE = re.compile(r"\s*\(\d+\)\s*$")
_LESS_ROW_RE = re.compile(
    r"(?i)^\s*less(?:\s*[:\-–—]\s*|\s+)(unamorti[sz]ed|discount|premium|debt issuance|"
    r"current portion|current maturities)")
_SPLIT_TOTAL_RE = re.compile(
    r"(?i)^\s*(?:long[- ]term (?:debt|portion)|short[- ]term debt and current portion)\s*$")
_LT_SECTION_RE = re.compile(r"(?i)^\s*long[- ]term debt\s*$")
_MATURITY_COL_RE = re.compile(r"(?i)\bmaturit(?:y|ies)\b|\bdate\s+due\b|\bdue\s+date\b")
_YEAR_ANY_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_HEDGE_DILUTIVE_RE = re.compile(r"(?i)\bhedge[sd]?\b|\bdilutive effect\b")
_LESS_GENERIC_RE = re.compile(r"(?i)^\s*less\s*[:\-–—]\s*")


def _blank_neighbor_is_less(all_rows: Sequence[Mapping[str, Any]], idx: int) -> bool:
    """True when the nearest non-section row before/after ``idx`` is a Less: row."""
    for step in (-1, 1):
        k = idx + step
        while 0 <= k < len(all_rows):
            row = all_rows[k]
            if str(row.get("kind") or "") == "section":
                k += step
                continue
            if _LESS_ROW_RE.search(str(row.get("label") or "")):
                return True
            break
    return False


def _canon(label: Any) -> str:
    s = str(label or "")
    if _canon_row_key is not None:
        try:
            return _canon_row_key(s)[0]
        except Exception:
            pass
    return _norm(s)


def _colnorm(header: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(header or "").lower()).strip()


def classify_debt_row_kind(label: str, row_path: Sequence[str] = ()) -> str | None:
    """Row kind for one debt-schedule line: ``tranche`` | ``adjustment`` |
    ``finance_lease`` | ``meta`` | None (total/subtotal/other rows).

    Precedence: total/subtotal (captured as printed totals, never rows)
    > meta (conversion rate/price, effective interest rate) >
    finance_lease > adjustment (incl. ``Less:``-prefixed discount /
    current-portion rows) > tranche (instrument patterns; hedge rows
    such as ``convertible note hedge`` are never tranches).
    """
    s = str(label or "")
    if not s.strip():
        return None
    if _TOTAL_ROW_RE.search(s):
        return None
    if _META_LABEL_RE.search(s):
        return "meta"
    if _LEASE_ROW_RE.search(s):
        return "finance_lease"
    if _ADJUST_ROW_RE.search(s):
        return "adjustment"
    if _NET_SUFFIX_RE.search(s) and _is_instrument_label(s):
        # Per-instrument carrying subtotal inside a gross-to-net schedule
        # ("Convertible Notes, net" after gross + issuance-cost rows):
        # capturing it as a tranche would double-count the gross row.
        return None
    if _is_instrument_label(s):
        return "tranche"
    return None


def _ancestors(label: str, row_path: Sequence[str]) -> list[str]:
    parts = [str(p or "") for p in (row_path or ()) if str(p or "").strip()]
    if parts and _norm(parts[-1]) == _norm(label):
        return parts[:-1]
    return parts


def _secured_cue(text: str) -> str | None:
    if _UNSECURED_RE.search(text):
        return "explicit_unsecured"
    if _SECURED_RE.search(text):
        return "explicit_secured"
    return None


def secured_hint_for(label: str, row_path: Sequence[str] = ()) -> str:
    """``explicit_secured`` / ``explicit_unsecured`` / ``unspecified``.

    Literal cues only (secured, first/second lien, mortgage,
    collateralized; unsecured). The row's own literal wins over any
    ancestor section; otherwise the nearest ancestor section with a
    literal cue wins. Never inferred from e.g. "Term Loan B".
    """
    cue = _secured_cue(str(label or ""))
    if cue:
        return cue
    for anc in reversed(_ancestors(str(label or ""), row_path)):
        cue = _secured_cue(anc)
        if cue:
            return cue
    return "unspecified"


def entity_group_for(row_path: Sequence[str], label: str) -> str:
    """Ancestor sections joined with ``" > "`` (row_path includes self)."""
    return " > ".join(a.strip() for a in _ancestors(str(label or ""), list(row_path or ())))


_BARE_YEAR_NOTES_RE = re.compile(r"(?i)^\s*((?:19|20)\d{2})\s+(?:\S+\s+){0,3}?(?:notes?|debentures?|bonds?)\b")


def _due_year(label: str) -> int | None:
    s = str(label or "")
    m = _DUE_YEAR_RE.search(s)
    if m:
        return int(m.group(1))
    m = _BARE_YEAR_NOTES_RE.search(s)
    return int(m.group(1)) if m else None


def _scale_unit(tbl: Mapping[str, Any]) -> tuple[float, str, str]:
    """(multiplier, currency, caption text) from a tables_to_json dict."""
    su = tbl.get("scale_unit")
    if isinstance(su, Mapping):
        try:
            mult = float(su.get("multiplier") or 1.0)
        except (TypeError, ValueError):
            mult = 1.0
        return mult, _norm_currency(su.get("currency")), str(su.get("raw") or "")
    if su:
        return 1.0, "", str(su)
    return 1.0, "", ""


def _norm_currency(cur: Any) -> str:
    s = str(cur or "").strip()
    if not s or s == "%":
        return ""
    if s == "$":
        return "USD"
    upper = s.upper()
    if re.fullmatch(r"[A-Z]{3}", upper):
        return upper
    for sym, code in _CUR_SYMBOL:
        if sym in s:
            return code
    low = upper.lower()
    for word, code in _CUR_WORD_CODE.items():
        if word in low:
            return code
    return ""


def _caption_currency(text: str) -> str:
    if not text:
        return ""
    m = _CUR_WORD_RE.search(text)
    if m:
        w = (m.group(1) or m.group(0)).upper()
        return _CUR_WORD_CODE.get(w.lower(), w if len(w) == 3 else "")
    for sym, code in _CUR_SYMBOL:
        if sym in text:
            return code
    return ""


def _parse_num(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw)
    # Peel a printed-parentheses negative first: the claims parser treats
    # a trailing "(30)" as a footnote marker, but in a value cell it is
    # the sign. Peel currency symmetrically; never re-sign by label.
    t = s.strip()
    neg = False
    for _ in range(3):
        t = t.strip()
        if t[:1] in "$€£¥":
            t = t[1:].strip()
            continue
        if t.startswith("(") and t.endswith(")"):
            neg = True
            t = t[1:-1].strip()
            continue
        break
    if neg and not t[:1] in "+-":
        inner = _parse_num_inner(t)
        return -abs(inner) if inner is not None else None
    return _parse_num_inner(s)


def _parse_num_inner(s: str) -> float | None:
    if _parse_table_number is not None:
        try:
            v = _parse_table_number(s)
        except Exception:
            v = None
        if v is not None:
            return v
    if not _cell_numeric(s):
        return None
    t = s.strip().strip("$€£¥% ").strip()
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    t = t.replace(",", "").replace(" ", "").lstrip("+-")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def _period_of(header: str) -> tuple[str, str]:
    """(period_key, qualifier) for a column header via the claims parser."""
    if _parse_col_period_and_qual is not None:
        try:
            p, q, _m = _parse_col_period_and_qual(header)
        except Exception:
            p, q = "", ""
    else:
        p, q = "", ""
    if p and re.search(r"\d", p):
        return p, q
    return "", q


def _is_usd_literal(header: str) -> bool:
    return bool(re.search(r"(?i)\bUSD\b|u\.s\.\s*dollars", str(header or "")))


def _is_usd_col(header: str, native_currency: str) -> bool:
    h = str(header or "")
    if _is_usd_literal(h):
        return True
    return "$" in h and native_currency in ("USD", "")


def _is_principal_col(header: str) -> bool:
    h = str(header or "")
    if "thereafter" in h.lower():
        return False
    return bool(_PRINCIPALISH_RE.search(h) or _is_period_col(h))


def _cget(claim: Any, key: str, default: Any = None) -> Any:
    if isinstance(claim, Mapping):
        return claim.get(key, default)
    return getattr(claim, key, default)


class _ClaimIndex:
    """Claims joined to table cells by normalized label + column/period.

    Each lookup tier keeps a *list* of candidates (the same label +
    period recurs across tables); the caller applies the numeric /
    scale consistency guards before trusting any of them.
    """

    def __init__(self, claims: Sequence[Any] | None):
        self.by_col: dict[tuple[str, str], list[Any]] = {}
        self.by_period: dict[tuple[str, str], list[Any]] = {}
        self.by_year: dict[tuple[str, str], list[Any]] = {}
        self.by_type_col: dict[tuple[str, str, str], list[Any]] = {}
        self.all_claims: list[Any] = []
        for c in claims or ():
            self.all_claims.append(c)
            lbl = _canon(_cget(c, "row_label") or _cget(c, "row_key") or "")
            if not lbl:
                continue
            col = _colnorm(_cget(c, "col_header") or "")
            per = str(_cget(c, "period_key") or "")
            stype = str(_cget(c, "statement_type") or "")
            if col:
                self.by_col.setdefault((lbl, col), []).append(c)
                if stype:
                    self.by_type_col.setdefault((stype, lbl, col), []).append(c)
            if per:
                self.by_period.setdefault((lbl, per), []).append(c)
                y = re.search(r"(?:19|20)\d{2}", per)
                if y:
                    self.by_year.setdefault((lbl, y.group()), []).append(c)

    def candidates(self, label: str, header: str, period: str,
                   stype: str) -> list[tuple[Any, str]]:
        """(claim, how) in priority order: typed-col, col, period, year."""
        lbl = _canon(label)
        col = _colnorm(header)
        out: list[tuple[Any, str]] = []
        seen: set[int] = set()

        def _add(cs: Sequence[Any], how: str) -> None:
            for c in cs:
                if id(c) not in seen:
                    seen.add(id(c))
                    out.append((c, how))

        if stype:
            _add(self.by_type_col.get((stype, lbl, col), ()), "typed_col")
        _add(self.by_col.get((lbl, col), ()), "col")
        if period:
            _add(self.by_period.get((lbl, period), ()), "period")
            y = re.search(r"(?:19|20)\d{2}", period or "")
            if y:
                _add(self.by_year.get((lbl, y.group()), ()), "year")
        return out


def _meta_scale(cell_meta: Any) -> int | None:
    if not isinstance(cell_meta, Mapping) or "scale" not in cell_meta:
        return None
    try:
        s = int(float(str(cell_meta.get("scale"))))
    except (TypeError, ValueError):
        return None
    return s if -12 <= s <= 12 else None


def _float_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _claim_numeric_ok(claim: Any, raw_num: float) -> bool:
    """Claim's unscaled number must match this cell's printed number
    (within half-ulp rounding). Rejects same-label claims from other
    tables/periods (NXST 1,857 vs printed 1,852) and wrong-measure
    claims (MCHP fair-value 1,359.0 vs carrying cell 1,355.1)."""
    cn = _float_or_none(_cget(claim, "numeric_value"))
    if cn is None:
        sv = _float_or_none(_cget(claim, "scaled_value"))
        cm = _float_or_none(_cget(claim, "scale_multiplier")) or 1.0
        if sv is None:
            return False
        cn = sv / cm if cm else sv
    hu = _float_or_none(_cget(claim, "half_ulp")) or 0.0
    cm = _float_or_none(_cget(claim, "scale_multiplier")) or 1.0
    tol = max(2.0 * hu / abs(cm), 0.5) if hu else 0.5
    return abs(cn - raw_num) <= tol


def _claim_scale_ok(claim: Any, table_mult: float, meta_mult: float | None) -> bool:
    """Claim scale_multiplier must be consistent with the table/cell
    scale. Rejects NXST-style claims whose multiplier is 1.0 while the
    table and cell are scaled by millions (scaled_value off by 1e6 —
    a claims.py defect reported to the parent, guarded here)."""
    cm = _float_or_none(_cget(claim, "scale_multiplier"))
    if cm is None:
        return table_mult == 1.0
    if cm == table_mult or table_mult == 1.0:
        return True
    return meta_mult is not None and cm == meta_mult


def _cell_value(cands: Sequence[tuple[Any, str]], raw: Any, table_mult: float,
                cell_meta: Any) -> tuple[float | None, Any]:
    """Scaled native value for one cell + the claim used (if any).

    Precedence: (1) numeric raw cell with iXBRL cell scale >= 0 →
    raw x 10**scale. The cell ``sign`` meta is deliberately NOT applied:
    it is tagging metadata for concept normalization, not the printed
    sign (NXST "Add: unamortized premium" prints 1, carries sign '-',
    and the printed column arithmetic 6,361-5-19+1-4-1=6,333 only
    reconciles with the printed +1). (2) consistent claim scaled_value
    (numeric match to the raw cell when raw is numeric; scale-consistent
    multiplier). (3) raw x table multiplier.
    """
    raw_s = str(raw or "").strip()
    if raw_s in ("-", "—", "–", "--"):
        return None, None
    raw_num = _parse_num(raw)
    scale = _meta_scale(cell_meta)
    meta_mult = (10.0 ** scale) if scale is not None else None
    if raw_num is not None and scale is not None and scale >= 0:
        return raw_num * meta_mult, None
    for claim, how in cands:
        if raw_num is None and how not in ("typed_col", "col"):
            continue  # period/year fallbacks need a numeric anchor cell
        if raw_num is not None and not _claim_numeric_ok(claim, raw_num):
            continue
        if not _claim_scale_ok(claim, table_mult, meta_mult):
            continue
        sv = _float_or_none(_cget(claim, "scaled_value"))
        if sv is not None:
            return sv, claim
        nv = _float_or_none(_cget(claim, "numeric_value"))
        cm = _float_or_none(_cget(claim, "scale_multiplier"))
        if nv is not None:
            return nv * (cm if cm is not None else table_mult), claim
    if raw_num is None:
        return None, None
    return raw_num * (table_mult if table_mult else 1.0), None


def _row_currency(claim: Any, cell_meta: Any, tbl_cur: str, header: str) -> str:
    cur = ""
    if claim is not None:
        cur = _norm_currency(_cget(claim, "currency"))
    if not cur and isinstance(cell_meta, Mapping):
        cur = _norm_currency(cell_meta.get("unit"))
    if not cur:
        cur = tbl_cur
    if not cur:
        cur = _caption_currency(header)
    return cur


def _table_native_currency(tbl: Mapping[str, Any], caption_cur: str,
                           claims: Sequence[Any] | None) -> str:
    _m, su_cur, _raw = _scale_unit(tbl)
    if su_cur:
        return su_cur
    if caption_cur:
        return caption_cur
    counts: dict[str, int] = {}
    for c in claims or ():
        cur = _norm_currency(_cget(c, "currency"))
        if cur:
            counts[cur] = counts.get(cur, 0) + 1
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    return ""


def _provenance_text(tbl: Mapping[str, Any], heading: str) -> str:
    parts = [heading or "",
             str(tbl.get("continued_caption") or ""),
             str(tbl.get("preceding_context") or "")]
    for s in tbl.get("subtables") or ():
        if isinstance(s, Mapping):
            parts.append(str(s.get("title") or ""))
    return " ".join(parts)


def _prov_score(text: str) -> int:
    if _is_discount_comp(text or ""):
        return -1
    if _NOTES_PROV_RE.search(text or ""):
        return 2
    if _MDA_PROV_RE.search(text or ""):
        return 1
    return 0


def _lookup_col_val(d: Any, leaf: str, col_idx: int, ncols: int) -> Any:
    if not isinstance(d, Mapping):
        return None
    if leaf in d:
        return d.get(leaf)
    if col_idx >= 0 and len(d) == ncols:
        vals = list(d.values())
        return vals[col_idx] if col_idx < len(vals) else None
    return None


def _cell_meta_lookup(values: Any, cell_meta_all: Any, leaf: str,
                      cidx: int, ncols: int) -> tuple[Any, Any]:
    raw = _lookup_col_val(values, leaf, cidx, ncols)
    meta = _lookup_col_val(cell_meta_all, leaf, cidx, ncols)
    if (meta is None and isinstance(cell_meta_all, Mapping)
            and isinstance(values, Mapping) and leaf not in values
            and len(values) == ncols and 0 <= cidx < ncols):
        alt_key = list(values.keys())[cidx]
        meta = cell_meta_all.get(alt_key)
    return raw, meta


def _col_due_year(values: Any, mat_cols: Sequence[tuple[int, str]], ncols: int) -> int | None:
    for cidx, leaf in mat_cols:
        raw = _lookup_col_val(values, leaf, cidx, ncols)
        if not raw:
            continue
        yrs = _YEAR_ANY_RE.findall(str(raw))
        if yrs:
            return int(yrs[-1])
    return None


def _recover_blank_totals(
    rows: Sequence[Mapping[str, Any]],
    totals: Sequence[Mapping[str, Any]],
    blank_candidates: Sequence[tuple[Mapping[str, Any], str]],
    periods_order: Sequence[str],
    native_of: Mapping[str, Mapping[str, Any]],
    col_pos: Mapping[str, int],
    ncols: int,
    mult: float,
    native_cur: str,
) -> list[dict[str, Any]]:
    """Recover unlabeled subtotals (e.g. Hilton/Marriott/Ball) only when they
    exactly equal tranches, tranches+leases, or tranches+leases+adjustments."""
    extra: list[dict[str, Any]] = []
    for brow, bgroup in blank_candidates:
        values = brow.get("values") or {}
        cell_meta_all = brow.get("cell_meta") or {}
        for period in periods_order:
            ncol = native_of[period]["best"]
            leaf = ncol["leaf"]
            cidx = col_pos.get(leaf, -1)
            raw, meta = _cell_meta_lookup(values, cell_meta_all, leaf, cidx, ncols)
            amount, _claim = _cell_value((), raw, mult, meta)
            if amount is None:
                continue
            p_rows = [r for r in rows if r.get("period") == period
                      and isinstance(r.get("amount"), (int, float))]
            tranches_sum = sum(float(r["amount"]) for r in p_rows if r.get("kind") == "tranche")
            leases_sum = sum(float(r["amount"]) for r in p_rows if r.get("kind") == "finance_lease")
            adj_sum = sum(float(r["amount"]) for r in p_rows if r.get("kind") == "adjustment")
            matched_target: tuple[float, bool, str] | None = None
            for cand_sum, is_carry, tot_lbl in (
                (tranches_sum, False, "Total debt"),
                (tranches_sum + leases_sum, False, "Total debt"),
                (tranches_sum + leases_sum + adj_sum, True, "Total carrying amount"),
            ):
                tol = max(1.0, abs(cand_sum) * 1e-6)
                if cand_sum > 0 and abs(amount - cand_sum) <= tol:
                    matched_target = (tol, is_carry, tot_lbl)
                    break
            if matched_target is None:
                continue
            tol, is_carry, tot_lbl = matched_target
            if any(t.get("period") == period and isinstance(t.get("amount"), (int, float))
                   and abs(float(t["amount"]) - amount) <= tol
                   for t in list(totals) + extra):
                continue
            currency = _row_currency(None, meta, native_cur, ncol["joined"])
            if ncol["is_usd"] and not currency:
                currency = "USD"
            carrying = amount if (ncol["is_usd"] and currency in ("USD", "")) else None
            extra.append({
                "label": tot_lbl,
                "amount": amount,
                "currency": currency,
                "carrying_usd": carrying,
                "period": period,
                "entity_group": bgroup,
                "is_carrying": is_carry,
                "recovered_blank_subtotal": True,
            })
    return extra


def _reconciles_within_unit(rows: Sequence[Mapping[str, Any]],
                            totals: Sequence[Mapping[str, Any]],
                            mult: float) -> bool:
    if not totals:
        return False
    rec = reconcile_capital_structure(rows, totals)
    if str(rec.get("status") or "").startswith("EXACT"):
        return True
    # Allow adopting rows when the only gap is within accumulated half-ulp
    # rounding (<=0.5*n_rows printed units, capped at 0.1% of the total) on
    # scaled tables (e.g. $2M rounding across 18 rows in a $27.4B "$ in
    # millions" table); reconciliation itself stays strict (tolerance=1.0).
    if mult > 1.0:
        unit_tol = mult * max(1.0, 0.5 * len(rows))
        rec_u = reconcile_capital_structure(rows, totals, tolerance=unit_tol)
        pt_u = rec_u.get("printed_total")
        dn_u = rec_u.get("delta_native")
        if (str(rec_u.get("status") or "").startswith("EXACT")
                and isinstance(pt_u, (int, float)) and isinstance(dn_u, (int, float))
                and pt_u > 0 and abs(dn_u) <= 0.001 * abs(pt_u)):
            return True
    return False


def _adopt_reconciling_candidates(
    rows_out: list[dict[str, Any]],
    totals_out: list[dict[str, Any]],
    cands: Sequence[dict[str, Any]],
    blank_candidates: Sequence[tuple[Mapping[str, Any], str]],
    periods_order: Sequence[str],
    native_of: Mapping[str, Mapping[str, Any]],
    col_pos: Mapping[str, int],
    ncols: int,
    mult: float,
    native_cur: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Adopt unclassified numeric data rows only when they make a period tie
    out EXACT_* (or within 1 printed rounding unit on scaled tables) against
    a printed total or recovered blank subtotal."""
    adopted: list[dict[str, Any]] = []
    extra_totals: list[dict[str, Any]] = []
    for period in periods_order:
        p_base = [r for r in rows_out if r.get("period") == period]
        p_tots = [t for t in totals_out if t.get("period") == period]
        p_cands = [c for c in cands if c["row"].get("period") == period]
        if p_tots and str(reconcile_capital_structure(p_base, p_tots).get("status") or "").startswith("EXACT"):
            continue
        if blank_candidates:
            bt_base = _recover_blank_totals(
                p_base, p_tots, blank_candidates, [period],
                native_of, col_pos, ncols, mult, native_cur)
            if bt_base:
                extra_totals.extend(bt_base)
                continue
        if not p_cands:
            continue
        subsets = (
            [c["row"] for c in p_cands if not c["after_top_total"] and not c["before_lt_section"]],
            [c["row"] for c in p_cands if not c["after_top_total"]],
            [c["row"] for c in p_cands],
        )
        seen_ids: set[tuple[int, ...]] = set()
        for sub in subsets:
            if not sub:
                continue
            sig = tuple(id(x) for x in sub)
            if sig in seen_ids:
                continue
            seen_ids.add(sig)
            trial_rows = p_base + sub
            if _reconciles_within_unit(trial_rows, p_tots, mult):
                adopted.extend(sub)
                break
            if blank_candidates:
                bt = _recover_blank_totals(
                    trial_rows, p_tots, blank_candidates, [period],
                    native_of, col_pos, ncols, mult, native_cur)
                if bt:
                    adopted.extend(sub)
                    extra_totals.extend(bt)
                    break
    out_rows = rows_out + adopted
    out_totals = totals_out + extra_totals
    if blank_candidates:
        # Final pass handles periods where base+adopted gained a valid blank subtotal.
        out_totals.extend(_recover_blank_totals(
            out_rows, out_totals, blank_candidates, periods_order,
            native_of, col_pos, ncols, mult, native_cur))
    return out_rows, out_totals


def _table_groups(cols: Sequence[dict[str, Any]]) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for c in cols:
        if c["qual"] == "adjustment":
            continue
        key = (c["period"], _norm(c["logical"]))
        g = groups.get(key)
        if g is None:
            g = {"period": c["period"], "logical": c["logical"], "cols": [],
                 "is_fair": c["is_fair"], "is_carrying": c["is_carrying"],
                 "principal_word": c["principal_word"],
                 "principalish": c["principalish"],
                 "is_usd_literal": c["is_usd_literal"], "is_usd": c["is_usd"],
                 "first_idx": c["idx"]}
            groups[key] = g
        g["cols"].append(c)
    for g in groups.values():
        g["best"] = max(g["cols"], key=lambda c: (c["n_num"], -c["idx"]))
        g["rank"] = ((4 if g["is_carrying"] else 0)
                     + (2 if g["principal_word"] else 0)
                     + (1 if g["principalish"] else 0)
                     - (5 if g["is_usd_literal"] else 0))
    periods_order: list[str] = []
    native_of: dict[str, dict[str, Any]] = {}
    usd_of: dict[str, list[dict[str, Any]]] = {}
    for p in dict.fromkeys(c["period"] for c in cols):
        cand = [g for g in groups.values()
                if g["period"] == p and (g["principalish"] or g["is_fair"] or g["is_carrying"])]
        if not cand:
            continue
        native = max(cand, key=lambda g: (g["rank"], g["best"]["n_num"], -g["first_idx"]))
        native_of[p] = native
        usd_of[p] = [g for g in groups.values()
                     if g["period"] == p and g["is_usd"] and g is not native]
        periods_order.append(p)
    return periods_order, native_of, usd_of


def _extract_table(tbl: Mapping[str, Any], heading: str, idx: _ClaimIndex,
                   stype: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows_out: list[dict[str, Any]] = []
    totals_out: list[dict[str, Any]] = []
    mult, _su_cur, su_raw = _scale_unit(tbl)
    caption_text = " ".join([su_raw, str(tbl.get("continued_caption") or ""),
                             str(tbl.get("preceding_context") or "")])
    caption_cur = _caption_currency(caption_text)
    native_cur = _table_native_currency(tbl, caption_cur, idx.all_claims)
    cols_leaf = [str(c or "") for c in (tbl.get("columns") or [])]
    cols_join = _joined_columns(tbl)
    all_rows = [r for r in (tbl.get("rows") or ()) if isinstance(r, Mapping)]
    skip_r0 = bool(_row0_year_headers(tbl))
    col_pos = {c: i for i, c in enumerate(cols_leaf)}
    ncols = len(cols_leaf)
    mat_cols = [(i, leaf) for i, leaf in enumerate(cols_leaf)
                if _MATURITY_COL_RE.search(cols_join[i] if i < len(cols_join) else leaf)]
    cols: list[dict[str, Any]] = []
    for i, leaf in enumerate(cols_leaf):
        joined = cols_join[i] if i < len(cols_join) else leaf
        logical = _DUP_SUFFIX_RE.sub("", joined.strip()).strip()
        period, qual = _period_of(joined)
        n_num = sum(
            1 for ri, r in enumerate(all_rows) if not (skip_r0 and ri == 0)
            and _cell_numeric(_lookup_col_val(r.get("values") or {}, leaf, i, ncols))
        )
        low = logical.lower()
        cols.append({
            "idx": i, "leaf": leaf, "joined": joined, "logical": logical,
            "period": period, "qual": qual, "n_num": n_num,
            "is_usd_literal": _is_usd_literal(logical),
            "is_usd": _is_usd_col(logical, native_cur),
            "is_fair": "fair value" in low,
            "is_carrying": "carrying" in low,
            "principal_word": bool(_PRINCIPAL_WORD_RE.search(logical)),
            "principalish": _is_principal_col(logical),
        })
    periods_order, native_of, usd_of = _table_groups(cols)
    if not periods_order:
        return rows_out, totals_out
    first_lt_sec = next(
        (ri for ri, r in enumerate(all_rows)
         if str(r.get("kind") or "") == "section" and _LT_SECTION_RE.search(str(r.get("label") or ""))),
        -1)
    seen_top_total = False
    section_stack: list[tuple[int, str]] = []
    blank_candidates: list[tuple[Mapping[str, Any], str]] = []
    cand_rows: list[dict[str, Any]] = []
    for row_idx, r in enumerate(all_rows):
        if skip_r0 and row_idx == 0:
            continue
        label = str(r.get("label") or "").strip()
        kind = str(r.get("kind") or "")
        try:
            indent = int(r.get("indent_level") or 0)
        except (TypeError, ValueError):
            indent = 0
        if kind == "section":
            section_stack = [(i2, l2) for i2, l2 in section_stack if i2 < indent]
            if label:
                section_stack.append((indent, label))
            continue
        if not label:
            if _blank_neighbor_is_less(all_rows, row_idx):
                anc = [l2 for i2, l2 in section_stack if i2 < indent]
                blank_candidates.append((r, " > ".join(anc)))
            continue
        row_path = [str(p or "") for p in (r.get("row_path") or ()) if str(p or "").strip()]
        if not row_path or _norm(row_path[-1]) != _norm(label):
            anc = [l2 for i2, l2 in section_stack if i2 < indent]
            row_path = anc + ([label] if _norm(label) not in [_norm(a) for a in row_path]
                              else row_path)
            if _norm(row_path[-1]) != _norm(label):
                row_path = row_path + [label]
        entity_group = entity_group_for(row_path, label)
        is_total = (kind in ("total", "subtotal")
                    or bool(_TOTAL_ROW_RE.search(label))
                    or bool(_SPLIT_TOTAL_RE.search(label))
                    or (_NET_SUFFIX_RE.search(label) and bool(_is_instrument_label(label))))
        row_kind = None if is_total else classify_debt_row_kind(label, row_path)
        is_cand = (not is_total and row_kind is None
                   and not _NET_SUFFIX_RE.search(label)
                   and not _HEDGE_DILUTIVE_RE.search(label)
                   and not _LESS_GENERIC_RE.search(label))
        if not is_total and row_kind is None and not is_cand:
            continue
        values = r.get("values") or {}
        cell_meta_all = r.get("cell_meta") or {}
        due_yr = _due_year(label)
        if due_yr is None and mat_cols:
            due_yr = _col_due_year(values, mat_cols, ncols)
        for period in periods_order:
            ncol = native_of[period]["best"]
            leaf = ncol["leaf"]
            cidx = col_pos.get(leaf, -1)
            raw, meta = _cell_meta_lookup(values, cell_meta_all, leaf, cidx, ncols)
            cands = idx.candidates(label, ncol["joined"], period, stype)
            amount, claim = _cell_value(cands, raw, mult, meta)
            if amount is None:
                continue
            currency = _row_currency(claim, meta, native_cur, ncol["joined"])
            if ncol["is_usd"] and not currency:
                currency = "USD"
            carrying: float | None = None
            for ug in usd_of.get(period) or ():
                ucol = ug["best"]
                uleaf = ucol["leaf"]
                ucidx = col_pos.get(uleaf, -1)
                uraw, umeta = _cell_meta_lookup(values, cell_meta_all, uleaf, ucidx, ncols)
                ucands = idx.candidates(label, ucol["joined"], period, stype)
                uval, _uc = _cell_value(ucands, uraw, mult, umeta)
                if uval is not None:
                    carrying = uval
                    break
            if carrying is None and ncol["is_usd"] and currency in ("USD", ""):
                carrying = amount
            if is_total:
                totals_out.append({
                    "label": label[:80], "amount": amount, "currency": currency,
                    "carrying_usd": carrying, "period": period,
                    "entity_group": entity_group,
                    "is_carrying": bool(_CARRYING_TOTAL_RE.search(label)),
                })
            else:
                entry = {
                    "label": label[:80], "kind": row_kind or "tranche",
                    "amount": amount, "currency": currency,
                    "carrying_usd": carrying,
                    "secured_hint": secured_hint_for(label, row_path),
                    "entity_group": entity_group, "period": period,
                    "due_year": due_yr,
                }
                if is_cand or (seen_top_total and not _LESS_ROW_RE.search(label)):
                    cand_rows.append({
                        "row": entry,
                        "after_top_total": seen_top_total,
                        "before_lt_section": first_lt_sec >= 0 and row_idx < first_lt_sec,
                    })
                else:
                    rows_out.append(entry)
        if is_total and (_DEBT_TOTAL_ROW_RE.search(label) or _SPLIT_TOTAL_RE.search(label)):
            seen_top_total = True
    return _adopt_reconciling_candidates(
        rows_out, totals_out, cand_rows, blank_candidates,
        periods_order, native_of, col_pos, ncols, mult, native_cur)


def _qualifies(tbl: Mapping[str, Any], heading: str, stype_upstream: str) -> bool:
    """Content rule, re-checked here (upstream type is never trusted alone)."""
    if stype_upstream == "debt_maturity":
        return False
    if _is_discount_comp(_provenance_text(tbl, heading)):
        return False
    return classify_table(tbl, heading=heading) == "debt_schedule"


def extract_capital_structure(tables: Sequence[Mapping[str, Any]],
                              claims: Sequence[Any] | None = None,
                              *, types: Sequence[str] | None = None,
                              headings: Sequence[str] | None = None) -> dict[str, Any]:
    """Extract debt-schedule rows from parsed tables.

    Returns the shared contract dict. When ``types`` is given it is the
    single source of truth for which tables are debt schedules (content
    re-check still vetoes); without it, tables qualify by content alone.
    Claims, when given, are joined by normalized label + column header /
    period (grouped by ``statement_type`` when ``types`` is given) and
    supply scaled values and iXBRL currency only when consistent with
    the printed cell. Duplicate disclosures keep one table (Notes over
    MD&A); rows duplicated across tables (same label/period/entity/
    kind) keep the higher-priority table's copy — a totals-bearing
    principal table beats a fair-value disclosure of the same loans.
    With no qualifying table the honest ``no_table_detected`` empty
    result is returned; prose is never read or fabricated from.
    """
    empty = {"source": "no_table_detected", "rows": [], "tranches": [],
             "printed_totals": [], "periods": []}
    tbls = [t for t in (tables or ()) if isinstance(t, Mapping)]
    if not tbls:
        return empty
    idx = _ClaimIndex(claims)
    kept: list[dict[str, Any]] = []
    for ti, tbl in enumerate(tbls):
        heading = str(headings[ti] or "") if headings and ti < len(headings) else \
            str(tbl.get("heading") or tbl.get("title") or "")
        upstream = str(types[ti] or "") if types and ti < len(types) else ""
        if types is not None and upstream != "debt_schedule":
            continue
        if upstream == "debt_maturity" or not _qualifies(tbl, heading, upstream):
            continue
        rows, totals = _extract_table(tbl, heading, idx, upstream)
        if not any(r["kind"] == "tranche" for r in rows):
            continue
        if totals:
            keys = {(t["period"], t["entity_group"],
                     round(float(t["amount"]), 4) if t["amount"] is not None else None,
                     t["currency"]) for t in totals}
        else:
            keys = {(r["period"], r["entity_group"], r["label"], r["kind"],
                     round(float(r["amount"]), 4) if r["amount"] is not None else None)
                    for r in rows}
        score = _prov_score(_provenance_text(tbl, heading))
        clash = next((k for k in kept if k["keys"] & keys), None)
        if clash is None:
            kept.append({"rows": rows, "totals": totals, "score": score,
                         "keys": keys, "order": ti})
        elif score > clash["score"]:
            clash.update({"rows": rows, "totals": totals, "score": score,
                          "keys": keys, "order": ti})
        # else: equal/lower provenance duplicate disclosure dropped.
    if not kept:
        return empty
    # When a table carries a comprehensive debt total that reconciles EXACT_*
    # on its own rows, drop untotaled subsidiary/detail tables so we never
    # double-count consolidated + subsidiary schedules (e.g. Charter Note 9
    # vs MD&A CCO Holdings breakdown).
    has_exact_comprehensive = any(
        k["totals"]
        and any(_DEBT_TOTAL_ROW_RE.search(str(t.get("label") or ""))
                or _SPLIT_TOTAL_RE.search(str(t.get("label") or ""))
                for t in k["totals"])
        and any(
            str(reconcile_capital_structure(
                [r for r in k["rows"] if r.get("period") == p],
                [t for t in k["totals"] if t.get("period") == p],
            ).get("status") or "").startswith("EXACT")
            for p in {r.get("period") for r in k["rows"] if r.get("period")}
        )
        for k in kept
    )
    if has_exact_comprehensive:
        kept = [k for k in kept if k["totals"]]
    # Cross-table row dedup: same (label, period, entity, kind) from a
    # lower-priority table is a re-disclosure of the same line (e.g. a
    # fair-value table repeating a principal table's loans). Priority:
    # totals-bearing tables first, then provenance score, then order.
    priority = sorted(range(len(kept)),
                        key=lambda ki: (-(1 if kept[ki]["totals"] else 0),
                                        -kept[ki]["score"], kept[ki]["order"]))
    owner: dict[tuple[str, str, str, str], int] = {}
    chosen: list[set[int]] = [set() for _ in kept]
    for ki in priority:
        for ri, r in enumerate(kept[ki]["rows"]):
            rkey = (_canon(r["label"]), r["period"], r["entity_group"], r["kind"])
            own = owner.get(rkey)
            if own is None:
                owner[rkey] = ki
                chosen[ki].add(ri)
            elif own == ki:
                chosen[ki].add(ri)  # repeat within one table: keep
    contributed = [len(c) > 0 for c in chosen]
    all_rows: list[dict[str, Any]] = []
    seen_sig: set[tuple[Any, ...]] = set()
    for ki, k in enumerate(kept):
        for ri in sorted(chosen[ki]):
            r = k["rows"][ri]
            sig = (r["label"], r["kind"], r["amount"], r["currency"],
                   r["carrying_usd"], r["entity_group"], r["period"], r["due_year"])
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            all_rows.append(r)
    # A table that contributed no chosen rows (pure re-disclosure) also
    # drops its printed totals when another table contributed.
    any_contrib = any(contributed)
    all_totals = [t for ki, k in enumerate(kept)
                  if not any_contrib or contributed[ki] for t in k["totals"]]
    periods: list[str] = []
    for p in [r["period"] for r in all_rows] + [t["period"] for t in all_totals]:
        if p not in periods:
            periods.append(p)
    return {
        "source": "debt_schedule",
        "rows": all_rows,
        "tranches": [r for r in all_rows if r["kind"] == "tranche"],
        "printed_totals": all_totals,
        "periods": periods,
    }
