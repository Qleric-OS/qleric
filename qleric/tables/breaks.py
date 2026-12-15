"""Intra-filing internal-break scan: subtotal math, footnote rollups, prose.

Three fail-closed passes on printed-precision intervals; shared table-cell
evaluation also serves ``formulas``.
"""
import functools
import re
from typing import Any, Mapping, Sequence

from .. import grounding
from ..documents import Document
from .align import basis_compatible, detect_basis
from .claims import (
    _BARE_YEAR_RE, _CUE_SUBSTR_HINTS, _DRIFT_DISCONTINUED_PAGE_RE, _DRIFT_RECLASS_PAGE_RE,
    _DRIFT_SPLIT_RE, _FY_YEAR_RE, _MONTH_DATE_RE, _PER_SHARE_RE, _QUARTER_RE, _canon_row_key,
    _cue_conflict, _find_page_cue, _ground_cell_verbatim, _interval_gap, _is_unit_caption_label,
    _parse_col_period_and_qual, _parse_table_number, _row_multiplier, _row_unit_kind, _table_except_scope,
)
from .drift import _normalize_doc_inputs
from .hierarchy import (_label_substantive_tokens, _norm_line, _printed_ulp, _rowset_jaccard,
                        _scope_tokens, _table_render_lines, _table_scope_fingerprint, tables_to_json)
# Leg 44.2 scanner: printed-precision intervals only (disjoint = break);
# scope fingerprints gate prose/footnote binding; sign flips are presentation.
_STRIP_LEAD_TOTAL_RE = re.compile(r"(?i)^\s*(?:grand\s+|sub-?\s*)?totals?\s*[:\-]?\s*")
_BREAK_CUE_PAGE_RES = (
    ("EXPLAINED_RECLASS", _DRIFT_RECLASS_PAGE_RE),
    ("DISCONTINUED_OPS", _DRIFT_DISCONTINUED_PAGE_RE),
    ("EXPLAINED_SPLIT", _DRIFT_SPLIT_RE),
    ("EXPLAINED_RECLASS", re.compile(
        r"(?i)\bheld\s+for\s+sale\b|\bretrospectiv\w+\s+(?:applied|adjusted|recast)\b|\bre-?presented\s+to\s+conform\w*\b")),
)
_CUE_SUBSTR_HINTS.update({
    _DRIFT_RECLASS_PAGE_RE.pattern: ("reclassif", "recast"),
    _DRIFT_DISCONTINUED_PAGE_RE.pattern: ("discontinued",),
    _DRIFT_SPLIT_RE.pattern: ("split",),
    _BREAK_CUE_PAGE_RES[3][1].pattern: ("held", "retrospectiv", "presented"),
})
_MENTION_RE = re.compile(
    r"(?P<pre>\(\s*[$€£¥]?\s*-?\s*|[$€£¥]\s*|-\s*[$€£¥]?\s*)?(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?P<post>\s*(?:thousand|million|billion|trillion)s?\b|\s*[KMB]\b|\s*%|\s*(?:percent(?:age)?|basis\s+points|bps)\b)?", re.I)
def _has_mention_hint(s: str) -> bool:
    """C-speed superset check for _parse_mention (no regex backtracking)."""
    if "$" in s or "%" in s or "€" in s or "£" in s or "¥" in s:
        return True
    if "(" in s and ("," in s or "." in s):
        return True
    low = s.lower()
    return ("million" in low or "billion" in low or "thousand" in low or "trillion" in low
            or "percent" in low or "bps" in low or "basis point" in low)

_PERIOD_TOKEN_RES = (_QUARTER_RE, _MONTH_DATE_RE, _FY_YEAR_RE, _BARE_YEAR_RE)
_SCALE_WORD_MULT = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_LETTER_MULT = {"k": 1e3, "m": 1e6, "b": 1e9}
_SIG_STOP = frozenset({"the", "and", "for", "per"})
# Row-sig tokens that never discriminate one metric from another (leg47 F9):
# a prose mention must name every OTHER sig token near the figure, else the
# number belongs to a different quantity (partial label overlap != conflict).
_PROSE_GENERIC_SIG = frozenset({"total", "subtotal", "common", "stock", "share",
                                "shares", "period", "company", "grand"})

@functools.lru_cache(maxsize=8192)
def _label_disc_tokens(label: str) -> frozenset[str]:
    """Discriminating label tokens incl. short ones sig drops (e.g. R&D)."""
    return frozenset(t for t in _scope_tokens(label)
                     if t.isalpha() and t not in _SIG_STOP
                     and t not in _PERIOD_VOCAB and t not in _PROSE_GENERIC_SIG)

@functools.lru_cache(maxsize=8192)
def _stripped_total_key(label: str) -> str:
    return _canon_row_key(_STRIP_LEAD_TOTAL_RE.sub("", label or ""))[0]

def _mag_interval(lo: float, hi: float) -> tuple[float, float]:
    if lo <= 0.0 <= hi:
        return 0.0, max(abs(lo), abs(hi))
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))

def _tol_floor(tol: float, rel_tol: float, a: float, b: float) -> float:
    mag = max(abs(a), abs(b))
    return max(float(tol), float(rel_tol) * mag, 1e-9 * max(1.0, mag))

def _intervals_agree(a_lo: float, a_hi: float, b_lo: float, b_hi: float,
                     a_val: float, b_val: float, tol: float, rel_tol: float,
                     scale_pass: bool = False) -> bool:
    floor = _tol_floor(tol, rel_tol, a_val, b_val)
    if _interval_gap(a_lo, a_hi, b_lo, b_hi) <= floor:
        return True
    ma_lo, ma_hi = _mag_interval(a_lo, a_hi)
    mb_lo, mb_hi = _mag_interval(b_lo, b_hi)
    if _interval_gap(ma_lo, ma_hi, mb_lo, mb_hi) <= floor:
        return True
    if scale_pass:
        # x1000/x1e6/x1e9 presentation-scale mismatch is not a contradiction
        # (incl. sign flips); check signed and magnitude intervals both ways.
        for _alo, _ahi, _blo, _bhi in ((a_lo, a_hi, b_lo, b_hi), (ma_lo, ma_hi, mb_lo, mb_hi)):
            for f in (1e3, 1e6, 1e9):
                if _interval_gap(_alo, _ahi, _blo * f, _bhi * f) <= floor:
                    return True
                if _interval_gap(_alo * f, _ahi * f, _blo, _bhi) <= floor:
                    return True
    return False

_VALID_PERIOD_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2])-\d{2})?|q[1-4] (?:19|20)\d{2}|(?:19|20)\d{2} q[1-4])")
_PERIOD_VOCAB = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "fiscal", "year", "years", "ended", "period", "month", "months", "quarter", "annual",
    "at", "as", "of", "the", "for", "in", "on",
})
_SHARES_WORD_RE = re.compile(r"(?i)\bshares?\b")
_SHARES_CAPTION_RE = re.compile(r"(?i)\bshares?\s+(?:authorized|issued|outstanding)\b")

@functools.lru_cache(maxsize=4096)
def _col_alpha_tokens(col_key: str) -> frozenset[str]:
    """Metric (non-period) alpha tokens of a column header, e.g. salary."""
    return frozenset(t for t in _scope_tokens(col_key)
                     if len(t) >= 3 and t.isalpha() and t not in _PERIOD_VOCAB)

_PER_END_RE = re.compile(r"(?i)\bper\s*$")
_SHARE_LEAD_RE = re.compile(r"(?i)share\b")
_AFTER_SHARES_RE = re.compile(r"(?i)\s*shares?\b")
_ALNUM_TOK_RE = re.compile(r"[a-z0-9]+")

def _eval_table_cells(tbl: dict[str, Any], doc: Document,
                      _cache: dict[Any, Any] | None = None):
    """Per-row metadata + per-column cells with printed-precision intervals.

    Only strict-period columns participate (2024, q1 2024, ISO dates).
    ``_cache`` (scan-scoped) memoizes pure per-string parses across tables.
    """
    _c: dict[Any, Any] = _cache if _cache is not None else {}
    _c_get = _c.get
    _miss = object()

    def _subst(text: str) -> list[str]:
        v = _c_get(("subst", text), _miss)
        if v is _miss:
            v = _label_substantive_tokens(text); _c[("subst", text)] = v
        return v

    rows = tbl.get("rows") or ()
    cols = tbl.get("columns") or ()
    pages = tbl.get("pages") or (1,)
    default_page = int(pages[0]) if pages else 1
    tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
    except_scope = _table_except_scope(tbl)
    col_info: list[tuple[str, str, str, float | None]] = []
    col_alpha: dict[str, frozenset[str]] = {}
    for ck in cols[1:]:
        p_key, col_qual, col_mult = _parse_col_period_and_qual(ck)
        if not p_key or not _VALID_PERIOD_RE.fullmatch(p_key): continue
        col_info.append((ck, p_key, col_qual, col_mult)); col_alpha[ck] = _col_alpha_tokens(ck)
    if not col_info:
        return [], {}, [], {}
    # Percent-column sniff: % in header path, or most cells carry % suffix.
    _col_paths = tbl.get("column_paths") or ()
    percent_cols: set[str] = set()
    for _ci, ck in enumerate(cols):
        _comb = (" ".join(str(x or "") for x in (_col_paths[_ci] if _ci < len(_col_paths) else ())) + " " + ck).lower()
        if "%" in _comb or "percent" in _comb: percent_cols.add(ck)
    if rows and cols:
        for ck, _pk, _cq, _cm in col_info:
            if ck in percent_cols: continue
            _tot = _pct = 0
            for _row in rows:
                _raw = str((_row.get("values") or {}).get(ck) or "").strip()
                if _raw:
                    _tot += 1
                    if _raw[-1] == "%": _pct += 1
            if _tot >= 3 and _pct / _tot >= 0.5:
                percent_cols.add(ck)
    # Precompute column-level per-share/share-lead flags once per table.
    active_cols: list[tuple[str, str, str, float | None, bool, bool, bool]] = []
    for ck, p_key, col_qual, col_mult in col_info:
        if not p_key or col_qual == "adjustment": continue
        _ck_ps = _c_get(("pershareck", ck), _miss)
        if _ck_ps is _miss:
            _ck_ps = _PER_SHARE_RE.search(ck) is not None; _c[("pershareck", ck)] = _ck_ps
        _ck_share = _c_get(("ckshare", ck), _miss)
        if _ck_share is _miss:
            _ck_share = _SHARE_LEAD_RE.match(ck) is not None; _c[("ckshare", ck)] = _ck_share
        active_cols.append((ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, ck in percent_cols))
    metas: list[dict[str, Any]] = []
    cells: dict[tuple[int, str], dict[str, Any]] = {}
    for ri, row in enumerate(rows):
        label = str(row.get("label") or "").strip()
        _rb_key = ("rowbase", label, except_scope)
        _rb = _c_get(_rb_key, _miss)
        if _rb is _miss:
            _low_lbl = label.lower()
            row_key, _rq = _canon_row_key(label)
            _scope_lbl = _scope_tokens(label)
            sig = {t for t in _scope_lbl if len(t) >= 3 and t.isalpha() and t not in _SIG_STOP and t not in _PERIOD_VOCAB}
            _stripped_text = _STRIP_LEAD_TOTAL_RE.sub("", label)
            _subst_list = _subst(_stripped_text)
            _hint = _row_unit_kind(label, "", except_scope)
            _row_ltoks = frozenset(_scope_lbl)
            _row_ltoks_nt = frozenset(t for t in _scope_lbl if t not in ("total", "subtotal"))
            _has_share = "share" in _low_lbl or "stock" in _low_lbl or "par" in _low_lbl
            _lbl_shares_caption = _has_share and (_SHARES_CAPTION_RE.search(label) is not None)
            _lbl_shares_word = ("share" in _low_lbl) and (_SHARES_WORD_RE.search(label) is not None)
            _lbl_ends_per = _low_lbl.endswith("per") and (_PER_END_RE.search(label) is not None)
            _is_cap = _is_unit_caption_label(label)
            _basis = detect_basis(label)
            if _hint == "per_share" and _lbl_shares_caption: _hint = "unknown"
            _stripped_key = _stripped_total_key(label)
            _qual_prose = len(_subst(label)) >= 1
            _rb = (row_key, sig, len(_subst_list), _hint, _row_ltoks, _row_ltoks_nt,
                   _lbl_shares_caption, _lbl_shares_word, _lbl_ends_per, _is_cap,
                   _basis, _stripped_key, _qual_prose)
            _c[_rb_key] = _rb
        (row_key, sig, _n_subst, _hint, _row_ltoks, _row_ltoks_nt,
         _lbl_shares_caption, _lbl_shares_word, _lbl_ends_per, _is_cap,
         _basis, _stripped_key, _qual_prose) = _rb
        _row_path = row.get("row_path")
        _qual_fn = bool(_n_subst >= 2 or (_n_subst >= 1 and _row_path and len(_row_path) > 1
                    and len(_subst(" ".join(str(x or "") for x in _row_path[:-1]))) >= 1))
        _pg_no = int(row.get("page_number") or default_page)
        metas.append({"label": label, "kind": str(row.get("kind") or "data"),
                      "indent": int(row.get("indent_level") or 0),
                      "subtable": int(row.get("subtable_index") or 0), "page": _pg_no,
                      "row_key": row_key, "stripped_key": _stripped_key, "sig": sig, "basis": _basis,
                      "caption": _is_cap, "unit_hint": _hint, "qualified_prose": _qual_prose,
                      "qualified_footnote": _qual_fn})
        if _is_cap:
            continue
        _vals = row.get("values") or {}
        for ck, p_key, col_qual, col_mult, _ck_ps, _ck_share, _is_pct_col in active_cols:
            raw = str(_vals.get(ck) or "").strip()
            if _ck_ps or (_lbl_ends_per and _ck_share):
                _uk = _row_unit_kind(label, ck, except_scope)
            else:
                _uk = _hint
            if _uk == "currency" and raw and raw[-1] == "%": _uk = "percent"
            if _is_pct_col and _uk == "currency": _uk = "percent"
            if _uk == "per_share" and _lbl_shares_caption: _uk = "unknown"
            if _uk == "currency" and _lbl_shares_word: _uk = "unknown"  # shares never currency
            num = _parse_table_number(raw) if raw else None
            if num is not None:
                mult = _row_multiplier(_uk, label, col_mult, tbl_scale, except_scope)
                if _uk == "percent":
                    if col_mult is not None and col_mult <= 0.01 and abs(num) <= 1.5:
                        value, ulp = float(num * 100.0), _printed_ulp(raw, 100.0)
                    else:
                        value, ulp = float(num), _printed_ulp(raw, 1.0)
                else:
                    value, ulp = float(num * mult), _printed_ulp(raw, mult)
            else:
                value, ulp = None, 0.0
            _half = ulp * 0.5
            cells[(ri, ck)] = {"row_idx": ri, "label": label, "col_key": ck, "period_key": p_key,
                               "col_qualifier": col_qual, "raw": raw, "page": _pg_no, "num": num,
                               "value": value, "lo": (value - _half if value is not None else 0.0),
                               "hi": (value + _half if value is not None else 0.0), "ulp": ulp,
                               "unit_kind": _uk, "ltoks": _row_ltoks, "ltoks_nt": _row_ltoks_nt,
                               "basis": _basis}
    return metas, cells, col_info, col_alpha

def _total_blocks(tbl: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Block children per subtotal/total row (consumed-block aware)."""
    blocks: list[dict[str, Any]] = []
    cur: list[int] = []
    consumed: list[tuple[int, list[int], set[str]]] = []
    cur_sub: int | None = None
    for i, m in enumerate(metas):
        if cur_sub is None: cur_sub = m["subtable"]
        if m["subtable"] != cur_sub:
            cur, consumed, cur_sub = [], [], m["subtable"]
        kind = m["kind"]
        if kind == "section" or m["caption"]:
            if kind == "section":
                # Section bounds the block; consumed subtotal blocks survive
                # for a later token-gated grand total.
                cur = []
            continue
        if kind == "data":
            cur.append(i); continue
        if kind in ("subtotal", "total"):
            cand = list(cur)
            if kind == "total" and consumed:
                tot_toks = set(m["stripped_key"].split())
                # Grand total: union children of consumed blocks whose label
                # strictly covers this total's tokens (leg47: unrelated
                # consumed blocks — current-assets subtotal before a
                # liabilities grand total — must not veto the complete set;
                # bare "Total" / same-measure blocks never re-add).
                _qual = [ch for _si, ch, sub_toks in consumed if tot_toks and tot_toks < sub_toks]
                if _qual:
                    cand = [j for ch in _qual for j in ch] + cand
            deeper = [j for j in cand if metas[j]["indent"] > m["indent"]]
            if len(deeper) >= 2:
                # Direct children = shallowest deeper indent (deeper rows
                # belong to an intermediate data-row subtotal).
                shallow = min(metas[j]["indent"] for j in deeper)
                cand = [j for j in deeper if metas[j]["indent"] == shallow]
            blocks.append({"total_idx": i, "children": cand, "total_kind": kind})
            # Every totalish row closes its block for a possible later grand
            # total; consumed survives sections until the subtable ends.
            consumed.append((i, list(cur), set(m["stripped_key"].split()))); cur = []
    return blocks

def _children_sum(child_cells: list[dict[str, Any] | None],
                  total_cell: dict[str, Any],
                  mixed_level_abort: bool = False) -> dict[str, Any]:
    """Signed interval sum of same-unit children; abort on any ambiguity.

    mixed_level_abort (breaks callsites only): also abort when a child
    equals a contiguous sibling run (foreign intermediate subtotal).
    Formula verification must not abort there — its sum gate still applies.
    """
    used: list[dict[str, Any]] = []
    abort = False
    for c in child_cells:
        if c is None or c.get("num") is None or c["unit_kind"] == "unknown":
            abort = True
            continue
        if c["unit_kind"] != total_cell["unit_kind"]:
            continue
        tb = str(total_cell.get("basis") or "unknown")
        cob = str(c.get("basis") or "unknown")
        if tb != "unknown" and cob != "unknown" and not basis_compatible(tb, cob):
            abort = True
            continue
        used.append(c)
    if abort: return {"status": "abort", "used": used}
    if len(used) < 2: return {"status": "skip", "used": used}
    # Header-subtotal guard: a row whose tokens subset the following rows'
    # labels and whose value equals their sum is their subtotal — drop it.
    _toks = [c.get("ltoks_nt") or set(_scope_tokens(str(c["label"]))) for c in used]
    _drop: set[int] = set()
    for _i in range(len(used) - 1):
        if not _toks[_i]: continue
        _run: list[int] = []
        for _j in range(_i + 1, len(used)):
            if _toks[_i] < _toks[_j]: _run.append(_j)
            else: break
        if not _run: continue
        _rlo = sum(float(used[_j]["lo"]) for _j in _run); _rhi = sum(float(used[_j]["hi"]) for _j in _run)
        if _interval_gap(float(used[_i]["lo"]), float(used[_i]["hi"]), _rlo, _rhi) == 0.0:
            _drop.add(_i)
    if _drop:
        used = [c for _i, c in enumerate(used) if _i not in _drop]
        if len(used) < 2:
            return {"status": "skip", "used": used}
    # Mixed-level guard (leg47 F9): a child equal to the sum of a contiguous
    # sibling run is an intermediate subtotal of a foreign breakdown that was
    # attached to this total — pairing is unreliable, abort fail-soft.
    if mixed_level_abort:
        _plo, _phi = [0.0], [0.0]
        for _c in used:
            _plo.append(_plo[-1] + float(_c["lo"])); _phi.append(_phi[-1] + float(_c["hi"]))
        for _i, _c in enumerate(used):
            _clo, _chi = float(_c["lo"]), float(_c["hi"])
            for _a in range(_i - 1):  # contiguous runs of >=2 siblings only
                if _interval_gap(_clo, _chi, _plo[_i] - _plo[_a], _phi[_i] - _phi[_a]) == 0.0:
                    return {"status": "abort", "used": used}
            for _b in range(_i + 2, len(used)):
                if _interval_gap(_clo, _chi, _plo[_b + 1] - _plo[_i + 1],
                                 _phi[_b + 1] - _phi[_i + 1]) == 0.0:
                    return {"status": "abort", "used": used}
    lo = sum(float(c["lo"]) for c in used); hi = sum(float(c["hi"]) for c in used)
    value = sum(float(c["value"]) for c in used); ulp = sum(float(c["ulp"]) for c in used)
    return {"status": "ok", "used": used, "value": value, "lo": lo, "hi": hi, "ulp": ulp}

def _block_far_off(sum_v: float, tot_v: float) -> bool:
    """Incomplete-block ghost gate (leg47): children sum missing >35% of the
    larger side means the block lost rows (multi-section HTML parse bleed),
    not audited math — never emit as a break."""
    d = max(abs(sum_v), abs(tot_v))
    return d > 0 and abs(sum_v - tot_v) / d > 0.35

def _make_break(*, kind: str, doc_id: str, row_key: str, row_label: str, period_key: str,
                col_header: str, unit_kind: str, old: dict[str, Any], new: dict[str, Any],
                scope_key: str, fp_a: Any, fp_b: Any, evidence: list[str],
                explanation_kind: str = "", explanation_verbatim: str = "",
                children: list[dict[str, Any]] | None = None, rowset_jaccard: float | None = None,
                tol: float = 0.01, rel_tol: float = 1e-4) -> dict[str, Any]:
    gap = _interval_gap(float(old["lo"]), float(old["hi"]), float(new["lo"]), float(new["hi"]))
    half_ulp = (float(old["ulp"]) + float(new["ulp"])) / 2.0
    mag = max(abs(float(old["value"])), abs(float(new["value"])))
    explained = bool(explanation_kind)
    classification = explanation_kind if explained else kind
    _expl = {"kind": explanation_kind, "source": "nearby_cue", "verbatim": explanation_verbatim}
    rec: dict[str, Any] = {
        "kind": kind, "status": classification, "classification": classification,
        "decision": "VERIFIED" if explained else "NEEDS_REVIEW", "contradiction": not explained,
        "explained": explained, "disclosed": explained,
        "explanations": ([dict(_expl)] if explained else []), "explanation": (_expl if explained else None),
        "explanation_verbatim": explanation_verbatim, "grounded": True, "doc_id": doc_id,
        "row_key": row_key, "row_label": row_label, "period_key": period_key, "col_header": col_header,
        "unit_kind": unit_kind, "old_value": float(old["value"]), "new_value": float(new["value"]),
        "normalized_old_value": float(old["value"]), "normalized_new_value": float(new["value"]),
        "delta": float(new["value"]) - float(old["value"]),
        "abs_delta": abs(float(new["value"]) - float(old["value"])),
        "old_interval": [float(old["lo"]), float(old["hi"])], "new_interval": [float(new["lo"]), float(new["hi"])],
        "old_lo": float(old["lo"]), "old_hi": float(old["hi"]), "new_lo": float(new["lo"]), "new_hi": float(new["hi"]),
        "old_ulp": float(old["ulp"]), "new_ulp": float(new["ulp"]), "half_ulp_tol": half_ulp,
        "tolerance": max(float(tol), float(rel_tol) * mag), "interval_gap": gap,
        "materiality_usd": gap if unit_kind == "currency" else None, "rel_delta": (gap / mag) if mag > 0 else 0.0,
        "old_raw": str(old.get("raw") or ""), "new_raw": str(new.get("raw") or ""),
        "old_verbatim": str(old.get("verbatim") or ""), "new_verbatim": str(new.get("verbatim") or ""),
        "old_page_number": old.get("page"), "new_page_number": new.get("page"),
        "scope_a": scope_key, "scope_b": scope_key, "scope_compatible": True, "scope_match": True,
        "table_scope": fp_a, "scope_fingerprint_a": fp_a, "scope_fingerprint_b": fp_b,
        "scope_evidence": list(evidence), "sign_flip_only": False, "silence_score": 0.1 if explained else 1.0,
    }
    if rowset_jaccard is not None:
        rec["rowset_jaccard"] = float(rowset_jaccard)
    if children is not None:
        rec["children"] = children
    return rec

_PROSE_EV_STOP = frozenset({"the", "a", "an", "was", "were", "in", "of", "for",
                            "million", "billion", "thousand", "percent"})

def _parse_mention(seg: str, m: re.Match[str]) -> dict[str, Any] | None:
    num_s = m.group("num")
    pre = m.group("pre") or ""
    post = (m.group("post") or "").strip().lower()
    has_cur = any(ch in pre for ch in "$€£¥")
    is_paren = pre.lstrip().startswith("(")
    if not has_cur and not post and not is_paren:
        return None
    try:
        num = float(num_s.replace(",", ""))
    except ValueError:
        return None
    dec = len(num_s.split(".", 1)[1]) if "." in num_s else 0
    step = 10.0 ** (-dec)
    kind = "currency"
    if post == "%" or post.startswith("percent"):
        value, ulp, kind = num, step, "percent"
    elif post.startswith("basis") or post == "bps":
        value, ulp, kind = num / 100.0, step / 100.0, "percent"
    elif post.rstrip("s") in _SCALE_WORD_MULT:
        mult = _SCALE_WORD_MULT[post.rstrip("s")]; value, ulp = num * mult, step * mult
    elif post in _LETTER_MULT:
        if not has_cur: return None
        mult = _LETTER_MULT[post]; value, ulp = num * mult, step * mult
    elif has_cur:
        value, ulp = num, step
    elif is_paren:
        # Bare "(2)" is a footnote marker, never money; accounting
        # negatives carry grouping or decimals ("(1,250)", "(42.0)").
        if "," not in num_s and "." not in num_s:
            return None
        value, ulp = num, step
    else:
        return None
    neg = (seg[m.end():].lstrip().startswith(")") if is_paren else pre.strip().startswith("-"))
    if neg:
        value = -value
    return {"value": float(value), "lo": float(value) - ulp / 2.0,
            "hi": float(value) + ulp / 2.0, "ulp": float(ulp), "kind": kind,
            "raw": seg[m.start():m.end()], "span": m.span()}

_VETO_BEFORE_RE = re.compile(
    r"(?:\b(?:over|more\s+than|at\s+least|greater\s+than|exceed\w*|above|under|less\s+than|below)\s*[$€£¥]?\s*$"
    r"|\b(?:increased?|decreased?|grew|growth|rose|risen|fell|fallen|declined?|dropped?|change[ds]?)\b[^.;]{0,28}\b(?:by|of)\s*[$€£¥]?\s*$"
    r"|\b(?:increased?|decreased?|grew|rose|risen|fell|fallen|declined?|dropped?|up|down)\s+(?:by\s+)?[$€£¥]?\s*$"
    r"|\b(?:up|down|higher|lower)\s*[$€£¥]?\s*$"
    r"|[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*[-–—]\s*$)", re.I)
_VETO_AFTER_RE = re.compile(
    r"(?:^\s*(?:higher|lower|increase|decrease)\b|^\s*[-–—]\s*[$€£¥]?\s*\d)", re.I)

def _mention_vetoed(seg: str, m: re.Match[str]) -> bool:
    start, end = m.span()
    before = seg[max(0, start - 48):start]
    after = seg[end:end + 32]
    # Delta attached to the figure, unlike level phrasing ("increased to $950").
    return bool(_VETO_BEFORE_RE.search(before) or _VETO_AFTER_RE.search(after))

_PERIOD_ANY_RE = re.compile(
    "|".join(f"(?:{p.pattern[4:] if p.pattern.startswith('(?i)') else p.pattern})"
             for p in _PERIOD_TOKEN_RES), re.I)

def _seg_periods(seg: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for m in _PERIOD_ANY_RE.finditer(seg):
        pk, _q, _c = _parse_col_period_and_qual(m.group(0))
        if pk: out.append((m.start(), m.end(), pk))
    return out

def _nearest_period(periods: list[tuple[int, int, str]], span: tuple[int, int]) -> str:
    best_pk, best_key = "", None
    for ps, pe, pk in periods:
        key = ((span[0] - pe, 0) if pe <= span[0] else ((ps - span[1], 1) if ps >= span[1] else (0, 0)))
        if best_key is None or key < best_key:
            best_pk, best_key = pk, key
    if best_key is None or best_key[0] > 80:
        return ""
    return best_pk

def _fp_tokens(fp: dict[str, Any]) -> set[str]:
    toks = set(fp.get("heading_tokens") or []) | set(fp.get("row_tokens") or [])
    for t in fp.get("subtable_titles") or []:
        toks |= set(_scope_tokens(str(t)))
    for lab in fp.get("section_labels") or []:
        toks |= set(_scope_tokens(str(lab)))
    return toks  # heading + row + subtable-title + section tokens

def _footnote_cue_mismatch(fp_primary: dict[str, Any],
                           fp_footnote: dict[str, Any]) -> bool:
    """No-total-path guard: footnote-only scope cues not covered by the
    primary's cues mean a different scope, even when primary cues empty.
    """
    ca = set(fp_primary.get("scope_cues") or [])
    cb = set(fp_footnote.get("scope_cues") or [])
    return bool(cb and not cb.issubset(ca))

class _BreakCtx:
    """Shared mutable state + emit/view helpers for the three scan passes."""
    __slots__ = ("doc", "doc_id", "tol", "rel_tol", "tbls", "evals", "fps", "blocks_by",
                 "prim_index", "breaks", "suppressed", "checked", "suppress_subtotal", "seen",
                 "verb_cache", "lines_cache", "val_index", "toks_cache", "cue_cache",
                 "cue_index_cache", "pages_by_num")

    def __init__(self, doc: Document, doc_id: str, tol: float, rel_tol: float,
                 tbls: Sequence[dict[str, Any]], evals: list[Any], fps: list[dict[str, Any]],
                 blocks_by: list[Any], prim_index: dict[tuple[str, str, str, str], Any]) -> None:
        self.doc, self.doc_id, self.tol, self.rel_tol = doc, doc_id, float(tol), float(rel_tol)
        self.tbls, self.evals, self.fps, self.blocks_by = tbls, evals, fps, blocks_by
        self.prim_index = prim_index
        self.breaks: list[dict[str, Any]] = []; self.suppressed: list[dict[str, Any]] = []
        self.checked = {"prose_mentions": 0, "subtotal_checks": 0, "footnote_checks": 0}
        self.suppress_subtotal: set[tuple[int, int, str]] = set(); self.seen: set[tuple[Any, ...]] = set()
        self.verb_cache: dict[tuple[int, str, str], str] = {}; self.lines_cache: dict[int, list[str]] = {}
        self.val_index: dict[tuple[int, str], list[str]] = {}; self.toks_cache: dict[str, list[str]] = {}
        self.cue_cache: dict[tuple[Any, ...], str] = {}; self.cue_index_cache: dict[tuple[Any, ...], Any] = {}
        self.pages_by_num = {pg.number: pg for pg in doc.pages}

    def cell_view(self, cell: dict[str, Any]) -> dict[str, Any]:
        key = (int(cell["page"]), str(cell["label"]), str(cell["raw"]))
        verb = self.verb_cache.get(key)
        if verb is None:
            verb = _ground_cell_verbatim(
                self.doc, int(cell["page"]), str(cell["label"]), str(cell["raw"]),
                lines_cache=self.lines_cache, val_index=self.val_index,
                toks_cache=self.toks_cache, pages_by_num=self.pages_by_num) or f"{cell['label']} {cell['raw']}".strip()
            self.verb_cache[key] = verb
        return {"value": float(cell["value"]), "lo": float(cell["lo"]), "hi": float(cell["hi"]),
                "ulp": float(cell["ulp"]), "raw": str(cell["raw"]), "verbatim": verb, "page": cell["page"]}

    @staticmethod
    def sum_view(s: dict[str, Any], page: int) -> dict[str, Any]:
        verb = "; ".join(f"{c['label']} {c['raw']}" for c in s["used"])[:300]
        return {"value": float(s["value"]), "lo": float(s["lo"]), "hi": float(s["hi"]),
                "ulp": float(s["ulp"]), "raw": "sum(children)", "verbatim": verb, "page": page}

    @staticmethod
    def child_ev(s: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"row_label": c["label"], "raw_value": c["raw"], "scaled_value": float(c["value"]),
                 "interval": [float(c["lo"]), float(c["hi"])]} for c in s["used"]]

    def fn_texts(self, ti: int) -> list[str]:
        fn = self.tbls[ti].get("footnotes") or {}
        return [str(v.get("text") or "") for v in fn.values() if isinstance(v, dict)]

    def cue_cached(self, pages: Sequence[int], anchor: str = "",
                   extra_texts: Sequence[str] = ()) -> tuple[str, str]:
        # Footnote-text cues first (extra-major); page cues cache per
        # (pages, anchor, kind) so varying footnote texts never re-scan.
        for _txt in extra_texts:
            _flat = " ".join((_txt or "").split())
            for _kind, _rx in _BREAK_CUE_PAGE_RES:
                if _rx.search(_flat):
                    return _kind, _flat[:200]
        for _ki, (_kind, _rx) in enumerate(_BREAK_CUE_PAGE_RES):
            _k = (tuple(pages), anchor, _ki)
            if _k not in self.cue_cache:
                self.cue_cache[_k] = _find_page_cue(
                    self.doc, pages, _rx, anchor=anchor, lines_cache=self.lines_cache,
                    cue_index_cache=self.cue_index_cache, pages_by_num=self.pages_by_num)
            _hit = self.cue_cache[_k]
            if _hit:
                return _kind, _hit
        return "", ""

    def emit(self, rec: dict[str, Any]) -> None:
        key = (rec["kind"], rec["row_key"], rec["period_key"], rec["unit_kind"],
               rec["old_value"], rec["new_value"], rec["old_page_number"])
        if key in self.seen:
            return
        self.seen.add(key)
        self.breaks.append(rec)

    def seg_collision(self, row_key: str, period_key: str, unit_kind: str, pi: int, pj: int,
                      old_cell: dict[str, Any], s: dict[str, Any]) -> None:
        self.suppressed.append({
            "kind": "FOOTNOTE_ROLLUP_BREAK", "status": "SEGMENT_COLLISION", "reason": "scope_cue_conflict",
            "row_key": row_key, "period_key": period_key, "unit_kind": unit_kind, "doc_id": self.doc_id,
            "scope_a": self.fps[pi].get("scope_cues"), "scope_b": self.fps[pj].get("scope_cues"),
            "scope_fingerprint_a": self.fps[pi], "scope_fingerprint_b": self.fps[pj],
            "old_value": float(old_cell["value"]), "new_value": float(s["value"]),
            "old_interval": [float(old_cell["lo"]), float(old_cell["hi"])],
            "new_interval": [float(s["lo"]), float(s["hi"])]})

def _footnote_rollup_pass(ctx: _BreakCtx) -> None:
    tbls, evals, blocks_by, fps = ctx.tbls, ctx.evals, ctx.blocks_by, ctx.fps
    doc_id, tol, rel_tol, checked = ctx.doc_id, ctx.tol, ctx.rel_tol, ctx.checked
    suppressed, suppress_subtotal, _prim_index = ctx.suppressed, ctx.suppress_subtotal, ctx.prim_index
    _cell_view, _sum_view, _child_ev = ctx.cell_view, ctx.sum_view, ctx.child_ev
    _fn_texts, _cue_cached, _emit, _seg_collision = ctx.fn_texts, ctx.cue_cached, ctx.emit, ctx.seg_collision

    # --- 3. Footnote rollup (first: classifies its own totals) ---
    for j, tbl in enumerate(tbls):
        metas, cells, col_info, _col_alpha_j = evals[j]
        for blk in blocks_by[j]:
            if len(blk["children"]) < 2: continue
            ti = int(blk["total_idx"]); rm = metas[ti]
            if not rm["qualified_footnote"] or not rm["stripped_key"]: continue
            for ck, p_key, col_qual, _cm in col_info:
                tot = cells.get((ti, ck))
                if tot is None or tot.get("num") is None or tot["unit_kind"] != "currency": continue
                s = _children_sum([cells.get((ci, ck)) for ci in blk["children"]], tot,
                                  mixed_level_abort=True)
                if s["status"] != "ok": continue
                _cands = [(i2, c2) for i2, c2 in _prim_index.get(
                    (rm["stripped_key"], p_key, col_qual, tot["unit_kind"]), ()) if i2 != j]
                if not _cands: continue
                _agreeing = next(((i2, c2) for i2, c2 in _cands
                                  if _intervals_agree(tot["lo"], tot["hi"], c2["lo"], c2["hi"],
                                                       float(tot["value"]), float(c2["value"]),
                                                       tol, rel_tol, scale_pass=True)), None)
                if _agreeing is not None:
                    pi, pcell = _agreeing
                elif len(_cands) == 1:
                    pi, pcell = _cands[0]
                else:
                    suppressed.append({
                        "kind": "FOOTNOTE_ROLLUP_BREAK", "status": "AMBIGUOUS_PRIMARY",
                        "reason": "multiple_primary_candidates_no_agreement", "row_key": rm["row_key"],
                        "period_key": p_key, "unit_kind": tot["unit_kind"], "doc_id": doc_id,
                        "candidates": [{"table_index": i2, "value": float(c2["value"]),
                                        "interval": [float(c2["lo"]), float(c2["hi"])], "fingerprint": fps[i2]}
                                       for i2, c2 in _cands]})
                    continue
                checked["footnote_checks"] += 1
                own_agrees = _intervals_agree(tot["lo"], tot["hi"], pcell["lo"], pcell["hi"],
                                               float(tot["value"]), float(pcell["value"]), tol, rel_tol, scale_pass=True)
                details_agree = _intervals_agree(s["lo"], s["hi"], pcell["lo"], pcell["hi"],
                                                  float(s["value"]), float(pcell["value"]), tol, rel_tol, scale_pass=True)
                # Own-total disagrees + cue conflict -> collision; details
                # agreeing with primary -> no break either way.
                if not own_agrees and _cue_conflict(fps[pi], fps[j]):
                    _seg_collision(rm["row_key"], p_key, tot["unit_kind"], pi, j, pcell, s)
                    continue
                if details_agree:
                    continue
                if _block_far_off(float(s["value"]), float(pcell["value"])):
                    continue  # incomplete breakdown block, ghost suspect
                if own_agrees:
                    suppress_subtotal.add((j, ti, ck))
                ek, ev = _cue_cached([int(tot["page"])], anchor=rm["label"], extra_texts=_fn_texts(j) + _fn_texts(pi))
                _ev = [f"stripped_label_match:{rm['stripped_key']}", f"period_match:{p_key}",
                       f"unit_match:{tot['unit_kind']}"]
                if own_agrees:
                    _ev.append("breakdown_total_agrees_with_primary")
                rec = _make_break(
                    kind="FOOTNOTE_ROLLUP_BREAK", doc_id=doc_id, row_key=rm["row_key"],
                    row_label=rm["label"], period_key=p_key, col_header=str(pcell["col_key"]),
                    unit_kind=tot["unit_kind"], old=_cell_view(pcell), new=_sum_view(s, int(tot["page"])),
                    scope_key=f"{rm['stripped_key']}|{p_key}|{tot['unit_kind']}", fp_a=fps[pi], fp_b=fps[j],
                    evidence=_ev, explanation_kind=ek, explanation_verbatim=ev, children=_child_ev(s),
                    rowset_jaccard=_rowset_jaccard(fps[pi].get("row_labels") or [], fps[j].get("row_labels") or []),
                    tol=tol, rel_tol=rel_tol)
                rec["primary_interval"] = rec["old_interval"]; rec["breakdown_interval"] = rec["new_interval"]
                rec["primary_verbatim"] = rec["old_verbatim"]
                _emit(rec)
        # Breakdown table with no total row: heading/section-matched totals.
        if blocks_by[j]:
            continue
        data_rows = [i for i, m in enumerate(metas) if m["kind"] == "data" and not m["caption"]]
        if len(data_rows) < 2:
            continue
        cand_keys: dict[str, str] = {}
        for lab in fps[j].get("section_labels") or []:
            cand_keys[_stripped_total_key(str(lab))] = f"section_match:{lab}"
        if len(fps[j].get("heading_tokens") or []) <= 8:
            htoks = set(fps[j].get("heading_tokens") or [])
            for i2 in range(len(tbls)):
                if i2 == j: continue
                for m2 in evals[i2][0]:
                    k2 = m2["stripped_key"]
                    if k2 and set(k2.split()) <= htoks:
                        cand_keys.setdefault(k2, f"heading_match:{fps[j].get('heading')}")
        for stripped, ev_tag in cand_keys.items():
            if not stripped:
                continue
            # Earliest qualified primary row with this stripped label.
            prim_any = next(((i2, ri2) for i2 in range(len(tbls)) if i2 != j
                             for ri2, m2 in enumerate(evals[i2][0])
                             if m2["stripped_key"] == stripped and m2["qualified_footnote"]), None)
            if prim_any is None:
                continue
            pi, pri = prim_any
            _pm, pcells, pcol_info, _ca_p = evals[pi]
            for ck_p, p_key, col_qual, _cm in pcol_info:
                pcell = pcells.get((pri, ck_p))
                if pcell is None or pcell.get("num") is None or pcell["unit_kind"] != "currency":
                    continue
                ck_j = next((c for c, pk2, q2, _c2 in col_info
                             if pk2 == p_key and q2 == col_qual), None)
                if ck_j is None:
                    continue
                child_cells = [cells.get((ci, ck_j)) for ci in data_rows]
                s = _children_sum(child_cells, pcell, mixed_level_abort=True)
                if s["status"] != "ok":
                    continue
                if _cue_conflict(fps[pi], fps[j]) or _footnote_cue_mismatch(fps[pi], fps[j]):
                    _seg_collision(stripped, p_key, pcell["unit_kind"], pi, j, pcell, s)
                    continue
                checked["footnote_checks"] += 1
                if _intervals_agree(s["lo"], s["hi"], pcell["lo"], pcell["hi"],
                                     float(s["value"]), float(pcell["value"]), tol, rel_tol,
                                     scale_pass=True):
                    continue
                if _block_far_off(float(s["value"]), float(pcell["value"])):
                    continue  # incomplete breakdown block, ghost suspect
                ek, ev = _cue_cached( [int(pcell["page"])],
                                         anchor=str(pcell["label"]),
                                         extra_texts=_fn_texts(j) + _fn_texts(pi))
                rec = _make_break(
                    kind="FOOTNOTE_ROLLUP_BREAK", doc_id=doc_id, row_key=stripped,
                    row_label=str(pcell["label"]), period_key=p_key, col_header=str(pcell["col_key"]),
                    unit_kind=pcell["unit_kind"], old=_cell_view(pcell),
                    new={"value": float(s["value"]), "lo": float(s["lo"]), "hi": float(s["hi"]),
                         "ulp": float(s["ulp"]), "raw": "sum(breakdown rows)",
                         "verbatim": "; ".join(f"{c['label']} {c['raw']}" for c in s["used"])[:300],
                         "page": int(pcell["page"])},
                    scope_key=f"{stripped}|{p_key}|{pcell['unit_kind']}", fp_a=fps[pi], fp_b=fps[j],
                    evidence=[ev_tag, f"period_match:{p_key}", f"unit_match:{pcell['unit_kind']}"],
                    explanation_kind=ek, explanation_verbatim=ev, children=_child_ev(s),
                    rowset_jaccard=_rowset_jaccard(fps[pi].get("row_labels") or [], fps[j].get("row_labels") or []),
                    tol=tol, rel_tol=rel_tol)
                rec["primary_interval"] = rec["old_interval"]; rec["breakdown_interval"] = rec["new_interval"]
                rec["primary_verbatim"] = rec["old_verbatim"]
                _emit(rec)

def _subtotal_math_pass(ctx: _BreakCtx) -> None:
    tbls, evals, blocks_by, fps = ctx.tbls, ctx.evals, ctx.blocks_by, ctx.fps
    doc_id, tol, rel_tol, checked = ctx.doc_id, ctx.tol, ctx.rel_tol, ctx.checked
    suppress_subtotal = ctx.suppress_subtotal
    _cell_view, _sum_view, _child_ev = ctx.cell_view, ctx.sum_view, ctx.child_ev
    _fn_texts, _cue_cached, _emit = ctx.fn_texts, ctx.cue_cached, ctx.emit

    # --- 2. Subtotal math inside each hierarchical table ---
    for j, tbl in enumerate(tbls):
        metas, cells, col_info, _col_alpha_j = evals[j]
        for blk in blocks_by[j]:
            if len(blk["children"]) < 2: continue
            ti = int(blk["total_idx"]); rm = metas[ti]
            for ck, p_key, col_qual, _cm in col_info:
                if (j, ti, ck) in suppress_subtotal: continue
                tot = cells.get((ti, ck))
                if tot is None or tot.get("num") is None or tot["unit_kind"] != "currency":
                    continue  # non-currency totals do not roll up additively
                s = _children_sum([cells.get((ci, ck)) for ci in blk["children"]], tot,
                                  mixed_level_abort=True)
                if s["status"] != "ok":
                    continue
                checked["subtotal_checks"] += 1
                if _intervals_agree(s["lo"], s["hi"], tot["lo"], tot["hi"],
                                     float(s["value"]), float(tot["value"]), tol, rel_tol):
                    continue
                if _block_far_off(float(s["value"]), float(tot["value"])):
                    continue  # incomplete block (lost children), ghost suspect
                ek, ev = _cue_cached( [int(tot["page"])], anchor=rm["label"],
                                         extra_texts=_fn_texts(j))
                rec = _make_break(
                    kind="SUBTOTAL_MATH_BREAK", doc_id=doc_id, row_key=rm["row_key"], row_label=rm["label"],
                    period_key=p_key, col_header=ck, unit_kind=tot["unit_kind"], old=_cell_view(tot),
                    new=_sum_view(s, int(tot["page"])),
                    scope_key=f"table:{j}|{rm['stripped_key']}|{p_key}|{tot['unit_kind']}", fp_a=fps[j], fp_b=fps[j],
                    evidence=[f"same_table:{j}", f"children:{len(s['used'])}"], explanation_kind=ek,
                    explanation_verbatim=ev, children=_child_ev(s), tol=tol, rel_tol=rel_tol)
                rec["reported_interval"] = rec["old_interval"]; rec["children_interval"] = rec["new_interval"]
                rec["reported_value"] = rec["old_value"]; rec["children_sum"] = rec["new_value"]
                _emit(rec)

def _prose_row_index(evals: Any, tbls: Any) -> tuple[dict[str, list[tuple[int, int]]], set[str], int]:
    row_index: dict[str, list[tuple[int, int]]] = {}
    _n_qualified_rows = 0
    for j in range(len(tbls)):
        for ri, rm in enumerate(evals[j][0]):
            if rm["caption"] or not rm["sig"] or not rm["qualified_prose"]: continue
            _n_qualified_rows += 1
            for tok in rm["sig"]:
                row_index.setdefault(tok, []).append((j, ri))
    _row_index_keys = set(row_index)
    # Generic-token ceiling: ties of doc-wide shared tokens are noise.
    _df_thresh = max(3, int(0.04 * _n_qualified_rows))
    return row_index, _row_index_keys, _df_thresh


def _prose_page_contains_norm(pg_obj: Any, needle: str, norm_pages_text: dict[int, str], norm_pages_blks: dict[int, str]) -> bool:
    if not needle:
        return False
    pt = norm_pages_text.get(pg_obj.number)
    if pt is None:
        pt = grounding._norm_page_text(pg_obj); norm_pages_text[pg_obj.number] = pt
    if needle in pt:
        return True
    pb = norm_pages_blks.get(pg_obj.number)
    if pb is None:
        pb = grounding._norm_blocks_text(pg_obj); norm_pages_blks[pg_obj.number] = pb
    return bool(pb) and needle in pb


def _prose_page_joined(doc: Any, pg: Any, boxes_by_page_all: dict[int, Any], get_render_set: Any) -> str:
    from statistics import median as _median
    _pg_text = pg.text or ""
    if doc.format == "HTML" and _pg_text and not _has_mention_hint(_pg_text):
        return ""
    raw_lines: list[str] | None = None
    joined = ""
    if pg.blocks:
        # Exclude table-interior and large-font heading blocks (heading
        # tokens must not leak into scope-evidence segments).
        pboxes = boxes_by_page_all.get(pg.number)
        if pboxes:
            body_blocks = []
            for b in pg.blocks:
                if not b.text.strip():
                    continue
                _bb = b.bbox; _mx2, _my2 = _bb[0] + _bb[2], _bb[1] + _bb[3]
                if not any(x0 <= _mx2 <= x1 and y0 <= _my2 <= y1 for x0, y0, x1, y1 in pboxes):
                    body_blocks.append(b)
        else:
            body_blocks = [b for b in pg.blocks if b.text.strip()]
        if body_blocks:
            fss = [b.font_size for b in body_blocks if b.font_size]
            prose_blocks = body_blocks
            if fss and max(fss) >= min(fss) * 1.35:
                _cut_fs = (_median(fss) if len(fss) >= 6 else min(fss)) * 1.35
                prose_blocks = [b for b in body_blocks
                                if not (b.font_size and b.font_size >= _cut_fs and len(b.text.split()) <= 14)]
            prose_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
            joined = " ".join((" ".join(t.split()) if ("\n" in t or "\t" in t or "  " in t) else t.strip())
                              for b in prose_blocks for t in (b.text,))
    if not joined:
        raw_lines = [ln for ln in _pg_text.splitlines() if ln.strip()]
        rs = get_render_set()
        lines = [ln for ln in raw_lines if _norm_line(ln) not in rs]
        joined = " ".join(" ".join(lines).split())
    return joined


def _prose_parse_mentions(seg: str) -> tuple[list[Any], dict[str, list[tuple[int, int]]]]:
    _same_unit_spans: dict[str, list[tuple[int, int]]] = {}
    _parsed_mentions: list[tuple[Any, dict[str, Any], str]] = []
    for _mm in _MENTION_RE.finditer(seg):
        _pm2 = _parse_mention(seg, _mm)
        if _pm2 is None or _mention_vetoed(seg, _mm):
            continue
        if _pm2["kind"] == "percent":
            _u2 = "percent"
        else:
            _afterx = seg[_mm.end():_mm.end() + 48]; _beforex = seg[max(0, _mm.start() - 48):_mm.start()]
            _al, _bl = _afterx.lower(), _beforex.lower()
            if (("per" in _al or "eps" in _al) and _PER_SHARE_RE.search(_afterx)) or (
                    ("per" in _bl or "eps" in _bl) and _PER_SHARE_RE.search(_beforex)):
                _u2 = "per_share"
            elif "share" in _al and _AFTER_SHARES_RE.match(_afterx):
                _u2 = "shares"
            else:
                _u2 = "currency"
        _parsed_mentions.append((_mm, _pm2, _u2))
        _same_unit_spans.setdefault(_u2, []).append(_mm.span())
    return _parsed_mentions, _same_unit_spans


def _prose_ref_pool(seg: str, evals: Any, row_index: dict[str, Any], row_index_keys: set[str], _df_thresh: int) -> Any:
    seg_toks = set(_scope_tokens(seg))
    if not (seg_toks & row_index_keys):
        return None
    _seg_refs: set[tuple[int, int]] = set()
    _seg_refs_generic: set[tuple[int, int]] = set()
    for _tok in seg_toks:
        if len(_tok) < 3: continue
        _refs_tok = row_index.get(_tok, ())
        (_seg_refs if len(_refs_tok) <= _df_thresh else _seg_refs_generic).update(_refs_tok)
    _ref_pool: dict[tuple[int, int], set[str]] = {}
    _ref_pool_generic: dict[tuple[int, int], set[str]] = {}
    for _ref in _seg_refs:
        _rm0 = evals[_ref[0]][0][_ref[1]]
        _m0 = _rm0["sig"] & seg_toks
        if _m0 and (len(_m0) * 2 >= len(_rm0["sig"]) or _rm0.get("unit_hint") == "per_share"):
            _ref_pool[_ref] = _m0
    for _ref in _seg_refs_generic:
        _rm0 = evals[_ref[0]][0][_ref[1]]
        if _rm0.get("unit_hint") == "per_share":
            _ref_pool_generic[_ref] = _rm0["sig"] & seg_toks
    _ref_pool_items = list(_ref_pool.items())
    _ref_pool_generic_items = list(_ref_pool_generic.items())
    return seg_toks, _ref_pool_items, _ref_pool_generic_items


def _prose_tok_spans(tok: str, seg_low: str, span_cache: dict[str, Any], holder: dict[str, Any]) -> Any:
    v = span_cache.get(tok)
    if v is None:
        if holder["word_spans"] is None:
            holder["word_spans"] = {}
            for mm in _ALNUM_TOK_RE.finditer(seg_low):
                # Hyphen-compound parts ("non-cash") are modifiers, not the
                # standalone token ("cash") — never span-match them (leg47 F9).
                _s0, _e0 = mm.span()
                if (_s0 > 0 and seg_low[_s0 - 1] == "-") or (_e0 < len(seg_low) and seg_low[_e0] == "-"):
                    continue
                holder["word_spans"].setdefault(mm.group(0), []).append(mm.span())
        v1, v2 = holder["word_spans"].get(tok), holder["word_spans"].get(tok + "s")
        v = (v1 + v2) if (v1 and v2) else (v1 or v2 or ())
        span_cache[tok] = v
    return v


def _prose_render_set(tbls: Any, holder: dict[str, Any]) -> set[str]:
    if holder["set"] is None:
        holder["set"] = set().union(*(_table_render_lines(t) for t in tbls))
    return holder["set"]


def _prose_boxes_by_page(tbls: Any) -> dict[int, list[tuple[float, float, float, float]]]:
    boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for t in tbls:
        for pk, bb in (t.get("bboxes_by_page") or {}).items():
            if bb and len(bb) == 4:
                boxes.setdefault(int(pk), []).append((
                    (float(bb[0]) - 2.0) * 2.0, (float(bb[1]) - 2.0) * 2.0, (float(bb[2]) + 2.0) * 2.0, (float(bb[3]) + 2.0) * 2.0))
    return boxes


def _prose_conflict_pass(ctx: _BreakCtx) -> None:
    doc, doc_id, tol, rel_tol = ctx.doc, ctx.doc_id, ctx.tol, ctx.rel_tol
    tbls, evals, fps, checked, suppressed = ctx.tbls, ctx.evals, ctx.fps, ctx.checked, ctx.suppressed
    _cell_view, _fn_texts, _cue_cached, _emit = ctx.cell_view, ctx.fn_texts, ctx.cue_cached, ctx.emit

    # --- 1. Table vs prose ---
    _render_holder: dict[str, Any] = {"set": None}

    def _get_render_set() -> set[str]:
        return _prose_render_set(tbls, _render_holder)

    row_index, _row_index_keys, _df_thresh = _prose_row_index(evals, tbls)
    norm_pages_text: dict[int, str] = {}
    norm_pages_blks: dict[int, str] = {}

    def _page_contains_norm(pg_obj: Any, needle: str) -> bool:
        return _prose_page_contains_norm(pg_obj, needle, norm_pages_text, norm_pages_blks)

    _norm_lines_cache: dict[int, Any] = {}
    _DIGIT_RE = re.compile(r"\d")
    boxes_by_page_all = _prose_boxes_by_page(tbls)

    from statistics import median as _median
    for pg in doc.pages:
        if getattr(pg, "sparse", False):
            continue
        _pg_text = pg.text or ""
        raw_lines: list[str] | None = None  # per-page lazy grounding lines
        joined = _prose_page_joined(doc, pg, boxes_by_page_all, _get_render_set)
        if not joined or not _has_mention_hint(joined):
            continue
        _segs = joined.replace(";", "\n").replace(". ", "\n").split("\n")
        for seg in _segs:
            seg = seg.strip()
            if len(seg) <= 3 or not _has_mention_hint(seg): continue
            _parsed_mentions, _same_unit_spans = _prose_parse_mentions(seg)
            if not _parsed_mentions:
                continue
            _pool_data = _prose_ref_pool(seg, evals, row_index, _row_index_keys, _df_thresh)
            if _pool_data is None:
                continue
            seg_toks, _ref_pool_items, _ref_pool_generic_items = _pool_data
            if not _ref_pool_items and not (_ref_pool_generic_items
                    and ("eps" in seg_toks or _PER_SHARE_RE.search(seg) is not None)):
                continue
            seg_grounded: bool | None = None  # lazy: only for bound mentions
            seg_low = seg.lower()
            _span_cache: dict[str, list[tuple[int, int]]] = {}

            _ws_holder: dict[str, Any] = {"word_spans": None}
            _tok_spans = lambda tok: _prose_tok_spans(tok, seg_low, _span_cache, _ws_holder)

            periods = _seg_periods(seg)
            for m, pm, unit in _parsed_mentions:
                # Label tie: best (recall, matched, label size) group wins.
                _near_cache: dict[str, bool] = {}
                _m_start = m.start()
                _m_end = m.end()

                def _tok_near(tok: str) -> bool:
                    hit = _near_cache.get(tok)
                    if hit is not None:
                        return hit
                    # Before: <=60 chars back; after (figure-first): <=15.
                    _ok = any(((_m_start - _e0) <= 60 if _e0 <= _m_start
                               else ((_s0 - _m_end) <= 15 if _s0 >= _m_end else True))
                              for _s0, _e0 in _tok_spans(tok))
                    _near_cache[tok] = _ok
                    return _ok

                cand_rows: dict[tuple[int, int], tuple[tuple[float, int, int], set[str]]] = {}
                _aug_ok = unit == "per_share" and (
                    "eps" in seg_toks or _PER_SHARE_RE.search(seg) is not None)
                # Generic refs bind only via per-share augmentation (DF gate
                # would reject every other tie they produce anyway).
                _pool_iter = _ref_pool_items
                if _aug_ok and _ref_pool_generic_items:
                    _pool_iter = _ref_pool_items + _ref_pool_generic_items
                for ref, matched in _pool_iter:
                        rm = evals[ref[0]][0][ref[1]]
                        _aug = _aug_ok and rm.get("unit_hint") == "per_share"
                        if _aug:
                            matched = set(rm["sig"])
                        if not matched:
                            continue
                        recall = len(matched) / max(1, len(rm["sig"]))
                        if ((len(rm["sig"]) >= 2 and recall < 1.0
                             and not any(len(t) >= 5 for t in matched))  # short-only tie
                                or (not _aug and recall < 0.5)):
                            continue
                        if not _aug:
                            matched = {t for t in matched if _tok_near(t)}  # near-figure only
                        if not matched:
                            continue
                        recall = len(matched) / max(1, len(rm["sig"]))
                        if recall < 0.5:
                            continue
                        if not _aug:
                            _disc = rm["sig"] - _PROSE_GENERIC_SIG
                            if _disc and not _disc <= matched:
                                continue  # F9: discriminating label tokens absent near figure
                            _ldisc = _label_disc_tokens(str(rm["label"]))
                            if _ldisc and not _ldisc <= seg_toks:
                                continue  # F9: full label (incl. R&D shorts) absent from prose
                        if min(len(row_index.get(t, ())) for t in matched) > _df_thresh:
                            continue  # doc-wide generic tokens only
                        # Matched-count first so scope evidence arbitrates ties.
                        score = (len(matched), recall, len(rm["sig"]))
                        cand_rows[ref] = (score, matched)
                if not cand_rows:
                    continue
                top_matched = max(v[0][0] for v in cand_rows.values())
                top_refs = [r for r, v in cand_rows.items() if v[0][0] == top_matched]
                bound_period = _nearest_period(periods, pm["span"])
                _spans_u = _same_unit_spans.get(unit, [])
                if len(periods) >= 2 and len(_spans_u) >= 2:
                    # Respectively-lists bind positionally, never by guessing.
                    _distinct_p = len({pk for _s, _e, pk in periods}) == len(periods)
                    _after_all = periods[0][0] >= _spans_u[-1][1]
                    _before_all = periods[-1][1] <= _spans_u[0][0]
                    if _distinct_p and (_after_all or _before_all):
                        if len(periods) == len(_spans_u):
                            bound_period = periods[sorted(_spans_u).index(pm["span"])][2]
                        else:
                            continue
                cand_cells: list[tuple[int, dict[str, Any]]] = []
                for (j, ri) in top_refs:
                    _metas, cells_j, col_info_j, col_alpha_j = evals[j]
                    for ck2, p_key2, _q2, _cm2 in col_info_j:
                        cell = cells_j.get((ri, ck2))
                        if cell is None or cell.get("num") is None: continue
                        if cell["unit_kind"] != unit: continue
                        if bound_period and cell["period_key"] != bound_period: continue
                        _calpha = col_alpha_j.get(ck2) or frozenset()
                        if _calpha and not (_calpha & seg_toks): continue  # mention must name the metric
                        cand_cells.append((j, cell))
                if len(tbls) >= 2 and cand_cells:
                    # Single-token stubs need distinctive scope evidence.
                    _filtered: list[tuple[int, dict[str, Any]]] = []
                    for _j2, _c2 in cand_cells:
                        _rm2 = evals[_j2][0][int(_c2["row_idx"])]
                        if len(_rm2["sig"]) != 1:
                            _filtered.append((_j2, _c2))
                            continue
                        _ev2 = {t for t in (seg_toks & _fp_tokens(fps[_j2]))
                                - _rm2["sig"] - _PROSE_EV_STOP
                                if len(t) >= 4 and not t.isdigit()}
                        if len(_ev2) >= 2:  # F9: stub rows need >=2 scope tokens
                            _filtered.append((_j2, _c2))
                    cand_cells = _filtered
                if bound_period == "" and len({c["period_key"] for _j, c in cand_cells}) != 1:
                    continue
                if not cand_cells:
                    continue
                # Fast-path agreement BEFORE page grounding: ~95% match.
                mint = {"value": pm["value"], "lo": pm["lo"], "hi": pm["hi"], "ulp": pm["ulp"]}
                if any(_intervals_agree(mint["lo"], mint["hi"], c["lo"], c["hi"], mint["value"],
                                         float(c["value"]), tol, rel_tol, scale_pass=True)
                       for _j, c in cand_cells):
                    checked["prose_mentions"] += 1
                    continue
                # Lazy grounding: only conflicting mentions get normalized.
                if seg_grounded is None:
                    seg_grounded = True if (_pg_text and seg in _pg_text) else _page_contains_norm(
                        pg, grounding.normalize_text_for_matching(seg))
                if seg_grounded:
                    seg_verbatim = seg[:240]
                else:
                    raw_norm = grounding.normalize_text_for_matching(pm["raw"])
                    if not _page_contains_norm(pg, raw_norm):
                        continue
                    if raw_lines is None:
                        raw_lines = [ln for ln in (pg.text or "").splitlines() if ln.strip()]
                    # Incremental: normalize digit-bearing lines on demand.
                    _entry = _norm_lines_cache.setdefault(pg.number, [[], 0])
                    _pairs, _nidx = _entry; seg_verbatim = seg[:240]
                    for _ln2, _nln2 in _pairs:
                        if raw_norm in _nln2:
                            seg_verbatim = _ln2.strip()[:240]
                            break
                    else:
                        while _nidx < len(raw_lines):
                            _ln2 = raw_lines[_nidx]
                            _nidx += 1
                            if _DIGIT_RE.search(_ln2):
                                _nln2 = grounding.normalize_text_for_matching(_ln2)
                                _pairs.append((_ln2, _nln2))
                                if raw_norm in _nln2:
                                    seg_verbatim = _ln2.strip()[:240]
                                    break
                        _entry[1] = _nidx
                checked["prose_mentions"] += 1
                cand_tables = sorted({j for j, _c in cand_cells})
                common_overlap = (max(float(c["lo"]) for _j, c in cand_cells)
                                  <= min(float(c["hi"]) for _j, c in cand_cells))
                chosen: tuple[int, dict[str, Any]] | None = None
                scope_evidence: list[str] = []
                if len(cand_tables) == 1 or common_overlap:
                    chosen = min(cand_cells, key=lambda jc: (jc[0], int(jc[1]["row_idx"]), str(jc[1]["col_key"])))
                    scope_evidence = [f"label_match:{chosen[1]['label']}"]
                else:
                    fp_toks = {j: _fp_tokens(fps[j]) for j in cand_tables}
                    shared = set.intersection(*fp_toks.values()) if fp_toks else set()
                    label_toks = set().union(*(evals[j0][0][ri0]["sig"] for j0, ri0 in top_refs))
                    ev_scores: dict[int, set[str]] = {}
                    for j0 in cand_tables:
                        ev_scores[j0] = {t for t in (seg_toks & fp_toks[j0]) - shared - label_toks
                                         if len(t) >= 4 and not t.isdigit() and t not in _PROSE_EV_STOP}
                    best_ev = max((len(v) for v in ev_scores.values()), default=0)
                    winners = [j0 for j0, v in ev_scores.items() if len(v) == best_ev]
                    if best_ev >= 1 and len(winners) == 1:
                        wj = winners[0]
                        chosen = min((jc for jc in cand_cells if jc[0] == wj),
                                     key=lambda jc: (int(jc[1]["row_idx"]), str(jc[1]["col_key"])))
                        scope_evidence = [f"label_match:{chosen[1]['label']}",
                                          f"scope_tokens:{sorted(ev_scores[wj])}"]
                    else:
                        suppressed.append({
                            "kind": "TABLE_PROSE_CONFLICT", "status": "SEGMENT_COLLISION", "reason": "ambiguous_scope",
                            "row_key": evals[top_refs[0][0]][0][top_refs[0][1]]["row_key"],
                            "period_key": str(cand_cells[0][1]["period_key"]), "unit_kind": unit, "doc_id": doc_id,
                            "prose_value": mint["value"], "prose_interval": [mint["lo"], mint["hi"]],
                            "prose_verbatim": seg[:240], "page_number": pg.number,
                            "candidates": [{"table_index": j0, "value": float(c0["value"]),
                                            "interval": [float(c0["lo"]), float(c0["hi"])], "fingerprint": fps[j0]}
                                           for j0, c0 in cand_cells]})
                        continue
                assert chosen is not None
                cj, ccell = chosen
                rm_c = evals[cj][0][int(ccell["row_idx"])]
                ek, ev = _cue_cached([pg.number], anchor=seg[:40], extra_texts=_fn_texts(cj))
                rec = _make_break(
                    kind="TABLE_PROSE_CONFLICT", doc_id=doc_id, row_key=rm_c["row_key"],
                    row_label=str(ccell["label"]), period_key=str(ccell["period_key"]),
                    col_header=str(ccell["col_key"]), unit_kind=unit, old=_cell_view(ccell),
                    new={"value": mint["value"], "lo": mint["lo"], "hi": mint["hi"], "ulp": mint["ulp"],
                         "raw": pm["raw"], "verbatim": seg_verbatim, "page": pg.number},
                    scope_key=f"{rm_c['row_key']}|{ccell['period_key']}|{unit}", fp_a=fps[cj],
                    fp_b={"page_number": pg.number, "segment_tokens": sorted(seg_toks)},
                    evidence=scope_evidence + [f"period:{ccell['period_key']}"],
                    explanation_kind=ek, explanation_verbatim=ev, tol=tol, rel_tol=rel_tol)
                rec["table_interval"] = rec["old_interval"]; rec["prose_interval"] = rec["new_interval"]
                rec["table_value"] = rec["old_value"]; rec["prose_value"] = rec["new_value"]
                rec["table_verbatim"] = rec["old_verbatim"]; rec["prose_verbatim"] = rec["new_verbatim"]
                _emit(rec)

def scan_internal_breaks(
    doc: Document,
    doc_id: str = "doc_0",
    *,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    tbls: Sequence[dict[str, Any]] | None = None,
    _eval_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Zero-query intra-filing break scan for one filing at $0.

    Three fail-closed passes on printed-precision intervals (footnote
    rollup, subtotal math, table-vs-prose); a break fires only when
    half-ULP intervals are disjoint beyond the tolerance floor. Disclosed
    nearby cues tag records ``EXPLAINED_*`` (contradiction=False).
    """
    doc_id = str(doc_id or "doc_0")
    if tbls is None:
        tbls = tables_to_json(doc)
    _pages_by_num = {p.number: p for p in doc.pages}
    _boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for _t in tbls:
        for _pk, _bb in (_t.get("bboxes_by_page") or {}).items():
            if _bb and len(_bb) == 4:
                _boxes_by_page.setdefault(int(_pk), []).append((float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])))
    _ecache: dict[Any, Any] = _eval_cache if _eval_cache is not None else {}
    evals = [_eval_table_cells(t, doc, _ecache) for t in tbls]
    fps = [_table_scope_fingerprint(t, doc, i, boxes_by_page=_boxes_by_page,
                                    pages_by_num=_pages_by_num) if evals[i][2] else {}
           for i, t in enumerate(tbls)]
    blocks_by = [_total_blocks(t, evals[i][0]) if evals[i][2] else [] for i, t in enumerate(tbls)]
    # Primary-cell index for footnote matching: qualified rows only,
    # earliest table first per (stripped label, period, qualifier, unit).
    _prim_index: dict[tuple[str, str, str, str], list[tuple[int, dict[str, Any]]]] = {}
    for _i in range(len(tbls)):
        _metas_i, _cells_i, _col_info_i, _ca_i = evals[_i]
        for _ri, _rm in enumerate(_metas_i):
            if not _rm["qualified_footnote"] or not _rm["stripped_key"]:
                continue
            for _ck, _pk, _cq, _cm in _col_info_i:
                _cell = _cells_i.get((_ri, _ck))
                if _cell is not None and _cell.get("num") is not None:
                    _prim_index.setdefault(
                        (_rm["stripped_key"], _pk, _cq, str(_cell["unit_kind"])),
                        []).append((_i, _cell))
    ctx = _BreakCtx(doc, doc_id, tol, rel_tol, tbls, evals, fps, blocks_by, _prim_index)
    _footnote_rollup_pass(ctx)  # first: classifies its own totals
    _subtotal_math_pass(ctx)
    _prose_conflict_pass(ctx)
    breaks, suppressed, checked = ctx.breaks, ctx.suppressed, ctx.checked
    unexplained = [b for b in breaks if not b["explained"]]
    by_kind = {"TABLE_PROSE_CONFLICT": 0, "SUBTOTAL_MATH_BREAK": 0, "FOOTNOTE_ROLLUP_BREAK": 0}
    for b in unexplained:
        if b["kind"] in by_kind:
            by_kind[b["kind"]] += 1
    checked_total = sum(checked.values())
    return {"decision": "VERIFIED" if (not unexplained and checked_total > 0) else "NEEDS_REVIEW",
            "doc_id": doc_id, "breaks": breaks, "items": breaks, "findings": breaks,
            "table_prose_conflict_count": by_kind["TABLE_PROSE_CONFLICT"],
            "subtotal_math_break_count": by_kind["SUBTOTAL_MATH_BREAK"],
            "footnote_rollup_break_count": by_kind["FOOTNOTE_ROLLUP_BREAK"],
            "explained_count": len(breaks) - len(unexplained), "break_count": len(unexplained),
            "suppressed_candidates": suppressed, "suppressed_count": len(suppressed),
            "checked": checked, "table_count": len(tbls), "table_scopes": fps}

def discover_internal_breaks(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Fan ``scan_internal_breaks`` out over filings and aggregate counts."""
    entries = _normalize_doc_inputs(docs, doc_ids, None)
    per_doc: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    counts = {"TABLE_PROSE_CONFLICT": 0, "SUBTOTAL_MATH_BREAK": 0, "FOOTNOTE_ROLLUP_BREAK": 0}
    explained_n = 0
    _shared_eval_cache: dict[Any, Any] = {}
    for did, doc, _role in entries:
        res = scan_internal_breaks(doc, did, tol=tol, rel_tol=rel_tol,
                                   tbls=(tbls_by_id.get(id(doc)) if tbls_by_id else None),
                                   _eval_cache=_shared_eval_cache)
        per_doc[did] = res
        for b in res["breaks"]:
            if b.get("kind") in counts and not b.get("explained"):
                counts[str(b["kind"])] += 1
            if b.get("explained"): explained_n += 1
            candidates.append(b)
        suppressed.extend(res.get("suppressed_candidates") or [])
    all_verified = bool(per_doc) and all(r.get("decision") == "VERIFIED" for r in per_doc.values())
    return {"decision": "VERIFIED" if all_verified else "NEEDS_REVIEW", "documents": per_doc,
            "doc_ids": [did for did, _doc, _r in entries], "candidates": candidates, "findings": candidates,
            "break_count": sum(counts.values()), "table_prose_conflict_count": counts["TABLE_PROSE_CONFLICT"],
            "subtotal_math_break_count": counts["SUBTOTAL_MATH_BREAK"],
            "footnote_rollup_break_count": counts["FOOTNOTE_ROLLUP_BREAK"], "explained_count": explained_n,
            "suppressed_candidates": suppressed, "suppressed_count": len(suppressed)}

