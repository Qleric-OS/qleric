"""Reconciliation-formula extraction and structural drift diff (Leg 45.1).

Additive bridges verified at $0 on printed-precision intervals; candidates
whose signed sum disagrees go to unverified_formulas, never diffed.
"""
import re
from typing import Any, Mapping, Sequence

from ..documents import Document
from .align import detect_basis, normalize_stems
from .claims import (
    _SCALE_WORD_MULT, _children_sum, _cue_conflict, _eval_table_cells, _ground_cell_verbatim,
    _interval_gap, _mag_interval, _stripped_total_key, _tol_floor, _total_blocks,
)
from .drift import _normalize_doc_inputs, _order_entries
from .hierarchy import _printed_ulp, _table_scope_fingerprint, tables_to_json

# ---------------------------------------------------------------------------
# Leg 45.1: reconciliation-formula extraction and structural drift diff.
#
# A formula is an additive bridge verified at $0 on printed-precision
# intervals:  Base_Metric + adj_1 + ... = Headline_Metric  (signed sum of
# the component intervals agrees with the headline interval). Bridges are
# located per period column from three headline tiers: total/subtotal rows
# (hierarchical blocks), non-GAAP-basis rows, and rows closing a table
# whose heading carries a reconciliation cue (plus the last data row of a
# subtable). Fail-closed: a candidate whose signed component sum disagrees
# is listed under unverified_formulas, never diffed.
# ---------------------------------------------------------------------------

FORMULA_DRIFT_VERSION = "45.1"

_DUR_9M_RE = re.compile(r"(?i)\b(?:nine|9)\s*months?\b")
_DUR_6M_RE = re.compile(r"(?i)\b(?:six|6)\s*months?\b")
_DUR_3M_RE = re.compile(r"(?i)\b(?:three|3)\s*months?\b")
_DUR_FY_RE = re.compile(r"(?i)\b(?:twelve|12)\s*months?\b|\byears?\b|\bfiscal\b|\bfull\s+year\b|\bannual\b")
_RECON_CUE_RE = re.compile(r"(?i)\breconcil\w*\b")
_LESS_CUE_RE = re.compile(r"(?i)^\s*(?:less|deduct\w*|minus|subtract\w*)\b\s*[:\-]?\s*")
_ADD_CUE_RE = re.compile(r"(?i)^\s*add(?:back)?\b\s*[:\-]?\s*")
_CAP_CUE_RE = re.compile(
    r"(?i)\b(?:capped|cap\s+(?:of|at)|not\s+to\s+exceed|up\s+to|limited\s+to|"
    r"maximum\s+of|max\.?\s+of|ceiling\s+of|no\s+more\s+than)\b")
_CAP_NUM_RE = re.compile(
    r"([$€£¥])?\s*(\d[\d,]*(?:\.\d+)?)\s*(%|percent|percentage|million|billion|thousand)?", re.I)
_FN_MARKER_RE = re.compile(r"\((?:\d{1,2}|[a-h*])\)|\[\d{1,2}\]|\*|†|‡")
_DASH_CELL_RE = re.compile(r"(?i)^\s*(?:-|—|–|--)\s*$|^\s*nil\s*$")

def _formula_duration(col_header: str, period_key: str) -> str:
    """Period-length enum {3M,6M,9M,FY,UNKNOWN}: header phrases win, else
    bare year=FY, quarter=3M, ISO date=UNKNOWN."""
    head = col_header or ""
    if _DUR_9M_RE.search(head): return "9M"
    if _DUR_6M_RE.search(head): return "6M"
    if _DUR_3M_RE.search(head): return "3M"
    if _DUR_FY_RE.search(head): return "FY"
    pk = period_key or ""
    if re.fullmatch(r"(?:19|20)\d{2}", pk): return "FY"
    if re.match(r"(?i)q[1-4]\s", pk + " "): return "3M"
    return "UNKNOWN"

def _parse_cap_bound(label: str) -> dict[str, Any] | None:
    """Cap bound in a component label, else None (percent/currency/plain)."""
    s = label or ""
    m = _CAP_CUE_RE.search(s)
    if not m: return None
    tail = s[m.end():m.end() + 64]
    nm = _CAP_NUM_RE.search(tail)
    if not nm: return None
    try:
        val = float(nm.group(2).replace(",", ""))
    except ValueError:
        return None
    unit = (nm.group(3) or "").lower()
    cur = nm.group(1) or ""
    if unit in ("%", "percent", "percentage"):
        kind, scaled = "percent", val
    elif cur or unit in ("million", "billion", "thousand"):
        kind = "currency"
        scaled = val * _SCALE_WORD_MULT.get(unit, 1.0)
    else:
        after = tail[nm.end():nm.end() + 12].lower()
        kind, scaled = ("percent", val) if ("%" in after or "percent" in after) else ("plain", val)
    return {"kind": kind, "value": float(scaled), "raw": nm.group(0).strip(),
            "cue": m.group(0).strip().lower()}

def _signed_cell_view(cell: dict[str, Any]) -> dict[str, Any]:
    """Less:/deduct rows enter negatively, Add: rows as positive magnitude."""
    view = dict(cell)
    label = str(cell.get("label") or "")
    lo, hi = float(cell["lo"]), float(cell["hi"])
    if _LESS_CUE_RE.match(label):
        m_lo, m_hi = _mag_interval(lo, hi)
        view["lo"], view["hi"] = -m_hi, -m_lo
        view["value"] = -abs(float(cell["value"]))
    elif _ADD_CUE_RE.match(label):
        m_lo, m_hi = _mag_interval(lo, hi)
        view["lo"], view["hi"] = m_lo, m_hi
        view["value"] = abs(float(cell["value"]))
    return view

def _sign_class(lo: float, hi: float) -> str:
    if lo > 0.0: return "+"
    if hi < 0.0: return "-"
    return "0"

def _formula_atoms(formula: dict[str, Any]) -> dict[str, Any]:
    """Bridge atoms (identity v2): headline + ordered (row_key, sign, value)
    + cap bounds + footnote crossrefs; any component change alters identity."""
    bounds = [{"row_key": c["row_key"], "kind": c["cap"]["kind"], "value": c["cap"]["value"],
               "raw": c["cap"]["raw"]} for c in formula["components"] if c.get("cap")]
    components = [{"row_key": c["row_key"],
                   "sign": _sign_class(float(c["interval"][0]), float(c["interval"][1])),
                   "value": float(c["signed_value"])} for c in formula["components"]]
    crossrefs: list[str] = []
    for lab in [formula["headline"]["row_label"]] + [c["row_label"] for c in formula["components"]]:
        for mk in _FN_MARKER_RE.findall(str(lab or "")):
            if mk not in crossrefs:
                crossrefs.append(mk)
    return {"headline_key": formula["headline_key"], "bounds": bounds,
            "operators": [c["sign"] for c in components], "crossrefs": crossrefs, "components": components}

def _extract_recon_formulas(
    doc: Document, doc_id: str, doc_index: int,
    tbls: Sequence[dict[str, Any]], *,
    tol: float, rel_tol: float,
    eval_cache: dict[Any, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verified additive bridges of one filing, plus unverified candidates."""
    formulas: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []
    if not tbls: return formulas, unverified
    _pages_by_num = {p.number: p for p in doc.pages}
    _boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for _t in tbls:
        for _pk, _bb in (_t.get("bboxes_by_page") or {}).items():
            if _bb and len(_bb) == 4:
                _boxes_by_page.setdefault(int(_pk), []).append(
                    (float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])))
    evals = [_eval_table_cells(t, doc, eval_cache) for t in tbls]
    fps = [_table_scope_fingerprint(t, doc, i, boxes_by_page=_boxes_by_page,
                                    pages_by_num=_pages_by_num) if evals[i][2] else {}
           for i, t in enumerate(tbls)]
    verb_cache: dict[tuple[int, str, str], str] = {}
    _lines_cache: dict[int, list[str]] = {}
    _val_index: dict[tuple[int, str], list[str]] = {}
    _toks_cache: dict[str, list[str]] = {}

    def _verb(cell: dict[str, Any]) -> str:
        key = (int(cell["page"]), str(cell["label"]), str(cell["raw"]))
        v = verb_cache.get(key)
        if v is None:
            v = _ground_cell_verbatim(doc, int(cell["page"]), str(cell["label"]), str(cell["raw"]),
                                      lines_cache=_lines_cache, val_index=_val_index,
                                      toks_cache=_toks_cache, pages_by_num=_pages_by_num) or f"{cell['label']} {cell['raw']}".strip()
            verb_cache[key] = v
        return v

    for ti, tbl in enumerate(tbls):
        metas, cells, col_info, _ca = evals[ti]
        if not col_info or not metas: continue
        tbl_scale = float(((tbl.get("scale_unit") or {}).get("multiplier")) or 1.0)
        blocks = _total_blocks(tbl, metas)
        block_children = {int(b["total_idx"]): list(b["children"]) for b in blocks}
        fp = fps[ti] if ti < len(fps) else {}
        cue_text = " ".join([str(fp.get("heading") or ""),
                             " ".join(str(x or "") for x in (fp.get("subtable_titles") or [])),
                             str(tbl.get("continued_caption") or "")])
        recon_cue = bool(_RECON_CUE_RE.search(cue_text))
        last_data: dict[int, int] = {}
        for i, m in enumerate(metas):
            if m["kind"] == "data" and not m["caption"]:
                last_data[int(m["subtable"])] = i
        tier_a: list[int] = []
        tier_b: list[tuple[int, bool]] = []  # (row_idx, record_if_unverified)
        for i, m in enumerate(metas):
            if m["caption"]: continue
            if m["kind"] in ("subtotal", "total"):
                tier_a.append(i)
            elif m["kind"] == "data":
                if detect_basis(str(m["label"])) == "non_gaap":
                    tier_b.append((i, True))
                elif recon_cue or last_data.get(int(m["subtable"])) == i:
                    tier_b.append((i, False))
        seen_h: set[tuple[int, str]] = set()
        candidates: list[tuple[int, list[int], bool]] = []
        for h in tier_a:
            ch = block_children.get(h) or []
            if len(ch) >= 2: candidates.append((h, ch, True))
        for h, rec_unver in tier_b:
            if (h, "") in [(x[0], "") for x in candidates]: continue
            lst: list[int] = []
            j = h - 1
            while j >= 0 and int(metas[j]["subtable"]) == int(metas[h]["subtable"]):
                mj = metas[j]
                if mj["kind"] == "section" or mj["caption"]: break
                if mj["kind"] in ("subtotal", "total"): break
                if int(mj["indent"]) < int(metas[h]["indent"]): break
                lst.append(j); j -= 1
            lst.reverse()
            if len(lst) >= 2: candidates.append((h, lst, rec_unver))
        for h, children, rec_unver in candidates:
            hm = metas[h]
            head_key = _stripped_total_key(str(hm["label"]))
            if not head_key: continue

            def _unverified(detail: str, **extra: Any) -> None:
                unverified.append({"reason": "UNVERIFIED_FORMULA", "status": "SUPPRESSED",
                                   "doc_id": doc_id, "doc_index": doc_index, "headline_key": head_key,
                                   "headline_label": str(hm["label"]), "period_key": p_key, "col_header": str(ck),
                                   "detail": detail, "table_index": ti, "page_number": int(hm["page"]), **extra})
            for ck, p_key, col_qual, _cm in col_info:
                if col_qual == "adjustment": continue
                if (h, ck) in seen_h: continue
                seen_h.add((h, ck))
                head = cells.get((h, ck))
                # Dash substitution below is component-only: a dash or
                # blank headline is a missing headline, never a 0.0
                # target manufactured by the extractor.
                if head is None or head.get("num") is None or head["unit_kind"] == "unknown":
                    continue
                raw_children = [cells.get((ci, ck)) for ci in children]
                if any(c is None or c.get("num") is None for c in raw_children):
                    # Dash cells print exact zero: substitute 0.0 only when
                    # every missing cell is a dash AND >=2 printed non-zero;
                    # blanks stay fail-closed (blank_component).
                    _missing = [c for c in raw_children if c is None or c.get("num") is None]
                    _nonzero = sum(1 for c in raw_children if c is not None and c.get("num"))
                    if not (all(c is not None and _DASH_CELL_RE.match(str(c["raw"]))
                                for c in _missing) and _nonzero >= 2):
                        if rec_unver:
                            _unverified("blank_component")
                        continue
                    raw_children = [
                        ({**c, "num": 0.0, "value": 0.0, "lo": 0.0, "hi": 0.0,
                          "ulp": 0.0, "unit_kind": str(head["unit_kind"]),
                          "_dash_zero": True}
                         if (c is not None and c.get("num") is None) else c)
                        for c in raw_children]
                def _corr(c: dict[str, Any]) -> dict[str, Any]:
                    # Cap-bound % misclassifies a currency cell as percent:
                    # re-scale at table scale when headline is currency and
                    # the cell has no % suffix (sum gate still verifies).
                    if (head["unit_kind"] == "currency" and c["unit_kind"] == "percent"
                            and not str(c["raw"]).rstrip().endswith("%")):
                        mult = tbl_scale if tbl_scale > 0 else 1.0
                        v = dict(c)
                        val = float(c["num"]) * mult
                        ulp = _printed_ulp(str(c["raw"]), mult)
                        v["value"], v["ulp"] = val, ulp
                        v["lo"], v["hi"] = val - ulp * 0.5, val + ulp * 0.5
                        v["unit_kind"] = "currency"
                        return v
                    return c

                corr_children = [_corr(c) for c in raw_children if c is not None]
                signed_children = [_signed_cell_view(c) for c in corr_children]
                signed_head = _signed_cell_view(head)
                s = _children_sum(signed_children, signed_head)
                if s["status"] != "ok" or len(s["used"]) != len(children):
                    if rec_unver:
                        _unverified(f"children_sum_{s['status']}" if s["status"] != "ok" else "children_sum_incomplete")
                    continue
                gap = _interval_gap(float(s["lo"]), float(s["hi"]),
                                    float(head["lo"]), float(head["hi"]))
                floor = _tol_floor(tol, rel_tol, float(s["value"]), float(head["value"]))
                residual = float(head["value"]) - float(s["value"])
                if gap > floor:
                    if rec_unver:
                        _unverified("sum_disagrees", residual=residual, interval_gap=gap,
                                    sum_value=float(s["value"]), headline_value=float(head["value"]))
                    continue
                comps: list[dict[str, Any]] = []
                for pos, (ci, raw_c, corr_c, sign_c) in enumerate(zip(children, raw_children, corr_children, signed_children)):
                    cm = metas[ci]
                    comps.append({"row_key": str(cm["row_key"]), "stripped_key": str(cm["stripped_key"]),
                                  "row_label": str(raw_c["label"]), "role": "base" if pos == 0 else "adjustment",
                                  "raw_value": str(raw_c["raw"]), "scaled_value": float(corr_c["value"]),
                                  "signed_value": float(sign_c["value"]),
                                  "interval": [float(sign_c["lo"]), float(sign_c["hi"])], "ulp": float(sign_c["ulp"]),
                                  "unit_kind": str(sign_c["unit_kind"]), "basis": str(cm["basis"]),
                                  "page_number": int(raw_c["page"]), "verbatim": _verb(raw_c),
                                  "dash_zero": bool(corr_c.get("_dash_zero")),
                                  "cap": _parse_cap_bound(str(raw_c["label"]))})
                headline = {"row_key": str(hm["row_key"]), "stripped_key": head_key,
                            "row_label": str(head["label"]), "kind": str(hm["kind"]), "basis": str(hm["basis"]),
                            "raw_value": str(head["raw"]), "scaled_value": float(head["value"]),
                            "signed_value": float(head["value"]),
                            "interval": [float(head["lo"]), float(head["hi"])], "ulp": float(head["ulp"]),
                            "unit_kind": str(head["unit_kind"]), "page_number": int(head["page"]),
                            "verbatim": _verb(head)}
                formulas.append({
                    "doc_index": doc_index, "doc_id": doc_id, "headline_key": head_key,
                    "headline_row_key": str(hm["row_key"]), "headline_label": str(hm["label"]),
                    "period_key": p_key, "col_header": str(ck), "col_qualifier": col_qual,
                    "period_duration": _formula_duration(str(ck), p_key), "unit_kind": str(head["unit_kind"]),
                    "basis": str(hm["basis"]), "table_index": ti, "subtable_index": int(hm["subtable"]),
                    "page_number": int(head["page"]), "headline": headline, "components": comps,
                    "base_key": comps[0]["row_key"] if comps else "", "sum_eq": True, "residual": residual,
                    "residual_usd": (residual if head["unit_kind"] == "currency" else None),
                    "sum_value": float(s["value"]), "sum_interval": [float(s["lo"]), float(s["hi"])],
                    "headline_value": float(head["value"]), "interval_gap": gap, "scope_fingerprint": fp,
                })
    return formulas, unverified

def _pct_points(impact: float | None, headline: float | None) -> float | None:
    """Signed impact as percent-points of the headline (0.01 = 0.01%)."""
    if impact is None or not headline:
        return None
    return 100.0 * float(impact) / float(headline)

def _stem_overlap(a: str, b: str) -> float:
    """Stem overlap coefficient |A∩B|/min(|A|,|B|) over label stems."""
    sa, sb = normalize_stems(a or ""), normalize_stems(b or "")
    if not sa or not sb: return 0.0
    return len(sa & sb) / min(len(sa), len(sb))

def _numeric_agree(o: dict[str, Any], n: dict[str, Any], tol: float, rel_tol: float) -> bool:
    """Signed printed-precision interval agreement between two components."""
    gap = _interval_gap(float(o["interval"][0]), float(o["interval"][1]),
                        float(n["interval"][0]), float(n["interval"][1]))
    return gap <= _tol_floor(tol, rel_tol, float(o["signed_value"]), float(n["signed_value"]))

def _pair_formula_transition(
    old_fs: list[dict[str, Any]], new_fs: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], str]], list[dict[str, Any]]]:
    """Pair verified bridges across one filing transition (fail-closed)."""
    pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    paired_old: set[int] = set()
    paired_new: set[int] = set()

    def _cue_ok(o: dict[str, Any], n: dict[str, Any]) -> bool:
        return not _cue_conflict(dict(o.get("scope_fingerprint") or {}),
                                 dict(n.get("scope_fingerprint") or {}))

    def _unpaired(f: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"kind": "UNPAIRED_FORMULA", "reason": reason, "status": "SUPPRESSED",
                "headline_key": f["headline_key"], "headline_label": f["headline_label"],
                "period_key": f["period_key"], "period_duration": f["period_duration"], "unit_kind": f["unit_kind"],
                "doc_id": f["doc_id"], "doc_index": f["doc_index"], "table_index": f["table_index"],
                "page_number": f["page_number"]}

    unpaired: list[dict[str, Any]] = []
    keys = sorted({(f["headline_key"], f["unit_kind"]) for f in old_fs}
                  | {(f["headline_key"], f["unit_kind"]) for f in new_fs})
    for hk, unit in keys:
        olds = sorted([f for f in old_fs if f["headline_key"] == hk and f["unit_kind"] == unit],
                      key=lambda f: (f["period_key"], f["table_index"], f["page_number"]))
        news = sorted([f for f in new_fs if f["headline_key"] == hk and f["unit_kind"] == unit],
                      key=lambda f: (f["period_key"], f["table_index"], f["page_number"]))
        o_by_p: dict[str, list[dict[str, Any]]] = {}
        n_by_p: dict[str, list[dict[str, Any]]] = {}
        for f in olds: o_by_p.setdefault(f["period_key"], []).append(f)
        for f in news: n_by_p.setdefault(f["period_key"], []).append(f)
        for p_key in sorted(set(o_by_p) & set(n_by_p)):
            o_p, n_p = o_by_p[p_key], n_by_p[p_key]
            if len(o_p) != len(n_p): continue
            for o, n in zip(o_p, n_p):
                if not _cue_ok(o, n):
                    unpaired.append(_unpaired(o, "scope_cue_conflict"))
                    unpaired.append(_unpaired(n, "scope_cue_conflict"))
                    paired_old.add(id(o)); paired_new.add(id(n))
                    continue
                pairs.append((o, n, "same_period"))
                paired_old.add(id(o)); paired_new.add(id(n))
        # Rolled-period pairing only for a lone bridge per side: with
        # comparative columns present, an unmatched period is not the
        # next period rolled forward, it is simply unpaired evidence.
        if len(olds) == 1 and len(news) == 1 and id(olds[0]) not in paired_old and id(news[0]) not in paired_new:
            o, n = olds[0], news[0]
            if _cue_ok(o, n):
                pairs.append((o, n, "rolled_period"))
                paired_old.add(id(o)); paired_new.add(id(n))
            else:
                unpaired.append(_unpaired(o, "scope_cue_conflict"))
                unpaired.append(_unpaired(n, "scope_cue_conflict"))
                paired_old.add(id(o)); paired_new.add(id(n))
    for f in old_fs:
        if id(f) not in paired_old:
            unpaired.append(_unpaired(f, "UNPAIRED_FORMULA"))
    for f in new_fs:
        if id(f) not in paired_new:
            unpaired.append(_unpaired(f, "UNPAIRED_FORMULA"))
    return pairs, unpaired

def _formula_floors_failed(ctx: dict[str, Any], impact_usd: float | None, pct_pts: float | None, bypass: bool = False):
    is_ccy = ctx["is_ccy"]
    min_abs_usd = ctx["min_abs_usd"]
    min_rel_impact_pct = ctx["min_rel_impact_pct"]
    if bypass: return []
    failed: list[str] = []
    if is_ccy and impact_usd is not None and abs(float(impact_usd)) < float(min_abs_usd):
        failed.append("min_abs_usd")
    if pct_pts is None or abs(float(pct_pts)) < float(min_rel_impact_pct):
        failed.append("min_rel_impact_pct")
    return failed


def _formula_base_record(ctx: dict[str, Any], kind: str, o: dict[str, Any] | None, n: dict[str, Any] | None, impact_signed: float | None, pct_primary: float | None, match_kind: str):
    atoms_new = ctx["atoms_new"]
    atoms_old = ctx["atoms_old"]
    dur_new = ctx["dur_new"]
    dur_old = ctx["dur_old"]
    head_new = ctx["head_new"]
    head_old = ctx["head_old"]
    is_ccy = ctx["is_ccy"]
    match_type = ctx["match_type"]
    new_f = ctx["new_f"]
    old_f = ctx["old_f"]
    same_period = ctx["same_period"]
    thresholds = ctx["thresholds"]
    unit = ctx["unit"]
    old_v = float(o["signed_value"]) if o else 0.0
    new_v = float(n["signed_value"]) if n else 0.0
    delta = new_v - old_v
    impact_usd = (float(impact_signed) if (is_ccy and impact_signed is not None) else None)
    pct_abs = abs(float(pct_primary)) if pct_primary is not None else None
    _imp = float(impact_signed) if impact_signed is not None else None
    return {
        "kind": kind, "status": kind, "classification": kind, "decision": "NEEDS_REVIEW",
        "contradiction": True, "explained": False, "explanations": [], "explanation": None,
        "headline_key": new_f["headline_key"], "headline_label": new_f["headline_label"],
        "headline_label_old": old_f["headline_label"], "headline_label_new": new_f["headline_label"],
        "headline_value": head_new, "headline_value_old": head_old, "headline_value_new": head_new,
        "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"], "period_match": same_period,
        "overlapping_periods": ([old_f["period_key"]] if same_period else []),
        "period_duration_old": dur_old, "period_duration_new": dur_new, "match_type": match_type,
        "match_kind": match_kind, "unit_kind": unit, "row_key": (n or o or {}).get("row_key", ""),
        "component_key": (n or o or {}).get("row_key", ""), "row_label": (n or o or {}).get("row_label", ""),
        "component_label": (n or o or {}).get("row_label", ""), "row_label_old": (o or {}).get("row_label"),
        "row_label_new": (n or {}).get("row_label"), "component_label_old": (o or {}).get("row_label"),
        "component_label_new": (n or {}).get("row_label"), "role": (n or o or {}).get("role"),
        "role_old": (o or {}).get("role"), "role_new": (n or {}).get("role"), "old_value": old_v, "new_value": new_v,
        "prior_period_value": (float(o["signed_value"]) if o else None),
        "prior_period_values": [(float(o["signed_value"]) if o else None), (float(n["signed_value"]) if n else None)],
        "delta": delta, "impact_usd": impact_usd, "impact_usd_abs": (abs(impact_usd) if impact_usd is not None else None),
        "abs_delta_usd": (abs(impact_usd) if impact_usd is not None else None), "impact_units": _imp,
        "materiality_usd": (abs(impact_usd) if impact_usd is not None else None),
        "materiality": (abs(impact_usd) if impact_usd is not None else None), "pct_of_headline": pct_primary,
        "pct_of_headline_abs": pct_abs, "percent_of_headline": pct_primary,
        "pct_of_headline_new": _pct_points(_imp, head_new), "pct_of_headline_old": _pct_points(_imp, head_old),
        "rel_delta": (abs(float(pct_primary)) / 100.0 if pct_primary is not None else None),
        "old_interval": (list(o["interval"]) if o else None), "new_interval": (list(n["interval"]) if n else None),
        "old_component": o, "new_component": n, "atoms_old": atoms_old, "atoms_new": atoms_new,
        "doc_id_old": old_f["doc_id"], "doc_id_new": new_f["doc_id"], "doc_index_old": old_f["doc_index"],
        "doc_index_new": new_f["doc_index"], "scope_fingerprint_old": old_f.get("scope_fingerprint"),
        "scope_fingerprint_new": new_f.get("scope_fingerprint"), "thresholds": dict(thresholds),
        "floors_failed": [],
    }


def _formula_gate_ambiguous(ctx: dict[str, Any], side_comp: dict[str, Any], side: str, cands: list[dict[str, Any]], reason_detail: str):
    atoms_new = ctx["atoms_new"]
    atoms_old = ctx["atoms_old"]
    dur_new = ctx["dur_new"]
    dur_old = ctx["dur_old"]
    head_new = ctx["head_new"]
    head_old = ctx["head_old"]
    new_f = ctx["new_f"]
    old_f = ctx["old_f"]
    same_period = ctx["same_period"]
    suppressed = ctx["suppressed"]
    thresholds = ctx["thresholds"]
    unit = ctx["unit"]
    own_f = old_f if side == "old" else new_f
    other_f = new_f if side == "old" else old_f
    rec = {
        "kind": "COSMETIC_RENAME_AMBIGUOUS", "status": "GATE", "reason": "AMBIGUOUS_COSMETIC_RENAME",
        "detail": reason_detail, "decision": "ESCALATE", "contradiction": False, "explained": False,
        "headline_key": new_f["headline_key"], "headline_label": new_f["headline_label"],
        "headline_label_old": old_f["headline_label"], "headline_label_new": new_f["headline_label"],
        "headline_value": head_new, "headline_value_old": head_old, "headline_value_new": head_new,
        "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"], "period_match": same_period,
        "overlapping_periods": ([old_f["period_key"]] if same_period else []),
        "period_duration_old": dur_old, "period_duration_new": dur_new, "unit_kind": unit, "side": side,
        "row_key": side_comp.get("row_key", ""), "component_key": side_comp.get("row_key", ""),
        "row_label": side_comp.get("row_label", ""), "component_label": side_comp.get("row_label", ""),
        "row_label_old": (side_comp.get("row_label") if side == "old" else None),
        "row_label_new": (side_comp.get("row_label") if side == "new" else None), "role": side_comp.get("role"),
        "old_value": (float(side_comp["signed_value"]) if side == "old" else None),
        "new_value": (float(side_comp["signed_value"]) if side == "new" else None),
        "prior_period_value": (float(side_comp["signed_value"]) if side == "old" else
                               (cands[0]["value"] if len(cands) == 1 else None)),
        "rename_candidates": cands, "rename_candidate_count": len(cands), "impact_usd": None,
        "impact_usd_abs": None, "abs_delta_usd": None, "pct_of_headline": None, "pct_of_headline_abs": None,
        "atoms_old": atoms_old, "atoms_new": atoms_new, "doc_id_old": old_f["doc_id"],
        "doc_id_new": new_f["doc_id"], "thresholds": dict(thresholds), "floors_failed": [],
        "own_period_key": own_f["period_key"], "other_period_key": other_f["period_key"],
    }
    suppressed.append(rec)


def _formula_cand(ctx: dict[str, Any], comp: dict[str, Any], f: dict[str, Any], side: str, extra: dict[str, Any] | None = None):
    c = {"label": comp.get("row_label", ""), "value": float(comp["signed_value"]),
         "period": f["period_key"], "row_key": comp.get("row_key", ""),
         "side": side, "interval": list(comp["interval"])}
    if extra: c.update(extra)
    return c


def _formula_emit_or_suppress(ctx: dict[str, Any], rec: dict[str, Any], failed: list[str]):
    findings = ctx["findings"]
    suppressed = ctx["suppressed"]
    if failed:
        rec["status"] = "SUPPRESSED"
        rec["reason"] = "IMMATERIAL"
        rec["decision"] = "SUPPRESSED"
        rec["contradiction"] = False
        rec["floors_failed"] = failed
        suppressed.append(rec)
    else:
        findings.append(rec)


def _diff_formula_pair(
    old_f: dict[str, Any], new_f: dict[str, Any], match_type: str, *,
    tol: float, rel_tol: float,
    min_abs_usd: float, min_rel_impact_pct: float, surge_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Component-set diff of one paired bridge (rename -> floors -> emit)."""
    thresholds = {"min_abs_usd": float(min_abs_usd), "min_rel_impact_pct": float(min_rel_impact_pct),
                  "min_rel_impact_fraction": float(min_rel_impact_pct) / 100.0, "semantics": "AND",
                  "surge_ratio": float(surge_ratio)}
    unit = str(new_f["unit_kind"])
    is_ccy = unit == "currency"
    head_old = float(old_f["headline_value"])
    head_new = float(new_f["headline_value"])
    dur_old, dur_new = str(old_f["period_duration"]), str(new_f["period_duration"])
    same_period = str(old_f["period_key"]) == str(new_f["period_key"])
    atoms_old, atoms_new = _formula_atoms(old_f), _formula_atoms(new_f)
    findings: list[dict[str, Any]] = []
    cosmetics: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    _fctx: dict[str, Any] = {
        "thresholds": thresholds, "unit": unit, "is_ccy": is_ccy,
        "head_old": head_old, "head_new": head_new, "dur_old": dur_old, "dur_new": dur_new,
        "same_period": same_period, "old_f": old_f, "new_f": new_f, "match_type": match_type,
        "atoms_old": atoms_old, "atoms_new": atoms_new,
        "min_abs_usd": min_abs_usd, "min_rel_impact_pct": min_rel_impact_pct,
        "findings": findings, "suppressed": suppressed,
    }

    def _floors_failed(impact_usd: float | None, pct_pts: float | None, bypass: bool = False) -> list[str]:
        return _formula_floors_failed(_fctx, impact_usd, pct_pts, bypass)

    def _base(kind: str, o: dict[str, Any] | None, n: dict[str, Any] | None,
              impact_signed: float | None, pct_primary: float | None, match_kind: str) -> dict[str, Any]:
        return _formula_base_record(_fctx, kind, o, n, impact_signed, pct_primary, match_kind)

    def _gate_ambiguous(side_comp: dict[str, Any], side: str,
                        cands: list[dict[str, Any]], reason_detail: str) -> None:
        return _formula_gate_ambiguous(_fctx, side_comp, side, cands, reason_detail)

    def _cand(comp: dict[str, Any], f: dict[str, Any], side: str,
              extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return _formula_cand(_fctx, comp, f, side, extra)

    def _emit_or_suppress(rec: dict[str, Any], failed: list[str]) -> None:
        return _formula_emit_or_suppress(_fctx, rec, failed)

    # --- matching: exact row_key, then stripped key -------------------------
    rem_old = list(old_f["components"])
    rem_new = list(new_f["components"])
    matched: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    def _exact_pass(keyfn: Any, kind: str) -> None:
        nonlocal rem_old, rem_new
        new_by: dict[str, list[dict[str, Any]]] = {}
        for c in rem_new: new_by.setdefault(str(keyfn(c)), []).append(c)
        used_o: list[dict[str, Any]] = []
        used_n: set[int] = set()
        for o in rem_old:
            bucket = new_by.get(str(keyfn(o))) or []
            pick = next((c for c in bucket if id(c) not in used_n), None)
            if pick is None: continue
            matched.append((o, pick, kind))
            used_o.append(o); used_n.add(id(pick))
        if used_o:
            rem_old = [c for c in rem_old if c not in used_o]
            rem_new = [c for c in rem_new if id(c) not in used_n]

    _exact_pass(lambda c: c.get("row_key", ""), "exact")
    _exact_pass(lambda c: c.get("stripped_key", ""), "stripped")

    # --- cosmetic rename: same-period numeric identity only -----------------
    if rem_old and rem_new:
        edges_old: dict[int, list[dict[str, Any]]] = {}
        edges_new: dict[int, list[dict[str, Any]]] = {}
        if same_period:
            for o in rem_old:
                for n in rem_new:
                    if _numeric_agree(o, n, tol, rel_tol):
                        edges_old.setdefault(id(o), []).append(n)
                        edges_new.setdefault(id(n), []).append(o)
        cos_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        amb_old: dict[int, dict[str, Any]] = {id(c): c for c in rem_old}
        amb_new: dict[int, dict[str, Any]] = {id(c): c for c in rem_new}
        if edges_old:
            for o in list(rem_old):
                partners = edges_old.get(id(o)) or []
                if len(partners) == 1 and len(edges_new.get(id(partners[0]), [])) == 1:
                    cos_pairs.append((o, partners[0]))
            cos_old_ids = {id(o) for o, _n in cos_pairs}
            cos_new_ids = {id(n) for _o, n in cos_pairs}
            for o, n in cos_pairs:
                matched.append((o, n, "cosmetic_rename_numeric"))
                cosmetics.append({
                    "kind": "COSMETIC_RENAME", "status": "COSMETIC_RENAME", "classification": "COSMETIC_RENAME",
                    "decision": "VERIFIED", "contradiction": False, "explained": False,
                    "headline_key": new_f["headline_key"], "headline_label": new_f["headline_label"],
                    "headline_label_old": old_f["headline_label"], "headline_label_new": new_f["headline_label"],
                    "headline_value": head_new, "headline_value_old": head_old, "headline_value_new": head_new,
                    "period_key_old": old_f["period_key"], "period_key_new": new_f["period_key"],
                    "period_match": same_period, "overlapping_periods": [old_f["period_key"]],
                    "period_duration_old": dur_old, "period_duration_new": dur_new, "unit_kind": unit,
                    "old_key": o.get("row_key", ""), "new_key": n.get("row_key", ""),
                    "row_key": n.get("row_key", ""), "component_key": n.get("row_key", ""),
                    "old_label": o.get("row_label", ""), "new_label": n.get("row_label", ""),
                    "row_label_old": o.get("row_label", ""), "row_label_new": n.get("row_label", ""),
                    "component_label_old": o.get("row_label", ""), "component_label_new": n.get("row_label", ""),
                    "role": n.get("role"), "old_value": float(o["signed_value"]), "new_value": float(n["signed_value"]),
                    "prior_period_value": float(o["signed_value"]),
                    "prior_period_values": [float(o["signed_value"]), float(n["signed_value"])],
                    "rename_candidates": [_cand(o, old_f, "old"), _cand(n, new_f, "new")], "rename_candidate_count": 2,
                    "delta": float(n["signed_value"]) - float(o["signed_value"]), "impact_usd": 0.0,
                    "impact_usd_abs": 0.0, "abs_delta_usd": 0.0, "pct_of_headline": 0.0, "pct_of_headline_abs": 0.0,
                    "old_interval": list(o["interval"]), "new_interval": list(n["interval"]),
                    "old_component": o, "new_component": n, "atoms_old": atoms_old, "atoms_new": atoms_new,
                    "doc_id_old": old_f["doc_id"], "doc_id_new": new_f["doc_id"], "thresholds": dict(thresholds),
                    "floors_failed": [],
                })
            amb_old = {k: v for k, v in amb_old.items() if k in edges_old and k not in cos_old_ids}
            amb_new = {k: v for k, v in amb_new.items() if k in edges_new and k not in cos_new_ids}
            for o in amb_old.values():
                _gate_ambiguous(o, "old",
                                [_cand(n, new_f, "new") for n in edges_old.get(id(o), [])],
                                "multiple_numeric_candidates")
            for n in amb_new.values():
                _gate_ambiguous(n, "new",
                                [_cand(o, old_f, "old") for o in edges_new.get(id(n), [])],
                                "multiple_numeric_candidates")
            rem_old = [c for c in rem_old if id(c) not in cos_old_ids and id(c) not in amb_old]
            rem_new = [c for c in rem_new if id(c) not in cos_new_ids and id(c) not in amb_new]

    # --- fuzzy-only leftovers: ambiguous, never confidently paired ----------
    if rem_old and rem_new:
        f_edges_old: dict[int, list[tuple[dict[str, Any], float]]] = {}
        f_edges_new: dict[int, list[tuple[dict[str, Any], float]]] = {}
        for o in rem_old:
            for n in rem_new:
                ov = _stem_overlap(str(o.get("row_label", "")), str(n.get("row_label", "")))
                if ov >= 0.5:
                    f_edges_old.setdefault(id(o), []).append((n, ov))
                    f_edges_new.setdefault(id(n), []).append((o, ov))
        if f_edges_old or f_edges_new:
            for o in rem_old:
                lst = f_edges_old.get(id(o)) or []
                if lst:
                    _gate_ambiguous(o, "old",
                                    [_cand(n, new_f, "new", {"stem_overlap": ov}) for n, ov in lst],
                                    "fuzzy_label_only_same_period" if same_period else "fuzzy_label_only_cross_period")
            for n in rem_new:
                lst = f_edges_new.get(id(n)) or []
                if lst:
                    _gate_ambiguous(n, "new",
                                    [_cand(o, old_f, "old", {"stem_overlap": ov}) for o, ov in lst],
                                    "fuzzy_label_only_same_period" if same_period else "fuzzy_label_only_cross_period")
            gated_o = {id(c) for c in rem_old if f_edges_old.get(id(c))}
            gated_n = {id(c) for c in rem_new if f_edges_new.get(id(c))}
            rem_old = [c for c in rem_old if id(c) not in gated_o]
            rem_new = [c for c in rem_new if id(c) not in gated_n]

    # --- matched-component drifts -------------------------------------------
    dur_equal_known = (dur_old == dur_new and dur_old != "UNKNOWN")
    for o, n, mk in matched:
        old_v, new_v = float(o["signed_value"]), float(n["signed_value"])
        delta = new_v - old_v
        o_cls = _sign_class(float(o["interval"][0]), float(o["interval"][1]))
        n_cls = _sign_class(float(n["interval"][0]), float(n["interval"][1]))
        both_adj = o.get("role") == "adjustment" and n.get("role") == "adjustment"
        if both_adj and o_cls in ("+", "-") and n_cls in ("+", "-") and o_cls != n_cls:
            pct = _pct_points(delta, head_new)
            rec = _base("SIGN_FLIP", o, n, delta, pct, mk)
            rec["sign_old"], rec["sign_new"] = o_cls, n_cls
            _emit_or_suppress(rec, _floors_failed(
                delta if is_ccy else None, pct))
        if both_adj and old_v != 0.0 and abs(old_v) > 0.0:
            ratio = abs(new_v) / abs(old_v)
            if ratio >= float(surge_ratio):
                pct = _pct_points(delta, head_new)
                failed = _floors_failed(delta if is_ccy else None, pct)
                rec = _base("ADJUSTMENT_MAGNITUDE_SURGE", o, n, delta, pct, mk)
                rec["surge_ratio_actual"] = ratio
                if ratio >= 1000.0:  # scale-collapse suspect (leg47), not a surge
                    rec["status"] = "SUPPRESSED"; rec["decision"] = "SUPPRESSED"; rec["contradiction"] = False
                    rec["reason"] = "SCALE_JUMP"
                    rec["magnitude_delta_usd"] = None; rec["surge_ratio"] = None; rec["surge_ratio_actual"] = None
                    rec["impact_usd"] = None; rec["impact_usd_abs"] = None; rec["abs_delta_usd"] = None
                    rec["materiality_usd"] = None; rec["pct_of_headline"] = None; rec["pct_of_headline_abs"] = None
                    rec["percent_of_headline"] = None
                    suppressed.append(rec)
                elif failed:
                    _emit_or_suppress(rec, failed)
                elif dur_equal_known:
                    rec["surge_ratio"] = ratio
                    findings.append(rec)
                else:
                    rec["status"] = "SUPPRESSED"; rec["decision"] = "SUPPRESSED"; rec["contradiction"] = False
                    rec["reason"] = ("PERIOD_DURATION_UNKNOWN" if "UNKNOWN" in (dur_old, dur_new)
                                     else "PERIOD_DURATION_MISMATCH")
                    rec["magnitude_delta_usd"] = None; rec["surge_ratio"] = None; rec["surge_ratio_actual"] = None
                    rec["impact_usd"] = None; rec["impact_usd_abs"] = None; rec["abs_delta_usd"] = None
                    rec["materiality_usd"] = None; rec["pct_of_headline"] = None; rec["pct_of_headline_abs"] = None
                    rec["percent_of_headline"] = None
                    suppressed.append(rec)
        oc, nc = o.get("cap"), n.get("cap")
        if oc and (not nc or (nc and nc.get("kind") == oc.get("kind")
                              and float(nc["value"]) > float(oc["value"]))):
            cap_removed = nc is None
            cap_delta = (None if cap_removed else float(nc["value"]) - float(oc["value"]))
            impact: float | None = None
            if not cap_removed and oc.get("kind") == "percent":
                impact = (cap_delta / 100.0) * abs(head_new)
            elif not cap_removed and oc.get("kind") == "currency":
                impact = cap_delta
            pct = _pct_points(impact, head_new) if impact is not None else None
            if oc.get("kind") == "percent" and impact is not None and head_new:
                pct = 100.0 * abs(impact) / abs(head_new)
            rec = _base("CAP_WIDENED", o, n, impact, pct, mk)
            rec["cap_old"], rec["cap_new"] = oc, nc
            rec["cap_kind"] = oc.get("kind")
            rec["cap_delta"] = cap_delta
            rec["cap_removed"] = cap_removed
            if cap_removed or impact is None:
                rec["floors_failed"] = []
                findings.append(rec)
            else:
                _emit_or_suppress(rec, _floors_failed(impact, pct))

    # --- genuine additions / drops (materiality-floored) --------------------
    for n in rem_new:
        impact = float(n["signed_value"])
        pct = _pct_points(impact, head_new)
        rec = _base("ADDED_ADJUSTMENT", None, n, impact, pct, "added")
        rec["prior_period_value"] = None
        _emit_or_suppress(rec, _floors_failed(impact if is_ccy else None, pct))
    for o in rem_old:
        impact = -float(o["signed_value"])
        pct = _pct_points(impact, head_old)
        rec = _base("DROPPED_ADJUSTMENT", o, None, impact, pct, "dropped")
        rec["new_component"] = None
        _emit_or_suppress(rec, _floors_failed(impact if is_ccy else None, pct))
    return findings, cosmetics, suppressed

def diff_reconciliation_formulas(
    docs: dict[str, Document] | Sequence[Any],
    *,
    doc_ids: Sequence[str] | None = None,
    roles: Sequence[str | None] | None = None,
    tol: float = 0.01,
    rel_tol: float = 1e-4,
    filed_as_of: Sequence[str | None] | Mapping[str, str | None] | None = None,
    tbls_by_id: Mapping[int, Sequence[dict[str, Any]]] | None = None,
    min_abs_usd: float = 100_000.0,
    min_rel_impact_pct: float = 1.0,
    surge_ratio: float = 1.5,
) -> dict[str, Any]:
    """Structurally diff verified additive reconciliation bridges at $0.

    Bridges are extracted per filing/period, verified on signed intervals,
    paired across consecutive filings (same headline/unit/period first, a
    lone bridge rolls forward), then component-matched: exact, cosmetic
    rename (same-period numeric identity only; ambiguous/fuzzy leftovers
    GATE-suppressed), then materiality floors (min_abs_usd AND
    min_rel_impact_pct; failing either suppresses as IMMATERIAL).
    Surge is duration-gated to equal known durations (3M/6M/9M/FY).
    """
    if float(min_abs_usd) < 0: raise ValueError("min_abs_usd must be >= 0")
    if float(min_rel_impact_pct) < 0: raise ValueError("min_rel_impact_pct must be >= 0")
    if float(surge_ratio) < 1.0: raise ValueError("surge_ratio must be >= 1")
    entries, filed_list, order_corrected = _order_entries(
        _normalize_doc_inputs(docs, doc_ids, roles), filed_as_of)

    formulas_by_doc: dict[str, list[dict[str, Any]]] = {}
    unverified_all: list[dict[str, Any]] = []
    _eval_cache: dict[Any, Any] = {}
    for idx, (did, doc, _rl) in enumerate(entries):
        tbls = tbls_by_id.get(id(doc)) if tbls_by_id else None
        if tbls is None: tbls = tables_to_json(doc)
        fs, unv = _extract_recon_formulas(doc, did, idx, list(tbls),
                                          tol=float(tol), rel_tol=float(rel_tol),
                                          eval_cache=_eval_cache)
        formulas_by_doc[did] = fs
        unverified_all.extend(unv)

    thresholds = {"min_abs_usd": float(min_abs_usd), "min_rel_impact_pct": float(min_rel_impact_pct),
                  "min_rel_impact_fraction": float(min_rel_impact_pct) / 100.0, "semantics": "AND",
                  "surge_ratio": float(surge_ratio)}
    findings: list[dict[str, Any]] = []
    cosmetics: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    pairs_out: list[dict[str, Any]] = []
    unpaired_all: list[dict[str, Any]] = []
    for idx in range(len(entries) - 1):
        old_id, _od, _orl = entries[idx]
        new_id, _nd, _nrl = entries[idx + 1]
        old_fs = formulas_by_doc.get(old_id) or []
        new_fs = formulas_by_doc.get(new_id) or []
        trans_pairs, trans_unpaired = _pair_formula_transition(old_fs, new_fs)
        unpaired_all.extend(trans_unpaired)
        for o_f, n_f, mtype in trans_pairs:
            f_find, f_cos, f_sup = _diff_formula_pair(
                o_f, n_f, mtype, tol=float(tol), rel_tol=float(rel_tol),
                min_abs_usd=float(min_abs_usd),
                min_rel_impact_pct=float(min_rel_impact_pct),
                surge_ratio=float(surge_ratio))
            findings.extend(f_find); cosmetics.extend(f_cos); suppressed.extend(f_sup)
            pairs_out.append({
                "headline_key": n_f["headline_key"], "headline_label_old": o_f["headline_label"],
                "headline_label_new": n_f["headline_label"], "period_key_old": o_f["period_key"],
                "period_key_new": n_f["period_key"], "period_match": o_f["period_key"] == n_f["period_key"],
                "overlapping_periods": ([o_f["period_key"]] if o_f["period_key"] == n_f["period_key"] else []),
                "period_duration_old": o_f["period_duration"], "period_duration_new": n_f["period_duration"],
                "match_type": mtype, "unit_kind": n_f["unit_kind"], "headline_value": float(n_f["headline_value"]),
                "headline_value_old": float(o_f["headline_value"]), "headline_value_new": float(n_f["headline_value"]),
                "doc_id_old": old_id, "doc_id_new": new_id, "doc_index_old": idx, "doc_index_new": idx + 1,
                "atoms_old": _formula_atoms(o_f), "atoms_new": _formula_atoms(n_f), "old_formula": o_f,
                "new_formula": n_f, "finding_count": len(f_find), "cosmetic_count": len(f_cos),
                "suppressed_count": len(f_sup)})

    kind_counts: dict[str, int] = {}
    for f in findings: kind_counts[str(f["kind"])] = kind_counts.get(str(f["kind"]), 0) + 1
    total_formulas = sum(len(v) for v in formulas_by_doc.values())
    paired_n = len(pairs_out)
    gated_n = sum(1 for s in suppressed if s.get("status") == "GATE")
    decision = ("VERIFIED" if (paired_n > 0 and not findings and gated_n == 0)
                else "NEEDS_REVIEW")
    return {"version": FORMULA_DRIFT_VERSION, "decision": decision, "findings": findings, "items": findings,
            "drift_findings": findings, "cosmetic_renames": cosmetics, "cosmetic_rename_count": len(cosmetics),
            "suppressed": suppressed, "suppressed_immaterial": [s for s in suppressed if s.get("reason") == "IMMATERIAL"],
            "suppressed_count": len(suppressed), "gated_count": gated_n, "pairs": pairs_out, "paired_count": paired_n,
            "compared_count": paired_n, "formulas_by_doc": formulas_by_doc,
            "formulas": [f for v in formulas_by_doc.values() for f in v], "formula_count": total_formulas,
            "unpaired_formulas": unpaired_all, "unpaired_count": len(unpaired_all),
            "unverified_formulas": unverified_all, "unverified_count": len(unverified_all),
            "drift_count": len(findings), "kind_counts": dict(kind_counts), "classification_counts": dict(kind_counts),
            "added_count": kind_counts.get("ADDED_ADJUSTMENT", 0), "dropped_count": kind_counts.get("DROPPED_ADJUSTMENT", 0),
            "sign_flip_count": kind_counts.get("SIGN_FLIP", 0), "cap_widened_count": kind_counts.get("CAP_WIDENED", 0),
            "magnitude_surge_count": kind_counts.get("ADJUSTMENT_MAGNITUDE_SURGE", 0),
            "doc_ids": [did for did, _d, _r in entries], "filed_as_of": list(filed_list),
            "order_corrected_by_filed_as_of": bool(order_corrected), "materiality_floors": dict(thresholds),
            "thresholds": dict(thresholds), "checked": {"formulas_extracted": total_formulas,
            "pairs_checked": paired_n, "docs": len(entries)}}

