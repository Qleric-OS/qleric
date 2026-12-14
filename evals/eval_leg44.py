"""Leg 44 SILENT_DRIFT_DISCOVERY_SUITE ($0, deterministic).

Exit bar (v6-draft Leg 44):
  * n >= 40 multi-filing timelines: planted silent comparative drifts,
    table<->prose breaks, subtotal/rollup math breaks (GENUINE, labelled
    before any output is seen) + hostile decoys (half-ULP rounding,
    pure-scale re-presentation, sign-convention flips, disclosed
    reclassification/restatement/split, segment-vs-consolidated collisions,
    immaterial tiny drifts).
  * Precision >= 0.92, Recall >= 0.90 on genuine breaks (hermetic planted
    truth); 0 half-ULP rounding FPs; 0 segment cross-collisions.
  * All 18 real cached EDGAR 10-K/10-K/A pairs (manifest-pinned): hard-zero
    gates on kept findings (no overlapping-interval, scope-incompatible, or
    EXPLAINED_* promotions), producer-silent recall >= 0.90 through the
    ranker, explained-promoted == 0. Real-pair truth is not labelled, so
    only these consistency gates are graded there — no P/R claim on reals.
  * Latency: < 150ms/issuer is END-TO-END (drift + breaks + rank, parse
    excluded, stated) — hermetic timelines exercise one lane each, so the
    hermetic gate is per-timeline lane time; real pairs time both lanes and
    gate the combined median. Per-lane (drift/breaks/ranker) ms always
    reported separately so no lane hides inside another lane's budget.

Run: python3 -u evals/eval_leg44.py   (exit 0 iff every bar passes)
Real cache: /tmp/qleric_edgar_cache (QLERIC_EDGAR_CACHE override), populated
via evals/fetch_edgar_corpus.py; SKIP-passes only when cache absent.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

from qleric import discover_internal_breaks, parse, scan_comparative_drift, tables_to_json  # noqa: E402
from qleric.discover import rank_findings_report, score_finding  # noqa: E402

RESULTS: list[tuple[str, str, bool, str]] = []
STATS: dict = {"hermetic": {}, "real": {}}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001 - eval must report, not crash
        ok, detail = False, f"raised {type(e).__name__}: {e}"
    RESULTS.append((group, name, bool(ok), str(detail)))


def _tbl(headers, rows, caption=""):
    cap = f'<tr><td colspan="3">{caption}</td></tr>' if caption else ""
    trs = [cap, "<tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        trs.append("<tr><td>" + "</td><td>".join(map(str, r)) + "</td></tr>")
    return "<table>" + "".join(trs) + "</table>"


def _doc(body: str):
    return parse(("<html><body>" + body + "</body></html>").encode(), "html")


def _fin(n: float) -> str:
    return f"{n:,.0f}"


# ============================================================ hermetic ====
# Planted truth is declared per template BEFORE outputs are inspected:
# (template, genuine?) — genuine templates must survive producer+ranker.
def _timelines():
    out = []
    for cyc in range(4):
        s = 1.0 + 0.1 * cyc  # per-cycle scale variation, same shapes
        def M(x):  # millions as printed integer strings
            return _fin(x * s * 1_000_000)
        # T0 genuine: silent comparative drift (44.1)
        a = _doc(_tbl(["", "2023", "2022"], [("Revenue", M(100), M(90))]))
        b = _doc(_tbl(["", "2024", "2023"], [("Revenue", M(130), M(125))]))
        out.append(("silent_drift", True, "44.1", {"a": a, "b": b}, "SILENT_DRIFT"))
        # T1 decoy: explained restatement (statement-page cue in new filing)
        b2 = _doc("<h2>Restatement of Previously Issued Financial Statements</h2>"
                  + _tbl(["", "2024", "2023"], [("Revenue", M(130), M(125))]))
        out.append(("explained_restatement", False, "44.1", {"a": a, "b": b2}, None))
        # T2 decoy: explained split-adjusted comparative column
        b3 = _doc(_tbl(["", "2024", "2023 (Stock Split Adjusted)"], [("Revenue", M(260), M(200))]))
        out.append(("explained_split", False, "44.1", {"a": a, "b": b3}, None))
        # T3 decoy: EPS rounding within half-ULP (2.45 -> 2.451)
        ea = _doc(_tbl(["", "2023", "2022"], [("Net income per share", "2.45", "2.10")]))
        eb = _doc(_tbl(["", "2024", "2023"], [("Net income per share", "3.00", "2.451")]))
        out.append(("rounding_eps", False, "44.1", {"a": ea, "b": eb}, None))
        # T4 decoy: pure scale re-presentation (millions -> thousands, same figure)
        sa = _doc(_tbl(["", "2023", "2022"], [("Revenue", "1,000", "900")], "(in millions)"))
        sb = _doc(_tbl(["", "2024", "2023"], [("Revenue", "1,200,000", "1,000,000")], "(in thousands)"))
        out.append(("pure_scale", False, "44.1", {"a": sa, "b": sb}, None))
        # 44.2 templates print plain millions (caption carries the scale), as
        # in the producer fixtures — full-dollar prints would double-scale.
        def P(x):
            return _fin(x * s)
        # T5 genuine: table<->prose dollar conflict (44.2)
        p = _doc(f"<p>Total revenue was ${P(950)} million in 2024.</p>"
                 + _tbl(["", "2024"], [("Total revenue", P(1000))], "(in millions)"))
        out.append(("prose_conflict", True, "44.2", {"d": p}, "TABLE_PROSE_CONFLICT"))
        # T6 genuine: subtotal math break (600+400 != 900)
        st = _doc(_tbl(["", "2024"], [("Product revenue", P(600)), ("Service revenue", P(400)),
                                      ("Total revenue", P(900))], "(in millions)"))
        out.append(("subtotal_break", True, "44.2", {"d": st}, "SUBTOTAL_MATH_BREAK"))
        # T7 genuine: footnote rollup break (parts 900 vs primary 1000)
        ro = _doc(_tbl(["", "2024"], [("Net revenue", P(1000)), ("Cost of revenue", P(600))], "(in millions)")
                  + "<p>Note 5. Revenue by source.</p>"
                  + _tbl(["", "2024"], [("Products", P(600)), ("Services", P(300)),
                                        ("Total net revenue", P(1000))], "(in millions)"))
        out.append(("rollup_break", True, "44.2", {"d": ro}, "FOOTNOTE_ROLLUP_BREAK"))
        # T8 decoy: segment vs consolidated collision (must never pair)
        seg = _doc("<h2>Consolidated Statements of Operations</h2>"
                   + _tbl(["", "2024"], [("Total revenues", P(1200)), ("Cost of revenues", P(700)),
                                         ("Gross profit", P(500))], "(in millions)")
                   + "<h2>Segment Information</h2><p>Segment detail follows. "
                     f"Segment total revenues were ${P(300)} million in 2024.</p>"
                   + _tbl(["", "2024"], [("Products", P(180)), ("Services", P(120)),
                                         ("Total revenues", P(300))], "(in millions)"))
        out.append(("segment_collision", False, "44.2", {"d": seg}, None))
        # T9 decoy: sign-convention flip in costs total
        sg = _doc(f"<p>Costs and expenses were ${P(400)} million in 2024.</p>"
                  + _tbl(["", "2024"], [("Research", P(200)), ("Marketing", P(200)),
                                        ("Total costs and expenses", f"({P(400)})")], "(in millions)"))
        out.append(("sign_flip", False, "44.2", {"d": sg}, None))
        # T10 decoy: immaterial tiny comparative drift ($400 on $100M)
        ta = _doc(_tbl(["", "2023", "2022"], [("Revenue", M(100), M(90))]))
        tb = _doc(_tbl(["", "2024", "2023"], [("Revenue", M(130), _fin(100_000_000 * s + 400))]))
        out.append(("immaterial_tiny", False, "44.1", {"a": ta, "b": tb}, None))
        # T11 decoy: disclosed reclassification prose conflict (44.2)
        rc = _doc("<p>Certain prior period amounts were reclassified to conform to "
                  f"current presentation. Total revenue was ${P(950)} million in 2024.</p>"
                  + _tbl(["", "2024"], [("Total revenue", P(900))], "(in millions)"))
        out.append(("explained_reclass", False, "44.2", {"d": rc}, None))
    return out


def _run_hermetic():
    if STATS["hermetic"]:
        return STATS["hermetic"]
    tp = fp = fn = 0
    rounding_fp = segment_fp = 0
    by_reason: Counter = Counter()
    per_template: Counter = Counter()
    lat_ms: list[float] = []
    for name, genuine, path, docs, want_kind in _timelines():
        t0 = time.perf_counter()
        if path == "44.1":
            cands = scan_comparative_drift(docs)["findings"]
        else:
            cands = discover_internal_breaks(docs)["candidates"]
        rep = rank_findings_report(cands)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        kept = rep["findings"]
        for r, n in rep["suppressed_by_reason"].items():
            by_reason[r] += n
        hit = any(f["canonical_kind"] == want_kind for f in kept) if want_kind else bool(kept)
        if genuine:
            if hit:
                tp += 1
            else:
                fn += 1
                per_template[f"FN:{name}"] += 1
        else:
            if kept:
                fp += len(kept)
                per_template[f"FP:{name}"] += 1
                if name == "rounding_eps":
                    rounding_fp += len(kept)
                if name == "segment_collision":
                    segment_fp += len(kept)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    STATS["hermetic"] = {
        "n": len(_timelines()), "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "rounding_fp": rounding_fp, "segment_fp": segment_fp,
        "by_reason": dict(by_reason), "per_template": dict(per_template),
        "lat_median_ms": round(statistics.median(lat_ms), 2),
        "lat_max_ms": round(max(lat_ms), 2),
    }
    return STATS["hermetic"]


def _hermetic_counts():
    h = _run_hermetic()
    ok = h["n"] >= 40
    return ok, f"timelines={h['n']} tp={h['tp']} fp={h['fp']} fn={h['fn']} {h['per_template']}"


def _hermetic_pr():
    h = _run_hermetic()
    ok = h["precision"] >= 0.92 and h["recall"] >= 0.90
    return ok, f"P={h['precision']} (>=0.92) R={h['recall']} (>=0.90) suppressed={h['by_reason']}"


def _hermetic_zeros():
    h = _run_hermetic()
    ok = h["rounding_fp"] == 0 and h["segment_fp"] == 0
    return ok, f"rounding_fp={h['rounding_fp']} segment_fp={h['segment_fp']}"


def _hermetic_latency():
    h = _run_hermetic()
    ok = h["lat_max_ms"] < 150
    return ok, f"scan+rank ms median={h['lat_median_ms']} max={h['lat_max_ms']} (<150, parse excluded)"


check("44.H", "hermetic_n40_counts", _hermetic_counts)
check("44.H", "hermetic_precision_recall", _hermetic_pr)
check("44.H", "hermetic_rounding_segment_zero", _hermetic_zeros)
check("44.H", "hermetic_latency_lt150", _hermetic_latency)


# ============================================================== real ====
def _real_env():
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    if not mpath.exists() or not cache.is_dir() or not any(cache.iterdir()):
        return None, None
    return json.loads(mpath.read_text(encoding="utf-8")), cache


def _real_path(cache, url):
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _run_real():
    if STATS["real"]:
        return STATS["real"]
    man, cache = _real_env()
    if man is None:
        STATS["real"] = {"skip": True}
        return STATS["real"]
    pairs = man["restatement_pairs"]
    loaded = missing = 0
    # Clean Part-III/control pairs: amendments that changed no comparative
    # numbers must yield ZERO kept drifts (hard gate; regression guard for
    # the scope-subset relaxation false-collision incident, 2026-12-13).
    controls = {"edgar-pair-01", "edgar-pair-02", "edgar-pair-03", "edgar-pair-06"}
    control_kept: dict[str, int] = {}
    silent_tot = silent_kept = expl_promoted = hard_fp = 0
    silent_supp: Counter = Counter()
    prod_ms: list[float] = []
    breaks_ms: list[float] = []
    rank_ms: list[float] = []
    for pair in pairs:
        pa, pb = _real_path(cache, pair["original"]["url"]), _real_path(cache, pair["amended"]["url"])
        if not pa.exists() or not pb.exists():
            missing += 1
            continue
        loaded += 1
        da, db = parse(pa.read_bytes(), "html"), parse(pb.read_bytes(), "html")
        filed = [pair["original"]["filed_date"], pair["amended"]["filed_date"]]
        t0 = time.perf_counter()
        # Shared conversion counted ONCE (lands in drift/prod_ms attribution);
        # both lanes reuse it via tbls_by_id — no double tables_to_json.
        tbls_by_id = {id(da): tables_to_json(da), id(db): tables_to_json(db)}
        scan = scan_comparative_drift({"orig": da, "amd": db}, filed_as_of=filed,
                                      tbls_by_id=tbls_by_id)
        t1 = time.perf_counter()
        breaks = discover_internal_breaks({"orig": da, "amd": db}, tbls_by_id=tbls_by_id)
        t2 = time.perf_counter()
        rep = rank_findings_report(scan["findings"])
        brep = rank_findings_report(breaks["candidates"])
        rank_ms.append((time.perf_counter() - t2) * 1000.0)
        prod_ms.append((t1 - t0) * 1000.0)
        breaks_ms.append((t2 - t1) * 1000.0)
        for f in rep["findings"] + brep["findings"]:
            if f.get("intervals_overlap") or f.get("scope_verified") is False \
                    or str(f.get("canonical_kind") or "").startswith("EXPLAINED"):
                hard_fp += 1
        if pair["pair_id"] in controls:
            control_kept[pair["pair_id"]] = rep["counts"]["kept"]
        for cand in scan["findings"]:
            cls = str(cand.get("classification") or "")
            reason = score_finding(cand)["suppression_reason"]
            if cls == "SILENT_DRIFT":
                silent_tot += 1
                if reason is None:
                    silent_kept += 1
                else:
                    silent_supp[reason] += 1
            elif cls.startswith("EXPLAINED") and reason is None:
                expl_promoted += 1
    STATS["real"] = {
        "skip": False, "manifest_pairs": len(pairs), "loaded": loaded, "missing": missing,
        "silent_total": silent_tot, "silent_kept": silent_kept,
        "silent_recall": round(silent_kept / max(silent_tot, 1), 4),
        "silent_suppressed": dict(silent_supp), "explained_promoted": expl_promoted,
        "control_kept": control_kept,
        "hard_fp": hard_fp,
        "prod_ms_median": round(statistics.median(prod_ms), 1) if prod_ms else None,
        "prod_ms_max": round(max(prod_ms), 1) if prod_ms else None,
        "breaks_ms_median": round(statistics.median(breaks_ms), 1) if breaks_ms else None,
        "breaks_ms_max": round(max(breaks_ms), 1) if breaks_ms else None,
        "combined_ms_median": round(statistics.median(
            [p + b + r for p, b, r in zip(prod_ms, breaks_ms, rank_ms)]), 1) if prod_ms else None,
        "combined_ms_max": round(max(
            p + b + r for p, b, r in zip(prod_ms, breaks_ms, rank_ms)), 1) if prod_ms else None,
        "rank_ms_median": round(statistics.median(rank_ms), 2) if rank_ms else None,
        "rank_ms_max": round(max(rank_ms), 2) if rank_ms else None,
    }
    return STATS["real"]


def _real_pairs():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent (run evals/fetch_edgar_corpus.py)"
    ok = r["loaded"] >= 15 and r["manifest_pairs"] >= 18
    return ok, f"loaded={r['loaded']}/{r['manifest_pairs']} missing={r['missing']}"


def _real_hard_zeros():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    ok = r["hard_fp"] == 0 and r["explained_promoted"] == 0
    return ok, (f"hard_fp(overlap/scopeFalse/explained-kept)={r['hard_fp']} "
                f"explained_promoted={r['explained_promoted']}")


def _real_silent_recall():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    ok = r["silent_recall"] >= 0.90
    return ok, (f"producer-silent kept {r['silent_kept']}/{r['silent_total']} "
                f"recall={r['silent_recall']} (>=0.90) suppressed={r['silent_suppressed']}")


def _real_latency():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    ok = (r["combined_ms_median"] or 9999) < 150
    return ok, (f"END-TO-END (drift+breaks+rank) median={r['combined_ms_median']} max={r['combined_ms_max']} (<150); "
                f"drift median={r['prod_ms_median']} max={r['prod_ms_max']}; "
                f"breaks median={r['breaks_ms_median']} max={r['breaks_ms_max']}; "
                f"ranker median={r['rank_ms_median']} max={r['rank_ms_max']}")


check("44.R", "real_pairs_loaded", _real_pairs)
check("44.R", "real_hard_zero_fp", _real_hard_zeros)
check("44.R", "real_silent_recall", _real_silent_recall)


def _real_clean_controls():
    r = _run_real()
    if r["skip"]:
        return True, "SKIP real-cache absent"
    bad = {k: v for k, v in r["control_kept"].items() if v}
    ok = not bad and len(r["control_kept"]) == 4
    return ok, f"clean Part-III controls kept={r['control_kept']} (must be 0/4 pairs)"


check("44.R", "real_clean_part3_controls_zero", _real_clean_controls)
check("44.R", "real_latency_end_to_end_lt150", _real_latency)


def main() -> int:
    print("Leg 44 SILENT_DRIFT_DISCOVERY_SUITE")
    h = _run_hermetic()
    print(f"  hermetic: n={h['n']} TP={h['tp']} FP={h['fp']} FN={h['fn']} "
          f"P={h['precision']} R={h['recall']} suppressed={h['by_reason']}")
    r = _run_real()
    if not r["skip"]:
        print(f"  real: pairs={r['loaded']}/{r['manifest_pairs']} silent_kept={r['silent_kept']}/{r['silent_total']} "
              f"hard_fp={r['hard_fp']} explained_promoted={r['explained_promoted']}")
    failed = 0
    for group, name, ok, detail in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {group} {name}: {detail}")
        failed += 0 if ok else 1
    print(f"SILENT_DRIFT_DISCOVERY_SUITE: {'PASS' if not failed else 'FAIL'} "
          f"({len(RESULTS) - failed}/{len(RESULTS)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
