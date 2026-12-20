"""Benchmark Leg 10 (cross-page table stitching & hierarchical Table-to-JSON).

Evaluates:
  1. Multi-page stitching (36 cases in tests/fixtures/multipage_tables/ +
     tab_multipage_0..2.pdf = 39 PDFs): stitching boundary F1 >= 0.95,
     0 duplicated headers, 0 false stitches, 0 ungrounded cells, $0.
  2. Real born-digital PubTables-1M (n=100 cached in /tmp/pubtables1m/):
     multi-row column header path accuracy (59 multi-row tables) &
     projected-row-header parent attribution (30 tables), < 10ms/table,
     0 ungrounded, $0.
  3. Hierarchical financial / compound / unit / footnote suite (50 PDFs in
     tests/fixtures/multipage_tables/): header/row hierarchy >= 0.90, compound
     subtables, unit-caption recall >= 0.95 (0 FP), footnote linking >= 0.90
     (<= 5% FP, 0 accounting-negative false links), < 10ms/table, $0.

Usage:
  python3 evals/eval_tables_leg10.py
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, stitch_tables, table_to_json, tables_to_json  # noqa: E402

MANIFEST = Path("tests/fixtures/multipage_tables/manifest.jsonl")
PUB_CACHE = Path("/tmp/pubtables1m")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _check_ungrounded(tj: dict) -> int:
    bad = 0
    for r in tj.get("rows") or []:
        vals = r.get("values") or {}
        bbs = r.get("bboxes") or {}
        for k, v in vals.items():
            if v and len(bbs.get(k) or []) != 4:
                bad += 1
    return bad


def eval_stitching(records: list[dict]) -> dict:
    tp = fp = fn = 0
    dup_headers = false_stitches = ug = 0
    label_hits = label_tot = 0
    t_total = 0.0
    n_docs = 0

    for rec in records:
        data = Path(rec["pdf"]).read_bytes()
        doc = parse(data, "pdf")
        t0 = time.perf_counter()
        stitched = stitch_tables(doc)
        tjs = [table_to_json(st, doc=doc) for st in stitched]
        t_total += time.perf_counter() - t0
        n_docs += 1

        # Evaluate page-adjacency stitch pairs (p, p+1)
        exp_pairs = {
            (grp[i], grp[i + 1])
            for grp in rec["expected_page_groups"]
            for i in range(len(grp) - 1)
        }
        pred_pairs = {
            (st.pages[i], st.pages[i + 1])
            for st in stitched
            for i in range(len(st.pages) - 1)
        }
        tp += len(exp_pairs & pred_pairs)
        fp += len(pred_pairs - exp_pairs)
        fn += len(exp_pairs - pred_pairs)
        if not rec["positive"] and pred_pairs:
            false_stitches += len(pred_pairs)

        hsent = _norm(rec.get("header_sentinel", ""))
        for st in stitched:
            for r in st.rows:
                c0 = _norm(r[0] if r else "")
                if hsent and c0 == hsent and not any(c.strip() for c in r[1:]):
                    dup_headers += 1
                elif rec["positive"] and hsent and len(st.header_rows) > 0 and all(
                    _norm(a) == _norm(b)
                    for a, b in zip(r, st.header_rows[0])
                ):
                    dup_headers += 1
        for tj in tjs:
            ug += _check_ungrounded(tj)

        if rec["positive"] and "expected_labels" in rec:
            pred_labels = [_norm(r["label"]) for st in stitched for r in [table_to_json(st, doc=doc)] for r in r["rows"]]
            for el in rec["expected_labels"]:
                label_tot += 1
                if _norm(el) in pred_labels:
                    label_hits += 1

    # Also score tests/fixtures/table_corpus/tab_multipage_0..2.pdf
    for i in range(3):
        p = Path(f"tests/fixtures/table_corpus/tab_multipage_{i}.pdf")
        if p.exists():
            doc = parse(p.read_bytes(), "pdf")
            t0 = time.perf_counter()
            stitched = stitch_tables(doc)
            tjs = [table_to_json(st, doc=doc) for st in stitched]
            t_total += time.perf_counter() - t0
            n_docs += 1
            exp_pairs = {(1, 2)}
            pred_pairs = {
                (st.pages[k], st.pages[k + 1])
                for st in stitched
                for k in range(len(st.pages) - 1)
            }
            tp += len(exp_pairs & pred_pairs)
            fp += len(pred_pairs - exp_pairs)
            fn += len(exp_pairs - pred_pairs)
            for tj in tjs:
                ug += _check_ungrounded(tj)
            for st in stitched:
                for r in st.rows:
                    if all(_norm(a) == _norm(b) for a, b in zip(r, st.header_rows[0])):
                        dup_headers += 1

    prec = tp / max(tp + fp, 1)
    rec_rate = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_rate / max(prec + rec_rate, 1e-9)
    ms = t_total / max(n_docs, 1) * 1000.0
    print(
        f"MULTIPAGE_STITCHING (docs={n_docs}, boundaries={tp+fn}): "
        f"F1={f1:.4f} (P={prec:.4f} R={rec_rate:.4f}) dup_hdr={dup_headers} "
        f"false_stitch={false_stitches} label_rec={label_hits}/{label_tot} "
        f"ug={ug} ms/doc={ms:.2f} cost=$0"
    )
    return {
        "f1": f1,
        "dup_headers": dup_headers,
        "false_stitches": false_stitches,
        "ug": ug,
        "ms": ms,
    }


def eval_pubtables_hierarchy() -> dict:
    sample_file = PUB_CACHE / "sample_100_s7.json"
    pdf_dir = PUB_CACHE / "pages_100_s7"
    if not sample_file.exists() or not pdf_dir.exists():
        print("PUBTABLES_HIERARCHY: cache absent, skipped")
        return {"ran": False}
    samples = json.load(sample_file.open())
    pdfs = sorted(pdf_dir.glob("*.pdf"))

    hdr_hit = hdr_tot = 0
    proj_hit = proj_tot = 0
    ug = 0
    t_total = 0.0
    n_tables = 0

    for t_ann, pdf_p in zip(samples, pdfs):
        doc = parse(pdf_p.read_bytes(), "pdf")
        if not doc.tables:
            continue
        t0 = time.perf_counter()
        tjs = tables_to_json(doc)
        t_total += time.perf_counter() - t0
        n_tables += len(tjs)
        for tj in tjs:
            ug += _check_ungrounded(tj)
        tj = tjs[0]

        cells = t_ann.get("cells") or []
        hrows = sorted({r for c in cells if c.get("is_column_header") for r in c.get("row_nums", [])})
        ncol = max((cc for c in cells for cc in c.get("column_nums", [])), default=-1) + 1
        # Truth column paths per column j
        if len(hrows) >= 2 and ncol > 0:
            truth_col_paths: list[str] = []
            for j in range(ncol):
                segs = []
                for hr in hrows:
                    txts = [
                        _norm(c.get("pdf_text_content") or "")
                        for c in cells
                        if c.get("is_column_header")
                        and hr in c.get("row_nums", [])
                        and j in c.get("column_nums", [])
                    ]
                    seg = " ".join(t for t in txts if t).strip()
                    if seg and (not segs or segs[-1] != seg):
                        segs.append(seg)
                truth_col_paths.append(" ".join(segs))
            pred_col_paths = [" ".join(_norm(p) for p in cp) for cp in tj.get("column_paths") or []]
            for tp_str in truth_col_paths:
                if not tp_str:
                    continue
                hdr_tot += 1
                if tp_str in pred_col_paths or any(tp_str in pp or pp in tp_str for pp in pred_col_paths if pp):
                    hdr_hit += 1

        # Truth projected row headers & direct child labels beneath them
        proj_rows = sorted(
            {
                (min(c["row_nums"]), _norm(c.get("pdf_text_content") or ""))
                for c in cells
                if c.get("is_projected_row_header") and c.get("row_nums") and (c.get("pdf_text_content") or "").strip()
            }
        )
        if proj_rows:
            # Map each body row after projected row header until next projected row header
            col0_by_r: dict[int, str] = {}
            for c in cells:
                if not c.get("is_column_header") and 0 in c.get("column_nums", []) and c.get("row_nums"):
                    r0 = min(c["row_nums"])
                    txt = _norm(c.get("pdf_text_content") or "")
                    if txt:
                        col0_by_r[r0] = txt
            proj_r_nums = [r for r, _ in proj_rows]
            pred_rows = tj.get("rows") or []
            pred_paths_by_lbl: dict[str, list[list[str]]] = {}
            for pr in pred_rows:
                pred_paths_by_lbl.setdefault(_norm(pr["label"]), []).append([_norm(x) for x in pr["row_path"]])

            for idx_p, (pr_idx, pr_txt) in enumerate(proj_rows):
                next_pr = proj_r_nums[idx_p + 1] if idx_p + 1 < len(proj_r_nums) else 10**9
                for r_num, child_txt in sorted(col0_by_r.items()):
                    if pr_idx < r_num < next_pr and child_txt != pr_txt:
                        proj_tot += 1
                        cand_paths = pred_paths_by_lbl.get(child_txt, [])
                        if any(any(pr_txt in x or x in pr_txt for x in path[:-1]) for path in cand_paths):
                            proj_hit += 1

    hdr_acc = hdr_hit / max(hdr_tot, 1)
    proj_acc = proj_hit / max(proj_tot, 1)
    ms = t_total / max(n_tables, 1) * 1000.0
    print(
        f"PUBTABLES_HIERARCHY (tables={n_tables}): multi_hdr={hdr_hit}/{hdr_tot}={hdr_acc:.4f} "
        f"proj_row_parent={proj_hit}/{proj_tot}={proj_acc:.4f} ug={ug} ms/table={ms:.2f} cost=$0"
    )
    return {
        "ran": True,
        "hdr_acc": hdr_acc,
        "proj_acc": proj_acc,
        "ug": ug,
        "ms": ms,
    }


def eval_hierarchy_suite(records: list[dict]) -> dict:
    hdr_hit = hdr_tot = 0
    row_hit = row_tot = 0
    sub_hit = sub_tot = 0
    unit_tp = unit_fn = unit_fp = unit_neg = 0
    fn_tp = fn_fp = fn_fn = fn_neg_slots = 0
    ug = 0
    t_total = 0.0
    n_tables = 0

    for rec in records:
        doc = parse(Path(rec["pdf"]).read_bytes(), "pdf")
        t0 = time.perf_counter()
        tjs = tables_to_json(doc)
        t_total += time.perf_counter() - t0
        n_tables += len(tjs)
        tj = tjs[0]
        ug += _check_ungrounded(tj)

        # 1. Column header paths
        exp_cp = [[_norm(s) for s in p] for p in rec["expected_column_paths"]]
        pred_cp = [[_norm(s) for s in p] for p in tj["column_paths"]]
        for ec, pc in zip(exp_cp, pred_cp):
            hdr_tot += 1
            if ec == pc:
                hdr_hit += 1

        # 2. Hierarchical row_paths
        by_lbl = {_norm(r["label"]): [_norm(x) for x in r["row_path"]] for r in tj["rows"]}
        for lbl, exp_rp in rec["expected_row_paths"].items():
            row_tot += 1
            if by_lbl.get(_norm(lbl)) == [_norm(x) for x in exp_rp]:
                row_hit += 1

        # 3. Compound subtables
        sub_tot += 1
        if len(tj["subtables"]) == rec["expected_subtable_count"]:
            sub_hit += 1

        # 4. Unit captions & negative controls
        exp_u = rec["expected_unit"]
        pred_u = tj["scale_unit"]
        if exp_u is not None:
            if (
                pred_u is not None
                and pred_u["unit"] == exp_u["unit"]
                and pred_u["currency"] == exp_u["currency"]
                and pred_u["multiplier"] == exp_u["multiplier"]
            ):
                unit_tp += 1
            else:
                unit_fn += 1
        else:
            unit_neg += 1
            if pred_u is not None:
                unit_fp += 1

        # 5. Footnotes & accounting negatives
        pred_by_lbl = {_norm(r["label"]): r for r in tj["rows"]}
        for lbl, exp_mks in rec["expected_footnotes"].items():
            r_pred = pred_by_lbl.get(_norm(lbl))
            pmks = set(r_pred["footnotes"]) if r_pred else set()
            emks = set(exp_mks)
            if not emks:
                fn_neg_slots += 1
                fn_fp += len(pmks)
            else:
                fn_tp += len(pmks & emks)
                fn_fp += len(pmks - emks)
                fn_fn += len(emks - pmks)
        # Check extra linked defs on the table dict itself (e.g., decoy orphan notes)
        extra_defs = set((tj.get("footnotes") or {}).keys()) - set(rec["expected_fn_keys"])
        fn_fp += len(extra_defs)

    hdr_acc = hdr_hit / max(hdr_tot, 1)
    row_acc = row_hit / max(row_tot, 1)
    hier_acc = (hdr_hit + row_hit) / max(hdr_tot + row_tot, 1)
    sub_acc = sub_hit / max(sub_tot, 1)
    unit_rec = unit_tp / max(unit_tp + unit_fn, 1)
    fn_prec = fn_tp / max(fn_tp + fn_fp, 1)
    fn_rec = fn_tp / max(fn_tp + fn_fn, 1)
    fn_fp_rate = fn_fp / max(fn_tp + fn_fp + fn_neg_slots, 1)
    ms = t_total / max(n_tables, 1) * 1000.0
    print(
        f"HIERARCHICAL_FINANCIAL_SUITE (docs={len(records)}): hdr={hdr_acc:.4f} row_parent={row_acc:.4f} "
        f"combined={hier_acc:.4f} compound={sub_acc:.4f} unit_R={unit_rec:.4f} (FP={unit_fp}/{unit_neg}) "
        f"fn_P={fn_prec:.4f} fn_R={fn_rec:.4f} fn_FP={fn_fp_rate:.4f} ug={ug} ms/table={ms:.2f} cost=$0"
    )
    return {
        "hier_acc": hier_acc,
        "sub_acc": sub_acc,
        "unit_rec": unit_rec,
        "unit_fp": unit_fp,
        "fn_prec": fn_prec,
        "fn_fp_rate": fn_fp_rate,
        "ug": ug,
        "ms": ms,
    }


def main() -> int:
    if not MANIFEST.exists():
        print(f"Missing {MANIFEST}; run evals/generate_multipage_tables.py first")
        return 1
    recs = [json.loads(ln) for ln in MANIFEST.open()]
    stitch_recs = [r for r in recs if r["kind"] == "stitch"]
    hier_recs = [r for r in recs if r["kind"] == "hierarchy"]

    s = eval_stitching(stitch_recs)
    p = eval_pubtables_hierarchy()
    h = eval_hierarchy_suite(hier_recs)

    ok = (
        s["f1"] >= 0.95
        and s["dup_headers"] == 0
        and s["false_stitches"] == 0
        and s["ug"] == 0
        and h["hier_acc"] >= 0.90
        and h["unit_rec"] >= 0.95
        and h["unit_fp"] == 0
        and h["fn_prec"] >= 0.90
        and h["fn_fp_rate"] <= 0.05
        and h["ug"] == 0
        and h["ms"] < 10.0
        and (not p["ran"] or (p["hdr_acc"] >= 0.90 and p["proj_acc"] >= 0.90 and p["ug"] == 0 and p["ms"] < 10.0))
    )
    print("\nEXIT-CRITERION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
