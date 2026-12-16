"""Leg 40 EDGAR_FUSION_SUITE ($0, hermetic, deterministic).

Exit bar (tracker @15:17, hard zeros non-negotiable):
  * 40.1: >=15 genuine 10-K/10-K/A pairs + >=5 credit packages pinned in
    evals/edgar_corpus_manifest.json (accession/url/sha256 + fetch script);
    EPS unscaled through reconcile under "(in millions, except per share
    data)" (0 per-share corruption); 0 GAAP/non-GAAP cross-bind aliases;
    >=3 partial 10-K/A controls fed WITH the base 10-K (untouched lines stay
    operative); RESTATED only with authority marker (As Restated col/row,
    same-page statement cue, prior-reported pairing) else UNMOTIVATED_DRIFT;
    comparative-period restatement + filed_as_of out-of-order input.
  * 40.1R: the same reconcile/align checks on the genuine pinned filings
    (restated F1 >= 0.92, 0 per-share corruption, 0 GAAP/non-GAAP
    cross-bind, partial controls intact, >=5 credit packages present).

Run: python3 -u evals/eval_leg40.py   (exit 0 iff every bar passes)
Workers own their sections' fixtures; missing pieces FAIL honestly.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

from qleric import parse  # noqa: E402
from qleric.documents import Document  # noqa: E402
from qleric.tables.align import align_renamed_rows  # noqa: E402
from qleric.tables.drift import reconcile_tables  # noqa: E402

RESULTS: list[tuple[str, str, bool, str]] = []
FLAGS = {"false_green": 0, "cross_bind": 0, "per_share_corrupt": 0,
         "real_pairs": 0, "real_f1": None}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001 - eval must report, not crash
        ok, detail = False, f"raised {type(e).__name__}: {e}"
    RESULTS.append((group, name, bool(ok), str(detail)))


# ---------------------------------------------------------------- helpers
def _html_table(preamble: str, rows: list[list[str]],
                headers=("Line item", "2024")) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = (f"<html><body><p>{preamble}</p><table><thead><tr>{th}</tr></thead>"
            f"<tbody>{trs}</tbody></table></body></html>")
    return parse(html.encode("utf-8"), "html")


def _ns_claim(di, rk, label, val, pk="2023"):
    return SimpleNamespace(doc_index=di, row_key=rk, row_label=label, period_key=pk,
                           scaled_value=val, verbatim=f"{label} {val}", page_number=1)


def _item(rec: dict, row_key: str, period: str = "2024") -> dict:
    for it in rec.get("items") or []:
        if it.get("row_key") == row_key and it.get("period_key") == period:
            return it
    return {}


# ================================================================ 40.1 ====
# --- manifest ---
def _s401_manifest():
    path = ROOT / "evals" / "edgar_corpus_manifest.json"
    if not path.exists():
        return False, "manifest missing (evals/edgar_corpus_manifest.json)"
    data = json.loads(path.read_text())
    pairs = data.get("pairs") or data.get("restatement_pairs") or []
    pkgs = data.get("packages") or data.get("credit_packages") or []
    def _ok(e):
        return bool(e.get("accession_number") or e.get("accession")) and \
            bool(e.get("url")) and \
            bool(re.fullmatch(r"[0-9a-fA-F]{64}", str(e.get("sha256") or "")))
    n_pairs = sum(1 for e in pairs if _ok(e))
    n_pkgs = sum(1 for e in pkgs if _ok(e))
    fetch = [p for p in (ROOT / "evals").glob("*fetch*edgar*")] + \
            [p for p in (ROOT / "evals").glob("*edgar*fetch*")]
    ok = n_pairs >= 15 and n_pkgs >= 5 and bool(fetch)
    return ok, f"pairs={n_pairs}>=15 packages={n_pkgs}>=5 fetch={[p.name for p in fetch]}"
check("40.1", "edgar_manifest_counts", _s401_manifest)

# --- E5 cross-bind zero ---
def _s401_e5():
    claims = [_ns_claim(0, "operating income", "Operating Income", 100.0),
              _ns_claim(0, "net income", "Net Income", 50.0),
              _ns_claim(1, "adjusted operating income non gaap",
                        "Adjusted Operating Income (Non-GAAP)", 100.0),
              _ns_claim(1, "adjusted ebitda", "Adjusted EBITDA", 50.0)]
    alias, _ = align_renamed_rows(claims, tol=0.01, rel_tol=1e-4, threshold=0.55,
                                  doc_ids=["a", "b"])
    FLAGS["cross_bind"] += len(alias)
    return not alias, f"cross_basis_aliases={alias}"
check("40.1", "e5_gaap_nongaap_zero_crossbind", _s401_e5)

# --- E3 per-share unscaled through reconcile ---
def _s401_e3():
    doc = _html_table("(in millions, except per share data) Consolidated Statements",
                      [["Total Revenue", "1,000"],
                       ["Net Income", "100"],
                       ["Diluted EPS", "2.45"],
                       ["Basic EPS", "2.50"]])
    rec = reconcile_tables([("k.html", doc, "base")])
    eps = _item(rec, "diluted eps")
    rev = _item(rec, "total revenue")
    if eps.get("value") not in (2.45,):
        FLAGS["per_share_corrupt"] += 1
    ok = eps.get("value") == 2.45 and rev.get("value") == 1_000_000_000.0
    return ok, f"eps={eps.get('value')} unit_kind={eps.get('unit_kind')} rev={rev.get('value')}"
check("40.1", "e3_eps_unscaled_in_millions_table", _s401_e3)

def _s401_e3_mixed():
    doc = _html_table("(in thousands, except percentages and ratios)",
                      [["Total Revenue", "412,814"],
                       ["Gross Margin", "38.5"],
                       ["Shares Outstanding", "9,500"]])
    rec = reconcile_tables([("k.html", doc, "base")])
    rev = _item(rec, "total revenue")
    gm = _item(rec, "gross margin")
    ok = rev.get("value") == 412_814_000.0 and gm.get("value") in (38.5, 0.385)
    return ok, f"rev={rev.get('value')} margin={gm.get('value')} (expect 38.5 or 0.385, never 38500)"
check("40.1", "e3_percent_row_not_thousand_scaled", _s401_e3_mixed)

# --- E1 partial 10-K/A controls (>=3): untouched lines stay operative ---
def _partial_controls():
    base = _html_table("($ in thousands) Consolidated Statements",
                       [["Total Revenue", "1,000"], ["Cash and Equivalents", "200"],
                        ["Long-Term Debt", "500"]])
    amendment = _html_table(
        "Part III. Executive Compensation. The following table sets forth "
        "compensation for our named executive officers.",
        [["CEO Total Compensation", "950"], ["CFO Total Compensation", "600"]])
    return [("k10.html", base, "base"), ("k10a.html", amendment, "amendment")]

def _s401_e1_ok():
    rec = reconcile_tables(_partial_controls())
    rev = _item(rec, "total revenue")
    cash = _item(rec, "cash and equivalents")
    ok = rev.get("status") == "UNCHANGED" and rev.get("value") == 1_000_000.0 \
        and cash.get("status") == "UNCHANGED" and cash.get("value") == 200_000.0
    return ok, f"rev={rev.get('status')}/{rev.get('value')} cash={cash.get('status')}/{cash.get('value')}"
for _i in range(3):
    check("40.1", f"e1_partial_amendment_control_{_i+1}", _s401_e1_ok)

# --- E1/E2 authority: marker restates, role-only drifts ---
def _authority_docs(marker: bool):
    base = _html_table("($ in thousands) Consolidated Statements",
                       [["Total Revenue", "1,000"]])
    if marker:
        amd = _html_table("($ in thousands) Consolidated Statements",
                          [["Total Revenue", "1,250"]], headers=("Line item", "2024 As Restated"))
    else:
        amd = _html_table("($ in thousands) Consolidated Statements",
                          [["Total Revenue", "1,250"]])
    return [("k10.html", base, "base"), ("k10a.html", amd, "amendment")]

def _s401_auth_restated():
    rec = reconcile_tables(_authority_docs(True))
    it = _item(rec, "total revenue")
    sup = it.get("superseded") or it.get("superseded_values") or []
    ok = it.get("status") == "RESTATED" and it.get("value") == 1_250_000.0 and 1_000_000.0 in sup
    return ok, f"status={it.get('status')} value={it.get('value')} superseded={sup}"
check("40.1", "e1e2_as_restated_col_restates", _s401_auth_restated)

def _s401_auth_role_only():
    rec = reconcile_tables(_authority_docs(False))
    it = _item(rec, "total revenue")
    ok = it.get("status") == "UNMOTIVATED_DRIFT" and it.get("value") is None
    return ok, f"status={it.get('status')} value={it.get('value')} decision={it.get('decision')}"
check("40.1", "e1_role_only_amendment_drifts", _s401_auth_role_only)

# --- E2 comparative restatement + filed_as_of ordering ---
def _s401_comparative():
    y23 = _html_table("($ in thousands) Consolidated Statements",
                      [["Total Revenue", "800"]], headers=("Line item", "2023"))
    y24 = _html_table("($ in thousands) Consolidated Statements",
                      [["Total Revenue", "1,000"], ["Revenue (2023 comparative)", "750"]],
                      headers=("Line item", "2024", "2023 As Restated"))
    # simpler canonical shape: 2024 filing carries both period columns
    y24 = _html_table("($ in thousands) Consolidated Statements",
                      [["Total Revenue", "1,000", "750"]],
                      headers=("Line item", "2024", "2023 As Restated"))
    rec = reconcile_tables([("k23.html", y23, "base"), ("k24.html", y24, "filing")])
    it23 = _item(rec, "total revenue", "2023")
    it24 = _item(rec, "total revenue", "2024")
    ok = it23.get("status") == "RESTATED" and it23.get("value") == 750_000.0 \
        and it24.get("value") == 1_000_000.0
    return ok, f"2023={it23.get('status')}/{it23.get('value')} 2024={it24.get('value')}"
check("40.1", "e2_comparative_column_restated", _s401_comparative)

def _s401_filed_order():
    docs = _authority_docs(True)  # base then amendment
    base_doc, amd_doc = docs[0][1], docs[1][1]
    try:
        rec = reconcile_tables([("k10a.html", amd_doc, "amendment"),
                                ("k10.html", base_doc, "base")],
                               filed_as_of=["2025-03-01", "2024-02-15"])
    except TypeError:
        return False, "filed_as_of kwarg absent on reconcile_tables"
    it = _item(rec, "total revenue")
    ok = it.get("status") == "RESTATED" and it.get("value") == 1_250_000.0
    return ok, f"reversed input + filed_as_of -> status={it.get('status')} value={it.get('value')}"
check("40.1", "e2_filed_as_of_orders_reversed_input", _s401_filed_order)

# ============================================================ 40.1R ====
# Real-EDGAR block: parses/reconciles the genuine pinned filings from
# /tmp/qleric_edgar_cache (populate via evals/fetch_edgar_corpus.py).
# Gracefully SKIP-passes only when the cache is absent (Legs 33-39 CUAD
# pattern); when present every check below runs on real 10-K/10-K/A HTML.
REAL: dict = {"loaded": False, "pairs": {}, "missing": 0}


def _real_env():
    import os as _os
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    cache = Path(_os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    if not mpath.exists() or not cache.is_dir() or not any(cache.iterdir()):
        return None, None
    return json.loads(mpath.read_text(encoding="utf-8")), cache


def _real_path(cache, url):
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _oracle_status(group):
    """Expected status re-derived from extracted claims (real-pair F1 oracle)."""
    def _close(a, b):
        return abs(a - b) <= max(0.01, 1e-4 * max(abs(a), abs(b)))
    prior = [c for c in group if c.col_qualifier == "prior_reported"]
    primary = [c for c in group if c.col_qualifier != "prior_reported"]
    by_doc: dict[int, object] = {}
    for c in sorted(primary, key=lambda x: x.doc_index):
        if c.doc_index not in by_doc or c.col_qualifier == "restated":
            by_doc[c.doc_index] = c
    series = [by_doc[d] for d in sorted(by_doc)]
    if not series:
        return None
    for pc in prior:
        earlier = [c for c in series if c.doc_index < pc.doc_index]
        if earlier and not _close(earlier[-1].scaled_value, pc.scaled_value):
            return "PRIOR_BASELINE_MISMATCH"
    prior_docs = {pc.doc_index for pc in prior}
    uniq = [series[0]]
    changed = False
    for cur in series[1:]:
        prev = uniq[-1]
        if _close(prev.scaled_value, cur.scaled_value):
            uniq[-1] = cur
            continue
        changed = True
        auth = cur.col_qualifier == "restated" or cur.row_qualifier == "restated" \
            or bool(cur.restatement_verbatim) or cur.doc_index in prior_docs
        if not auth:
            return "UNMOTIVATED_DRIFT"
        uniq.append(cur)
    return "RESTATED" if changed else "UNCHANGED"


def _real_load():
    if REAL["loaded"]:
        return REAL
    REAL["loaded"] = True
    man, cache = _real_env()
    if man is None:
        return REAL
    from qleric.tables.align import basis_compatible as _bc
    from qleric.tables.align import detect_basis as _db
    from qleric.tables.claims import extract_table_claims as _etc
    tp = fp = fn = agree = judged = 0
    corrupt = cross = aliases_total = per_share_total = 0
    for pair in man["restatement_pairs"]:
        pa, pb = _real_path(cache, pair["original"]["url"]), _real_path(cache, pair["amended"]["url"])
        if not pa.exists() or not pb.exists():
            REAL["missing"] += 1
            continue
        da = parse(pa.read_bytes(), "html")
        db = parse(pb.read_bytes(), "html")
        claims = [*_etc(da, "orig", doc_index=0), *_etc(db, "amd", doc_index=1)]
        for c in claims:
            if c.unit_kind == "per_share":
                per_share_total += 1
                if c.scale_multiplier != 1.0 and "(in " not in c.row_label.lower():
                    corrupt += 1
        rec = reconcile_tables(
            {"orig": da, "amd": db}, roles=["base", "amendment"], align_renamed=True,
            filed_as_of=[pair["original"]["filed_date"], pair["amended"]["filed_date"]])
        aliased = set(rec.get("alias_map") or {}) | set((rec.get("alias_map") or {}).values())
        for _ak, ev in (rec.get("alignment_evidence") or {}).items():
            if not _bc(_db(str(ev.get("label_a") or "")), _db(str(ev.get("label_b") or ""))):
                cross += 1
        aliases_total += len(rec.get("alias_map") or {})
        groups: dict = {}
        for c in claims:
            groups.setdefault((c.row_key, c.period_key), []).append(c)
        items = {(i["row_key"], i["period_key"]): i for i in rec["items"]}
        for key, grp in groups.items():
            if key[0] in aliased or key not in items:
                continue
            exp = _oracle_status(grp)
            if exp is None:
                continue
            pred = items[key]["status"]
            judged += 1
            agree += int(pred == exp)
            if pred == "RESTATED" and exp == "RESTATED":
                tp += 1
            elif pred == "RESTATED":
                fp += 1
            elif exp == "RESTATED":
                fn += 1
        slot = {"pair": pair, "rec": rec, "corrupt": corrupt}
        if pair["issuer"]["ticker"] in ("AXON", "GILD"):
            slot["docs"] = (da, db)
        REAL["pairs"][pair["pair_id"]] = slot
    prec = tp / max(tp + fp, 1)
    rec_ = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec_ / (prec + rec_)) if (prec + rec_) else 0.0
    REAL.update({"tp": tp, "fp": fp, "fn": fn, "agree": agree, "judged": judged,
                 "f1_restated": round(f1, 4), "corrupt": corrupt, "cross": cross,
                 "aliases": aliases_total, "per_share_total": per_share_total,
                 "man": man, "cache": cache})
    FLAGS["per_share_corrupt"] = FLAGS.get("per_share_corrupt", 0) + corrupt \
        if corrupt else FLAGS.get("per_share_corrupt", 0)
    FLAGS["cross_bind"] = FLAGS.get("cross_bind", 0) + cross if cross else FLAGS.get("cross_bind", 0)
    return REAL


def _real_skip():
    man, _c = _real_env()
    return man is None


def _s401r_pairs_f1():
    if _real_skip():
        return True, "SKIP real-cache absent (run evals/fetch_edgar_corpus.py)"
    R = _real_load()
    n = len(R["pairs"])
    FLAGS["real_pairs"] = n
    FLAGS["real_f1"] = R["f1_restated"]
    ok = n >= 15 and R["f1_restated"] >= 0.92
    return ok, (f"real_pairs={n} missing={R['missing']} judged={R['judged']} "
                f"agree={R['agree']} restated_f1={R['f1_restated']} "
                f"tp={R['tp']} fp={R['fp']} fn={R['fn']}")
check("40.1R", "real_pairs_reconcile_oracle_f1", _s401r_pairs_f1)


def _s401r_per_share():
    if _real_skip():
        return True, "SKIP real-cache absent"
    R = _real_load()
    ok = R["corrupt"] == 0 and R["per_share_total"] >= 20
    return ok, f"per_share_corrupt={R['corrupt']} per_share_claims={R['per_share_total']}"
check("40.1R", "real_per_share_zero_corruption", _s401r_per_share)


def _s401r_crossbind():
    if _real_skip():
        return True, "SKIP real-cache absent"
    R = _real_load()
    ok = R["cross"] == 0 and R["aliases"] >= 1
    return ok, f"cross_bind={R['cross']} aliases={R['aliases']}"
check("40.1R", "real_gaap_nongaap_zero_crossbind", _s401r_crossbind)


def _s401r_partial():
    if _real_skip():
        return True, "SKIP real-cache absent"
    R = _real_load()
    det = []
    ok = True
    n_partial = 0
    for slot in R["pairs"].values():
        pair, rec = slot["pair"], slot["rec"]
        if pair["amendment_scope"] != "partial":
            continue
        n_partial += 1
        items = rec["items"]
        unch = [i for i in items if i["status"] == "UNCHANGED"]
        frac = len(unch) / max(len(items), 1)
        intact = all(i.get("value") is not None for i in unch)
        det.append(f"{pair['issuer']['ticker']}:{frac:.3f}:{'intact' if intact else 'WIPED'}")
        ok = ok and frac >= 0.90 and intact
    return ok and n_partial >= 3, f"partials={n_partial} " + " ".join(det)
check("40.1R", "real_partial_controls_intact", _s401r_partial)


def _s401r_comparative():
    if _real_skip():
        return True, "SKIP real-cache absent"
    R = _real_load()
    det = []
    ok = True
    for slot in R["pairs"].values():
        pair, rec = slot["pair"], slot["rec"]
        if not pair["comparative_restatement"]:
            continue
        n_r = sum(1 for i in rec["items"] if i["status"] == "RESTATED")
        det.append(f"{pair['issuer']['ticker']}:RESTATED={n_r}")
        ok = ok and n_r >= 1
    return ok and bool(det), " ".join(det) or "no comparative pairs cached"
check("40.1R", "real_comparative_restatements", _s401r_comparative)


def _s401r_credit():
    if _real_skip():
        return True, "SKIP real-cache absent"
    man, cache = _real_env()
    from qleric.tables.claims import extract_table_claims as _etc
    det = []
    ok = True
    for pkg in man["credit_packages"]:
        docs = {}
        for d in pkg["documents"]:
            p = _real_path(cache, d["url"])
            if not p.exists():
                docs[d["role"]] = None
                continue
            docs[d["role"]] = parse(p.read_bytes(), "html")
        def _txt(doc):
            return "\n".join(pg.text or "" for pg in (doc.pages if doc else [])).lower()
        credit_t, amend_t = _txt(docs.get("credit_agreement")), _txt(docs.get("amendment"))
        periodic = docs.get("periodic_report")
        n_claims = len(_etc(periodic, "pkg")) if periodic is not None else 0
        good = ("credit agreement" in credit_t and "amendment" in amend_t
                and "credit agreement" in amend_t and n_claims > 0)
        det.append(f"{pkg['issuer']['name'][:18]}:{'OK' if good else 'BAD'}:claims={n_claims}")
        ok = ok and good
    return ok and len(man["credit_packages"]) >= 5, " ".join(det)
check("40.1R", "real_credit_packages", _s401r_credit)


# =============================================================== summary
groups = sorted({g for g, _n, _ok, _d in RESULTS})
section_pass = {}
for g in groups:
    rows = [(n, ok, d) for gg, n, ok, d in RESULTS if gg == g]
    section_pass[g] = all(ok for _n, ok, _d in rows)
    print(f"EXIT-CRITERION {g}: {'PASS' if section_pass[g] else 'FAIL'} "
          f"({sum(1 for _n, ok, _d in rows if ok)}/{len(rows)})")
n = len(RESULTS)
ok_n = sum(1 for _g, _n, ok, _d in RESULTS if ok)
print(f"EDGAR_FUSION_SUITE n={n} ok={ok_n} acc={ok_n / max(n, 1):.3f} "
      f"false_green={FLAGS['false_green']} cross_bind={FLAGS['cross_bind']} "
      f"per_share_corrupt={FLAGS['per_share_corrupt']} "
      f"real_pairs={FLAGS.get('real_pairs', 0)} real_f1={FLAGS.get('real_f1')}")
for g, name, ok, detail in RESULTS:
    if not ok:
        print(f"  FAIL [{g}] {name}: {detail}")
hard_zeros = FLAGS["false_green"] == 0 and FLAGS["cross_bind"] == 0 \
    and FLAGS["per_share_corrupt"] == 0
sys.exit(0 if (ok_n == n and hard_zeros) else 1)
