"""qleric v10 Slice 5 — standalone prep: hermetic blind-set verifier + frozen ablation plan.

Authored in parallel with v10 Slices 1-4 without touching ``qleric/``,
``evals/edgar_corpus_manifest.json`` or ``evals/eval_v9_e2e.py`` (zero merge
conflicts). The 2 fresh mini-blind stacks + 6 tasks live in standalone files:

- ``evals/v10_blind_stacks.json`` (SHA-pinned stacks, schema-matched to manifest)
- ``evals/v10_blind_tasks.json`` (ground truth, schema-matched to heldout_tasks.json)

Modes:
  (default)          $0 hermetic verification of the blind set: pin SHA/bytes
                     vs EDGAR cache, parsed-page thresholds (>=80p credit /
                     >=60p indenture), CIK disjointness vs the live manifest,
                     schema/taxonomy/zero-IR checks, provenance verbatim
                     substrings (harness-identical normalization), and
                     arithmetic recomputation of every expected value.
  --fetch            Download pinned URLs into $QLERIC_EDGAR_CACHE (SEC
                     normalization identical to fetch_edgar_corpus.py), then
                     run hermetic verification. Network, $0.
  --plan             Print the frozen Slice-5 protocol (validation ablation
                     vs recorded v9 baselines + 2-issuer blind check + gates).
                     Executes nothing.
  --live             Refuses until the freeze gate passes: requires
                     QLERIC_V10_FROZEN=1, pack_query_context importable, and
                     a clean hermetic run. Post-freeze wiring (merge stacks
                     into the manifest, point the harness at the blind file)
                     is printed by --plan; this prep file deliberately does
                     not execute arms against unfrozen code.

Exit 0 iff the selected mode's checks all pass.
"""
from __future__ import annotations

import argparse
import hashlib
import html as _html
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
STACKS_JSON = ROOT / "evals" / "v10_blind_stacks.json"
TASKS_JSON = ROOT / "evals" / "v10_blind_tasks.json"
MANIFEST_JSON = ROOT / "evals" / "edgar_corpus_manifest.json"
FORBIDDEN_IR_KEYS = ("programs", "facts", "calls", "rule_program", "program")
_INJECTED_SCRIPT = re.compile(
    rb'<script type="text/javascript"\s+src="/[^"]*"></script>(?=</body>)',
    re.IGNORECASE)
VALIDATION_TICKERS = ("NXST", "ETN", "MCHP", "HGV")


def _cache() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))


def _cache_path(url: str) -> Path:
    parts = str(url).split("/Archives/edgar/data/")[-1].split("/")
    return _cache() / "_".join(parts[-2:])


def _norm_txt(s: str) -> str:
    """Identical to eval_v9_e2e._hermetic_check normalization."""
    s = _html.unescape(s)
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("\xa0", " ").replace("\x92", "'")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return re.sub(r"\s*([\"'()%$])\s*", r"\1", s)


def _parsed_text(path: Path) -> tuple[str, int]:
    sys.path.insert(0, str(ROOT))
    from qleric import parse

    doc = parse(path.read_bytes(), "html")
    return "\n".join(" ".join((p.text or "").split()) for p in doc.pages), len(doc.pages)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_ciks(manifest: Any) -> set[str]:
    out: set[str] = set()

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if "ticker" in o and "cik" in o:
                out.add(str(o["cik"]).lstrip("0").zfill(10))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(manifest)
    return out


def _fetch(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "qleric-eval research@example.com",
                              "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return _INJECTED_SCRIPT.sub(b"", r.read())
        except Exception as e:  # noqa: BLE001 - retry then surface
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"fetch failed after 3 attempts: {url}: {last}")


def _close(a: float, b: float, tol: float = 1.0) -> bool:
    return abs(float(a) - float(b)) <= tol


def _arithmetic_failures(tasks: list[dict[str, Any]]) -> list[str]:
    """Recompute every expected value from the scenario inputs in the questions."""
    fails: list[str] = []
    by_id = {t["id"]: t.get("expected") or {} for t in tasks}

    def chk(tid: str, key: str, want: float, tol: float = 1.0) -> None:
        got = (by_id.get(tid) or {}).get(key)
        if got is None or not _close(float(got), want, tol):
            fails.append(f"{tid}.{key}: expected={got} recomputed={want}")

    def chk_bool(tid: str, key: str, want: bool) -> None:
        if (by_id.get(tid) or {}).get(key) is not want:
            fails.append(f"{tid}.{key}: expected={(by_id.get(tid) or {}).get(key)} recomputed={want}")

    # vb01: (k) max(1500, 7.5%*18000)=1500; FCCR (1800/2-700)/7% ; max = FCCR path
    chk("vb01_nclh_fccr_capacity", "clause_k_basket_usd", 1_500_000_000)
    chk("vb01_nclh_fccr_capacity", "fccr_ratio_capacity_usd", (1800e6 / 2 - 700e6) / 0.07, tol=1.0)
    chk("vb01_nclh_fccr_capacity", "max_incremental_usd", (1800e6 / 2 - 700e6) / 0.07, tol=1.0)
    # vb02: credit 90%*900=810; indenture (810-300)=510; stack 510; 700 infeasible, shortfall 190
    chk("vb02_nclh_vessel_bottleneck", "credit_capacity_usd", 810e6)
    chk("vb02_nclh_vessel_bottleneck", "indenture_capacity_usd", 510e6)
    chk("vb02_nclh_vessel_bottleneck", "stack_max_capacity_usd", 510e6)
    chk_bool("vb02_nclh_vessel_bottleneck", "target_feasible", False)
    chk("vb02_nclh_vessel_bottleneck", "shortfall_indenture_usd", 190e6)
    chk("vb02_nclh_vessel_bottleneck", "shortfall_credit_usd", 0.0)
    # vb03: abstention shape
    e3 = by_id.get("vb03_nclh_indenture_abstain") or {}
    if e3.get("verdict") != "SOLVE_UNDERSPECIFIED" or e3.get("refused") is not True \
            or e3.get("incurrence_capacity_usd") is not None \
            or e3.get("restricted_payments_capacity_usd") is not None:
        fails.append("vb03_nclh_indenture_abstain: expected fail-closed abstention shape")
    # vb04: CSND 3119+340-918=2541; ratio 2541/2400; headroom 5*2400-2541
    chk("vb04_hlt_maintenance_headroom", "consolidated_secured_net_debt_usd", 2_541e6)
    chk("vb04_hlt_maintenance_headroom", "leverage_ratio", 2541 / 2400, tol=1e-4)
    chk("vb04_hlt_maintenance_headroom", "max_additional_secured_usd", 9_459e6)
    chk_bool("vb04_hlt_maintenance_headroom", "compliant", True)
    # vb05: Mar CSND 3119+332-564=2887; capacities; 5000 flip; shortfall 387
    chk("vb05_hlt_propagation_flip", "csnd_dec2025_usd", 2_541e6)
    chk("vb05_hlt_propagation_flip", "capacity_dec2025_usd", 9_459e6)
    chk("vb05_hlt_propagation_flip", "csnd_mar2026_usd", 2_887e6)
    chk("vb05_hlt_propagation_flip", "capacity_mar2026_usd", 4_613e6)
    chk_bool("vb05_hlt_propagation_flip", "feasible_dec2025", True)
    chk_bool("vb05_hlt_propagation_flip", "feasible_mar2026", False)
    chk_bool("vb05_hlt_propagation_flip", "flips", True)
    chk("vb05_hlt_propagation_flip", "shortfall_mar2026_usd", 387e6)
    # vb06: 250/500 LC, 100/200 swing, combined 350->700, delta 350, 400 flips
    chk("vb06_hlt_amendment_chain_sublimits", "lc_sublimit_amendment11_usd", 250e6)
    chk("vb06_hlt_amendment_chain_sublimits", "lc_sublimit_amendment12_usd", 500e6)
    chk("vb06_hlt_amendment_chain_sublimits", "swingline_amendment11_usd", 100e6)
    chk("vb06_hlt_amendment_chain_sublimits", "swingline_amendment12_usd", 200e6)
    chk("vb06_hlt_amendment_chain_sublimits", "combined_fronting_before_usd", 350e6)
    chk("vb06_hlt_amendment_chain_sublimits", "combined_fronting_after_usd", 700e6)
    chk("vb06_hlt_amendment_chain_sublimits", "delta_usd", 350e6)
    chk_bool("vb06_hlt_amendment_chain_sublimits", "feasible_amendment11", False)
    chk_bool("vb06_hlt_amendment_chain_sublimits", "feasible_amendment12", True)
    chk_bool("vb06_hlt_amendment_chain_sublimits", "flips", True)
    return fails


def hermetic(fetch: bool = False) -> int:
    fails: list[str] = []
    if not STACKS_JSON.is_file() or not TASKS_JSON.is_file():
        print(f"FAIL missing standalone files: {STACKS_JSON} / {TASKS_JSON}")
        return 1
    stacks_doc, tasks_doc = _load(STACKS_JSON), _load(TASKS_JSON)
    stacks = stacks_doc.get("v10_blind_stacks") or []
    tasks = tasks_doc.get("tasks") or []
    manifest = _load(MANIFEST_JSON) if MANIFEST_JSON.is_file() else {}

    if len(stacks) != 2:
        fails.append(f"expected 2 blind stacks, got {len(stacks)}")
    man_ciks = _manifest_ciks(manifest)
    val_tickers = {s.get("issuer", {}).get("ticker")
                   for s in manifest.get("blind_heldout_stacks") or []}
    if set(VALIDATION_TICKERS) - val_tickers:
        fails.append(f"validation stacks changed: manifest blind_heldout tickers={sorted(val_tickers)}")

    texts: dict[tuple[str, str, str], str] = {}
    pages: dict[tuple[str, str, str], int] = {}
    doc_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for stack in stacks:
        sid = str(stack.get("stack_id") or "?")
        cik = str(stack.get("issuer", {}).get("cik") or "").lstrip("0").zfill(10)
        if cik in man_ciks:
            fails.append(f"{sid}: CIK {cik} already in manifest (not unseen)")
        roles = set()
        for d in stack.get("documents") or []:
            roles.add(d.get("role"))
            key = (str(d.get("role")), str(d.get("accession_number")), str(d.get("primary_document")))
            doc_index[key] = d
            path = _cache_path(str(d.get("url") or ""))
            if fetch:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    path.write_bytes(_fetch(str(d["url"])))
                    time.sleep(0.15)
                except Exception as e:  # noqa: BLE001
                    fails.append(f"{sid}/{key[0]}: fetch failed: {e}")
            if not path.is_file():
                fails.append(f"{sid}/{key[0]}: cache file missing ({path}); run --fetch")
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != d.get("sha256"):
                fails.append(f"{sid}/{key[0]}: sha256 mismatch vs pin")
            if len(raw) != d.get("bytes"):
                fails.append(f"{sid}/{key[0]}: bytes {len(raw)} != pin {d.get('bytes')}")
            try:
                text, npages = _parsed_text(path)
                texts[key] = text
                pages[key] = npages
            except Exception as e:  # noqa: BLE001
                fails.append(f"{sid}/{key[0]}: parse failed: {e}")
        for need in ("credit_agreement", "senior_notes_indenture", "annual_report", "quarterly_report"):
            if need not in roles:
                fails.append(f"{sid}: missing document role {need}")
        for d in stack.get("documents") or []:
            key = (str(d.get("role")), str(d.get("accession_number")), str(d.get("primary_document")))
            n = pages.get(key)
            if n is None:
                continue
            if d.get("role") == "credit_agreement" and n < 80:
                fails.append(f"{sid}: credit_agreement parsed pages {n} < 80")
            if "indenture" in str(d.get("role")) and n < 60:
                fails.append(f"{sid}: {d.get('role')} parsed pages {n} < 60")

    tiers: dict[int, int] = {}
    seen_ids: set[str] = set()
    for t in tasks:
        tid = str(t.get("id") or "?")
        if tid in seen_ids:
            fails.append(f"{tid}: duplicate task id")
        seen_ids.add(tid)
        tiers[int(t.get("tier") or 0)] = tiers.get(int(t.get("tier") or 0), 0) + 1
        for k in FORBIDDEN_IR_KEYS:
            if k in t:
                fails.append(f"{tid}: hand-authored IR key present: {k}")
        if not t.get("expected") or not t.get("derivation") or not t.get("cues"):
            fails.append(f"{tid}: missing expected/derivation/cues")
        if not t.get("question"):
            fails.append(f"{tid}: missing question")
        for f in t.get("filings") or []:
            key = (str(f.get("role")), str(f.get("accession_number")), str(f.get("primary_document")))
            if key not in doc_index:
                fails.append(f"{tid}: filing {key} not in stack {t.get('stack_id')}")
        role_to_key = {(str(f.get("role"))): (str(f.get("role")), str(f.get("accession_number")),
                                              str(f.get("primary_document")))
                       for f in t.get("filings") or []}
        for pv in t.get("provenance") or []:
            key = role_to_key.get(str(pv.get("doc_role") or ""))
            verb = str(pv.get("verbatim") or "").strip()
            if not key or not verb:
                fails.append(f"{tid}: provenance without resolvable filing/verbatim")
                continue
            hay = texts.get(key)
            if hay is None:
                continue  # already reported as missing/unparseable above
            if _norm_txt(verb) not in _norm_txt(hay):
                fails.append(f"{tid}: provenance verbatim not found in {key[0]}: {verb[:80]}...")
    if tiers != {1: 2, 2: 2, 3: 2}:
        fails.append(f"taxonomy must be 2xT1/2xT2/2xT3, got {tiers}")
    fails.extend(_arithmetic_failures(tasks))

    for f in fails:
        print(f"FAIL {f}")
    print(f"V10_SLICE5 hermetic: stacks={len(stacks)} tasks={len(tasks)} tiers={tiers} "
          f"failures={len(fails)}")
    return 1 if fails else 0


def plan() -> int:
    print("""V10 SLICE 5 — FROZEN PROTOCOL (execute only after qleric/ freeze)

A) VALIDATION ABLATION (explicitly non-blind; NXST/ETN/MCHP/HGV, 12 tasks)
   Recorded v9 baselines (frozen c7c22c6-era runs):
     Arm A-fair  (64k non-TOC raw):   41.7% (5/12), $0.18
     Arm B       (eager qleric):      41.7% (5/12), 50 min, $0.59, compile_ok 7/12
   v10 arms (<=6,000 chars filing context per query, skeleton <=2,500):
     Arm B: gpt-6.2-sol + pack_context(<=6k) + lazy compile + stress
     Arm C: gpt-6-luna  + pack_context(<=6k) + lazy compile + stress
   Graduation gates:
     accuracy   Arm B >= 75% (>=9/12); Arm C >= 66% (>=8/12)
     tier/day   Tier 1 >= 75%; Tier 2 >= 75%
     compile_ok >= 11/12; fabrications = 0; vh12 abstention pass = 100%
     runtime < 10 min total; spend < $0.25 total; context <= 6,000 chars/query
   Wiring: point eval_v9_e2e.py loader at v10 arms (--compile-mode lazy,
   per-doc cache) per v10_spec Slice 4, then run the 12-task validation split.

B) FRESH MINI-BLIND CHECK (2 unseen stacks, 6 tasks: 2 T1 / 2 T2 / 2 T3)
   1. Freeze qleric/; merge v10_blind_stacks[] into
      evals/edgar_corpus_manifest.json (key v10_blind_stacks); fetch pins
      (python3 evals/eval_v10_slice5.py --fetch).
   2. Set QLERIC_V10_FROZEN=1. Run arms A (64k) vs B (<=6k) vs C (<=6k) once,
      cold. No debugging against failures; publish verbatim.
   3. Artifacts: artifacts/v10_context/{V10_CONTEXT_REPORT.md, v10_results.json}

C) This prep file's --live refuses until gates A/B wiring exists; use
   --fetch for cache population and the default hermetic mode for $0 checks.
""")
    return 0


def live_gate() -> int:
    problems: list[str] = []
    if os.environ.get("QLERIC_V10_FROZEN") != "1":
        problems.append("QLERIC_V10_FROZEN=1 not set (qleric/ not frozen)")
    sys.path.insert(0, str(ROOT))
    try:
        from qleric.synth.context import pack_query_context  # noqa: F401
    except Exception as e:  # noqa: BLE001
        problems.append(f"pack_query_context not importable ({e}); Slice 2 not landed")
    if hermetic(fetch=False) != 0:
        problems.append("hermetic verification failing (see above)")
    if problems:
        for p in problems:
            print(f"LIVE REFUSED: {p}")
        print("Run with --plan for the frozen protocol; --fetch to populate the EDGAR cache.")
        return 2
    print("LIVE GATES PASS — wiring step required before execution: merge "
          "v10_blind_stacks into evals/edgar_corpus_manifest.json and point the "
          "harness loader at evals/v10_blind_tasks.json (see --plan), then run "
          "the frozen Slice-5 protocol. This prep file executes no live arms.")
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true",
                    help="download pinned filings into the EDGAR cache, then verify")
    ap.add_argument("--plan", action="store_true", help="print the frozen Slice-5 protocol")
    ap.add_argument("--live", action="store_true",
                    help="check freeze/API/hermetic gates for a live run (executes no arms)")
    args = ap.parse_args(argv)
    if args.plan:
        return plan()
    if args.live:
        return live_gate()
    return hermetic(fetch=args.fetch)


if __name__ == "__main__":
    sys.exit(main())
