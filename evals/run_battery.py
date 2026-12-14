"""v2.0 standing battery (§7.4): canonical $0 regression gates.

Runs the standing suites sequentially and exits 0 iff every floor holds
(floors indexed in evals/README.md). eval_reading.py runs standalone-first:
it measures XY-Cut/IR latency and must be timed uncontended. Priced suites
(eval_leg24 --priced, eval_leg25 --real-filings/--ocr) stay standalone.

Usage: python3 evals/run_battery.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (suite id, invocations, floor). eval_amend covers L1 + L2 corpora.
SUITES: list[tuple[str, list[list[str]], str]] = [
    ("eval_reading", [["evals/eval_reading.py"]], "XY-Cut>=0.96 IR<20ms ug=0"),
    ("eval", [["evals/eval.py"]], "LOCAL 400/400 fg=0"),
    ("eval_amend L1+L2", [["evals/eval_amend.py"],
                           ["evals/eval_amend.py", "samples/renew_corpus/renew_corpus.jsonl"]],
     "46/46 + 59/59 stale=0"),
    ("eval_fifth", [["evals/eval_fifth.py"]], "11/11 stale=0"),
    ("eval_retrieve", [["evals/eval_retrieve.py"]], "12/12 avg<=220"),
    ("score_tables", [["evals/score_tables.py"]], "4/4"),
    ("score_table_corpus", [["evals/score_table_corpus.py"]], "merged 6/6"),
    ("eval_pubtables", [["evals/eval_pubtables.py"]], "P>=0.959 R>=0.965 ug=0"),
    ("eval_tables_leg10", [["evals/eval_tables_leg10.py"]], "Leg10 PASS"),
    ("eval_hrdoc", [["evals/eval_hrdoc.py"]], ">=0.8075"),
    ("eval_vrdu", [["evals/eval_vrdu.py"]], ">=0.8362 fg=0"),
    ("eval_patch", [["evals/eval_patch.py"]], "60/60 fg=0"),
    ("eval_contested", [["evals/eval_contested.py"]], "30/30 0FA fg=0"),
    ("eval_leg16", [["evals/eval_leg16.py"]], "45/45 F1=1 graph<25ms"),
    ("eval_leg18", [["evals/eval_leg18.py"]], "100% proof<1ms 30/30"),
    ("eval_leg19", [["evals/eval_leg19.py"]], "60/60 F1=1 0 fg"),
    ("eval_leg20", [["evals/eval_leg20.py"]], "12/12 tools 90/90 parity"),
    ("eval_leg21", [["evals/eval_leg21.py"]], "F1=1.00 <2ms fg=0"),
    ("eval_leg22", [["evals/eval_leg22.py"]], "FIN 40/40 fg=0"),
    ("eval_leg23", [["evals/eval_leg23.py"]], "30+36 <1ms $0"),
    ("eval_leg26", [["evals/eval_leg26.py"]], "repair>=0.85 false=0 proof=40/40"),
    ("eval_leg27", [["evals/eval_leg27.py"]], "acc>=0.90 replay=70/70 <2ms"),
    ("eval_leg28", [["evals/eval_leg28.py"]], "box>=0.90 strike>=0.95 chart>=0.85 sha=1"),
    ("eval_leg29", [["evals/eval_leg29.py"]], "bitemp>=0.95 snap=1 def>=0.95 diff>=0.92 fg=0"),
    ("eval_leg30", [["evals/eval_leg30.py"]], "aliasF1=1 drift=3/3 proof=16/16 lift>=.15 rec=1 fg=0"),
    ("eval_leg33", [["evals/eval_leg33.py"]], "64/64 fp=0 <30ms $0"),
    ("eval_leg34", [["evals/eval_leg34.py"]], "n>=40 replay=1 rec>=.95 holes=1 shrink>=.85"),
    ("eval_leg35", [["evals/eval_leg35.py"]], "n=30runs rec>=.92 cripple=40/40 leak=0"),
    ("eval_leg36", [["evals/eval_leg36.py"]], "n>=80 viol<=5% comp>=10/25x cost<=.25 tel=1"),
    ("eval_leg37", [["evals/eval_leg37.py"]], "n>=30 schema=1 replay=1 tamper>=15 viewer<50ms xss=0"),
    ("eval_leg39", [["evals/eval_leg39.py"]], "n>=85 acc=1 tamper>=15 fg=0 realdocs>=15"),
    ("eval_leg40", [["evals/eval_leg40.py"]], "pairs>=15 F1>=0.92 tamper>=15 viewer<50ms fg=0"),
    ("eval_leg41", [["evals/eval_leg41.py"]], "n>=30 conv>=0.95 const/omit catch=1 fg=0 $0"),
    ("eval_leg42", [["evals/eval_leg42.py"]], "n>=60 tp=1 cliffs=1 stack-sound sweep<50ms tip/stack<5ms $0"),
    ("eval_leg44", [["evals/eval_leg44.py"]], "n>=40 timelines P>=0.92 R>=0.90 roundingFP=0 segmentFP=0 real18 silent-recall>=0.90 part3=0/4 e2e<150ms $0"),
    ("eval_leg45", [["evals/eval_leg45.py"]], "n=68 P>=0.92 R>=0.90 decoyFP<=5% cosmetic/format/period real credit5 periodic18 core<100ms/pair $0 gate-calls0 seams"),
    ("eval_leg46", [["evals/eval_leg46.py"]], "n=36 pooled/per-category=1.0000 cosmeticFP=0 fg=0 $0 hermetic (live --live separate dual-ledger)"),
    ("eval_v5_arena", [["evals/eval_v5_arena.py"]], "n>=12 replay fg=0 $0 hermetic"),
    ("eval_showcase", [["evals/eval_showcase_dataroom.py"]], "certs20 replay20/20 pp>=1000 cost<=.25 ung=0"),
]

TIMEOUT_S = 600


def _run_one(argv: list[str]) -> tuple[int, float, str]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True,
                           text=True, timeout=TIMEOUT_S)
        return p.returncode, time.perf_counter() - t0, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return 124, time.perf_counter() - t0, f"TIMEOUT after {TIMEOUT_S}s"


def main() -> int:
    print(f"qleric standing battery: {len(SUITES)} $0 suites, sequential", flush=True)
    rows = []
    failed = False
    t_all = time.perf_counter()
    for sid, commands, floor in SUITES:
        ok_all, wall_all, tail = True, 0.0, ""
        for argv in commands:
            rc, wall, out = _run_one(argv)
            wall_all += wall
            tail = out
            if rc != 0:
                ok_all = False
                break
        rows.append((sid, ok_all, wall_all, floor, tail))
        print(f"  [{'PASS' if ok_all else 'FAIL'}] {sid:<22} {wall_all:6.1f}s  {floor}", flush=True)
        failed = failed or not ok_all
    total = time.perf_counter() - t_all
    print(f"\nSTANDING_BATTERY: {'PASS' if not failed else 'FAIL'} "
          f"({sum(1 for r in rows if r[1])}/{len(rows)} suites, {total:.1f}s)", flush=True)
    for sid, ok_all, wall_all, floor, tail in rows:
        if not ok_all:
            print(f"\n--- {sid} FAIL ({wall_all:.1f}s, floor: {floor}) ---\n{tail}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
