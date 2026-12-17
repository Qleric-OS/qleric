"""Standing battery: canonical $0 regression gates (14 suites).

Runs the standing suites sequentially and exits 0 iff every floor holds.

Usage: python3 evals/run_battery.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (suite id, invocations, floor)
SUITES: list[tuple[str, list[list[str]], str]] = [
    ("eval_tables_stitch", [["evals/eval_tables_stitch.py"]], "cross-page stitch + hierarchy JSON PASS"),
    ("eval_tables_scale", [["evals/eval_tables_scale.py", "--skip-state-subprocess"]], "iXBRL scale>=0.95 junk=0 gate (state via standalone eval_state; latency advisory; --timing-strict)"),
    ("eval_program", [["evals/eval_program.py"]], "n>=85 acc=1 fg=0 realdocs>=15"),
    ("eval_reconcile", [["evals/eval_reconcile.py"]], "pairs>=15 F1>=0.92 fg=0"),
    ("eval_synth", [["evals/eval_synth.py"]], "n>=30 conv>=0.95 const/omit catch=1 fg=0 $0"),
    ("eval_coldstart", [["evals/eval_coldstart.py"]], "n>=12 acc=1 ($0 sharded merge+link replay; --live separate)"),
    ("eval_solve", [["evals/eval_solve.py"]], "n>=60 tp=1 cliffs=1 stack-sound sweep<50ms tip/stack<5ms $0"),
    ("eval_paths_spread", [["evals/eval_paths_spread.py"]], "n>=35 acc=1 path<25ms spread<10ms CEGIS<=3r $0"),
    ("eval_covenant_diff", [["evals/eval_covenant_diff.py"]], "n=36 pooled/per-category=1.0000 cosmeticFP=0 fg=0 $0 hermetic"),
    ("eval_propagate", [["evals/eval_propagate.py"]], "n>=15 acc=1 fab=0 prop<20ms $0"),
    ("eval_state", [["evals/eval_state.py"]], "precision>=0.95 collisions=0 stress<5ms $0"),
    ("eval_arena", [["evals/eval_arena.py"]], "20x5=100 turns ($0 MCP replay) acc=1 fab=0 sym<10ms"),
    ("eval_v8_stack", [["evals/eval_v8_stack.py"]], "n=13 acc=1 fab=0 med<15ms $0 (v8 frontier replay)"),
    ("eval_v9_e2e", [["evals/eval_v9_e2e.py"]], "n=12 tiers 4/4/4 zero-IR provenance hermetic $0 (v9 dev e2e smoke)"),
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
