# Evaluation Suites

Canonical entry point: `python3 evals/run_battery.py` — runs all **13 standing `$0` regression suites** sequentially and exits `0` iff every floor holds.

Standing `$0` suites are deterministic and keyless. Live model benchmarks (`--live`) require API credentials and stay outside the `$0` battery.

## Standing Gates (14 `$0` Suites in `run_battery.py`)

| Script | Coverage | Floor |
|---|---|---|
| `eval_tables_stitch.py` | Cross-page table stitching & hierarchy JSON | PASS |
| `eval_tables_scale.py` | iXBRL cell scaling, heading-reset banners, non-financial table gate | `scale>=0.95`, `junk=0` (`--timing-strict` optional) |
| `eval_program.py` | Rule-exception-basket programs, temporal windows, real filings | `n>=85`, `acc=1.0`, `realdocs>=15`, `fg=0`, `$0` |
| `eval_reconcile.py` | Real 10-K / 10-K-A table alignment & reconciliation | `pairs>=15`, `F1>=0.92`, `fg=0` |
| `eval_synth.py` | Compiler-in-the-loop convergence & omission catching | `n>=30`, `conv>=0.95`, `fg=0`, `$0` |
| `eval_coldstart.py` | Section-sharded covenant compilation + cross-section linking (`--live` separate) | `n>=12`, `acc=1.0`, `$0` |
| `eval_solve.py` | Simulation, sweeps, tipping points, cliffs, stacking | `n>=60`, `tp=1`, `cliffs=1`, `sweep<50ms`, `tip/stack<5ms`, `$0` |
| `eval_paths_spread.py` | Coupled pro-forma ratios, multi-step legal paths, clause-spread solver (`--live` separate) | `n>=35`, `acc=1.0`, `path<25ms`, `spread<10ms`, `$0` |
| `eval_covenant_diff.py` | Covenant capacity drift, HTML/PDF redlines, patch amendments (`--det`/`--live` separate) | `n=36`, `acc=1.0`, `cosmeticFP=0`, `fg=0`, `$0` |
| `eval_propagate.py` | Live causal event propagation across 10-Q/8-K/10-K-A (hermetic + real SEC) | `n>=15`, `acc=1.0`, `fab=0`, `prop<20ms`, `$0` |
| `eval_state.py` | Persistent `IssuerState`, table identity, CLI/MCP parity (`--live` separate) | `precision>=0.95`, `collisions=0`, `stress<5ms`, `$0` |
| `eval_arena.py` | Multi-turn agent benchmark (`$0` MCP replay; `--live` head-to-head separate) | `20×5=100` turns, `acc=1.0`, `fab=0`, `sym<10ms` |
| `eval_v8_stack.py` | v8 frontier hard eval: 13 real-EDGAR stack/consent/amend tasks (`--live` Raw vs MCP Flagship/Small separate) | `n=13`, `acc=1.0`, `fab=0`, `med<15ms`, `$0` |
| `eval_v9_e2e.py` | v9 dev raw-HTML e2e benchmark: 12 zero-IR tasks (Tier 1/2/3) over TALO/EQT/MKSI/LYB + AXON pair (`--live` Raw/Flagship+MCP/Small+MCP, stage telemetry separate) | `n=12`, tiers `4/4/4`, hermetic provenance, `$0` |

## Live Benchmarks & Helpers

| Script | Role |
|---|---|
| `run_battery.py` | Runs all 12 `$0` standing suites |
| `eval_arena.py --live --write-report` | Head-to-head Raw LLM vs LLM + `qleric mcp` → `artifacts/agent_arena/` |
| `eval_coldstart.py --live` | Cold-start compilation on 6 real 112–177p SEC Exhibit 10.1 credit agreements |
| `eval_covenant_diff.py --det` / `--live` | Real cached EDGAR credit-package covenant diff verification |
| `eval_paths_spread.py --live` | Real cached EDGAR credit-package live compilation |
| `fetch_edgar_corpus.py --verify-only` | Offline SHA-256 verification of the pinned EDGAR corpus |
| `bench_ingest.py` | Ingest latency benchmark |
