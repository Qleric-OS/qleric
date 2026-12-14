# Evals index (54 scripts)

Canonical entry point: `python3 evals/run_battery.py` — runs the 21
standing `$0` regression gates sequentially and exits `0` iff every
floor holds. Floors below are the v2.0 Pre-Phase 9 bars (§7.5).

Conventions: every gate prints `EXIT-CRITERION PASS|FAIL` and returns
`0|1`. `$0` suites are deterministic (seeded); anything needing a key,
a priced model call, or an unvendored dataset lives outside the battery.
`eval_reading.py` runs standalone-first inside the battery (timing
sensitive: XY-Cut/IR latency must be measured uncontended).

## Standing Gates (34 suites, all in `run_battery.py`)

| Script | What it gates | Floor |
|---|---|---|
| `eval.py` | Accuracy + grounding integrity, all packs | LOCAL 400/400, fg=0 |
| `eval_amend.py [corpus]` | L1 amend + L2 renew operative chains | 46/46, 59/59, stale=0 |
| `eval_fifth.py` | Fifth-domain portability, resolver unchanged | 11/11, stale=0 |
| `eval_retrieve.py` | Gold-span retrieval recall | 12/12, avg_chars≤220 |
| `score_tables.py` | Golden invoice tables + bboxes | 4/4 |
| `score_table_corpus.py` | Seeded table corpus (merged shapes) | merged 6/6 |
| `eval_pubtables.py` | PubTables-1M complex/merged, n=100 | P≥0.959, R≥0.965, ug=0 |
| `eval_tables_leg10.py` | Leg 10 cross-page stitch + Table-to-JSON | Leg10 PASS |
| `eval_reading.py` | Leg 9 XY-Cut order + stateless IR | XY-Cut≥0.96, IR<20ms, ug=0 |
| `eval_hrdoc.py` | HRDoc outline-tree TEDS, n=50 | ≥0.8075 |
| `eval_vrdu.py` | VRDU ad-buy KV micro-F1, n=50 | ≥0.8362, fg=0 |
| `eval_patch.py` | Section patches + delta arithmetic | 60/60, stale=0, fg=0 |
| `eval_contested.py` | L4 contradiction abstention vs controls | 30/30, 0/20 FA, fg=0 |
| `eval_leg16.py` | Leg 16 override closure + external gaps | 45/45, F1=1.000, graph<25ms |
| `eval_leg18.py` | Leg 18 override/conflict/invariants/proof | 100% + proof<1ms, 30/30 tamper |
| `eval_leg19.py` | Leg 19 stateless SchemaSpec + invariants | 60/60 F1=1.00, 0 fg |
| `eval_leg20.py` | Leg 20 MCP/CLI/API v2.1 surface parity | 12/12 tools, 90/90 parity+tamper |
| `eval_leg21.py` | Leg 21 corpus gap resolution + closure | F1=1.00, <2ms/corpus, fg=0 |
| `eval_leg22.py` | Leg 22 restated table/prose reconcile | FIN 40/40, fg=0 |
| `eval_leg23.py` | Leg 23 corpus proof replay + tamper | 30+36 100%, <1ms, $0 |
| `eval_leg33.py` | Leg 33 external firewall + predicate gates | 64/64, fp=0, <30ms/doc, $0 |
| `eval_leg34.py` | Leg 34 compositional elimination (partitioner + witnesses) | n>=40 rooms, replay=1 tamper=3/3, rec>=.95, holes=100%, shrink>=.85, $0 |
| `eval_leg35.py` | Leg 35 threat-model mutation gate | 30 runs, rec=1.000, cripple 40/40, leak=0, $0 |
| `eval_leg36.py` | Leg 36 residual calibration + miss-correlation telemetry | n>=80 queries, viol<=5%, comp>=10x (big>=25x), cost<=0.25, nan=0, $0 |
| `eval_leg37.py` | Leg 37 qleric-proof/v1 cert protocol + offline viewer | n>=30 bundles, schema=1 replay=1, tamper>=15/15, viewer<50ms/doc, xss=0, $0 |
| `eval_leg39.py` | Leg 39 compositional rule-exception-basket programs | n>=85, acc=1.000, tamper>=15/15 rehashed, realdocs>=15, fg=0, $0 |
| `eval_leg40.py` | Leg 40 EDGAR fusion: real 10-K/10-K/A pairs + credit packages, hardened table reconciliation | EDGAR_FUSION_SUITE acc=1.000 hard-zeros fg=0/cross_bind=0/per_share_corrupt=0, EPS unscaled, tamper>=15, $0 |
| `eval_leg41.py` | Leg 41 compiler-in-the-loop doc-to-program synthesis (`qleric/synth.py`) | hermetic n=35 conv=13/13<=3r const/omit catch=1 fg=0 $0; `--live` priced: 5 EDGAR pkgs/10 queries acc>=0.85 <=$0.05/pkg fg=0 (default run hermetic-only, live SKIP-clean) |
| `eval_leg42.py` | Leg 42 counterfactual simulation, tipping-point solver, temporal cliffs & basket stacking (`qleric/solve.py`) | n>=60 tp=1 cliffs=1 stack-sound (0 double-count/bad-witness) sweep<50ms tip/stack<5ms $0 (perf medians measured; sweep gate RED at ~210ms) |
| `eval_leg44.py` | Leg 44 silent-drift & table/prose miner (`qleric/tables/reconcile.py` scanners + `qleric/discover.py` ranker) | SILENT_DRIFT_DISCOVERY_SUITE n=48 timelines P=1.0 R=1.0 roundingFP=0 segmentFP=0, real 18/18 pairs silent-recall=0.9769 (127/130) hardFP=0 Part-III controls=0/4, hermetic<150ms & real END-TO-END median ~128ms (<150ms), $0 (9/9 PASS) |
| `eval_leg45.py` | Leg 45 formula & definition drift miner (`qleric/tables/reconcile.py` `diff_reconciliation_formulas` + `qleric/temporal.py` `diff_defined_terms` + `qleric/confirm.py` gate) | DEFINITION_DRIFT_SUITE n=68 (drift29+diff33+gate6) P=1.0 R=1.0 trapFP cosmetic0/4 immaterial0/1 formatting0/10 period0/3, gate E2E seams (reviewer5/confirm/ranker-keeps/dash-zero/empty-atom/boilerplate F1-F4), real credit 5/5 defs=42 + periodic 18/18 formulas=1238 paired=299 (no oracle), core median <100ms/pair, gate lm_calls=0, $0 (8/8 PASS) |
| `eval_leg46.py` | Leg 46 covenant capacity diff (`qleric/temporal.py` `locate_covenant_deltas`/`diff_covenant_capacity` + `qleric/solve.py` `diff_program_capacity`/`guard_program_diff`) | COVENANT_DRIFT_SUITE hermetic n=36 pooled/per-category=1.0000 cosmeticFP=0 $0 (battery gate); `--live` dual-ledger (gating-6 + disclosed, hard-coded semantic oracle) pooled/per-pkg>=0.85 fab=0 <=$0.05/pkg — PASS latest live (pooled 1.0000 6/6: pkg01 1/1 exact -$225M, pkg02 3/3 + disclosed 3/3, pkg03 2/2 exact -$120.5M; det-primary route $0.0000/pkg gating, pkg04/05 LLM-fallback fail-closed; fab=0, max $0.0155/pkg), thresholds unchanged; `--det` $0 deterministic: 6/6, fab=0 |

## Phase 1–8 Leg Harnesses (not in battery unless gated above)

Per-leg acceptance records; most need keys, priced calls, or external
data. (`eval_leg16.py` / `eval_leg18.py`–`eval_leg23.py` double as
standing gates above.)

| Script | Covers |
|---|---|
| `eval_leg11.py` | MMLongBench-Doc retrieval, AzulSa lazy speedup, CUAD expiration |
| `eval_leg12.py` | OCR hostile/SROIE/Kleister + SEC HTML & DOCX |
| `eval_leg13.py` | AzulSa lazy+query, BM25+ long-doc, MMLongBench-Doc |
| `eval_leg14.py` | RapidOCR engine + scanned table hierarchy |
| `eval_leg15.py` | (see file docstring) |
| `eval_leg17.py` | Live Map-Filter-Reduce long-doc eval (keyed, priced) |
| `eval_leg24.py` | Visual crop-to-VLM suite (priced `--priced` only) |
| `eval_leg25.py` | ONNX OCR + dense reranker + real-filing audit (external data) |

## Dataset / Corpus Generators

Seeded, reproducible builders for `samples/*_corpus/` and table sets.
Run once; outputs are committed.

| Script | Builds |
|---|---|
| `generate.py` | Synthetic messy corpus + exact truth |
| `generate_amend.py` | L1 amendment-pair corpus |
| `generate_renew.py` | L2 renewal operative-date corpus |
| `generate_fifth.py` | Fifth-domain versioned corpus |
| `generate_patch.py` | Section-patch & delta corpus |
| `generate_contested.py` | L4 contradiction/control corpus |
| `generate_retrieve.py` | Retrieval corpus + decoys + gold spans |
| `generate_tables.py` | Invoice-table corpus |
| `generate_multipage_tables.py` | Leg 10 multipage table benchmark |
| `score_fintab_build.py` | FinTabNet.c text-layer PDF renderer |

## Private / Optional / Priced Harnesses, Meters & Workbenches

Not standing gates: need keys, private data, unvendored datasets, or
measure (meters) rather than gate.

| Script | Why not standing |
|---|---|
| `bench_big_tier.py` | Priced model head-to-head meter |
| `bench_ingest.py` | Parse-throughput meter (not a gate) |
| `bench_retrieval.py` | Retrieval cost meter (not a gate) |
| `eval_abstention.py` | Cross-domain abstention benchmark (mixed) |
| `eval_compile.py` | Leg 8 schema-compiler eval (needs VRDU/Kleister) |
| `eval_contractnli.py` | External ContractNLI probe (needs dataset) |
| `eval_ecfr.py` | External eCFR probe (needs dataset) |
| `eval_quantum_tables.py` | CUAD/Quantum table spot-checks |
| `score_fintab.py` | FinTabNet benchmark (needs FinTabNet split) |
| `retrieve.py` | Retrieval workbench (interactive tuning) |
| `real_truth.py` / `real_truth_local.py` | Your-docs validation pattern + private overlay |
| `validate_field_blind.py` | Blind CUAD validation (needs CUAD) |
| `validate_obligation_blind.py` | Blind CUAD obligations (needs CUAD) |
| `validate_real.py` | Private-docs validation (needs your docs) |
| `_private/adapter + scorers (5)` | BLB SPA / SROIE / VQA private adapters |

Also here: `exit_gates.md` (per-gate metric archive),
`benchmarks_private.md` (private notes), `fintab100.txt` (seed list).
