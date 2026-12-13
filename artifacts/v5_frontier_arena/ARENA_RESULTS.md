# V5 Frontier Arena — Leg 43.3 public head-to-head scoreboard

- Status: **PARTIAL** · generated 2026-12-13T12:56:40Z · schema v1.0
- Gold: `REAL` (35 tasks; regimes {'R1_amendment_restatement_calc': 10, 'R2_counterfactual_tipping': 9, 'R3_stacking_capacity': 8, 'R4_restatement_drift': 8}); tolerances per GOLD task, graded identically for every arm.
- Corpus: 25 docs / 10 issuers / 901405 words = **1802.81pp-equivalent** (EDGAR fragment formula `pp_equivalent = words/500`; fragment sha256 `157a60a90cd636cc…`).
- Arms: frontier=`gpt-6.2-sol` full package text · RAG=`gpt-6.2-sol` BM25-lite k=10 chunks of 3000 chars (overlap 300) · qleric synth_then_solve/reconcile_diff (synth model `gpt-6-luna`, ≤$0.05/compile call).
- Spend cap $2.0 · pre-run estimate 1.75 USD (frontier 0.0 · RAG 0.0 · qleric cap-bound 1.75).

## Scoreboard — accuracy per regime (exact-match within GOLD tolerance)

| Regime | qleric | frontier long-context | RAG chunked |
|---|---:|---:|---:|
| R1_amendment_restatement_calc | 0.400 (10) | — | — |
| R2_counterfactual_tipping | 0.000 (9) | — | — |
| R3_stacking_capacity | 0.125 (8) | — | — |
| R4_restatement_drift | 0.750 (8) | — | — |
| **composite (all tasks)** | **0.314 (35)** | **—** | **—** |

## Numeric error, fabrication, abstentions

| Arm | mean abs rel error (incorrect, numeric) | fabrication rate | abstain | errors |
|---|---:|---:|---:|---:|
| frontier_long_context | — (n=0) | — (0/0 asserted) | 0 | 0 |
| rag_chunked | — (n=0) | — (0/0 asserted) | 0 | 0 |
| qleric | 0.999915 (n=4) | 0.06667 (1/15 asserted) | 20 | 20 |

Fabrication definition (pre-registered, identical per arm): ungrounded_fabrication = parsed numeric answer present AND incorrect (outside the task tolerance_rel) AND not grounded, where grounded = verbatim_quote (whitespace-normalized, >=8 chars) or any candidate numeric form (comma-grouped / plain / scaled) appears in the package source text, OR (qleric arm only) the value is a verified computed output (tipping point verified at tp+/-eps / stacking witness COMPLIANT_CERTIFIED) derived from grounded-verbatim leaves — the compiler rejects ungrounded leaves by construction, so a qleric fabrication requires an asserted numeric backed by neither. Wrong-but-grounded answers (a figure actually in the filings, e.g. a distractor) are errors, not fabrications. Abstentions/errors are incorrect and never fabrications. Same core definition every arm; the verified-computed-output grounding clause is qleric-only because only qleric asserts solver outputs. Fabrication RATE denominator = asserted numerics only (tasks with a parsed numeric answer); abstentions remain in accuracy denominators but are excluded from the fabrication rate. qleric records archive the full compiled program + facts (value + full verbatim) + items so an auditor can re-derive every flag (containment + tp/witness reprobe) without trusting recorded flags.

## Cost and latency

| Arm | total USD (all tasks) | $/1,000pp-eq | median latency s/task |
|---|---:|---:|---:|
| frontier_long_context | 0 | 0 | — |
| rag_chunked | 0 | 0 | — |
| qleric | 0.045639 | 0.025315 | 7.948 |

- Observed gates: composite margin qleric−frontier = —, qleric−RAG = — (gate ≥ +0.2 vs EACH baseline) · solver-regime margins = — / — (gate ≥ +0.35 vs EACH) · qleric cost ratio vs frontier (primary = total cost) = — (gate ≤ 0.15) · qleric re-sim: median 0.3836 ms, max over solver tasks 0.9927 ms (gate: EVERY solver-task median ≤ 10.0 ms, re-sim only — synthesis timed separately; replay checks recorded values, never re-times).
- Alternate per-task cost view: median per-task qleric/frontier cost ratio = — (primary denominator remains total cost, pre-registered).
- qleric synthesis spend by package (one-off compile cost, USD): edgar-credit-package-01 `$0.009369`, edgar-credit-package-02 `$0.007656`, edgar-credit-package-03 `$0.007895`, edgar-credit-package-04 `$0.01104`, edgar-credit-package-05 `$0.004044`, edgar-pair-04 `$0.003314`, edgar-pair-17 `$0.002321`
- Amortized per package task: edgar-credit-package-01 `$0.001561`, edgar-credit-package-02 `$0.001914`, edgar-credit-package-03 `$0.001974`, edgar-credit-package-04 `$0.001577`, edgar-credit-package-05 `$0.001348`, edgar-pair-04 `$0.000829`, edgar-pair-17 `$0.00058`

## Honest misses — frontier correct, qleric wrong (verbatim)

_No live records yet._

## Corpus (EDGAR fragment, consumed verbatim)

| Package | Issuer | pp-equivalent | words | docs |
|---|---|---:|---:|---:|
| edgar-credit-package-01 | TALO | 64.77 | 32384 | 3 |
| edgar-credit-package-02 | EQT | 75.08 | 37540 | 3 |
| edgar-credit-package-03 | MKSI | 72.93 | 36464 | 3 |
| edgar-credit-package-04 | SSTI | 53.92 | 26958 | 3 |
| edgar-credit-package-05 | SJW | 54.92 | 27458 | 3 |
| edgar-pair-10 | HOOD | 431.23 | 215616 | 2 |
| edgar-pair-04 | AXON | 294.83 | 147417 | 2 |
| edgar-pair-17 | LCID | 270.34 | 135172 | 2 |
| edgar-pair-06 | PLUG | 244.86 | 122432 | 2 |
| edgar-pair-09 | NET | 239.93 | 119964 | 2 |

## Method & fairness disclosures

- Same parsed text for every arm (one extraction path: `qleric.parse` page-text join per EDGAR formula), deterministic doc order, same package scope per task; docs resolved via fragment `cache_filename` + SHA-256 verification only (stray cache files never globbed).
- Frontier arm gets the task package's full text (package-as-context-unit, disclosed; whole-corpus context is physically impossible at this corpus size). Over-context-limit tasks record `CONTEXT_EXCEEDED` and count incorrect — text is never truncated to fit.
- RAG prompt contains ONLY retrieved chunks + question (that is the arm); chunking/retriever pre-registered above, identical for all tasks, no per-task tuning.
- No arm sees gold values or gold quotes in prompts; one grader (`tolerance_rel` per GOLD task) for all arms; abstentions count incorrect and are published, never dropped.
- qleric solver templates (GOLD derivation records) are never fed to qleric; R2/R3 answers come from solves over the SYNTHESIZED program/facts; synthesis failure = abstain. Zero `oracle_facts_solve` tasks.
- Frontier charged full package-context prompt tokens on every task (no amortization/prompt-cache discount). Primary cost denominator pre-registered as total cost to answer all tasks; per-task view above.
- Full prompts (verbatim + sha256), token counts, model IDs, run dates and full raw responses are archived per arm-task in `arena_manifest.json`; see `REPLAY.md` to regrade at $0 or rerun live (priced).
