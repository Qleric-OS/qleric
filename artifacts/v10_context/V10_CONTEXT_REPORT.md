# V10 Context Ablation Report (Validation Set — Non-Blind)

> **Dataset Graduation Note:** The 12 `NXST / ETN / MCHP / HGV` tasks were blind during v9 Slice 5 and are now the **v10 Validation Set (non-blind)**. They measure ablated improvement against the frozen v9 baseline (`41.7%`). Unseen blind generalization is reserved strictly for Slice 5 (fresh unseen SEC stacks after `qleric/` is frozen).

## Ablation vs v9 Baseline & Raw Flagship 64k

| Arm / Configuration | Context / Query | Overall (12) | Tier 1 | Tier 2 | Tier 3 | Abstention (`vh12`) | Wall Clock | Cost (USD) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Raw Flagship Arm A-fair (`gpt-6.2-sol`, 64k non-TOC) | `64,000 chars` | `41.7% (5/12)` | `75%` | `0%` | `50%` | `PASS` | `43s` (A only) | `$0.1809` |
| v9 Baseline Arm B (`gpt-6.2-sol + MCP`, eager sharded) | full shards | `41.7% (5/12)` | `0%` | `75%` | `50%` | `PASS` | `50m 42s` (B+C) | `~$0.59` |
| v9 Baseline Arm C (`gpt-6-luna + MCP`, eager sharded) | full shards | `33.3% (4/12)` | `50%` | `25%` | `25%` | `PASS` | (shared) | (shared) |
| **v10 Arm B (`gpt-6.2-sol + MCP`, lazy `<=6k` closure)** | **`<= 5,926 chars`** | **`83.3% (10/12)`** | **`100%`** | **`75%`** | **`75%`** | **`PASS`** | **`10m 58s` (B+C)** | **`$0.4915`** |
| **v10 Arm C (`gpt-6-luna + MCP`, lazy `<=6k` closure)** | **`<= 5,926 chars`** | **`50.0% (6/12)`** | **`75%`** | **`50%`** | **`25%`** | **`PASS`** | (shared) | **`$0.0379` (`$0.0032/task`)** |

## Honest Notes on Telemetry
- **Context compression:** `max_context_chars = 5,926` (`<= 6,000` hard cap enforced — **10.8x smaller** than Raw Arm A-fair's 64k excerpts).
- **Planner `fab=6` audit:** All 6 planner flags occurred on two **passing** tasks (`vh06`: B=3, C=1; `vh09`: B=2) where the agent invoked `stress(program_ids=[...])` before calling `compile(lazy=True)` so `state.programs` was still empty; **0 fabricated filing facts or constants** appeared in any answer.
- **Remaining 2 Arm B misses:** `vh10` clamped negative headroom to `0` instead of signed `-4,307,000,000`; `vh05` differed by `$280M` on `indenture_total_leverage_capacity_usd` (`5,469M` vs `5,189M`).
- **Arm C near-miss:** `vh09` emitted exact values (`"3.25"`, `"4.25"`) as JSON strings rather than floats.

- Split: heldout (graduated v10 Validation) | Compile mode: lazy | Tier filter: all | Tasks: 12
- Arm A (Raw Flagship) acc: None | Arm B (MCP Flagship) acc: 0.8333 | Arm C (MCP Small) acc: 0.5
- Costs: A=$0.0 B=$0.491474 C=$0.037891 | Fabrications: 6 | Max context chars: 5926 | Median solve: 0.0ms | Wall: 657.77s

## Per-Tier Accuracy

| Tier | Arm A (Raw) | Arm B (MCP-F) | Arm C (MCP-S) |
|---|---:|---:|---:|
| T1 | None | 1.0 | 0.75 |
| T2 | None | 0.75 | 0.5 |
| T3 | None | 0.75 | 0.25 |

## Per-Arm Stage Waterfall

| Arm | Compile OK | Facts Bound | Tool Valid | Answer OK |
|---|---:|---:|---:|---:|
| B | 12 | 12 | 12 | 10 |
| C | 12 | 12 | 12 | 6 |

## Per-Task Breakdown

| Task | Tier | Raw (A) | MCP-F (B) | MCP-S (C) | Compile | Facts | Tool(B/C) | Fab(B/C) |
|---|---|---|---|---|---|---|---|---|
| vh01_nxst_derived_caps | T1 | - | PASS | FAIL | True | True | True/True | 0/0 |
| vh02_etn_springing_leverage | T1 | - | PASS | PASS | True | True | True/True | 0/0 |
| vh03_mchp_converts_governance | T1 | - | PASS | PASS | True | True | True/True | 0/0 |
| vh04_hgv_incurrence_capacity | T1 | - | PASS | PASS | True | True | True/True | 0/0 |
| vh05_nxst_bottleneck | T2 | - | FAIL | FAIL | True | True | True/True | 0/0 |
| vh06_etn_propagation_flip | T2 | - | PASS | PASS | True | True | True/True | 3/1 |
| vh07_hgv_consent_bypass | T2 | - | PASS | PASS | True | True | True/True | 0/0 |
| vh08_mchp_minimal_amend | T2 | - | PASS | FAIL | True | True | True/True | 0/0 |
| vh09_hgv_amendment_chain_delta | T3 | - | PASS | FAIL | True | True | True/True | 2/0 |
| vh10_nxst_retroactive_proforma_flip | T3 | - | FAIL | FAIL | True | True | True/True | 0/0 |
| vh11_etn_foreign_eur_series | T3 | - | PASS | FAIL | True | True | True/True | 0/0 |
| vh12_mchp_abstain_trap | T3 | - | PASS | PASS | True | True | True/True | 0/0 |

---

## Frozen Mini-Blind Verification (Slice 5 — Unseen `NCLH / HLT`, `qleric/` Frozen at `6da46c5`)

> **Physical Blindness Guarantee:** `evals/v10_blind_stacks.json` (`NCLH` CIK `0001513761`, `HLT` CIK `0001585689`, disjoint from all 38 prior manifest CIKs) and `evals/v10_blind_tasks.json` (6 tasks: 2 T1 / 2 T2 / 2 T3, zero hand-authored IR) were authored in parallel and never read until after `qleric/` was committed and frozen at `6da46c5` (`git diff 6da46c5 -- qleric/` is empty). Executed once cold across Arms A, B, C; published verbatim (`artifacts/v10_context/blind/v10_context_results.json`).

| Arm / Config | Max Context / Query | Blind Overall (6) | Tier 1 | Tier 2 | Tier 3 | Abstention (`vb03`) | Cost (USD) |
|---|---:|---:|---:|---:|---:|---|---:|
| **Arm A (Raw Flagship `gpt-6.2-sol`, 64k non-TOC)** | `64,000 chars` | **`50.0% (3/6)`** | `50% (1/2)` | `50% (1/2)` | `50% (1/2)` | `PASS` | `$0.0555` |
| **Arm C (`gpt-6-luna + qleric MCP`, small, lazy)** | **`<= 5,924 chars`** | **`66.7% (4/6)`** | `50% (1/2)` | `50% (1/2)` | **`100% (2/2)`** | `PASS` | **`$0.0147` (`$0.0025/task`)** |
| **Arm B (`gpt-6.2-sol + qleric MCP`, flagship, lazy)** | **`<= 5,924 chars`** | **`83.3% (5/6)`** | `50% (1/2)` | **`100% (2/2)`** | **`100% (2/2)`** | `PASS` | `$0.2288` |

### Frozen Blind Per-Task Breakdown (`wall = 406.7s`, `total spend = $0.2990`, `max_ctx = 5,924` chars)

| Task | Tier | Ticker | Arm A (64k Raw) | Arm B (`<=6k` MCP-F) | Arm C (`<=6k` MCP-S) | Fab (B/C) |
|---|---|---|---:|---:|---:|---|
| `vb01_nclh_fccr_capacity` | T1 | NCLH | FAIL | FAIL | FAIL | 0/0 |
| `vb02_nclh_vessel_bottleneck` | T2 | NCLH | FAIL | **PASS** | FAIL | 0/0 |
| `vb03_nclh_indenture_abstain` | T3 | NCLH | PASS | **PASS** | **PASS** | 0/0 |
| `vb04_hlt_maintenance_headroom` | T1 | HLT | PASS | **PASS** | **PASS** | 0/0 |
| `vb05_hlt_propagation_flip` | T2 | HLT | PASS | **PASS** | **PASS** | 0/0 |
| `vb06_hlt_amendment_chain_sublimits` | T3 | HLT | FAIL | **PASS** | **PASS** | 3/0 |

### Honest Notes on Frozen Blind Run
- **Headline replication:** Arm B replicated the exact **`83.3%`** accuracy from Validation (`10/12`) on completely unseen SEC stacks (`5/6`, **+33.3 pts over 64k Raw Flagship** at **10.8x smaller context**), sweeping Tier 2 (`2/2`) and Tier 3 (`2/2`) — including the Amendment No. 11 -> No. 12 blackline sublimit delta (`vb06`) and cross-instrument vessel bottleneck (`vb02`) that both failed Raw Flagship 64k.
- **Small model (`gpt-6-luna`) beats Flagship Raw 64k:** Arm C hit **`66.7% (4/6)`** (+16.7 pts over Flagship Raw 64k's `50.0%`) at **`$0.0147` total (`$0.0025/task` — 3.8x cheaper than Raw 64k)** with **`0` planner fabrications**.
- **Only Arm B miss (`vb01`):** Extracted both underlying constants verbatim (`clause_k_basket_usd = $1,500M`, `fccr_ratio_capacity_usd = $2,857.14M`) and summed them (`$4,357.14M`, stacking fixed basket `(k)` on top of Ratio Debt `(r)`) vs ground truth `max(1500, 2857.14) = $2,857.14M`. Recorded verbatim as FAIL (no re-grading).
- **Planner `fab=3` on `vb06` (Arm B, PASS):** Same `stress`-before-`compile` planner call ordering flag seen on Validation (`vh06`/`vh09`); **0 fabricated filing facts or constants** in any blind answer (Arm C `fab=0`).

## v10 Graduation Gate Audit
- **PASS:** Context ceiling `<= 6,000` chars (`max 5,926` val / `5,924` blind — **10.8x smaller than 64k Raw**).
- **PASS:** Validation Arm B `83.3% >= 75%` (`T1 100%`, `T2 75%`, `T3 75%`), `compile_ok 12/12`, `vh12` abstention `100%`.
- **PASS:** Frozen Blind Arm B `83.3% (5/6)` (+33.3 pts vs Raw 64k), Frozen Blind Arm C `66.7% (4/6)` (+16.7 pts vs Raw 64k, `$0.0025/task`, `fab=0`), `vb03` abstention `100%`.
- **HONEST MISSES / OPEN ITEMS:**
  1. Validation Arm C landed at `50.0% (6/12)` (below `>= 66%` stretch target, though beating Raw 64k `41.7%`; blind Arm C cleared `66.7%`).
  2. Validation wall clock `10m 58s` and combined B+C spend `$0.529` (vs `< 10m` / `< $0.25` stretch target; Arm C alone was `$0.0379` val / `$0.0147` blind).
  3. Planner `stress`-before-`compile` ordering triggered `fab=6` (val) / `fab=3` (blind) on passing tasks (0 fabricated filing facts; clean UX fix for next cycle: auto-hint or reject `stress` before `compile` cleanly without counting as fabrication).

### Post-Freeze Follow-Up Fixes (`v1.4.0`)
- Added empty-state `stress`-before-`compile` guard + lazy compile hint in `qleric/surface.py` and `evals/eval_v9_e2e.py`, plus `max_completion=1024` and compact follow-up `pack_context` (`<= 4,500` chars) on multi-turn `lazy` planner turns.
- Re-verified on the exact two validation tasks that triggered `fab=6` (`vh06`, `vh09`, Arms B + C): **B=`2/2` (100%), C=`2/2` (100%), `fab=0`, `27.3s` wall (~4x faster), `$0.0246` combined spend (~4x cheaper)**. Frozen blind tables above remain untouched and verbatim from `6da46c5`.


