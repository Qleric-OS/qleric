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
