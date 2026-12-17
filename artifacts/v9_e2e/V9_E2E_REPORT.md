# V9 Slice 5 — Frozen Blind Held-Out E2E Live Report

- **Frozen engine commit:** `c7c22c6` (`qleric/` untouched throughout Slice 4 and Slice 5)
- **Split:** `heldout` (`NXST`, `ETN`, `MCHP`, `HGV` — 4 unseen SEC debt stacks, full base `Ex-10.1` + `Ex-4.1` + `10-K` + `10-Q`, zero hand-authored IR)
- **Tasks:** 12 (4 Tier 1, 4 Tier 2, 4 Tier 3)
- **Primary live run (`task-8912`, 50m42s, `$0.7060`):**
  - Arm A (`gpt-6.2-sol`, 26k first-hit excerpts): **16.7% (2/12)** @ `$0.0976`
  - Arm B (`gpt-6.2-sol` + `qleric mcp`): **41.7% (5/12)** @ `$0.5923` *(includes cold-start compiles; median local solve `0.63 ms`)*
  - Arm C (`gpt-6-luna` small + `qleric mcp`): **33.3% (4/12)** @ `$0.0162` *(reused compiled bundle; median local solve `0.63 ms`)*
  - Plan fabrications (B + C combined): `9` (B: `6`, C: `3`)
- **Arm A context-fairness audit (`task-8951`, 43s, `$0.1809`):**
  - Auditing Arm A's original `26k` first-hit excerpts showed 4 tasks received `0/N` provenance hits (`14/32 = 43.8%` overall) due to `.find()` hitting Table-of-Contents lines.
  - Re-running **Arm A only** with non-TOC 2-hit body retrieval (`64k` budget, zero `fallback` leak; provenance coverage `22/32 = 68.8%`, zero `0/N` tasks) lifted **Arm A-fair** to **41.7% (5/12)** @ `$0.1809`.

## Per-Tier Accuracy (Honest Side-by-Side)

| Tier | Arm A (26k TOC-hit) | Arm A-fair (64k non-TOC) | Arm B (`gpt-6.2-sol` + MCP) | Arm C (`gpt-6-luna` + MCP) |
|---|---:|---:|---:|---:|
| **T1** (Cold-start truth) | 25.0% (1/4) | **75.0%** (3/4) | 0.0% (0/4) | **50.0%** (2/4) |
| **T2** (Multi-doc credit) | 0.0% (0/4) | **0.0%** (0/4) | **75.0%** (3/4) | 25.0% (1/4) |
| **T3** (Adversarial stretch) | 25.0% (1/4) | **50.0%** (2/4) | **50.0%** (2/4) | 25.0% (1/4) |
| **Overall (12 tasks)** | 16.7% (2/12) | **41.7%** (5/12) | **41.7%** (5/12) | **33.3%** (4/12) |

## Per-Arm Stage Waterfall (Arms B & C)

| Arm | Compile OK | Facts Bound | Tool Valid | Answer OK |
|---|---:|---:|---:|---:|
| **B** (`gpt-6.2-sol` + MCP) | 7 / 12 | 11 / 12 | 12 / 12 | 5 / 12 |
| **C** (`gpt-6-luna` + MCP) | 7 / 12 | 11 / 12 | 12 / 12 | 4 / 12 |

## Per-Task Breakdown

| Task | Tier | A (26k) | A-fair (64k) | B (MCP-F) | C (MCP-S) | Compile | Facts | Fab (B/C) |
|---|---|---:|---:|---:|---:|---|---|---|
| `vh01_nxst_derived_caps` | T1 | FAIL | FAIL | FAIL | FAIL | True | True | 0/0 |
| `vh02_etn_springing_leverage` | T1 | FAIL | PASS | FAIL | PASS | False | True | 0/0 |
| `vh03_mchp_converts_governance` | T1 | PASS | PASS | FAIL | PASS | True | True | 0/0 |
| `vh04_hgv_incurrence_capacity` | T1 | FAIL | PASS | FAIL | FAIL | False | True | 0/0 |
| `vh05_nxst_bottleneck` | T2 | FAIL | FAIL | FAIL | FAIL | True | True | 1/2 |
| `vh06_etn_propagation_flip` | T2 | FAIL | FAIL | PASS | PASS | False | True | 1/1 |
| `vh07_hgv_consent_bypass` | T2 | FAIL | FAIL | PASS | FAIL | True | True | 0/0 |
| `vh08_mchp_minimal_amend` | T2 | FAIL | FAIL | PASS | FAIL | False | True | 1/0 |
| `vh09_hgv_amendment_chain_delta` | T3 | FAIL | PASS | FAIL | FAIL | True | True | 2/0 |
| `vh10_nxst_retroactive_proforma_flip` | T3 | FAIL | FAIL | FAIL | FAIL | False | True | 1/0 |
| `vh11_etn_foreign_eur_series` | T3 | FAIL | FAIL | PASS | FAIL | True | True | 0/0 |
| `vh12_mchp_abstain_trap` | T3 | PASS | PASS | PASS | PASS | True | False | 0/0 |

## Key Engineering Takeaways (Verbatim Diagnosis)

1. **Multi-document solver advantage holds even against un-starved Raw Flagship:** On **Tier 2** (`10-K -> 10-Q` propagation flip, multi-instrument consent + bypass, minimal ratio amendment), Raw Flagship scored **`0/4` (`0%`)** even with 64k non-TOC context, while **`gpt-6.2-sol` + `qleric mcp` scored `3/4` (`75%`)** — and also solved Tier 3 `vh11` (foreign Ireland EUR series + CNTA) where Raw failed.
2. **Abstention safety (`vh12`):** **100% PASS** across all arms (`A`, `A-fair`, `B`, `C`), zero fabricated thresholds.
3. **Why Tier 1 lagged on Arm B (`0/4` vs Arm C `2/4` vs Arm A-fair `3/4`):**
   - Cold-start compilation (`compile_ok`) failed on **5/12** blind tasks (`vh02`, `vh04`, `vh06`, `vh08`, `vh10`) on unseen 80–250p base agreements.
   - When a compiled program was absent or missed an Article 1 definition, the MCP agent only had exact-string `find_quote` and 3-page `read_pages` within a 4-turn budget (no keyword/section-search MCP tool), causing `gpt-6.2-sol` to exhaust turns or conservatively abstain (`SOLVE_UNDERSPECIFIED`) on `vh01`–`vh05`, `vh09`, `vh10`.
   - Meanwhile, Arm A-fair received pre-retrieved cue windows directly in Turn 1.
4. **Harness optimization note:** Caching compiled programs per-document (rather than per-doc-set tuple) in `eval_v9_e2e.py` will cut repeat blind runs from ~50 min to ~15 min and save ~60% of cold-start spend.
