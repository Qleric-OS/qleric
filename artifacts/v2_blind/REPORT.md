# `v2.0.0` Blind Evaluation Summary (Blind Sets 4 & 5)

Controlled 4-arm evaluation across **24 SHA-256-pinned tasks on 10 brand-new, unseen Fortune 500 issuers** (`WYNN`, `LVS`, `ORLY`, `CAR`, `EXPE`, `DVA`, `THC`, `UHS`, `BKR`, `HAL`) with `qleric` frozen before each run, zero pre-authored rules, and identical `gpt-6-luna` tool-calling loops (`reasoning_effort="none"`, max 6 tool turns, 12,000-char tool output clip).

- **Blind Set 4** (`a21f67b` vs `e08dfbe`): `blind4_note10_report.json`, `blind4_ab_report.json` (`n = 12`, total spend `$0.1076`).
- **Blind Set 5** (`b5ce2ec` vs `e08dfbe`): `blind5_note10_report.json`, `blind5_ab_report.json` (`n = 12`, total spend `$0.0746`).

| Arm | Pooled Accuracy (`n = 24`) | Blind 4 (`n = 12`) | Blind 5 (`n = 12`) | Abstentions | Fabrications | Blind 5 `p50` Wall | Blind 5 `$/task` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw `bash` (shell only) | 50.0% (12/24) | 33.3% (4/12) | 66.7% (8/12) | 5 / 7 | 0 | 9.8 s | `$0.00154` |
| `qleric v1.4.0` (10 MCP tools) | 54.2% (13/24) | 50.0% (6/12) | 58.3% (7/12) | 4 / 7 | 0 | 9.1 s | `$0.00186` |
| `bash` + `qleric solve` CLI | 70.8% (17/24) | 58.3% (7/12) | 83.3% (10/12) | 4 / 7 | 0 | 7.5 s | **`$0.00121`** |
| **`qleric v2.0.0` (1 MCP tool: `solve`)** | **87.5% (21/24)** | **75.0% (9/12)** | **100.0% (12/12)** | **7 / 7 (100%)** | **0** | **5.5 s** | `$0.00161` |

- **Symbolic solver engagement:** `1.77 ms` (Blind 4) / `1.94 ms` (Blind 5) median solve time; `0` fabrications.
- **Cold Note 10 debt reconciliation (`$0`, unseen 10-Ks):** Blind 4 **4/5 (80%)**, Blind 5 **3/5 (60%)** → pooled **7/10 (70%)** exact/carrying tie-out, **10/10** `<= 8 KB` state, **0** silent FX or secured-status errors.
