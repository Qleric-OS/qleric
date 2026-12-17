# v8 Slice 4 Coldstart Eval (live)

- Command: `python3 evals/eval_v8_coldstart.py --live` (full log: `live.log`)
- Duration: 393s (~6.6 min; down from 678s after filtering non-voting Article 9 boilerplate shards: `61 -> 31` shards)
- Hermetic: `n=8 ok=8` PASS. Live verdict: **FAIL** (honest)
- Shards: **26/31 (0.839)** (up from `49/61 = 0.803`; bar `>= 0.90`) | Fabrications: **0** | Double-counts: **0**
- Spend: **`$0.044547`** across 12 instrument compiles (49% cheaper than `$0.087587`)

| Stack | Stack query (bar: ok, <15ms) | Consent query (bar: ok + fail-closed) | Amend query (bar: ok) |
|---|---|---|---|
| TALO | PASS ok, 8.7ms | FAIL (`gov_pids=0`; `fail_closed=True`) | PASS ok, verified, edits=0, 6.3ms |
| EQT | PASS ok, 3.9ms | PASS (`gov_pids=1`, max=100.0%, `fail_closed=True`, 0.8ms) | PASS ok, verified, edits=0, 3.8ms |
| MKSI | FAIL (`AlgebraError: table 'commitments'`) | PASS (`gov_pids=2`, max=50.1%, `fail_closed=True`, 0.4ms) | FAIL (`AlgebraError: table 'commitments'`) |
| LYB | PASS ok, cap=$750M, 1.1ms | FAIL (`gov_pids=0`; `fail_closed=True`) | PASS ok, verified, edits=0, cap=$750M, 1.5ms |

## Honest Findings (Queued Post-v8)

1. **Governance shard variance:** `EQT` (`gov=5`) and `MKSI` (`gov=9+2`) compiled and cleared both `consent` and `fail_closed=True` on `gov=0` overlays, whereas on this run the `With Consent` amendment shards in `TALO` (`8/9`), `LYB/base_indenture` (`3/4`), and `LYB/credit_agreement` (`5/7`) missed convergence (`gov=0`), accounting for 4 of the 5 failed shards.
2. **Ungrounded `table_lookup` guard (`MKSI`):** One compiled shard emitted a `table_lookup` on `table='commitments'` that failed at `stress_state` time (`AlgebraError: no grounded rows`). Adding a table-presence check on `table_lookup` leaves in `compile.py` is a small follow-up.
3. **Cold-start `derived_fields`:** `derived=0` across all 12 compiles; seeding Article 1 formula definitions (`Consolidated EBITDA`, `Fixed Charge Coverage Ratio`) into shard dossiers is queued post-v8.
