# v8 Slice 4 Coldstart Eval (live — post v9 Slice 1 hardening)

- Command: `python3 evals/eval_v8_coldstart.py --live` (full log: `live.log`)
- Duration: 452s (~7.5 min)
- Hermetic: `n=8 ok=8` PASS. Live verdict: **FAIL** (honest; substantial gains logged below)
- Shards: **27/31 (0.871)** (up from `49/61 = 0.803` → `26/31 = 0.839` → `27/31 = 0.871`; bar `>= 0.90`)
- **`derived_fields` extracted cold:** **`8`** (`LYB/base_indenture`: `4`, `LYB/credit_agreement`: `4` — up from `0` across all 12 filings)
- **`governance_rules` extracted cold:** **`33`** (`EQT`: `6`, `MKSI`: `10`, `LYB`: `12 + 5`)
- Fabrications: **0** | Double-counts: **0**
- Spend: **`$0.0479`** across 12 instrument compiles

| Stack | Stack query (bar: ok, <15ms) | Consent query (bar: ok + fail-closed) | Amend query (bar: ok) |
|---|---|---|---|
| TALO | PASS ok, cap=$800M, 0.4ms | FAIL (`TALO/senior_notes` merge witness fail → `gov_pids=0`) | PASS ok, verified, edits=0, 0.4ms |
| EQT | PASS ok, 0.3ms | PASS (`gov_pids=1`, max=50.1%, `fail_closed=True`, 0.1ms) | PASS ok, verified, edits=0, 0.4ms |
| MKSI | PASS ok, cap=$2.65B, 0.6ms | PASS (`gov_pids=1`, max=50.1%, `fail_closed=True`, 0.2ms) | PASS ok, verified, edits=0, 0.9ms |
| LYB | FAIL (`AlgebraError`: parametric `lien_basket_cap` needs caller CNTA) | PASS (`gov_pids=2`, max=50.1%, `fail_closed=True`, 0.5ms) | FAIL (same missing CNTA) |

## What Slice 1 Fixed & What Remains

1. **Fixed:** `MKSI` `table 'commitments'` / `table 'total'` leak is eliminated (`MKSI` now passes 3/3 queries in `< 1 ms`); `derived_fields` extraction moved from `0 -> 8` on real raw filings (`LYB/base_indenture` `4/4` `gov=12 derived=4`, `LYB/credit_agreement` `6/7` `gov=5 derived=4`); `0` fabrications and `0` double-counts held.
2. **Dual-probe merge fix landed right after this run:** `EQT/supplemental_indenture` (`2/2` shards) and `TALO/senior_notes_indenture` (`8/9` shards) failed merge witness verification when a formula mixed `USD` money constants with dimensionless symbolic probes (`UNIT_MISMATCH`); `run_global_verification` now falls back to a `"$100,000,000"` USD probe when a dimensionless probe fails.
3. **Honest fail-closed behavior (`LYB`):** `LYB` extracted real parametric `15% * CNTA` `derived_fields` (`lien_basket_cap`), and `stress_state` rightly fails closed with `AlgebraError` when `CNTA` is not present as a raw 10-K balance-sheet line item until supplied by the caller or derived from `total_assets - goodwill - intangibles`.
