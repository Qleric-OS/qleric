# Multi-Turn Agent Benchmark Report

> **Head-to-Head Model:** `gpt-6.2-sol` (identical model on both arms)  
> **Datarooms:** 20 distinct SHA-256-pinned SEC EDGAR issuers × 5 turns = **100 machine-graded turns per arm**  
> **Grading:** Zero LLM-as-judge. Every turn requires exact numerical tolerance (`<= 0.5%`), exact compliance verdict, or verified step allocations.

## Headline Scorecard

| Metric | Arm A (`Raw Frontier LLM`) | Arm B (`Same LLM + qleric mcp`) | Delta / Ratio |
|---|---:|---:|---:|
| **Overall Accuracy (100 turns)** | **83.0%** (83/100) | **100.0%** (100/100) | **+17.0 pp** |
| **Turns 3–5 Accuracy (Coupled / Path / Cliff+Spread)** | **91.7%** | **100.0%** | **+8.3 pp** |
| **Total USD Cost (20 × 5-turn sessions)** | `$1.32462` | `$0.07428` | **17.8x cheaper** |
| **Mean Cost / 5-Turn Session** | `$0.06623` | `$0.00371` | **17.8x** |
| **Median Symbolic Execution (Turns 2–5)** | N/A (LLM arithmetic) | **6.245 ms** | `< 10 ms` gate |
| **Ungrounded Fabrications (Arm B)** | — | **0** | `0` gate |

## Per-Turn Accuracy Breakdown

| Turn | Task Class | Arm A (`Raw LLM`) | Arm B (`LLM + qleric mcp`) |
|---|---|---:|---:|
| Turn 1 | Baseline Compliance, Headroom & Active Capacity | 15/20 (75.0%) | 20/20 (100.0%) |
| Turn 2 | Live Event Propagation (`10-Q` / `8-K` / `10-K/A`) | 13/20 (65.0%) | 20/20 (100.0%) |
| Turn 3 | Coupled Counterfactual Tipping Point | 19/20 (95.0%) | 20/20 (100.0%) |
| Turn 4 | Optimal Multi-Step Structuring Path (Sublimits / Pro-Forma / Scopes) | 18/20 (90.0%) | 20/20 (100.0%) |
| Turn 5 | Temporal Waiver Cliff Snap-Back + Interpretation Spread | 18/20 (90.0%) | 20/20 (100.0%) |

## Per-Issuer Dataroom Results (SHA-256 Pinned)

| Session | Issuer | t₀ SHA-256 (12) | t₁ SHA-256 (12) | Arm A | Arm B | Arm A $ | Arm B $ | Sym ms |
|---|---|---|---|---:|---:|---:|---:|---:|
| `S01_ADBE` | Adobe Inc. | `eaffa10017cb` | `b4d741899102` | 5/5 | 5/5 | `$0.08120` | `$0.00410` | `10.55ms` |
| `S02_BKNG` | Booking Holdings Inc. | `ebcc900b7034` | `66a255693316` | 5/5 | 5/5 | `$0.07998` | `$0.00367` | `4.60ms` |
| `S03_COST` | Costco Wholesale Corp. | `cf958321822b` | `74177e0b40ca` | 5/5 | 5/5 | `$0.08320` | `$0.00361` | `8.55ms` |
| `S04_LEN` | Lennar Corp. | `13f2fc0277ee` | `980e8de29b92` | 1/5 | 5/5 | `$0.08486` | `$0.00355` | `11.99ms` |
| `S05_CMG` | Chipotle Mexican Grill | `0ad7be7cdda1` | `d863180bf674` | 5/5 | 5/5 | `$0.08874` | `$0.00367` | `4.64ms` |
| `S06_NKE` | NIKE, Inc. | `fc7ae22ee731` | `e88f9dbaf738` | 5/5 | 5/5 | `$0.08573` | `$0.00361` | `9.74ms` |
| `S07_ABBV` | AbbVie Inc. | `94f74397ed6e` | `818e9253ce4d` | 5/5 | 5/5 | `$0.08430` | `$0.00405` | `10.03ms` |
| `S08_HOOD` | Robinhood Markets, Inc. | `de662fc4b490` | `7e25badff44a` | 3/5 | 5/5 | `$0.07770` | `$0.00359` | `4.60ms` |
| `S09_AXON` | Axon Enterprise, Inc. | `7ea26e21b478` | `78caa49b358d` | 5/5 | 5/5 | `$0.08169` | `$0.00357` | `13.74ms` |
| `S10_DASH` | DoorDash, Inc. | `8d2f5ed441d4` | `5c691ceeba91` | 5/5 | 5/5 | `$0.07627` | `$0.00360` | `13.47ms` |
| `S11_CDNS` | Cadence Design Systems | `aaa774c4406d` | `fbe45fa160d7` | 4/5 | 5/5 | `$0.07964` | `$0.00367` | `4.65ms` |
| `S12_SHAK` | Shake Shack Inc. | `1c5349abae64` | `6275907fe4fc` | 2/5 | 5/5 | `$0.07259` | `$0.00362` | `6.33ms` |
| `S13_LCID` | Lucid Group, Inc. | `fc2f5e769122` | `6f7e40b69c4a` | 5/5 | 5/5 | `$0.06273` | `$0.00360` | `7.03ms` |
| `S14_BILL` | BILL Holdings, Inc. | `429c8f5eb547` | `b7a0db8cfaa8` | 5/5 | 5/5 | `$0.08103` | `$0.00363` | `4.86ms` |
| `S15_SSTI` | SoundThinking, Inc. | `103a33defb69` | `4d123e666874` | 5/5 | 5/5 | `$0.01421` | `$0.00412` | `6.16ms` |
| `S16_SJW` | SJW Group | `5217ebb90cb8` | `765fecfb4bac` | 4/5 | 5/5 | `$0.01395` | `$0.00366` | `5.20ms` |
| `S17_KR` | Kroger Co. | `30ed9adbc4c4` | `b93b42eee3b7` | 5/5 | 5/5 | `$0.01437` | `$0.00363` | `6.82ms` |
| `S18_TALO` | Talos Energy Inc. | `441128ddf819` | `6bffc0430e98` | 3/5 | 5/5 | `$0.05706` | `$0.00362` | `5.37ms` |
| `S19_EQT` | EQT Corp. | `da0b205342ee` | `c73e23b7956f` | 3/5 | 5/5 | `$0.05680` | `$0.00361` | `5.29ms` |
| `S20_MKSI` | MKS Instruments | `beca0267db0c` | `ab6f9ee51ab1` | 3/5 | 5/5 | `$0.04858` | `$0.00409` | `4.38ms` |

## Verbatim Failures (Zero Cherry-Picking)

### Arm A (Raw Frontier LLM) — 17 Failed Turn(s)

- **`S04_LEN` Turn 1**: predicted `{"verdict": "BREACHED", "headroom_usd": -1605887600, "capacity_usd": 20545112400}` vs oracle `{"verdict": "COMPLIANT", "headroom_usd": 1969436400.0, "capacity_usd": 24120436400.0}`
- **`S04_LEN` Turn 2**: predicted `{"verdict_after": "BREACHED", "headroom_delta_usd": -2530671200, "capacity_delta_usd": -2530671200, "breach_triggered": false}` vs oracle `{"verdict_after": "BREACHED", "headroom_delta_usd": -3939690400.0, "capacity_delta_usd": -3939690400.0, "breach_triggered": true}`
- **`S04_LEN` Turn 4**: predicted `{"max_capacity_usd": 21200248740, "steps": [{"basket_id": "B_RATIO", "amount_usd": 15386360500}, {"basket_id": "B_FREE_CLEAR", "amount_usd": 3015000000}, {"basket_id": "B_GEN_GROW", "amount_usd": 2798888240}]}` vs oracle `{"max_capacity_usd": 40588737302.799866, "steps": [{"step": 1, "action": "incur", "basket_id": "B_RATIO", "amount": 34340864000.0, "from_scope": null, "to_scope": null, "tier": null}, {"step": 2, "action": "incur", "basket_id": "B_RATIO", "amount": 724096.0, "from_scope": null, "to_scope": null, "tier": null}, {"step": 3, "action": "incur", "basket_id": "B_RATIO", "amount": 6.794922, "from_scope": null, "to_scope": null, "tier": null}, {"step": 4, "action": "incur", "basket_id": "B_RATIO", "amount": 0.004944, "from_scope": null, "to_scope": null, "tier": null}, {"step": 5, "action": "incur", "basket_id": "B_FREE_CLEAR", "amount": 3015000000.0, "from_scope": null, "to_scope": null, "tier": null}, {"step": 6, "action": "incur", "basket_id": "B_GEN_GROW", "amount": 3232149200.0, "from_scope": null, "to_scope": null, "tier": null}], "witness_verified": true}`
- **`S04_LEN` Turn 5**: predicted `{"post_cliff_capacity_usd": 13994441200, "interpretation_spread_usd": 10479332360}` vs oracle `{"post_cliff_capacity_usd": 16160746000.0, "interpretation_spread_usd": 11129223800.0}`
- **`S08_HOOD` Turn 1**: predicted `{"verdict": "COMPLIANT", "headroom_usd": 48200000, "capacity_usd": 884200000}` vs oracle `{"verdict": "BREACHED", "headroom_usd": -48600000.0, "capacity_usd": 787400000.0}`
- **`S08_HOOD` Turn 2**: predicted `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 0, "capacity_delta_usd": 0, "breach_triggered": false}` vs oracle `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 96800000.0, "capacity_delta_usd": 96800000.0, "breach_triggered": false}`
- **`S11_CDNS` Turn 2**: predicted `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 0, "capacity_delta_usd": 0, "breach_triggered": false}` vs oracle `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 16000.0, "capacity_delta_usd": 16000.0, "breach_triggered": false}`
- **`S12_SHAK` Turn 2**: predicted `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 0, "capacity_delta_usd": 0, "breach_triggered": false}` vs oracle `{"verdict_after": "BREACHED", "headroom_delta_usd": -135194400.0, "capacity_delta_usd": -135194400.0, "breach_triggered": true}`
- **`S12_SHAK` Turn 4**: predicted `{"max_capacity_usd": 2957978020, "steps": [{"basket_id": "B_T1_RATIO", "amount_usd": 2844944000}, {"basket_id": "B_T1_FREE", "amount_usd": 50000000}, {"basket_id": "B_T1_GROW", "amount_usd": 63034020}]}` vs oracle `{"max_capacity_usd": 281086952.409912, "steps": [{"step": 1, "action": "incur", "basket_id": "B_T1_RATIO", "amount": 204079104.0, "from_scope": null, "to_scope": null, "tier": 1}, {"step": 2, "action": "incur", "basket_id": "B_T1_RATIO", "amount": 7848.0, "from_scope": null, "to_scope": null, "tier": 1}, {"step": 3, "action": "incur", "basket_id": "B_T1_RATIO", "amount": 0.404968, "from_scope": null, "to_scope": null, "tier": 1}, {"step": 4, "action": "incur", "basket_id": "B_T1_RATIO", "amount": 0.004944, "from_scope": null, "to_scope": null, "tier": 1}, {"step": 5, "action": "incur", "basket_id": "B_T1_FREE", "amount": 50000000.0, "from_scope": null, "to_scope": null, "tier": 1}, {"step": 6, "action": "incur", "basket_id": "B_T1_GROW", "amount": 27000000.0, "from_scope": null, "to_scope": null, "tier": 1}], "witness_verified": true}`
- **`S12_SHAK` Turn 5**: predicted `{"post_cliff_capacity_usd": 360194400, "interpretation_spread_usd": 220058320}` vs oracle `{"post_cliff_capacity_usd": 225000000.0, "interpretation_spread_usd": 140832597.76}`
- **`S16_SJW` Turn 3**: predicted `{"tipping_value_usd": 275000000.0}` vs oracle `{"tipping_value_usd": 277500000.0}`
- **`S18_TALO` Turn 1**: predicted `{"verdict": "BREACHED", "headroom_usd": -160000000, "capacity_usd": 828000000}` vs oracle `{"verdict": "BREACHED", "headroom_usd": -250000000.0, "capacity_usd": 738000000.0}`
- **`S18_TALO` Turn 2**: predicted `{"verdict_after": "BREACHED", "headroom_delta_usd": -90000000, "capacity_delta_usd": -90000000, "breach_triggered": false}` vs oracle `{"verdict_after": "BREACHED", "headroom_delta_usd": -225000000.0, "capacity_delta_usd": -225000000.0, "breach_triggered": true}`
- **`S19_EQT` Turn 1**: predicted `{"verdict": "COMPLIANT", "headroom_usd": 57500000, "capacity_usd": 507500000}` vs oracle `{"verdict": "COMPLIANT", "headroom_usd": 120000000.0, "capacity_usd": 570000000.0}`
- **`S19_EQT` Turn 2**: predicted `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 62500000, "capacity_delta_usd": 62500000, "breach_triggered": false}` vs oracle `{"verdict_after": "COMPLIANT", "headroom_delta_usd": 25000000.0, "capacity_delta_usd": 125000000.0, "breach_triggered": false}`
- **`S20_MKSI` Turn 1**: predicted `{"verdict": "BREACHED", "headroom_usd": -501820000, "capacity_usd": 838180000}` vs oracle `{"verdict": "BREACHED", "headroom_usd": -550028000.0, "capacity_usd": 789972000.0}`
- **`S20_MKSI` Turn 2**: predicted `{"verdict_after": "BREACHED", "headroom_delta_usd": -48208000, "capacity_delta_usd": -48208000, "breach_triggered": false}` vs oracle `{"verdict_after": "COMPLIANT", "headroom_delta_usd": -853518987.34, "capacity_delta_usd": -120518987.34, "breach_triggered": false}`

### Arm B (Frontier LLM + qleric mcp) — 0 Failed Turn(s)

_None — 100% pass across all graded turns._

## Summary Takeaways

- **Accuracy:** `100.0%` vs `83.0%` overall (`+17.0 pp`), `100.0%` vs `91.7%` on Turns 3–5 (`+8.3 pp`), with `0` ungrounded fabrications.
- **Cost:** **`17.8×` lower USD spend** (`$0.07428` vs `$1.32462` across 20 five-turn sessions).
- **Speed:** **`6.245 ms`** median local calculation time on Turns 2–5.
