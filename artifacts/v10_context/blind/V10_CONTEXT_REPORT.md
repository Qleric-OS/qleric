# V10 Context Ablation Report (lazy)

- Split: v10_blind | Compile mode: lazy | Tier filter: all | Tasks: 6
- Arm A (Raw Flagship) acc: 0.5 | Arm B (MCP Flagship) acc: 0.8333 | Arm C (MCP Small) acc: 0.6667
- Costs: A=$0.055512 B=$0.228757 C=$0.014739 | Fabrications: 3 | Max context chars: 5924 | Median solve: 0.0ms | Wall: 406.72s

## Per-Tier Accuracy

| Tier | Arm A (Raw) | Arm B (MCP-F) | Arm C (MCP-S) |
|---|---:|---:|---:|
| T1 | 0.5 | 0.5 | 0.5 |
| T2 | 0.5 | 1.0 | 0.5 |
| T3 | 0.5 | 1.0 | 1.0 |

## Per-Arm Stage Waterfall

| Arm | Compile OK | Facts Bound | Tool Valid | Answer OK |
|---|---:|---:|---:|---:|
| B | 6 | 6 | 6 | 5 |
| C | 6 | 6 | 6 | 4 |

## Per-Task Breakdown

| Task | Tier | Raw (A) | MCP-F (B) | MCP-S (C) | Compile | Facts | Tool(B/C) | Fab(B/C) |
|---|---|---|---|---|---|---|---|---|
| vb01_nclh_fccr_capacity | T1 | FAIL | FAIL | FAIL | True | True | True/True | 0/0 |
| vb02_nclh_vessel_bottleneck | T2 | FAIL | PASS | FAIL | True | True | True/True | 0/0 |
| vb03_nclh_indenture_abstain | T3 | PASS | PASS | PASS | True | True | True/True | 0/0 |
| vb04_hlt_maintenance_headroom | T1 | PASS | PASS | PASS | True | True | True/True | 0/0 |
| vb05_hlt_propagation_flip | T2 | PASS | PASS | PASS | True | True | True/True | 0/0 |
| vb06_hlt_amendment_chain_sublimits | T3 | FAIL | PASS | PASS | True | True | True/True | 3/0 |
