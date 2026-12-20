"""Leg 49 V7_CEGIS_SOLVER_SUITE: Final-Form Credit IR, coupled/path/spread solvers & L5 CEGIS.

Hermetic $0 suite (n >= 35 cases):
  1. Grower / ratio baskets & nested sublimits (0 double-counts, up to 3 levels deep).
  2. Cross-doc IssuerState binding (10-Q drawn/EBITDA -> 8-K credit baskets).
  3. Coupled self-referential pro-forma leverage & FCCR constraints (plus PROGRAM_CYCLE distinction).
  4. Multi-step legal transaction & reclassification paths (J.Crew dropdown, Serta reclassification,
     impossibility certificates, and 15-basket <25ms latency benchmark).
  5. Interpretation-sensitivity spread matrices over legal ambiguity branches (<10ms).
  6. True L5 CEGIS loop: 100% counterexample catch & repair convergence <= 3 rounds.

Optional ``--live`` mode runs real EDGAR credit packages when cached + provider key configured.

Usage: python3 evals/eval_leg49.py [--live]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qleric.documents import Document, Page
from qleric.program import (
    LogicError,
    ProgramCycleError,
    apply_assumptions,
    bind_state_facts,
    compile_rule_program,
    evaluate_program,
)
from qleric.solve import (
    solve_interpretation_spread,
    solve_max_capacity,
    solve_optimal_path,
    solve_pro_forma_capacity,
)
from qleric.synth import compile_from_docs

LIVE = "--live" in sys.argv
RESULTS: list[tuple[str, str, bool, str]] = []


def rec(group: str, name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((group, name, bool(ok), detail))
    if not ok:
        print(f"  [FAIL] {group}/{name}: {detail}")


def _close(a: Any, b: float, tol: float = 2e4) -> bool:
    return isinstance(a, (int, float)) and abs(float(a) - b) <= tol


def _doc(text: str) -> Document:
    return Document(format="text", pages=[Page(number=1, text=text)])


def _run_grower_sublimit_group() -> None:
    g = "grower_sublimit"
    # 1-2: Grower floor vs pct branch
    grower = compile_rule_program({
        "program_id": "g1", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"greater_of": [
                         {"const": "$100M"},
                         {"pct_of": [{"const": "15%"}, {"field": "ebitda"}]}]}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B1"}],
    })
    rec(g, "grower_floor_wins", _close(solve_max_capacity(grower, {"ebitda": "$500M"})["max_capacity"], 100e6, 1.0))
    rec(g, "grower_pct_wins", _close(solve_max_capacity(grower, {"ebitda": "$1000M"})["max_capacity"], 150e6, 1.0))

    # 3-4: 2-level & 3-level sublimit zero double-counting
    sub2 = compile_rule_program({
        "program_id": "s2", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_REV", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$700M"}},
            {"basket_id": "B_LC", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$250M"},
             "parent_basket_id": "B_REV"},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
        ],
    })
    rec(g, "sublimit_2lvl_stack", _close(solve_max_capacity(sub2, {})["max_capacity"], 700e6, 1.0))
    p2 = solve_optimal_path(sub2, {})
    rec(g, "sublimit_2lvl_path", _close(p2["max_capacity"], 700e6, 1.0) and p2["witness_verified"])

    sub3 = compile_rule_program({
        "program_id": "s3", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_REV", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$700M"}},
            {"basket_id": "B_LC", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$250M"},
             "parent_basket_id": "B_REV"},
            {"basket_id": "B_SWING", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$100M"},
             "parent_basket_id": "B_LC"},
            {"basket_id": "B_SIDE", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$125M"}},
        ],
        "exceptions": [
            {"exception_id": f"E{i}", "effect": "ALLOW", "conditions": ["C1"], "basket_id": bid}
            for i, bid in enumerate(["B_REV", "B_LC", "B_SWING", "B_SIDE"], 1)
        ],
    })
    p3 = solve_optimal_path(sub3, {})
    rec(g, "sublimit_3lvl_plus_side", _close(p3["max_capacity"], 825e6, 1.0) and p3["witness_verified"])

    # 6: Cross-doc IssuerState binding (safe primitive from 10-Q + pinned bespoke facts -> 8-K revolver + grower)
    state = {
        "schema_version": "7.0",
        "filings": [{"doc_id": "q3_10q.html"}, {"doc_id": "8k_amend.html"}],
        "statements": {
            "q3_10q.html": [{
                "statement_type": "balance_sheet",
                "claims": [
                    {"row_key": "cash and cash equivalents", "period_key": "2025-09-30",
                     "scaled_value": 150e6, "currency": "USD", "unit_kind": "currency",
                     "doc_id": "q3_10q.html", "verbatim": "$150M cash", "grounded": True},
                    {"row_key": "long term debt", "period_key": "2025-09-30",
                     "scaled_value": 250e6, "currency": "USD", "unit_kind": "currency",
                     "doc_id": "q3_10q.html", "verbatim": "$250M debt", "grounded": True},
                ],
            }],
        },
        "facts": {
            "revolver_commit": {"value": "$700M", "grounded": True},
            "ltm_ebitda": {"value": "$800M", "grounded": True},
        },
    }
    cd_prog = compile_rule_program({
        "program_id": "cd_bind", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_AVAIL", "cycle_mode": "pre_cap",
             "aggregate_cap": {"op": "sub", "args": [
                 {"field": "revolver_commit"}, {"field": "long_term_debt"}]}},
            {"basket_id": "B_GROW", "cycle_mode": "pre_cap",
             "aggregate_cap": {"greater_of": [
                 {"const": "$100M"}, {"pct_of": [{"const": "15%"}, {"field": "ltm_ebitda"}]}]}},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_AVAIL"},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_GROW"},
        ],
    })
    pcd = solve_optimal_path(cd_prog, {}, state=state)
    # 700-250 = 450M + max(100M, 15%*800M=120M) = 570M
    rec(g, "cross_doc_state_bind", _close(pcd["max_capacity"], 570e6, 1.0) and pcd["witness_verified"])


def _run_coupled_pro_forma_group() -> None:
    g = "pro_forma"
    def _lev_prog(limit: float, static_cap: str | None = None):
        b: dict[str, Any] = {
            "basket_id": "B_R", "cycle_mode": "pre_cap",
            "pro_forma": {
                "var": "x", "currency": "USD",
                "expr": {"op": "le", "args": [
                    {"op": "div", "args": [
                        {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                        {"field": "ebitda"}]},
                    {"const": limit}]},
            },
        }
        if static_cap is not None:
            b["aggregate_cap"] = {"const": static_cap}
        return compile_rule_program({
            "program_id": "lev", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [b],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_R"}],
        })

    # 7-11: Coupled leverage sweep across multiple debt/EBITDA points + static intersection
    for name, lim, d0, eb, sc, exp in [
        ("lev_45x_50m", 4.5, "$400M", "$100M", None, 50e6),
        ("lev_40x_120m", 4.0, "$280M", "$100M", None, 120e6),
        ("lev_35x_breached", 3.5, "$400M", "$100M", None, 0.0),
        ("lev_capped_by_static", 5.0, "$200M", "$100M", "$150M", 150e6),
        ("lev_capped_by_ratio", 4.0, "$320M", "$100M", "$200M", 80e6),
    ]:
        r = solve_pro_forma_capacity(_lev_prog(lim, sc), {"debt": d0, "ebitda": eb}, "B_R")
        rec(g, name, r["verified"] and _close(r["binding_cap"], exp, 2e4), f"got={r['binding_cap']} exp={exp}")

    # 12-13: Coupled FCCR (interest depends on x)
    fccr = compile_rule_program({
        "program_id": "fccr", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{
            "basket_id": "B_F", "cycle_mode": "pre_cap",
            "pro_forma": {
                "var": "x", "currency": "USD",
                "expr": {"op": "ge", "args": [
                    {"op": "div", "args": [
                        {"field": "ebitda"},
                        {"op": "add", "args": [
                            {"field": "interest"},
                            {"op": "mul", "args": [{"field": "rate"}, {"field": "x"}]}]}]},
                    {"const": 2.0}]},
            },
        }],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_F"}],
    })
    r1 = solve_pro_forma_capacity(fccr, {"ebitda": "$100M", "interest": "$30M", "rate": 0.08}, "B_F")
    rec(g, "fccr_8pct_250m", r1["verified"] and _close(r1["binding_cap"], 250e6, 5e4), str(r1["binding_cap"]))
    r2 = solve_pro_forma_capacity(fccr, {"ebitda": "$100M", "interest": "$40M", "rate": 0.10}, "B_F")
    rec(g, "fccr_10pct_100m", r2["verified"] and _close(r2["binding_cap"], 100e6, 5e4), str(r2["binding_cap"]))

    # 14: Circular metric still raises PROGRAM_CYCLE (distinction control)
    cyc = compile_rule_program({
        "program_id": "cyc_ctrl", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": "post_cap", "aggregate_cap": {"field": "ebitda"}}],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B1"}],
    })
    caught_cycle = False
    try:
        evaluate_program(cyc, {"ebitda": "$100M"},
                         derived_specs=[{"name": "ebitda", "expr": {"op": "add", "args": [
                             {"field": "ebitda"}, {"const": "$5M"}]}}])
    except ProgramCycleError:
        caught_cycle = True
    rec(g, "cycle_distinction_control", caught_cycle)


def _run_multistep_paths_group() -> None:
    g = "paths"
    # 15-16: J.Crew dropdown (transfer -> unrestricted incurrence) + impossibility control
    jcrew = compile_rule_program({
        "program_id": "jc", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_INV1", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$150M"},
             "from_scope": "core_obligor", "to_scope": "unrestricted", "action_kind": "transfer"},
            {"basket_id": "B_INV2", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$75M"},
             "from_scope": "core_obligor", "to_scope": "unrestricted", "action_kind": "transfer"},
            {"basket_id": "B_UNRES", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$500M"},
             "to_scope": "unrestricted", "tier": 1, "requires_scope_capacity": "unrestricted"},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_INV1"},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_INV2"},
            {"exception_id": "E3", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_UNRES"},
        ],
    })
    r_jc = solve_optimal_path(jcrew, {}, objective_scope="unrestricted", target_amount=225e6)
    rec(g, "jcrew_stacked_dropdown_225m",
        _close(r_jc["objective_capacity"], 225e6, 1.0) and r_jc["witness_verified"] and not r_jc["impossible"],
        str(r_jc["objective_capacity"]))
    r_imp = solve_optimal_path(jcrew, {}, objective_scope="unrestricted", target_amount=300e6)
    rec(g, "jcrew_impossibility_cert",
        r_imp["impossible"] and _close(r_imp["impossibility_certificate"]["shortfall"], 75e6, 1.0))

    # 17-18: Serta reclassification stacking (fixed -> ratio -> reopen fixed) + non-reclass control
    def _reclass_prog(reclass: bool):
        return compile_rule_program({
            "program_id": f"rc_{reclass}", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [
                {"basket_id": "B_FIX", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$100M"}, "reclassifiable": reclass},
                {"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                 "pro_forma": {
                     "var": "x", "currency": "USD",
                     "expr": {"op": "le", "args": [
                         {"op": "div", "args": [
                             {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                             {"field": "ebitda"}]},
                         {"const": 4.5}]},
                 }},
            ],
            "exceptions": [
                {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_FIX"},
                {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_RATIO"},
            ],
        })

    r_rc = solve_optimal_path(_reclass_prog(True), {"debt": "$350M", "ebitda": "$100M"})
    rec(g, "serta_reclass_200m", _close(r_rc["max_capacity"], 200e6, 2e4) and r_rc["witness_verified"],
        str(r_rc["max_capacity"]))
    r_norc = solve_optimal_path(_reclass_prog(False), {"debt": "$350M", "ebitda": "$100M"})
    # Without reclassification, incurring B_RATIO first (100M) then B_FIX (100M) still gives 200M,
    # while incurring B_FIX first would exhaust ratio headroom unless ordered B_RATIO -> B_FIX.
    rec(g, "optimal_ordering_ratio_then_fixed", _close(r_norc["max_capacity"], 200e6, 2e4))

    # 19: Scope + tier filtering (tier=1 priming only)
    tiered = compile_rule_program({
        "program_id": "tier1", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_1L", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$120M"},
             "to_scope": "guarantor", "tier": 1},
            {"basket_id": "B_2L", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$300M"},
             "to_scope": "guarantor", "tier": 2},
            {"basket_id": "B_NG", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$90M"},
             "to_scope": "non_guarantor", "tier": 1},
        ],
        "exceptions": [
            {"exception_id": f"E{i}", "effect": "ALLOW", "conditions": ["C1"], "basket_id": b}
            for i, b in enumerate(["B_1L", "B_2L", "B_NG"], 1)
        ],
    })
    rt = solve_optimal_path(tiered, {}, objective_tier=1)
    rec(g, "tier1_priming_filter_210m", _close(rt["objective_capacity"], 210e6, 1.0))
    rtg = solve_optimal_path(tiered, {}, objective_scope="guarantor", objective_tier=1)
    rec(g, "scope_and_tier_filter_120m", _close(rtg["objective_capacity"], 120e6, 1.0))

    # 21-22: 15-basket perf benchmark (< 25ms) + correctness
    baskets15 = [
        {"basket_id": "B_REV", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$500M"}},
        {"basket_id": "B_LC", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$150M"},
         "parent_basket_id": "B_REV"},
        {"basket_id": "B_TR", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$50M"},
         "from_scope": "core_obligor", "to_scope": "unrestricted", "action_kind": "transfer"},
        {"basket_id": "B_UR", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$200M"},
         "to_scope": "unrestricted", "requires_scope_capacity": "unrestricted"},
        {"basket_id": "B_PF", "cycle_mode": "pre_cap", "pro_forma": {
            "var": "x", "currency": "USD",
            "expr": {"op": "le", "args": [
                {"op": "div", "args": [
                    {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                    {"field": "ebitda"}]},
                {"const": 4.0}]}}},
    ] + [
        {"basket_id": f"B_IND{i}", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$10M"}}
        for i in range(1, 11)
    ]
    prog15 = compile_rule_program({
        "program_id": "p15", "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": baskets15,
        "exceptions": [
            {"exception_id": f"E{i}", "effect": "ALLOW", "conditions": ["C1"], "basket_id": b["basket_id"]}
            for i, b in enumerate(baskets15, 1)
        ],
    })
    times15 = []
    r15 = None
    for _ in range(5):
        t0 = time.perf_counter()
        r15 = solve_optimal_path(prog15, {"debt": "$300M", "ebitda": "$100M"})
        times15.append((time.perf_counter() - t0) * 1000.0)
    med15 = sorted(times15)[2]
    # B_PF first (at debt=300 => $100M) + B_REV ($500M) + B_UR ($50M from B_TR) + 10 indep ($100M) = $750M
    rec(g, "15basket_exact_capacity", _close(r15["max_capacity"], 750e6, 2e4) and r15["witness_verified"],
        f"cap={r15['max_capacity']}")
    rec(g, "15basket_latency_lt25ms", med15 < 25.0, f"median={med15:.2f}ms")


def _run_spread_group() -> None:
    g = "spread"
    # 23-25: 2-assumption spread + negated assumption branch + <10ms latency
    prog = compile_rule_program({
        "program_id": "sp1", "base_rule": "DENY",
        "assumptions": [
            {"assumption_id": "A1", "default": False, "section_id": "6.04(f)",
             "verbatim": "stackable general basket $180M"},
            {"assumption_id": "A2", "default": False, "section_id": "1.01",
             "verbatim": "IP carve-out $70M"},
        ],
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B0", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$175M"}},
            {"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$180M"},
             "when_assumption": "A1"},
            {"basket_id": "B2", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$70M"},
             "when_assumption": "A2"},
        ],
        "exceptions": [
            {"exception_id": "E0", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B0"},
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B1", "when_assumption": "A1"},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B2", "when_assumption": "A2"},
        ],
    })
    times = []
    sp = None
    for _ in range(5):
        t0 = time.perf_counter()
        sp = solve_interpretation_spread(prog, {})
        times.append((time.perf_counter() - t0) * 1000.0)
    med = sorted(times)[2]
    rec(g, "spread_min_max_250m",
        _close(sp["min_value"], 175e6, 1.0) and _close(sp["max_value"], 425e6, 1.0)
        and _close(sp["total_spread"], 250e6, 1.0))
    rec(g, "spread_ranking_A1_gt_A2",
        [x["assumption_id"] for x in sp["per_assumption_impact"]] == ["A1", "A2"]
        and _close(sp["per_assumption_impact"][0]["marginal_spread"], 180e6, 1.0))
    rec(g, "spread_latency_lt10ms", med < 10.0, f"median={med:.2f}ms")

    # 26: Mutually exclusive branches (A1 vs !A1)
    excl = compile_rule_program({
        "program_id": "sp_neg", "base_rule": "DENY",
        "assumptions": [{"assumption_id": "A1", "default": False, "section_id": "6.01",
                         "verbatim": "either $100M or $250M"}],
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [
            {"basket_id": "B_LO", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$100M"},
             "when_assumption": "!A1"},
            {"basket_id": "B_HI", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$250M"},
             "when_assumption": "A1"},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LO", "when_assumption": "!A1"},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_HI", "when_assumption": "A1"},
        ],
    })
    spn = solve_interpretation_spread(excl, {})
    rec(g, "spread_negated_branch",
        _close(spn["min_value"], 100e6, 1.0) and _close(spn["max_value"], 250e6, 1.0)
        and _close(spn["total_spread"], 150e6, 1.0))

    # 27: Large |A|=8 switches cleanly to non-exhaustive marginal mode
    prog8 = compile_rule_program({
        "program_id": "sp8", "base_rule": "DENY",
        "assumptions": [{"assumption_id": f"A{i}", "default": False, "section_id": f"6.{i}",
                         "verbatim": f"clause {i} $10M"} for i in range(1, 9)],
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": [{"basket_id": "B0", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$50M"}}] + [
            {"basket_id": f"B{i}", "cycle_mode": "pre_cap", "aggregate_cap": {"const": f"${i * 10}M"},
             "when_assumption": f"A{i}"} for i in range(1, 9)
        ],
        "exceptions": [{"exception_id": "E0", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B0"}] + [
            {"exception_id": f"E{i}", "effect": "ALLOW", "conditions": ["C1"], "basket_id": f"B{i}",
             "when_assumption": f"A{i}"} for i in range(1, 9)
        ],
    })
    sp8 = solve_interpretation_spread(prog8, {})
    rec(g, "spread_8_assumptions_bounded",
        not sp8["exhaustive"] and sp8["corners_evaluated"] <= 20
        and sp8["per_assumption_impact"][0]["assumption_id"] == "A8")


def _run_cegis_group() -> None:
    g = "cegis"
    # 28-29: Sublimit double-count (unlinked + child > parent) -> repair <= 3 rounds
    doc_sub = _doc(
        "Section 2.01 Revolving Facility $700,000,000. "
        "Section 2.04 LC sublimit of $250,000,000 included within the revolving commitment."
    )
    c1 = [0]

    def p_sub(*_a, **_k):
        c1[0] += 1
        blc: dict[str, Any] = {
            "basket_id": "B_LC", "cycle_mode": "pre_cap", "aggregate_cap": {"field": "lc"},
            "label": "LC sublimit of $250,000,000 included within the revolving commitment",
        }
        if c1[0] >= 2:
            blc["sublimit_of"] = "B_REV"
        return {
            "rule_program": {
                "program_id": "cs1", "base_rule": "DENY",
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": [
                    {"basket_id": "B_REV", "cycle_mode": "pre_cap", "aggregate_cap": {"field": "rev"},
                     "label": "Revolving Facility $700,000,000"},
                    blc,
                ],
                "exceptions": [
                    {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
                    {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
                ],
            },
            "bindings": {
                "rev": {"value": "$700,000,000", "verbatim": "Revolving Facility $700,000,000"},
                "lc": {"value": "$250,000,000", "verbatim": "LC sublimit of $250,000,000 included within the revolving commitment"},
            },
        }

    r_sub = compile_from_docs(doc_sub, "revolver + LC capacity", proposer_fn=p_sub)
    rec(g, "cegis_unlinked_sublimit_catch",
        any(d["code"] == "SUBLIMIT_DOUBLE_COUNT" for d in r_sub.diagnostics_history[0]))
    rec(g, "cegis_unlinked_sublimit_repair",
        r_sub.status == "COMPILED" and r_sub.rounds <= 3
        and _close(solve_max_capacity(r_sub.program, r_sub.facts)["max_capacity"], 700e6, 1.0))

    # 30-31: Child cap > parent cap caught & repaired
    c2 = [0]

    def p_gt(*_a, **_k):
        c2[0] += 1
        return {
            "rule_program": {
                "program_id": "cs2", "base_rule": "DENY",
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": [
                    {"basket_id": "B_REV", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "lc" if c2[0] == 1 else "rev"}},
                    {"basket_id": "B_LC", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "rev" if c2[0] == 1 else "lc"},
                     "sublimit_of": "B_REV"},
                ],
                "exceptions": [
                    {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_REV"},
                    {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_LC"},
                ],
            },
            "bindings": {
                "rev": {"value": "$700,000,000", "verbatim": "Revolving Facility $700,000,000"},
                "lc": {"value": "$250,000,000", "verbatim": "LC sublimit of $250,000,000"},
            },
        }

    r_gt = compile_from_docs(doc_sub, "revolver sublimit", proposer_fn=p_gt)
    rec(g, "cegis_child_gt_parent_catch",
        any(d["code"] == "SUBLIMIT_DOUBLE_COUNT" for d in r_gt.diagnostics_history[0]))
    rec(g, "cegis_child_gt_parent_repair", r_gt.status == "COMPILED" and r_gt.rounds <= 3)

    # 32-33: Unbounded leakage on explicitly capped clause -> catch & repair
    doc_cap = _doc("Section 6.01 Permitted Debt not to exceed $50,000,000 in aggregate.")
    c3 = [0]

    def p_unb(*_a, **_k):
        c3[0] += 1
        return {
            "rule_program": {
                "program_id": "cs3", "base_rule": "DENY",
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": ([] if c3[0] == 1 else [
                    {"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": {"field": "cap1"}}]),
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                                "basket_id": (None if c3[0] == 1 else "B1"),
                                "label": "Permitted Debt not to exceed $50,000,000 in aggregate"}],
            },
            "bindings": {"cap1": {"value": "$50,000,000", "verbatim": "not to exceed $50,000,000 in aggregate"}},
        }

    r_unb = compile_from_docs(doc_cap, "max debt", proposer_fn=p_unb)
    rec(g, "cegis_unbounded_leakage_catch",
        any(d["code"] == "UNBOUNDED_LEAKAGE_COUNTEREXAMPLE" for d in r_unb.diagnostics_history[0]))
    rec(g, "cegis_unbounded_leakage_repair", r_unb.status == "COMPILED" and r_unb.rounds <= 3)

    # 34-35: Fabricated ungrounded assumption -> catch & repair
    doc_amb = _doc("Section 6.04(f) Basket of $50,000,000 may be reclassified at borrower option.")
    c4 = [0]

    def p_amb(*_a, **_k):
        c4[0] += 1
        return {
            "rule_program": {
                "program_id": "cs4", "base_rule": "DENY",
                "assumptions": [{"assumption_id": "A1", "default": False, "section_id": "6.04(f)",
                                 "verbatim": ("fake invented text" if c4[0] == 1
                                              else "may be reclassified at borrower option")}],
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": {"field": "cap1"}}],
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B1"}],
            },
            "bindings": {"cap1": {"value": "$50,000,000", "verbatim": "Basket of $50,000,000"}},
        }

    r_amb = compile_from_docs(doc_amb, "basket capacity", proposer_fn=p_amb)
    rec(g, "cegis_fabricated_assumption_catch",
        any(d["code"] == "UNGROUNDED_ASSUMPTION" for d in r_amb.diagnostics_history[0]))
    rec(g, "cegis_fabricated_assumption_repair", r_amb.status == "COMPILED" and r_amb.rounds <= 3)

    # 36-37: Broken pro-forma constraint -> catch & repair
    doc_pf = _doc("Section 6.01 Ratio Debt allowed if Total Debt of $400,000,000 divided by EBITDA of $100,000,000 <= 4.5x.")
    c5 = [0]

    def p_pf(*_a, **_k):
        c5[0] += 1
        bad_field = "missing_metric" if c5[0] == 1 else "ebitda"
        return {
            "rule_program": {
                "program_id": "cs5", "base_rule": "DENY",
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": [{
                    "basket_id": "B_R", "cycle_mode": "pre_cap",
                    "pro_forma": {
                        "var": "x", "currency": "USD",
                        "expr": {"op": "le", "args": [
                            {"op": "div", "args": [
                                {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                                {"field": bad_field}]},
                            {"const": 4.5}]},
                    },
                }],
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"], "basket_id": "B_R"}],
            },
            "bindings": {
                "debt": {"value": "$400,000,000", "verbatim": "Total Debt of $400,000,000"},
                "ebitda": {"value": "$100,000,000", "verbatim": "EBITDA of $100,000,000"},
            },
        }

    r_pf = compile_from_docs(doc_pf, "max ratio debt", proposer_fn=p_pf)
    rec(g, "cegis_pro_forma_catch",
        any(d["code"] == "PRO_FORMA_CONTRADICTORY" for d in r_pf.diagnostics_history[0]))
    rec(g, "cegis_pro_forma_repair", r_pf.status == "COMPILED" and r_pf.rounds <= 3)


def _run_live_credit_packages() -> bool:
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    if not mpath.exists() or not cache.is_dir():
        print("  [FAIL] live: manifest or EDGAR cache missing")
        return False
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    from qleric import costs, lm, parse
    if not lm.has_key():
        print("  [FAIL] live: no provider API key configured")
        return False
    man = json.loads(mpath.read_text(encoding="utf-8"))
    pkgs = (man.get("credit_packages") or [])[:5]
    ok_n = tot = 0
    max_cost = 0.0
    for pkg in pkgs:
        pid = pkg.get("package_id", "?")
        docs_meta = pkg.get("documents") or []
        loaded = {}
        for dm in docs_meta[:2]:
            parts = str(dm.get("url") or "").split("/Archives/edgar/data/")[-1].split("/")
            fp = cache / "_".join(parts[-2:])
            if fp.exists():
                loaded[str(dm.get("primary_document") or fp.name)] = parse(fp.read_bytes(), "html")
        if not loaded:
            continue
        tot += 1
        c0 = costs.total()["cost_usd"]
        res = compile_from_docs(
            loaded, "Maximum permitted borrowing / debt basket capacity under this agreement",
            max_cost_usd=0.05, escalate_model=getattr(lm, "DEFAULT_BIG_MODEL", None))
        spent = round(costs.total()["cost_usd"] - c0, 6)
        max_cost = max(max_cost, spent)
        compiled_ok = res.status == "COMPILED" and res.program is not None
        if compiled_ok:
            ok_n += 1
        print(f"  [LIVE] {pid}: status={res.status} rounds={res.rounds} cost=${spent:.4f}")
    acc = ok_n / tot if tot else 0.0
    print(f"LIVE: compiled={ok_n}/{tot} ({acc:.3f}) max_pkg_cost=${max_cost:.4f}")
    return tot > 0 and acc >= 0.90 and max_cost <= 0.05


def main() -> int:
    _run_grower_sublimit_group()
    _run_coupled_pro_forma_group()
    _run_multistep_paths_group()
    _run_spread_group()
    _run_cegis_group()

    n = len(RESULTS)
    passed = sum(1 for _, _, ok, _ in RESULTS if ok)
    acc = passed / n if n else 0.0
    groups = sorted({g for g, _, _, _ in RESULTS})
    print(f"V7_CEGIS_SOLVER_SUITE n={n} ok={passed} acc={acc:.4f} groups={groups} cost=$0")
    ok_all = n >= 35 and passed == n
    if LIVE:
        ok_all = ok_all and _run_live_credit_packages()
    print("VERDICT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
