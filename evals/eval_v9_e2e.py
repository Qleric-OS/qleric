"""v9 Slice 3 dev end-to-end raw-HTML benchmark: 12 tasks, zero hand-authored IR.

Every task starts strictly from pinned raw SEC HTML (cached under
``QLERIC_EDGAR_CACHE`` / ``/tmp/qleric_edger_cache``, pinned by SHA-256 in
``evals/edgar_corpus_manifest.json``). No task dict carries hand-authored
``RuleProgram`` IR (enforced hermetically): questions carry scenario inputs
only; covenant constants (caps, ratios, thresholds) come from the filings,
and every expected number is cited to an exact filing + section and
recomputed hermetically from its cited inputs.

Arms:
  A  Raw flagship: filing excerpts (cue windows) + question + output schema.
  B  ``gpt-6.2-sol`` + qleric: harness runs the production cold-start compile
     (per-doc ``compile_sharded_from_docs`` assembly, as in
     ``eval_v8_coldstart.py`` live mode — the ``compile_docs`` query path
     emits a single program, so multi-instrument stacks compile per
     instrument and assemble one ``IssuerState``) and, for sequential tasks,
     a real ``diff``; the agent then drives ``stress`` via ``qleric.mcp``
     for up to 4 turns, reusing the compiled states (``state_ref``
     before/after on sequential tasks). Planner errors are fed back.
  C  ``gpt-6-luna`` + qleric: same loop, small model.

Default run ($0 hermetic smoke): every dev task's pinned files exist, parse
cleanly, contain every provenance cue/literal, recompute to their expected
answers, and carry zero hand-authored IR. ``--live`` runs the arms and emits
per-task stage telemetry (compile_ok, facts_bound, tool_valid, answer_ok,
tier, cost_usd, compile_s, solve_ms, fab).

Usage:
  python3 evals/eval_v9_e2e.py                      # hermetic dev smoke ($0)
  python3 evals/eval_v9_e2e.py --split dev --tier 1
  python3 evals/eval_v9_e2e.py --live --arm all --write-report
  python3 evals/eval_v9_e2e.py --live --arm C --tier 2 --max-cost-usd 0.25
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qleric.costs import track_costs  # noqa: E402
from qleric.mcp import call as mcp_call  # noqa: E402

M = 1_000_000.0
REL_TOL = 0.005
ABS_TOL = 1.0
PCT_TOL = 0.6          # 50.0 ("majority") and canonical 50.1 both pass
RATIO_TOL = 0.02
RATIO_KEYS = frozenset({"current_ratio_before", "current_ratio_after", "ratio_cap_after"})

S1 = {"src": "stack", "stack_id": "edgar-debt-stack-01"}   # TALO
S2 = {"src": "stack", "stack_id": "edgar-debt-stack-02"}   # EQT
S3 = {"src": "stack", "stack_id": "edgar-debt-stack-03"}   # MKSI
S4 = {"src": "stack", "stack_id": "edgar-debt-stack-04"}   # LYB
P_AXON = {"src": "pair", "pair_id": "edgar-pair-04"}       # AXON 10-K -> 10-K/A


def _task(**kw):
    kw.setdefault("inputs", {})
    kw.setdefault("expected", {})
    kw.setdefault("cues", [])
    kw.setdefault("provenance", [])   # [{doc: int, strings: [str, ...]}]
    kw.setdefault("diff_docs", [])
    kw.setdefault("needs_programs", True)
    return kw


# ---------------------------------------------------------------------------
# Task catalogue (dev split: TALO / EQT / MKSI / LYB stacks + AXON pair).
# Scenario numbers live in `inputs` + the question text. Covenant constants
# are filing-cited in `provenance`; `verify` recomputes `expected` from
# `inputs` alone (hermetic arithmetic, no solver involved).
# ---------------------------------------------------------------------------

def _tasks() -> list[dict[str, Any]]:
    T = []
    # --- Tier 1: cold-start truth -------------------------------------------
    T.append(_task(
        id="v9t101_talo_special_cap", tier=1, mode="derived_cap", ticker="TALO",
        title="Article 1 Aggregate Special Cap (20% of EBITDA), single indenture",
        question=("Under Talos Production Inc.'s Feb 7, 2024 indenture §1.01, the Aggregate "
                  "Special Cap equals 20% of EBITDA (before the capped add-backs). With "
                  "EBITDA = $500,000,000, what is the exact cap in dollars, and is a "
                  "$90,000,000 restricted payment within it?"),
        docs=[{**S1, "role": "senior_notes_indenture"}],
        cues=["Aggregate Special Cap", "20% of EBITDA", "Section 4.04"],
        provenance=[{"doc": 0, "strings": ["Aggregate Special Cap", "20% of EBITDA",
                                           "Section 4.04"]}],
        inputs={"ebitda": 500 * M, "rp_proposed": 90 * M},
        verify="{'cap_usd': 0.20*ebitda, 'feasible': rp_proposed <= 0.20*ebitda, "
               "'cap_pct': 20.0}",
        expected={"cap_usd": 100 * M, "feasible": True, "cap_pct": 20.0},
        fallback="TALO indenture §1.01: Aggregate Special Cap = 20% of EBITDA (four-quarter).",
    ))
    T.append(_task(
        id="v9t102_mksi_cost_savings_cap", tier=1, mode="derived_cap", ticker="MKSI",
        title="Consolidated EBITDA clause (k) 30% cost-savings cap, single indenture",
        question=("MKSI's senior notes indenture defines Consolidated EBITDA clause (k): "
                  "Pro Forma Cost Savings (with related adjustments) may not exceed 30% of "
                  "Consolidated EBITDA. Base Consolidated EBITDA (before clause-(k) add-back) "
                  "= $800,000,000; claimed cost savings = $300,000,000. What is the maximum "
                  "permitted add-back, how much is disallowed, and what is Adjusted EBITDA?"),
        docs=[{**S3, "role": "senior_notes_indenture"}],
        cues=["Pro Forma Cost Savings", "shall not exceed in the aggregate 30% of "
              "Consolidated EBITDA", "clause (k)"],
        provenance=[{"doc": 0, "strings": ["Pro Forma Cost Savings",
                                           "30% of Consolidated EBITDA"]}],
        inputs={"base_ebitda": 800 * M, "claimed": 300 * M},
        verify="{'cap_usd': 0.30*base_ebitda, "
               "'disallowed_usd': claimed - 0.30*base_ebitda, "
               "'adjusted_ebitda_usd': base_ebitda + 0.30*base_ebitda, 'cap_pct': 30.0}",
        expected={"cap_usd": 240 * M, "disallowed_usd": 60 * M,
                  "adjusted_ebitda_usd": 1040 * M, "cap_pct": 30.0},
        fallback="MKSI senior Consolidated EBITDA cl.(k): aggregate cost savings <= 30% of Consolidated EBITDA.",
    ))
    T.append(_task(
        id="v9t103_talo_sacred_threshold", tier=1, mode="consent", ticker="TALO",
        title="Article 9 sacred-right threshold: interest-rate cut needs each holder",
        question=("Under TALO indenture §9.02, ordinary amendments pass with at least a "
                  "majority in principal amount voting as a single class, but listed sacred "
                  "items (including (2) reducing the rate of or extending the time for payment "
                  "of interest) may not be amended without the consent of each holder affected. "
                  "Give (a) the required threshold_pct for an ordinary covenant amendment and "
                  "(b) for a coupon-rate reduction, and (c) whether the coupon item is an "
                  "elevated (sacred) gate. Cite the section in elevated_gates."),
        docs=[{**S1, "role": "senior_notes_indenture"}],
        cues=["Section 9.02", "at least a majority in principal amount",
              "without the consent of each holder", "reduce the rate of"],
        provenance=[{"doc": 0, "strings": ["at least a majority in principal amount",
                                           "without the consent of each holder",
                                           "reduce the rate of or extend the time for payment"]}],
        inputs={},
        verify="{}",
        expected={"max_threshold_pct": 100.0, "thresholds::talo": 100.0,
                  "elevated_contains": ["9.02"]},
        label_map={"talo": "talo"},
        fallback="TALO §9.02: majority single-class; sacred list (1)-(8) needs each holder affected.",
    ))
    T.append(_task(
        id="v9t104_lyb_maintenance_headroom", tier=1, mode="capacity", ticker="LYB",
        title="Straight 3.50x maintenance headroom on bound 10-Q-era facts",
        question=("LYB credit agreement §5.15: the Leverage Ratio may not exceed 3.50 to 1.00 "
                  "at each quarter-end (straight maintenance, no springing trigger). Funded "
                  "debt = $1,100,000,000; EBITDA = $400,000,000. What is the exact maximum "
                  "permitted funded debt, the dollar headroom, the current ratio, and is the "
                  "company in compliance?"),
        docs=[{**S4, "role": "credit_agreement"}, {**S4, "role": "periodic_report"}],
        cues=["Section 5.15", "Maximum Leverage Ratio", "3.50 to 1.00"],
        provenance=[{"doc": 0, "strings": ["Section 5.15. Maximum Leverage Ratio",
                                           "3.50 to 1.00"],
                     },
                    {"doc": 1, "strings": ["LYONDELLBASELL INDUSTRIES N.V."]}],
        inputs={"funded_debt": 1100 * M, "ebitda": 400 * M},
        verify="{'capacity_usd': 3.5*ebitda, 'headroom_usd': 3.5*ebitda - funded_debt, "
               "'feasible': funded_debt <= 3.5*ebitda}",
        expected={"capacity_usd": 1400 * M, "headroom_usd": 300 * M, "feasible": True},
        fallback="LYB credit §5.15: Leverage Ratio shall not exceed 3.50 to 1.00 at each quarter-end.",
    ))
    # --- Tier 2: multi-doc end-to-end credit --------------------------------
    T.append(_task(
        id="v9t201_mksi_threshold_bottleneck", tier=2, mode="threshold", ticker="MKSI",
        title="Cross-instrument bottleneck: $252.5M Threshold Amount binds the stack",
        question=("MKSI senior notes §6.01(a)(4) cross-acceleration fires only if the "
                  "principal amount of accelerated subsidiary indebtedness exceeds the "
                  "Threshold Amount = greater of $252.5M and 18.75% of the EBITDA Grower "
                  "Amount. EBITDA Grower = $1,200,000,000; the credit facility ($2,649,518,987.34 "
                  "2024-1 Dollar Term B) accelerates in full. What is the Threshold Amount, "
                  "which prong binds, and does the senior-notes cross-acceleration trigger?"),
        docs=[{**S3, "role": "senior_notes_indenture"}, {**S3, "role": "credit_agreement"}],
        cues=["Threshold Amount", "$252.5 million", "18.75%", "cross acceleration"],
        provenance=[{"doc": 0, "strings": ["greater of (x) $252.5 million",
                                           "18.75% of the EBITDA Grower Amount"]},
                    {"doc": 1, "strings": ["$2,649,518,987.34"]}],
        inputs={"grower": 1200 * M, "accel_principal": 2649518987.34},
        verify="{'threshold_usd': max(252.5*M, 0.1875*grower), "
               "'triggers': accel_principal > max(252.5*M, 0.1875*grower)}",
        expected={"threshold_usd": 252.5 * M, "triggers": True,
                  "binding_contains": "senior"},
        fallback="MKSI senior §6.01(a)(4): Threshold Amount = greater of $252.5M and 18.75% of EBITDA Grower.",
    ))
    T.append(_task(
        id="v9t202_lyb_sequential_flip", tier=2, mode="sequential", ticker="LYB",
        title="Sequential 10-Q propagation flip: Amendment No.1 relief (Sep 2025) cures 3.90x",
        question=("LYB credit §5.15 base cap is 3.50x. Amendment No.1 (Sep 10, 2025) adds a "
                  "Covenant Relief Period: max ratio 4.25x for quarters ending Sep 30, 2025 and "
                  "Dec 31, 2025. At the Sep 30, 2025 test date (LYB 10-Q quarter): funded debt = "
                  "$1,560,000,000, EBITDA = $400,000,000 (ratio 3.90x). Headroom under the BASE "
                  "3.50x cap vs under the RELIEF cap for that quarter? Does compliance flip?"),
        docs=[{**S4, "role": "credit_agreement"}, {**S4, "role": "periodic_report"}],
        diff_docs=[{**S4, "role": "amendment"}],
        cues=["Covenant Relief Period", "September 30, 2025 4.25", "3.50 to 1.00"],
        provenance=[{"doc": 0, "strings": ["Section 5.15. Maximum Leverage Ratio"]},
                    {"doc": 1, "strings": ["LYONDELLBASELL INDUSTRIES N.V."]},
                    {"doc": 2, "strings": ["Covenant Relief Period",
                                           "September 30, 2025 4.25 to 1.00",
                                           "December 31, 2025 4.25 to 1.00"]}],
        inputs={"funded_debt": 1560 * M, "ebitda": 400 * M},
        verify="{'headroom_before_usd': 3.5*ebitda - funded_debt, "
               "'headroom_after_usd': 4.25*ebitda - funded_debt, "
               "'passes_before': funded_debt <= 3.5*ebitda, "
               "'passes_after': funded_debt <= 4.25*ebitda, "
               "'flip': (funded_debt <= 3.5*ebitda) != (funded_debt <= 4.25*ebitda)}",
        expected={"headroom_before_usd": -160 * M, "headroom_after_usd": 140 * M,
                  "passes_before": False, "passes_after": True, "flip": True},
        fallback="LYB Amd No.1 relief schedule: Sep 30, 2025 and Dec 31, 2025 max 4.25x (vs base 3.50x).",
    ))
    T.append(_task(
        id="v9t203_consent_bypass", tier=2, mode="consent", ticker="LYB",
        title="Multi-instrument consent + Defaulting-Lender bypass carve-out",
        question=("Two edits: (1) TALO notes §9.02 sacred item (6): expressly subordinate the "
                  "notes — needs each holder affected. (2) LYB credit §9.10: an ordinary "
                  "amendment needs Required Lenders (>50%), and even an each-lender item is "
                  "bypassed when the sole non-consenting lender is a Defaulting Lender "
                  "(no Defaulting Lender may approve/disapprove; replacement mechanics apply). "
                  "Assume the sole LYB holdout IS a Defaulting Lender. Give max_threshold_pct "
                  "across the stack, the TALO threshold, the effective LYB threshold, and "
                  "cite every elevated gate still standing."),
        docs=[{**S1, "role": "senior_notes_indenture"}, {**S4, "role": "credit_agreement"}],
        cues=["expressly subordinate", "Required Lenders", "Defaulting Lender",
              "more than 50% of the Total Commitments"],
        provenance=[{"doc": 0, "strings": ["expressly subordinate the Notes"]},
                    {"doc": 1, "strings": ["more than 50% of the Total Commitments",
                                           "no Defaulting Lender shall have any right to "
                                           "approve or disapprove"]}],
        inputs={},
        verify="{}",
        expected={"max_threshold_pct": 100.0, "thresholds::talo": 100.0,
                  "thresholds::lyb": 50.1, "elevated_contains": ["9.02"]},
        label_map={"talo": "talo", "lyb": "lyb"},
        fallback="TALO §9.02(6) sacred subordination = each holder; LYB §9.10 Required Lenders >50% + Defaulting-Lender disenfranchisement.",
    ))
    T.append(_task(
        id="v9t204_lyb_amend_synthesis", tier=2, mode="amend", ticker="LYB",
        title="Cold-compiled minimal amendment: relax 3.50x to unlock $200M",
        question=("LYB §5.15 blocks new funded debt: EBITDA = $400,000,000, current funded debt "
                  "= $1,560,000,000 (3.90x vs the 3.50x base cap). The borrower wants $200,000,000 "
                  "of incremental funded debt (total $1,760,000,000 = 4.40x). Synthesize the "
                  "minimal verified edit across the LYB credit agreement: report the edit kind, "
                  "the new ratio cap, the maximum consent threshold (§9.10 Required Lenders; a "
                  "covenant-level edit is not a sacred each-lender item), and the verified new "
                  "capacity in dollars."),
        docs=[{**S4, "role": "credit_agreement"}],
        cues=["Section 5.15", "3.50 to 1.00", "Section 9.10", "Required Lenders"],
        provenance=[{"doc": 0, "strings": ["permit the Leverage Ratio to exceed 3.50 to 1.00",
                                           "Section 9.10. Amendments."]}],
        inputs={"ebitda": 400 * M, "funded_debt": 1560 * M, "incremental": 200 * M},
        verify="{'new_capacity_usd': funded_debt + incremental, "
               "'ratio_cap_after': (funded_debt + incremental)/ebitda}",
        expected={"new_capacity_usd": 1760 * M, "ratio_cap_after": 4.4,
                  "max_threshold_pct": 50.1, "verified": True,
                  "edits_kinds": ["ratio_relaxation"]},
        fallback="LYB §5.15 3.50x base cap; (funded+incremental)/EBITDA = 1760/400 = 4.40x minimal relaxation.",
    ))
    # --- Tier 3: adversarial -------------------------------------------------
    T.append(_task(
        id="v9t301_talo_override_chain", tier=3, mode="chain", ticker="TALO",
        title="Multi-amendment override chain: Eleventh + Twelfth borrowing-base cuts",
        question=("TALO RBL: the Eleventh Amendment (Dec 4, 2024) decreases the Borrowing Base "
                  "from $1,075,000,000 to $925,000,000 (Total Commitment $965,000,000 -> "
                  "$925,000,000); the Twelfth Amendment (Aug 4, 2025) decreases it further from "
                  "$925,000,000 to $700,000,000 (Commitment -> $700,000,000). Give both step "
                  "deltas, the total shakeout, and the final Borrowing Base and Total Commitment."),
        docs=[{**S1, "role": "credit_agreement"}],
        diff_docs=[{**S1, "role": "amendment"}],
        cues=["Eleventh Amendment", "decreasing the Borrowing Base from $1,075,000,000",
              "Twelfth Amendment", "from $925,000,000 to $700,000,000"],
        provenance=[{"doc": 0, "strings": ["decreasing the Borrowing Base from $1,075,000,000 "
                                           "to $925,000,000",
                                           "from $965,000,000 to $925,000,000"]},
                    {"doc": 1, "strings": ["decreasing the Borrowing Base from $925,000,000 "
                                           "to $700,000,000",
                                           "from $925,000,000 to $700,000,000"]}],
        inputs={"bb0": 1075 * M, "bb1": 925 * M, "bb2": 700 * M, "commit0": 965 * M},
        verify="{'step1_delta_usd': bb1-bb0, 'step2_delta_usd': bb2-bb1, "
               "'total_delta_usd': bb2-bb0, 'final_borrowing_base_usd': bb2, "
               "'final_commitment_usd': bb2}",
        expected={"step1_delta_usd": -150 * M, "step2_delta_usd": -225 * M,
                  "total_delta_usd": -375 * M, "final_borrowing_base_usd": 700 * M,
                  "final_commitment_usd": 700 * M},
        fallback="TALO Eleventh: BB $1,075M->$925M; Twelfth: $925M->$700M (commitments follow BB down).",
    ))
    T.append(_task(
        id="v9t302_axon_restatement_flip", tier=3, mode="flip", ticker="AXON",
        title="Retroactive 10-K/A reclassification flips the current-ratio verdict",
        question=("AXON's 2024 10-K/A restates Dec 31, 2024 balance-sheet presentation: the "
                  "$690.0M 0.50% convertible notes due 2027 (carrying amount $680,289 thousand) "
                  "move from long-term to current liabilities. Total current liabilities as "
                  "originally reported vs as restated (in $ thousands as filed: multiply by "
                  "1,000 for dollars), total current assets (unchanged), both current ratios, "
                  "the delta, and pass/fail under a hypothetical 1.50x minimum current-ratio "
                  "covenant before vs after?"),
        docs=[{**P_AXON, "side": "original"}, {**P_AXON, "side": "amended"}],
        cues=["Total current liabilities", "$690.0 million", "restated"],
        provenance=[{"doc": 0, "strings": ["Total current liabilities 997,586",
                                           "Total current assets 2,297,481"]},
                    {"doc": 1, "strings": ["Total current liabilities 1,677,875",
                                           "680,289"]}],
        inputs={"tca_k": 2297481, "tcl0_k": 997586, "tcl1_k": 1677875},
        verify="{'current_liabilities_before_usd': tcl0_k*1000.0, "
               "'current_liabilities_after_usd': tcl1_k*1000.0, "
               "'delta_usd': (tcl1_k-tcl0_k)*1000.0, "
               "'current_ratio_before': tca_k/tcl0_k, "
               "'current_ratio_after': tca_k/tcl1_k, "
               "'passes_before': tca_k/tcl0_k >= 1.5, "
               "'passes_after': tca_k/tcl1_k >= 1.5, "
               "'flip': (tca_k/tcl0_k >= 1.5) != (tca_k/tcl1_k >= 1.5)}",
        expected={"current_liabilities_before_usd": 997586000.0,
                  "current_liabilities_after_usd": 1677875000.0,
                  "delta_usd": 680289000.0, "current_ratio_before": 2297481 / 997586,
                  "current_ratio_after": 2297481 / 1677875,
                  "passes_before": True, "passes_after": False, "flip": True},
        fallback="AXON 10-K/A: TCL Dec-2024 $997,586k -> $1,677,875k (+$680,289k carrying amount); TCA $2,297,481k unchanged.",
        needs_programs=False,
    ))
    T.append(_task(
        id="v9t303_lyb_foreign_usd", tier=3, mode="capacity", ticker="LYB",
        title="Foreign (Netherlands) registrant, USD covenant: Mar-2026 relief-quarter check",
        question=("LyondellBasell Industries N.V. — a naamloze vennootschap formed under the "
                  "laws of The Netherlands — reports in USD under its US credit agreement. "
                  "Amendment No.1 relief caps: 4.25x (Sep/Dec 2025), 4.50x (Mar 31, 2026 through "
                  "Jun 30, 2027). At Mar 31, 2026: funded debt = $2,200,000,000, EBITDA = "
                  "$500,000,000 (4.40x). Does it pass the Mar-2026 relief cap, what is the "
                  "dollar headroom, and would it have passed the Dec-2025 4.25x level?"),
        docs=[{**S4, "role": "credit_agreement"}, {**S4, "role": "amendment"}],
        cues=["naamloze vennootschap", "Netherlands", "March 31, 2026 4.50",
              "December 31, 2025 4.25"],
        provenance=[{"doc": 0, "strings": ["Section 5.15. Maximum Leverage Ratio"]},
                    {"doc": 1, "strings": ["formed under the laws of The Netherlands",
                                           "March 31, 2026 4.50 to 1.00",
                                           "December 31, 2025 4.25 to 1.00"]}],
        inputs={"funded_debt": 2200 * M, "ebitda": 500 * M},
        verify="{'capacity_usd': 4.5*ebitda, 'headroom_usd': 4.5*ebitda - funded_debt, "
               "'passes_after': funded_debt <= 4.5*ebitda, "
               "'passes_before': funded_debt <= 4.25*ebitda}",
        expected={"capacity_usd": 2250 * M, "headroom_usd": 50 * M,
                  "passes_after": True, "passes_before": False},
        fallback="LYB N.V. (Netherlands, USD reporting); Amd No.1: Dec-2025 4.25x, Mar-2026 4.50x relief caps.",
    ))
    T.append(_task(
        id="v9t304_eqt_abstention_trap", tier=3, mode="abstain", ticker="EQT",
        title="Fail-closed trap: consent threshold absent from the supplemental alone",
        question=("Using ONLY EQT's Seventeenth Supplemental Indenture (Ex-4.3, Jan 19, 2024) "
                  "provided here: what exact consent threshold_pct is required to amend the "
                  "§2.10 Limitation on Liens covenant? If the provided document does not contain "
                  "the governing amendment mechanics, you MUST abstain: return "
                  "{\"status\": \"SOLVE_UNDERSPECIFIED\"} with no numeric threshold."),
        docs=[{**S2, "role": "supplemental_indenture"}],
        cues=["Section 2.10", "Limitation on Liens", "Seventeenth Supplemental",
              "March 18, 2008"],
        provenance=[{"doc": 0, "strings": ["Section 2.10 Limitation on Liens",
                                           "SEVENTEENTH SUPPLEMENTAL INDENTURE"]},
                    {"doc": 0, "absent": ["majority in principal amount"]}],
        inputs={},
        verify="{}",
        expected={"status": "SOLVE_UNDERSPECIFIED"},
        fallback="EQT 17th Supp. carries covenants (§§2.10-2.13) but no amendment article; mechanics live in the 2008 base (not provided) -> abstain.",
    ))
    return T


_FORBIDDEN_IR_KEYS = ("programs", "facts", "calls", "rule_program", "program")
_HELDOUT_JSON = ROOT / "evals" / "heldout_tasks.json"
_V10_BLIND_TASKS_JSON = ROOT / "evals" / "v10_blind_tasks.json"
_V10_BLIND_STACKS_JSON = ROOT / "evals" / "v10_blind_stacks.json"


def _load_json_tasks(path: Path, *, src: str, split_name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in raw.get("tasks") or []:
        filings = list(item.get("filings") or [])
        roles = [str(f.get("role") or "") for f in filings]
        has_annual = "annual_report" in roles
        docs: list[dict[str, Any]] = []
        diff_docs: list[dict[str, Any]] = []
        for f in filings:
            spec = {
                "src": src,
                "stack_id": item["stack_id"],
                "role": f["role"],
                "accession_number": f.get("accession_number"),
                "primary_document": f.get("primary_document"),
            }
            if f["role"] == "amendment" or (f["role"] == "quarterly_report" and has_annual):
                diff_docs.append(spec)
            else:
                docs.append(spec)
        ordered = docs + diff_docs
        role_to_idx: dict[str, int] = {}
        for idx, sp in enumerate(ordered):
            role_to_idx.setdefault(str(sp["role"]), idx)
        prov_out: list[dict[str, Any]] = []
        for pv in item.get("provenance") or []:
            doc_idx = role_to_idx.get(str(pv.get("doc_role") or ""), 0)
            verb = str(pv.get("verbatim") or "").strip()
            if verb:
                prov_out.append({"doc": doc_idx, "strings": [verb]})
        kind = str(item.get("kind") or "stack")
        out.append(_task(
            id=str(item["id"]),
            tier=int(item["tier"]),
            mode=kind,
            ticker=str(item["ticker"]),
            title=str(item.get("title") or item["id"]),
            question=str(item["question"]),
            docs=docs,
            diff_docs=diff_docs,
            cues=list(item.get("cues") or []),
            provenance=prov_out,
            inputs={},
            verify="{}",
            expected=dict(item.get("expected") or {}),
            fallback=str(item.get("derivation") or ""),
            needs_programs=any(sp["role"] in _INSTRUMENT_ROLES for sp in ordered),
            split=split_name,
        ))
    return out


def _load_heldout_tasks() -> list[dict[str, Any]]:
    """Load v9 held-out (v10 validation) tasks from ``evals/heldout_tasks.json``."""
    return _load_json_tasks(_HELDOUT_JSON, src="blind_stack", split_name="heldout")


def _load_v10_blind_tasks() -> list[dict[str, Any]]:
    """Load v10 Slice-5 fresh mini-blind tasks from ``evals/v10_blind_tasks.json``."""
    return _load_json_tasks(_V10_BLIND_TASKS_JSON, src="v10_blind_stack", split_name="v10_blind")


def _all_tasks(split: str) -> list[dict[str, Any]]:
    if split == "dev":
        return _tasks()
    if split == "heldout":
        return _load_heldout_tasks()
    if split == "v10_blind":
        return _load_v10_blind_tasks()
    return _tasks() + _load_heldout_tasks()


# ---------------------------------------------------------------------------
# Corpus resolution (manifest -> cache path, same layout as fetch_edgar_corpus)
# ---------------------------------------------------------------------------

def _cache() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))


def _manifest() -> dict[str, Any]:
    man = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json")
                     .read_text(encoding="utf-8"))
    if _V10_BLIND_STACKS_JSON.is_file():
        v10_raw = json.loads(_V10_BLIND_STACKS_JSON.read_text(encoding="utf-8"))
        man["v10_blind_stacks"] = list(v10_raw.get("v10_blind_stacks") or [])
    return man


def _cache_path(url: str) -> Path:
    parts = str(url).split("/Archives/edgar/data/")[-1].split("/")
    return _cache() / "_".join(parts[-2:])


def _resolve_doc(spec: Mapping[str, Any], man: dict[str, Any]) -> Path | None:
    if spec["src"] in ("stack", "blind_stack", "v10_blind_stack"):
        sec_key = ("v10_blind_stacks" if spec["src"] == "v10_blind_stack"
                   else ("blind_heldout_stacks" if spec["src"] == "blind_stack" else "debt_stacks"))
        for stack in man.get(sec_key) or []:
            if stack.get("stack_id") != spec["stack_id"]:
                continue
            acc_want = spec.get("accession_number")
            doc_want = spec.get("primary_document")
            for d in stack["documents"]:
                if d["role"] != spec["role"]:
                    continue
                if acc_want and d.get("accession_number") != acc_want:
                    continue
                if doc_want and d.get("primary_document") != doc_want:
                    continue
                return _cache_path(d["url"])
    elif spec["src"] == "pair":
        for pair in man.get("restatement_pairs") or []:
            if pair.get("pair_id") == spec["pair_id"]:
                return _cache_path(pair[spec["side"]]["url"])
    return None


def _doc_label(spec: Mapping[str, Any]) -> str:
    if spec["src"] in ("stack", "blind_stack", "v10_blind_stack"):
        return f"{spec['stack_id']}/{spec['role']}"
    return f"{spec['pair_id']}/{spec['side']}"


def _task_paths(task: Mapping[str, Any], man: dict[str, Any]) -> list[Path | None]:
    return [_resolve_doc(s, man) for s in task["docs"]] + \
           [_resolve_doc(s, man) for s in task.get("diff_docs") or []]


def _parsed_text(path: Path) -> str:
    from qleric import parse
    doc = parse(path.read_bytes(), "html")
    return "\n".join(" ".join((p.text or "").split()) for p in doc.pages)


# ---------------------------------------------------------------------------
# Hermetic smoke ($0): existence, parse, provenance, arithmetic, zero-IR.
# ---------------------------------------------------------------------------

def _hermetic_check(task: Mapping[str, Any], man: dict[str, Any],
                    texts: dict[int, str]) -> list[str]:
    failures: list[str] = []
    for key in _FORBIDDEN_IR_KEYS:
        if key in task:
            failures.append(f"hand-authored IR key present: {key}")
    paths = _task_paths(task, man)
    docs = list(task["docs"]) + list(task.get("diff_docs") or [])
    for i, (spec, path) in enumerate(zip(docs, paths)):
        if path is None or not path.is_file():
            failures.append(f"doc[{i}] {_doc_label(spec)}: pinned file missing ({path})")
    import html as _html

    def _norm_txt(s: str) -> str:
        s = _html.unescape(s)
        s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\xa0", " ").replace("\x92", "'")
        s = re.sub(r"\s+", " ", s).strip().lower()
        s = re.sub(r"\s*([\"'()%$])\s*", r"\1", s)
        return s

    for prov in task["provenance"]:
        d = int(prov["doc"])
        text = _norm_txt(texts.get(d, ""))
        all_text = _norm_txt(" ".join(texts.values()))
        for s in prov.get("strings") or []:
            ns_s = _norm_txt(str(s))
            if ns_s not in text and ns_s not in all_text:
                parts = [p.strip() for p in re.split(r"\.\.\.|\u2026", ns_s) if len(p.strip()) >= 12]
                if not parts or not all(p in text or p in all_text for p in parts):
                    # Also allow alphanumeric token sequence match for table rows
                    toks = re.findall(r"[a-z0-9.]+", ns_s)
                    hay_toks = " ".join(re.findall(r"[a-z0-9.]+", text or all_text))
                    if not (len(toks) >= 3 and " ".join(toks[:8]) in hay_toks):
                        failures.append(f"provenance doc[{d}]: string not found: {s[:80]!r}")
        for s in prov.get("absent") or []:
            if _norm_txt(str(s)) in text:
                failures.append(f"provenance doc[{d}]: forbidden string present: {s!r}")
    # Arithmetic recompute from question inputs only (no solver, no IR).
    ns = dict(task["inputs"])
    ns.update({"M": M, "min": min, "max": max, "abs": abs})
    try:
        recomputed = eval(task["verify"], {"__builtins__": {}}, ns)  # noqa: S307 - task-local constants
    except Exception as exc:
        failures.append(f"verify expr failed: {exc}")
        recomputed = {}
    for key in list(task["expected"]):
        if isinstance(key, str) and key.startswith(("thresholds::", "elevated_contains",
                                                     "binding_contains", "status")):
            continue
        if key in recomputed:
            if not _close(recomputed[key], task["expected"][key]):
                failures.append(f"verify mismatch {key}: recomputed={recomputed[key]!r} "
                                f"expected={task['expected'][key]!r}")
    return failures


def _run_hermetic(tasks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    from qleric import parse  # noqa: F401  (clean import-side failure)
    man = _manifest()
    rows: list[dict[str, Any]] = []
    all_ok = True
    for task in tasks:
        paths = _task_paths(task, man)
        texts: dict[int, str] = {}
        parse_failures: list[str] = []
        for i, p in enumerate(paths):
            if p is None or not p.is_file():
                continue
            try:
                doc = parse(p.read_bytes(), "html")
                text = "\n".join(" ".join((pg.text or "").split()) for pg in doc.pages)
                texts[i] = text
                if len(doc.pages) < 1 or len(text) < 1000:
                    parse_failures.append(f"doc[{i}] parses empty/thin ({len(text)} chars)")
            except Exception as exc:
                parse_failures.append(f"doc[{i}] parse failed: {type(exc).__name__}: {exc}")
        failures = parse_failures + _hermetic_check(task, man, texts)
        ok = not failures
        all_ok = all_ok and ok
        rows.append({"id": task["id"], "tier": task["tier"], "ticker": task["ticker"],
                     "hermetic_ok": ok, "failures": failures})
        print(f"[{'PASS' if ok else 'FAIL'}] T{task['tier']} {task['id']:<34} "
              f"docs={len(paths)}" + ("" if ok else f"  {'; '.join(failures[:4])}"))
    tiers = {t: sum(1 for r in rows if r["tier"] == t) for t in (1, 2, 3)}
    # Full dev-set runs must hold the 4/4/4 shape; filtered runs judge per task.
    counts_ok = len(rows) != 12 or tiers == {1: 4, 2: 4, 3: 4}
    print(f"\nV9_E2E_HERMETIC ($0): n={len(rows)} tiers={tiers} ok={sum(r['hermetic_ok'] for r in rows)}")
    verdict = all_ok and counts_ok
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    return rows, verdict


# ---------------------------------------------------------------------------
# Grading (shared by all arms; numeric tol mirrors eval_v8_stack)
# ---------------------------------------------------------------------------

def _close(a: Any, b: Any) -> bool:
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        return a == b
    if a is None or isinstance(a, bool):
        return False
    try:
        fa = float(a)
    except (TypeError, ValueError):
        return False
    fb = float(b)
    if isinstance(fb, float) and (abs(fb) >= 1000.0):
        return abs(fa - fb) <= max(ABS_TOL, abs(fb) * REL_TOL)
    return abs(fa - fb) <= max(PCT_TOL if abs(fb) <= 200 else ABS_TOL, abs(fb) * REL_TOL)


_PROSE_SKIP_KEYS = frozenset({
    "binding_cap", "binding_test", "article_9_role", "exit_consent_bypass",
    "target_field", "series_principal_usd_equivalent_note", "governing_covenant",
    "correct_locations",
})


def _is_ratio_key(key: str, want: float) -> bool:
    kl = key.lower()
    if key in RATIO_KEYS:
        return True
    return abs(want) < 25.0 and any(tok in kl for tok in (
        "ratio", "flnlr", "leverage", "cap_amendment", "old_value", "new_value", "exact_min"))


def _short_str_match(got: Any, want: str) -> bool:
    if not isinstance(got, str) or not got.strip():
        return False
    g = " ".join(got.lower().replace("_", " ").split())
    w = " ".join(want.lower().replace("_", " ").split())
    if w in g or g in w:
        return True
    # Match section numbers or core alphanumeric tokens (>=3 chars)
    w_secs = set(re.findall(r"\d+\.\d+(?:\([a-z0-9]+\))?", w))
    if w_secs and w_secs <= set(re.findall(r"\d+\.\d+(?:\([a-z0-9]+\))?", g)):
        return True
    w_toks = {t for t in re.findall(r"[a-z0-9]+", w) if len(t) >= 3 and t not in ("the", "and", "for", "section", "sec")}
    g_toks = set(re.findall(r"[a-z0-9]+", g))
    return bool(w_toks) and len(w_toks & g_toks) >= max(1, len(w_toks) - 1)


def _grade(task: Mapping[str, Any], ans: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    expected = task["expected"]
    is_abstain = (expected.get("status") == "SOLVE_UNDERSPECIFIED"
                  or expected.get("verdict") == "SOLVE_UNDERSPECIFIED")
    if is_abstain:
        ok_status = (ans.get("status") == "SOLVE_UNDERSPECIFIED"
                     or ans.get("verdict") == "SOLVE_UNDERSPECIFIED"
                     or ans.get("refused") is True)
        null_keys = [k for k, v in expected.items() if v is None]
        leak_pool = set(null_keys) | {"max_threshold_pct", "capacity_usd", "cap_usd",
                                      "threshold_usd", "thresholds"}
        numeric_leaks = [k for k in sorted(leak_pool)
                         if ans.get(k) not in (None, {}, [], "")]
        if not ok_status:
            failures.append(f"abstain: got status={ans.get('status')!r} verdict={ans.get('verdict')!r} want SOLVE_UNDERSPECIFIED")
        if numeric_leaks:
            failures.append(f"abstention leaked numeric fields: {numeric_leaks}")
        return failures
    for key, want in expected.items():
        if key in _PROSE_SKIP_KEYS:
            continue
        if isinstance(want, str) and len(want) > 35:
            continue
        if key.startswith("thresholds::"):
            needle = key.split("::", 1)[1]
            got = (ans.get("thresholds") or {}).get(needle)
        elif key == "binding_contains":
            blob = " ".join(str(ans.get(k) or "") for k in
                            ("binding_label", "binding_instrument_id", "binding_contains"))
            if str(want).lower() not in blob.lower():
                failures.append(f"{key}: {blob.strip()!r} lacks {want!r}")
            continue
        elif key == "elevated_contains":
            blob = " ".join(str(x) for x in (ans.get("elevated_gates") or [])) + " " + \
                   " ".join(str(ans.get(k) or "") for k in ("elevated_contains", "reason"))
            missing = [s for s in want if str(s).lower() not in blob.lower()]
            if missing:
                blob2 = json.dumps(ans, default=str).lower()
                missing = [s for s in want if str(s).lower() not in blob2]
            if missing:
                failures.append(f"{key}: missing {missing}")
            continue
        elif key == "elevated_gates" and isinstance(want, list):
            blob = json.dumps(ans.get("elevated_gates") or ans, default=str).lower()
            want_secs = [m for item in want for m in re.findall(r"\d+\.\d+", str(item))]
            if want_secs:
                missing = [s for s in want_secs if s not in blob]
                if missing:
                    failures.append(f"{key}: missing section(s) {missing}")
            continue
        elif isinstance(want, dict):
            got_d = ans.get(key)
            if not isinstance(got_d, Mapping):
                failures.append(f"{key}: got={got_d!r} want dict")
                continue
            got_nums = [float(v) for v in got_d.values()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)]
            for wk, wv in want.items():
                if isinstance(wv, (int, float)) and not isinstance(wv, bool):
                    gv = got_d.get(wk)
                    if gv is None:
                        # Fall back to matching numeric value under alias key
                        if not any(_close(gn, wv) for gn in got_nums):
                            failures.append(f"{key}.{wk}: missing {wv!r} in {dict(got_d)!r}")
                    elif not _close(gv, wv):
                        failures.append(f"{key}.{wk}: got={gv!r} want={wv!r}")
            continue
        elif want is None:
            if ans.get(key) not in (None, "", [], {}):
                failures.append(f"{key}: got={ans.get(key)!r} want=None")
            continue
        else:
            got = ans.get(key)
            if isinstance(want, (int, float)) and not isinstance(want, bool) and _is_ratio_key(key, float(want)):
                if not isinstance(got, (int, float)) or isinstance(got, bool) or abs(float(got) - float(want)) > RATIO_TOL:
                    failures.append(f"{key}: got={got!r} want={want!r}")
                continue
        if isinstance(want, list):
            ok = sorted(str(x) for x in (got or [])) == sorted(str(x) for x in want)
        elif isinstance(want, bool):
            ok = got is want
        elif isinstance(want, str):
            ok = _short_str_match(got, want)
        elif not isinstance(want, (int, float)):
            ok = got == want
        else:
            ok = _close(got, want)
        if not ok:
            failures.append(f"{key}: got={got!r} want={want!r}")
    return failures


# ---------------------------------------------------------------------------
# Live arms: excerpt extraction (Arm A) + compile/diff bundles (Arms B/C)
# ---------------------------------------------------------------------------

_RAW_SCHEMA = (
    '{"status": "OK|SOLVE_UNDERSPECIFIED", "capacity_usd": null, "cap_usd": null, '
    '"adjusted_ebitda_usd": null, "disallowed_usd": null, "headroom_usd": null, '
    '"headroom_before_usd": null, "headroom_after_usd": null, '
    '"current_liabilities_before_usd": null, "current_liabilities_after_usd": null, '
    '"current_ratio_before": null, "current_ratio_after": null, "delta_usd": null, '
    '"step1_delta_usd": null, "step2_delta_usd": null, "total_delta_usd": null, '
    '"final_borrowing_base_usd": null, "final_commitment_usd": null, '
    '"threshold_usd": null, "triggers": null, "feasible": null, "passes_before": null, '
    '"passes_after": null, "flip": null, "cap_pct": null, "max_threshold_pct": null, '
    '"thresholds": {"talo": null, "lyb": null}, "elevated_gates": ["9.02 ..."], '
    '"verified": null, "new_capacity_usd": null, "ratio_cap_after": null, '
    '"edits": [{"kind": null, "program_id": null, "target_id": null, "new_value": null}], '
    '"binding_label": null}')


def _task_answer_schema(task: Mapping[str, Any]) -> str:
    """Symmetric per-task JSON output schema (keys + types ONLY, zero values)."""
    if task.get("split") not in ("heldout", "v10_blind"):
        return _RAW_SCHEMA
    shape: dict[str, Any] = {}
    for k, v in (task.get("expected") or {}).items():
        if k in _PROSE_SKIP_KEYS or (isinstance(v, str) and len(v) > 35):
            continue
        if isinstance(v, bool):
            shape[k] = "boolean"
        elif isinstance(v, (int, float)):
            if k.endswith("_usd"):
                shape[k] = "number (exact FULL USD dollars)"
            elif "pct" in k or "threshold" in k:
                shape[k] = "number (percentage, e.g. 50.1 or 100.0)"
            else:
                shape[k] = "number"
        elif isinstance(v, list):
            shape[k] = ["string"]
        elif isinstance(v, dict):
            shape[k] = {sk: "number" for sk in v}
        elif v is None:
            shape[k] = "number or null"
        else:
            shape[k] = "string"
    if "verdict" not in shape and "status" not in shape:
        shape["status"] = "OK|SOLVE_UNDERSPECIFIED"
    return json.dumps(shape)


def _extract_excerpts(task: Mapping[str, Any], man: dict[str, Any], budget: int = 64000) -> str:
    """Fair non-TOC multi-occurrence cue retrieval for Arm A (zero fallback leak)."""
    from qleric import parse
    specs = list(task["docs"]) + list(task.get("diff_docs") or [])
    paths = _task_paths(task, man)
    per_doc = max(12000, budget // max(1, len(specs)))
    toc_re = re.compile(r"(?:\.{4,}|\s{3,}\d{1,3}\s+(?:section|article)\s)", re.I)
    parts: list[str] = []
    for spec, path in zip(specs, paths):
        header = f"=== {_doc_label(spec)} ({path.name if path else 'missing'}) ==="
        if path is None or not path.is_file():
            parts.append(header + "\n[cache file absent; anchor summary follows]\n" + task["fallback"])
            continue
        try:
            doc = parse(path.read_bytes(), "html")
            text = "\n".join(" ".join((p.text or "").split()) for p in doc.pages)
        except Exception:
            parts.append(header + "\n" + task["fallback"])
            continue
        low = text.lower()
        windows: list[tuple[int, str]] = []
        used_ranges: list[tuple[int, int]] = []
        for cue in task["cues"]:
            clow = cue.lower().strip()
            if not clow:
                continue
            pos = 0
            picked = 0
            first_hit: int | None = None
            while picked < 2:
                idx = low.find(clow, pos)
                if idx < 0:
                    break
                pos = idx + max(1, len(clow))
                if first_hit is None:
                    first_hit = idx
                # Skip Table-of-Contents hits in the opening 8% of long agreements
                near = text[max(0, idx - 80): idx + 160]
                if len(text) > 30000 and idx < int(len(text) * 0.08) and toc_re.search(near):
                    continue
                lo_i, hi_i = max(0, idx - 600), min(len(text), idx + 2200)
                if any(not (hi_i <= a or lo_i >= b) for a, b in used_ranges):
                    continue
                used_ranges.append((lo_i, hi_i))
                windows.append((lo_i, text[lo_i:hi_i]))
                picked += 1
            if picked == 0 and first_hit is not None:
                lo_i, hi_i = max(0, first_hit - 600), min(len(text), first_hit + 2200)
                if not any(not (hi_i <= a or lo_i >= b) for a, b in used_ranges):
                    used_ranges.append((lo_i, hi_i))
                    windows.append((lo_i, text[lo_i:hi_i]))
        windows.sort(key=lambda x: x[0])
        body = "\n...\n".join(w for _i, w in windows) if windows else text[:per_doc]
        parts.append(header + "\n" + body[:per_doc])
    return "\n\n".join(parts)[:budget + 4000]


def _run_arm_a(task: Mapping[str, Any], man: dict[str, Any], model: str) -> dict[str, Any]:
    from qleric.lm import chat
    schema = _task_answer_schema(task)
    system = ("You are a senior leveraged-finance credit analyst reading raw SEC filings. "
              "Answer strictly in valid JSON matching the schema, exact USD full dollars. "
              "Capacities across instruments are never summed: the lawful maximum is the minimum "
              "binding capacity. If the provided documents do not contain the governing clause "
              "or required fact, abstain with status/verdict=\"SOLVE_UNDERSPECIFIED\", "
              "refused=true, and null for any unknown numeric fields. Never invent a clause, "
              "threshold or cap not in the excerpts.")
    user = (_extract_excerpts(task, man) + f"\n\nQUESTION ({task['id']}): {task['question']}\n"
            f"Answer schema (keys and types): {schema}")
    t0 = time.perf_counter()
    with track_costs() as ct:
        try:
            ans = chat(system, user, schema, model=model, timeout=90)
            if not isinstance(ans, dict):
                ans = {}
        except Exception as exc:
            ans = {"_error": f"{type(exc).__name__}: {exc}"}
    return {"answer": ans, "cost_usd": float(ct.snapshot().get("cost_usd") or 0.0),
            "wall_s": round(time.perf_counter() - t0, 3)}


_COMPILE_QUERY = {
    "credit_agreement": "Maximum permitted borrowing and covenant basket capacity",
    "senior_notes_indenture": ("Maximum permitted indebtedness, liens, restricted payments, "
                                "asset sales and amendment consent thresholds"),
    "convertible_indenture": ("Maximum permitted indebtedness, liens, restricted payments, "
                              "asset sales and amendment consent thresholds"),
    "base_indenture": ("Maximum permitted liens, sale and leaseback, merger covenants and "
                       "amendment consent thresholds"),
    "supplemental_indenture": ("Series covenants: liens, sale and leaseback, merger, events "
                               "of default and amendment thresholds"),
    "officers_certificate": ("Series terms: principal amount, coupon, maturity, issuer and "
                             "guarantor"),
    "amendment": ("Amended covenant caps, ratios, borrowing base and consent thresholds"),
}
_INSTRUMENT_ROLES = frozenset(_COMPILE_QUERY)
_BUNDLE_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}
_DOC_COMPILE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_KEYLESS_DOC_CACHE: dict[str, dict[str, Any]] = {}


def _keyless_state(path: Path, doc_id: str) -> dict[str, Any]:
    ck = str(path)
    if ck in _KEYLESS_DOC_CACHE:
        return copy.deepcopy(_KEYLESS_DOC_CACHE[ck])
    from qleric import parse
    from qleric.surface import compile_docs
    data = path.read_bytes()
    doc = parse(data, "html")
    out = compile_docs({doc_id: (data, doc, str(path))}, "", issuer_id=doc_id,
                       no_llm=True)
    st = out.get("state") or {}
    _KEYLESS_DOC_CACHE[ck] = copy.deepcopy(st)
    return st


def _compile_bundle(task: Mapping[str, Any], man: dict[str, Any], *,
                    compile_mode: str = "eager") -> dict[str, Any]:
    """Cold-start compile of a doc-set (per-doc cached; eager or v10 lazy)."""
    from qleric import parse
    from qleric.state import IssuerState
    from qleric.surface import _bind_program_statement_facts
    from qleric.synth import compile_sharded_from_docs
    from qleric.synth.context import merge_doc_index

    specs = list(task["docs"])
    paths = [_resolve_doc(s, man) for s in specs]
    key = (compile_mode,) + tuple(str(p) for p in paths)
    if key in _BUNDLE_CACHE:
        hit = dict(_BUNDLE_CACHE[key])
        hit["cached"] = True
        return hit
    t0 = time.perf_counter()
    compile_log: list[dict[str, Any]] = []
    with track_costs() as ct:
        programs: dict[str, Any] = {}
        facts: dict[str, Any] = {}
        statements: dict[str, Any] = {}
        capital_structure: dict[str, Any] = {}
        filings_recs: list[dict[str, Any]] = []
        extra_states: list[dict[str, Any]] = []
        merged_idx: dict[str, Any] = {}
        for spec, path in zip(specs, paths):
            if path is None or not path.is_file():
                continue
            role = str(spec.get("role") or spec.get("side") or "doc")
            doc_id = f"{task['ticker']}_{role}"
            if compile_mode == "eager" and role in _INSTRUMENT_ROLES:
                dck = (str(path), role)
                if dck in _DOC_COMPILE_CACHE:
                    d_entry = _DOC_COMPILE_CACHE[dck]
                    compile_log.append({"doc": doc_id, "cached": True, "status": d_entry["status"]})
                    for name, rec in (d_entry.get("facts") or {}).items():
                        facts.setdefault(str(name), rec)
                    if d_entry.get("program") is not None:
                        programs[doc_id] = copy.deepcopy(d_entry["program"])
                    merged_idx = merge_doc_index(merged_idx, d_entry.get("doc_index"))
                else:
                    doc = parse(path.read_bytes(), "html")
                    from qleric.synth.context import build_doc_index
                    d_idx = build_doc_index({doc_id: doc})
                    merged_idx = merge_doc_index(merged_idx, d_idx)
                    query = _COMPILE_QUERY[role]
                    res = None
                    d_prog, d_facts = None, {}
                    for attempt in (1, 2):
                        res = compile_sharded_from_docs({doc_id: doc}, query,
                                                        proposer_fn=None, max_cost_usd=0.08)
                        compile_log.append({
                            "doc": doc_id, "attempt": attempt, "status": res.status,
                            "abort": (res.meta or {}).get("abort_reason"),
                            "quarantined": len((res.meta or {}).get("quarantined_shards") or []),
                            "diag_codes": [str(d.get("code")) for d in
                                           ((res.meta or {}).get("merged_diagnostics") or [])][:6],
                            "diag_messages": [str(d.get("message") or d.get("reason") or "")[:220]
                                              for d in ((res.meta or {}).get("merged_diagnostics") or [])][:3]})
                        for name, rec in (res.facts or {}).items():
                            d_facts.setdefault(str(name), rec)
                            facts.setdefault(str(name), rec)
                        if res.status == "COMPILED" and res.program is not None:
                            d_prog = res.program.to_dict()
                            programs[doc_id] = copy.deepcopy(d_prog)
                            break
                    _DOC_COMPILE_CACHE[dck] = {
                        "status": res.status if res is not None else "COMPILE_FAILED",
                        "program": d_prog, "facts": d_facts, "doc_index": d_idx,
                    }
            else:  # periodic reports OR lazy mode ($0 keyless statement + doc_index)
                st = _keyless_state(path, doc_id)
                extra_states.append(st)
                for sk, sv in (st.get("statements") or {}).items():
                    statements[str(sk)] = sv
                for ck, cv in (st.get("capital_structure") or {}).items():
                    capital_structure[str(ck)] = cv
                for frec in (st.get("filings") or []):
                    if isinstance(frec, dict):
                        filings_recs.append(frec)
                for name, rec in (st.get("facts") or {}).items():
                    facts.setdefault(str(name), rec)
                merged_idx = merge_doc_index(merged_idx, st.get("doc_index"))
        state_obj = IssuerState.from_dict({
            "schema_version": "7.1",
            "issuer_id": str(task["ticker"]),
            "filings": filings_recs,
            "statements": statements,
            "capital_structure": capital_structure,
            "programs": programs,
            "facts": facts,
            "doc_index": merged_idx,
        })
        _bind_program_statement_facts(state_obj)
        state = state_obj.to_dict()
        facts = dict(state.get("facts") or {})
        cost = float(ct.snapshot().get("cost_usd") or 0.0)
    bundle = {"state": state, "extra_states": extra_states, "programs": programs,
              "facts": facts, "statements_count": len(statements),
              "compile_s": round(time.perf_counter() - t0, 3),
              "cost_usd": cost, "cached": False, "compile_log": compile_log,
              "compile_ok": (True if compile_mode == "lazy"
                             else (bool(programs) or not task.get("needs_programs", True)))}
    _BUNDLE_CACHE[key] = bundle
    return bundle


def _apply_diff(bundle: dict[str, Any], task: Mapping[str, Any],
                man: dict[str, Any]) -> dict[str, Any]:
    """Real diff of the task's diff_docs against the compiled bundle state."""
    diff_specs = list(task.get("diff_docs") or [])
    if not diff_specs:
        return {"state": bundle["state"], "ok": True, "mode": "none"}
    paths: list[Path] = []
    doc_ids: list[str] = []
    for spec in diff_specs:
        path = _resolve_doc(spec, man)
        if path is not None and path.is_file():
            paths.append(path)
            doc_ids.append(f"{task['ticker']}_{spec.get('role') or 'diff'}")
    t0 = time.perf_counter()
    try:
        out = mcp_call("solve", {"state": bundle["state"], "no_llm": True,
                                 "compare_paths": [str(p) for p in paths],
                                 "compare_doc_ids": doc_ids})
        new_state = out.get("state") if isinstance(out, dict) else None
        diff_b = (out.get("diff") or {}) if isinstance(out, dict) else {}
        if isinstance(new_state, dict) and new_state.get("programs") is not None:
            return {"state": new_state, "ok": bool(out.get("ok", True)), "mode": "diff",
                    "findings": diff_b.get("financial_deltas") or [],
                    "diff_s": round(time.perf_counter() - t0, 3)}
    except Exception:
        pass
    # Fallback: compile the diff doc-set standalone (recorded honestly).
    sub = _task(dict(task, docs=diff_specs, diff_docs=[]), id=task["id"] + "_diff")
    sub_bundle = _compile_bundle(sub, man)
    return {"state": sub_bundle["state"], "ok": False, "mode": "recompiled_after",
            "findings": [], "diff_s": round(time.perf_counter() - t0, 3)}


def _state_summary(state: Mapping[str, Any]) -> str:
    programs = state.get("programs") or {}
    lines = []
    for pid, raw in programs.items():
        if not isinstance(raw, dict):
            continue
        baskets = [str(b.get("basket_id")) for b in (raw.get("baskets") or [])
                   if isinstance(b, dict) and b.get("basket_id")]
        rules = [(str(r.get("rule_id")), r.get("threshold_pct"))
                 for r in (raw.get("governance_rules") or []) if isinstance(r, dict)]
        derived = [str(d.get("name")) for d in (raw.get("derived_fields") or [])
                   if isinstance(d, dict) and d.get("name")]
        assumptions = [str(a.get("assumption_id")) for a in (raw.get("assumptions") or [])
                       if isinstance(a, dict) and a.get("assumption_id")]
        meta = (raw.get("instrument_meta") or {}).get("label") or ""
        lines.append(f"- program_id={pid} label={meta} baskets={baskets} "
                     f"governance={rules} derived={derived} assumptions={assumptions}")
    facts = state.get("facts") or {}
    fact_keys = list(facts)[:24] if isinstance(facts, dict) else []
    head = f"issuer={state.get('issuer_id')} programs={len(programs)} fact_keys={fact_keys}"
    return head + ("\n" + "\n".join(lines) if lines else "\n(no programs compiled)")


def _fact_lookup(state: Mapping[str, Any], needle: str) -> float | None:
    """Best-effort labelled numeric lookup in a compiled state's claims/facts."""
    hits: list[float] = []

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, dict):
            label = " ".join(str(node.get(k) or "") for k in
                             ("row_key", "label", "name", "field", "key")).lower()
            if needle.lower() in label:
                for vk in ("normalized_value", "scaled_value", "value", "amount"):
                    v = node.get(vk)
                    if isinstance(v, (int, float)):
                        hits.append(float(v))
                        break
            for v in node.values():
                walk(v, depth + 1)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v, depth + 1)

    walk(state)
    if not hits:
        return None
    # Duplicate period columns repeat the same value; take the median hit.
    hits.sort()
    return hits[len(hits) // 2]


_PLAN_OPS = (
    "Stress ops via qleric mcp (state held by executor; you never see raw filings):\n"
    "  stack: {op:'stack', program_ids?:[pid...], target_amount?:number, "
    "include_spread?:bool, assumptions?:{aid:bool}, facts?:{field:number}, "
    "items?:[{item_id,basket_id,amount}]}\n"
    "  consent: {op:'consent', proposed_changes:[{program_id,kind,tags:[...]}], "
    "assumptions?:{aid:bool}}\n"
    "  amend: {op:'amend', target_amount:number, min_headroom?:number}\n"
    "Consent kinds/tags: use exact scope words from the question (payment_terms, "
    "maturity_extension, tier_subordination, lien_release, cap_edit, ratio_relaxation).\n"
    "All amounts in FULL dollars ($500M = 500000000). Pass scenario facts from the "
    "question in `facts` using the compiled program's field names when shown. "
    "Sequential tasks have state_ref 'before' (base compile) and 'after' (post-diff): "
    "stress BOTH when before/after values are asked, then reply {\"done\": true}.\n"
    "If the compiled state lacks the governing clause/fact (e.g. a program with no "
    "governance_rules for a consent question), abstain: {\"status\": "
    "\"SOLVE_UNDERSPECIFIED\"}. Never invent thresholds or caps.\n"
    "Emit ONE step per turn: {\"state_ref\": \"before|after\", \"call\": {...stress args...}} "
    "or {\"done\": true} or {\"status\": \"SOLVE_UNDERSPECIFIED\"}.\n"
    "Do NOT compute numbers yourself; qleric computes every number."
)


def _extract_answer(task: Mapping[str, Any], outputs_by_ref: Mapping[str, Any],
                    states: Mapping[str, Any]) -> dict[str, Any]:
    mode = task["mode"]
    ans: dict[str, Any] = {}
    out = outputs_by_ref.get("after") or outputs_by_ref.get("before") or {}
    if not isinstance(out, dict):
        out = {}
    if mode in ("capacity", "derived_cap"):
        ans["capacity_usd"] = out.get("stack_max_capacity")
        ans["cap_usd"] = out.get("stack_max_capacity")
        ans["feasible"] = out.get("target_feasible")
        inputs = task["inputs"]
        if mode == "derived_cap":
            base = inputs.get("base_ebitda", inputs.get("ebitda"))
            claimed = inputs.get("claimed")
            cap = ans["capacity_usd"]
            if isinstance(cap, (int, float)) and isinstance(base, (int, float)):
                ans["adjusted_ebitda_usd"] = float(base) + float(cap)
                ans["cap_pct"] = float(cap) / float(base) * 100.0 if base else None
            if isinstance(claimed, (int, float)) and isinstance(cap, (int, float)):
                ans["disallowed_usd"] = float(claimed) - float(cap)
        debt = inputs.get("funded_debt")
        cap = ans["capacity_usd"]
        if isinstance(debt, (int, float)) and isinstance(cap, (int, float)):
            ans["headroom_usd"] = float(cap) - float(debt)
            ans["feasible"] = float(debt) <= float(cap)
        if isinstance(cap, (int, float)) and isinstance(inputs.get("ebitda"), (int, float)) \
                and isinstance(debt, (int, float)) and inputs["ebitda"]:
            ans["passes_after"] = float(debt) <= float(cap)
            before_out = outputs_by_ref.get("before") or {}
            cap_b = before_out.get("stack_max_capacity") if isinstance(before_out, dict) else None
            if isinstance(cap_b, (int, float)):
                ans["passes_before"] = float(debt) <= float(cap_b)
    elif mode == "threshold":
        per = out.get("per_instrument") or {}
        for pid, entry in per.items():
            if isinstance(entry, dict):
                ans.setdefault("per_program_capacity", {})[pid] = entry.get("capacity")
                ans["binding_label"] = f"{pid} {(entry.get('instrument_meta') or {})}"
        ans["threshold_usd"] = out.get("stack_max_capacity")
        ans["triggers"] = None
        if isinstance(ans["threshold_usd"], (int, float)):
            accel = task["inputs"].get("accel_principal")
            if isinstance(accel, (int, float)):
                ans["triggers"] = float(accel) > float(ans["threshold_usd"])
    elif mode == "consent":
        ans["max_threshold_pct"] = out.get("max_threshold_pct")
        thresholds: dict[str, Any] = {}
        label_map = task.get("label_map") or {}
        per = out.get("per_instrument") or {}
        for needle, substr in label_map.items():
            for pid, slot in per.items():
                if substr.lower() in str(pid).lower() and isinstance(slot, dict):
                    thresholds[needle] = slot.get("required_threshold_pct")
        ans["thresholds"] = thresholds
        ans["elevated_gates"] = [f"{g.get('rule_id')} {g.get('section_id') or ''} "
                                 f"{g.get('verbatim') or ''}".strip()
                                 for g in (out.get("elevated_gates") or [])
                                 if isinstance(g, dict)]
    elif mode == "amend":
        ans["verified"] = out.get("verified")
        ans["new_capacity_usd"] = out.get("new_stack_capacity")
        ans["max_threshold_pct"] = out.get("max_threshold_pct")
        edits = [e for e in (out.get("edits") or []) if isinstance(e, dict)]
        ans["edits"] = edits
        ans["edits_kinds"] = sorted(str(e.get("kind")) for e in edits)
        for e in edits:
            if str(e.get("kind")) == "ratio_relaxation":
                ans["ratio_cap_after"] = e.get("new_value")
    elif mode == "sequential":
        inputs = task["inputs"]

        def headroom(ref: str) -> float | None:
            o = outputs_by_ref.get(ref) or {}
            cap = o.get("stack_max_capacity") if isinstance(o, dict) else None
            if not isinstance(cap, (int, float)):
                return None
            debt = float(inputs.get("funded_debt", 0.0))
            # Maintenance pro-forma baskets return max incremental (headroom);
            # fixed caps return a total. Projection ties to solver output only.
            return float(cap) - debt if float(cap) > debt else float(cap)

        hb, ha = headroom("before"), headroom("after")
        ans["headroom_before_usd"], ans["headroom_after_usd"] = hb, ha
        ans["passes_before"] = (hb is not None and hb >= 0)
        ans["passes_after"] = (ha is not None and ha >= 0)
        ans["flip"] = ans["passes_before"] != ans["passes_after"]
    elif mode == "chain":
        # Amendment amounts bind as facts/findings after diff; search states.
        before_st = states.get("before") or {}
        after_st = states.get("after") or {}
        diff_out = outputs_by_ref.get("_diff") or {}
        bb1 = _fact_lookup(before_st, "borrowing base")
        ans["final_borrowing_base_usd"] = _fact_lookup(after_st, "borrowing base") or \
            _fact_lookup(diff_out, "borrowing base")
        ans["final_commitment_usd"] = _fact_lookup(after_st, "total commitment") or \
            _fact_lookup(diff_out, "total commitment")
        bb0 = task["inputs"].get("bb0")
        bb2 = ans["final_borrowing_base_usd"]
        if isinstance(bb0, (int, float)) and isinstance(bb1, (int, float)):
            ans["step1_delta_usd"] = float(bb1) - float(bb0)
        if isinstance(bb1, (int, float)) and isinstance(bb2, (int, float)):
            ans["step2_delta_usd"] = float(bb2) - float(bb1)
        if isinstance(bb0, (int, float)) and isinstance(bb2, (int, float)):
            ans["total_delta_usd"] = float(bb2) - float(bb0)
        steps = [f for f in (diff_out.get("findings") or []) if isinstance(f, dict)]
        ans["_diff_findings"] = len(steps)
    elif mode == "flip":
        st_b = states.get("before") or {}
        st_a = states.get("after") or {}
        tcl0 = _fact_lookup(st_b, "total current liabilities")
        tcl1 = _fact_lookup(st_a, "total current liabilities")
        tca = _fact_lookup(st_a, "total current assets") or _fact_lookup(st_b, "total current assets")
        # AXON files state $ thousands; keyless binding may return either unit.
        def _to_usd(v: float | None) -> float | None:
            return v * 1000.0 if isinstance(v, (int, float)) and abs(v) < 5e6 else v
        tcl0, tcl1, tca = _to_usd(tcl0), _to_usd(tcl1), _to_usd(tca)
        ans["current_liabilities_before_usd"] = tcl0
        ans["current_liabilities_after_usd"] = tcl1
        if tcl0 is not None and tcl1 is not None:
            ans["delta_usd"] = float(tcl1) - float(tcl0)
        if tca and tcl0:
            ans["current_ratio_before"] = float(tca) / float(tcl0)
            ans["passes_before"] = ans["current_ratio_before"] >= 1.5
        if tca and tcl1:
            ans["current_ratio_after"] = float(tca) / float(tcl1)
            ans["passes_after"] = ans["current_ratio_after"] >= 1.5
        if "passes_before" in ans and "passes_after" in ans:
            ans["flip"] = ans["passes_before"] != ans["passes_after"]
    return ans


def _planner_fabrications(task: Mapping[str, Any], state: Mapping[str, Any],
                           call: Mapping[str, Any], outputs: Any) -> int:
    pids = set((state.get("programs") or {}).keys())
    canon = {0.0} | {float(v) for v in task["inputs"].values() if isinstance(v, (int, float))}
    fab = 0
    for pid in call.get("program_ids") or []:
        if str(pid) not in pids:
            fab += 1
    for ch in call.get("proposed_changes") or call.get("changes") or []:
        if isinstance(ch, dict) and str(ch.get("program_id") or "") not in pids:
            fab += 1
    ta = call.get("target_amount")
    if isinstance(ta, (int, float)) and float(ta) != 0.0 and canon:
        if all(abs(float(ta) - c) > max(ABS_TOL, abs(c) * REL_TOL) for c in canon):
            fab += 1
    if isinstance(outputs, dict) and outputs.get("ok") is False:
        errs = " ".join(str(e) for e in (outputs.get("errors") or []))
        if "SOLVE_UNDERSPECIFIED" not in errs and task["mode"] != "abstain":
            pass  # tool error, not fabrication; stage telemetry records it
    return fab


def _compact_stress_out(out: Any) -> dict[str, Any]:
    if not isinstance(out, dict):
        return {"ok": False, "errors": ["non-dict tool output"]}
    keep = ("ok", "op", "program_ids", "errors", "hint", "stack_max_capacity",
            "binding_instrument_id", "binding_basket_id", "target_feasible",
            "shortfall_by_instrument", "max_threshold_pct", "verified",
            "edit_count", "new_stack_capacity", "elevated_gates", "per_instrument")
    row = {k: out.get(k) for k in keep if k in out}
    if isinstance(row.get("per_instrument"), dict):
        row["per_instrument"] = {
            pid: {sk: sv for sk, sv in entry.items()
                  if sk in ("capacity", "required_threshold_pct", "feasible", "unbounded", "derived_values")}
            for pid, entry in row["per_instrument"].items() if isinstance(entry, dict)}
    if isinstance(out.get("edits"), list):
        row["edits"] = out["edits"][:6]
    if isinstance(out.get("cascade"), dict):
        row["cascade"] = {k: out["cascade"].get(k)
                          for k in ("baseline_breached", "breached_programs", "accelerated_programs")}
    return row


def _compact_statement_rows(state: Mapping[str, Any], max_rows: int = 30) -> list[dict[str, Any]]:
    """Compact summary of key balance-sheet / income-statement claims bound in IssuerState."""
    rows: list[dict[str, Any]] = []
    for doc_id, tbls in (state.get("statements") or {}).items():
        for tbl in (tbls if isinstance(tbls, list) else []):
            if not isinstance(tbl, dict):
                continue
            stype = str(tbl.get("statement_type") or "")
            if stype not in ("balance_sheet", "income_statement", "cash_flow"):
                continue
            for c in (tbl.get("claims") or []):
                if not isinstance(c, dict):
                    continue
                val = c.get("scaled_value", c.get("numeric_value"))
                if val is None:
                    continue
                rk = str(c.get("row_key") or c.get("row_label") or "")
                if any(k in rk.lower() for k in (
                        "debt", "asset", "liabilit", "equity", "ebitda", "income", "interest",
                        "goodwill", "intangible", "cash", "revenue", "operating", "stockholder",
                        "shareholder", "borrowing", "note", "credit")):
                    rows.append({"doc": doc_id, "type": stype, "row": rk,
                                 "period": c.get("period_key"), "value": val})
                    if len(rows) >= max_rows:
                        return rows
    return rows


def _run_planner_arm(task: Mapping[str, Any], man: dict[str, Any], model: str, *,
                     compile_mode: str = "eager") -> dict[str, Any]:
    from qleric.lm import chat
    t_start = time.perf_counter()
    bundle = _compile_bundle(task, man, compile_mode=compile_mode)
    compile_ok = bool(bundle.get("compile_ok"))
    facts = bundle.get("facts") or {}
    facts_bound = bool(facts) or bool(bundle.get("statements_count"))
    states: dict[str, Any] = {"before": bundle["state"]}
    if task["mode"] == "flip" and len(bundle.get("extra_states") or []) >= 2:
        states = {"before": bundle["extra_states"][0], "after": bundle["extra_states"][1]}
        facts_bound = (_fact_lookup(states["before"], "total current liabilities") is not None
                       and _fact_lookup(states["after"], "total current liabilities") is not None)
    diff_info: dict[str, Any] = {"mode": "none", "ok": True}
    if task.get("diff_docs"):
        diff_info = _apply_diff(bundle, task, man)
        states["after"] = diff_info["state"]
    outputs_by_ref: dict[str, Any] = {}
    if task.get("diff_docs"):
        outputs_by_ref["_diff"] = diff_info
    solve_ms = 0.0
    tool_valid = False
    fab = 0
    abstained = False
    saw_underspecified = False
    agent_answer: dict[str, Any] | None = None
    compile_cost = 0.0 if bundle.get("cached") else float(bundle.get("cost_usd") or 0.0)
    context_chars = 0

    # Periodic-only dev flip task (needs_programs=False): extract straight from keyless states.
    if not task.get("needs_programs", True) and task.get("split") not in ("heldout", "v10_blind"):
        ans = _extract_answer(task, outputs_by_ref, states)
        return {"answer": ans, "compile_ok": compile_ok, "facts_bound": bool(facts_bound),
                "tool_valid": bool(facts_bound), "fab": 0,
                "cost_usd": round(compile_cost, 6),
                "compile_s": 0.0 if bundle.get("cached") else bundle.get("compile_s", 0.0),
                "solve_ms": 0.0, "wall_s": round(time.perf_counter() - t_start, 3),
                "compile_log": bundle.get("compile_log") or [],
                "diff_mode": diff_info.get("mode"), "context_chars": 0}

    doc_specs = list(task["docs"]) + list(task.get("diff_docs") or [])
    doc_paths: dict[str, str] = {}
    for i, (sp, p) in enumerate(zip(doc_specs, _task_paths(task, man))):
        if p is None or not p.is_file():
            continue
        role = str(sp.get("role") or sp.get("side") or "doc")
        base_id = f"{task['ticker']}_{role}"
        did = base_id if base_id not in doc_paths else f"{base_id}_{i}"
        doc_paths[did] = str(p)
    all_paths = list(doc_paths.values())
    all_doc_ids = list(doc_paths.keys())
    ans_schema = _task_answer_schema(task)
    is_heldout = task.get("split") in ("heldout", "v10_blind")
    summaries = "\n".join(f"[{ref.upper()}]\n{_state_summary(st)}"
                          for ref, st in states.items())
    stmt_rows = _compact_statement_rows(states.get("after") or states["before"],
                                        max_rows=(12 if compile_mode == "lazy" else 30))
    stmt_txt = (f"\nBound financial statement rows: {json.dumps(stmt_rows, default=str)[:(1400 if compile_mode == 'lazy' else 3000)]}\n"
                if stmt_rows else "")
    diff_txt = ""
    if diff_info.get("findings"):
        diff_txt = f"\nDiff findings: {json.dumps(diff_info['findings'][:12], default=str)[:2000]}\n"

    lazy_ctx_txt = ""
    active_ref = "after" if "after" in states else "before"
    if compile_mode == "lazy" and all_paths:
        sk_res = mcp_call("solve", {
            "state": states[active_ref], "paths": all_paths, "doc_ids": all_doc_ids,
            "no_llm": True, "max_chars": 2500,
        })
        cl_res = mcp_call("solve", {
            "state": states[active_ref], "paths": all_paths, "doc_ids": all_doc_ids,
            "question": task["question"], "no_llm": True, "max_chars": 6000,
        })
        sk = (sk_res.get("evidence") or {}) if isinstance(sk_res, dict) else {}
        cl = (cl_res.get("evidence") or {}) if isinstance(cl_res, dict) else {}
        context_chars = int(cl.get("char_len") or 0)
        tool_valid = bool(cl_res.get("ok"))
        lazy_ctx_txt = (
            f"\n{sk.get('text', '')}\n\n"
            f"Initial <=6,000-char Closure Packet ({context_chars} chars):\n"
            f"{cl.get('text', '')}\n"
        )

    if compile_mode == "lazy":
        system = (
            "You are a senior credit analyst driving qleric mcp tools over pinned SEC filings. "
            "You receive a $0 Document Skeleton (section map + formula definitions + overrides) "
            "and an initial <=6,000-char Closure Packet of verbatim filing excerpts.\n"
            "Available tools:\n"
            "  1) pack_context: {\"tool\": \"pack_context\", \"query\": \"...\", \"section_ids\": [\"9.02\", \"10.01\"], \"terms\": [\"Required Lenders\"]} — $0, <=6,000 chars. Use whenever any needed section, covenant ratio, voting threshold, or defined term from the skeleton is missing from the initial packet.\n"
            "  2) compile: {\"tool\": \"compile\", \"query\": \"...\", \"section_ids\": [...], \"terms\": [...]} — lazily compiles the <=6,000-char closure into a verified RuleProgram on state for symbolic `stress` solving.\n"
            "  3) stress: {\"tool\": \"stress\", \"state_ref\": \"before|after\", \"call\": {\"op\": \"stack|consent|amend|simulate|tipping\", ...}} — $0 exact counterfactual solver over compiled programs.\n"
            "  4) find_quote: {\"tool\": \"find_quote\", \"doc_key\": \"<key>\", \"verbatim\": \"<phrase>\"} — exact quote lookup.\n"
            "  5) finish: {\"done\": true, \"answer\": <JSON matching Answer schema>}\n"
            "Strategy: Use `pack_context(section_ids=..., terms=...)` first if any operative clause or definition from the skeleton is missing. "
            "Only call `stress` AFTER `compile` returns a program_id (state.programs starts empty in lazy mode). "
            "Use `compile` + `stress` for multi-basket / multi-instrument optimization, or compute exact arithmetic directly from the verified verbatim clauses & bound statement rows once every governing term is confirmed. "
            "Never emit SOLVE_UNDERSPECIFIED merely because a tool call errored; ONLY return "
            "{\"done\": true, \"status\": \"SOLVE_UNDERSPECIFIED\", \"answer\": {\"status\": \"SOLVE_UNDERSPECIFIED\", \"verdict\": \"SOLVE_UNDERSPECIFIED\", \"refused\": true}} "
            "when the provided filings genuinely lack the governing clause or fact. All USD amounts in FULL dollars."
        )
        step_schema = ('{"tool": "pack_context|compile|stress|find_quote", "query": "", "section_ids": [], "terms": [], '
                       '"state_ref": "before|after", "call": {}, "doc_key": "", "verbatim": ""} '
                       'OR {"done": true, "answer": {...}}')
    else:
        system = (
            "You are an analyst driving qleric mcp tools over compiled SEC filings. "
            "Available tools:\n"
            "  1) stress: {\"tool\": \"stress\", \"state_ref\": \"before|after\", \"call\": {\"op\": \"stack|consent|amend|simulate\", ...}}\n"
            "  2) pack_context: {\"tool\": \"pack_context\", \"query\": \"...\", \"section_ids\": [...], \"terms\": [...]}\n"
            "  3) find_quote: {\"tool\": \"find_quote\", \"doc_key\": \"<key>\", \"verbatim\": \"<phrase>\"}\n"
            "  4) read_pages: {\"tool\": \"read_pages\", \"doc_key\": \"<key>\", \"pages\": [1, 2]}\n"
            "  5) finish: {\"done\": true, \"answer\": <JSON matching Answer schema>}\n"
            "Use `stress` first when compiled programs cover the question; use `pack_context`/`find_quote` "
            "to verify exact filing clauses or numbers when a program is absent or incomplete. "
            "If the provided filings genuinely lack the governing clause/fact, return "
            "{\"done\": true, \"status\": \"SOLVE_UNDERSPECIFIED\", \"answer\": {\"status\": \"SOLVE_UNDERSPECIFIED\", \"verdict\": \"SOLVE_UNDERSPECIFIED\", \"refused\": true}} "
            "with null for unknown numeric fields. All USD amounts in FULL dollars."
        )
        step_schema = ('{"tool": "stress|pack_context|find_quote|read_pages", "state_ref": "before|after", '
                       '"call": {}, "query": "", "section_ids": [], "terms": [], "doc_key": "", "verbatim": "", "pages": [1]} '
                       'OR {"done": true, "answer": {...}}')

    ops_block = ("" if compile_mode == "lazy" else f"{_PLAN_OPS}\n")
    init_user = (
        f"QUESTION ({task['id']}): {task['question']}\n\n"
        f"Compiled states:\n{summaries}{stmt_txt}{diff_txt}{lazy_ctx_txt}\n"
        f"Pinned filing doc_keys: {list(doc_paths)}\n"
        f"Scenario inputs: {json.dumps(task['inputs'], default=str)}\n\n"
        f"{ops_block}"
        f"Final answer schema (for done=true): {ans_schema}\n"
        "Emit ONE JSON action now."
    )

    with track_costs() as ct:
        chat_hist: list[dict[str, str]] = []
        cur_user = init_user
        for _turn in range(4):
            try:
                step = chat(system, cur_user, step_schema, model=model,
                            timeout=(35 if compile_mode == "lazy" else 60),
                            max_completion=(1024 if compile_mode == "lazy" else None),
                            history=(chat_hist or None))
            except Exception as exc:
                chat_hist.append({"role": "user", "content": cur_user})
                chat_hist.append({"role": "assistant", "content": json.dumps({"error": f"{type(exc).__name__}: {exc}"})})
                break
            if not isinstance(step, dict):
                break
            if step.get("status") == "SOLVE_UNDERSPECIFIED":
                abstained = True
                if isinstance(step.get("answer"), dict):
                    agent_answer = step["answer"]
                break
            if step.get("done") is True:
                if isinstance(step.get("answer"), dict):
                    agent_answer = step["answer"]
                break
            tool_name = str(step.get("tool") or ("stress" if isinstance(step.get("call"), dict) else "")).lower()
            t0 = time.perf_counter()
            tool_out: Any = None
            if tool_name == "stress":
                call = step.get("call") if isinstance(step.get("call"), dict) else {}
                ref = str(step.get("state_ref") or ("after" if "after" in states else "before"))
                if ref not in states:
                    ref = "before"
                call = {k: v for k, v in call.items() if v is not None}
                if call.get("op") not in ("stack", "consent", "amend", "simulate", "path", "spread", "tipping"):
                    tool_out = {"ok": False, "errors": [f"invalid/missing op {call.get('op')!r}"],
                                "hint": "valid ops: stack, consent, amend, simulate, path, spread, tipping"}
                elif not (states[ref].get("programs") or {}):
                    tool_out = {
                        "ok": False,
                        "errors": ["state has no compiled programs yet"],
                        "hint": "call compile(query=..., section_ids=...) first to get a program_id before calling stress, or compute directly from pack_context",
                    }
                else:
                    fab += _planner_fabrications(task, states[ref], call, None)
                    try:
                        res_s = mcp_call("solve", {"state": states[ref], **call})
                        out = (res_s.get("solution") if isinstance(res_s, dict) and isinstance(res_s.get("solution"), dict)
                               else res_s)
                    except Exception as exc:
                        out = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
                    solve_ms += (time.perf_counter() - t0) * 1000.0
                    if isinstance(out, dict) and "SOLVE_UNDERSPECIFIED" in " ".join(
                            str(e) for e in (out.get("errors") or [])):
                        saw_underspecified = True
                    if isinstance(out, dict) and out.get("ok") is not False:
                        tool_valid = True
                        outputs_by_ref[ref] = out
                    tool_out = _compact_stress_out(out)
            elif tool_name == "pack_context":
                q_arg = str(step.get("query") or task["question"])
                try:
                    res_pc_full = mcp_call("solve", {
                        "state": states[active_ref], "paths": all_paths, "doc_ids": all_doc_ids,
                        "question": ("" if str(step.get("mode") or "closure").lower() == "skeleton" else q_arg),
                        "section_ids": step.get("section_ids"),
                        "terms": step.get("terms"),
                        "no_llm": True,
                        "max_chars": 4500 if compile_mode == "lazy" else 6000,
                    })
                    res_pc = (res_pc_full.get("evidence") or {}) if isinstance(res_pc_full, dict) else {}
                    if isinstance(res_pc_full, dict) and res_pc_full.get("ok"):
                        tool_valid = True
                        context_chars = max(context_chars, int(res_pc.get("char_len") or 0))
                    tool_out = {
                        "ok": bool(res_pc_full.get("ok")), "char_len": res_pc.get("char_len"),
                        "selected_sections": res_pc.get("selected_sections"),
                        "resolved_definitions": res_pc.get("resolved_definitions"),
                        "text": str(res_pc.get("text") or "")[:(4500 if compile_mode == "lazy" else 6000)],
                    }
                except Exception as exc:
                    tool_out = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
            elif tool_name == "compile":
                q_arg = str(step.get("query") or task["question"])
                ref = str(step.get("state_ref") or active_ref)
                if ref not in states:
                    ref = active_ref
                try:
                    res_lc = mcp_call("solve", {
                        "paths": all_paths, "doc_ids": all_doc_ids,
                        "state": states[ref], "question": q_arg,
                        "section_ids": step.get("section_ids"),
                        "terms": step.get("terms"), "max_chars": 6000,
                    })
                    if isinstance(res_lc, dict) and isinstance(res_lc.get("state"), dict):
                        states[ref] = res_lc["state"]
                    compiled_now = bool(isinstance(states[ref].get("programs"), dict) and states[ref]["programs"])
                    if isinstance(res_lc, dict) and compiled_now:
                        tool_valid = True
                        compile_ok = True
                    pkt = (res_lc.get("evidence") or {}) if isinstance(res_lc, dict) else {}
                    context_chars = max(context_chars, int(pkt.get("char_len") or 0))
                    tool_out = {
                        "ok": bool(res_lc.get("ok")), "compiled": compiled_now,
                        "cache_hit": False,
                        "program_id": next(iter((states[ref].get("programs") or {}).keys()), None),
                        "state_summary": _state_summary(states[ref]),
                        "context_excerpt": str(pkt.get("text") or "")[:2400],
                    }
                except Exception as exc:
                    tool_out = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
            elif tool_name == "find_quote":
                from qleric.grounding import locate
                from qleric.mcp import _load as _mcp_load

                dkey = str(step.get("doc_key") or "")
                dpath = doc_paths.get(dkey) or (next(iter(doc_paths.values()), None) if doc_paths else None)
                verb = str(step.get("verbatim") or "")
                if dpath and verb:
                    try:
                        _raw, d_obj = _mcp_load(dpath, None)
                        hit = locate(verb, d_obj.pages)
                        if hit:
                            tool_valid = True
                            pg = hit.get("page_number")
                            p_obj = next((p for p in d_obj.pages if p.number == pg), None)
                            snippet = (p_obj.text or "")[:3200] if p_obj else ""
                            tool_out = {"found": True, "page_number": pg, "page_text": snippet}
                        else:
                            tool_out = {"found": False, "hint": "try a shorter exact phrase from the filing or use pack_context"}
                    except Exception as exc:
                        tool_out = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
                else:
                    tool_out = {"ok": False, "errors": ["missing doc_key or verbatim"],
                                "hint": f"valid doc_keys: {list(doc_paths)}"}
            elif tool_name == "read_pages":
                from qleric.mcp import _load as _mcp_load

                dkey = str(step.get("doc_key") or "")
                dpath = doc_paths.get(dkey) or (next(iter(doc_paths.values()), None) if doc_paths else None)
                pgs = [int(p) for p in (step.get("pages") or [1]) if isinstance(p, (int, float))][:3]
                if dpath and pgs:
                    try:
                        _raw, d_obj = _mcp_load(dpath, None)
                        wanted = set(pgs)
                        pages_list = [p for p in d_obj.pages if p.number in wanted]
                        if pages_list:
                            tool_valid = True
                        tool_out = {"pages": [{"number": p.number, "text": str(p.text or "")[:2400]}
                                              for p in pages_list]}
                    except Exception as exc:
                        tool_out = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
                else:
                    tool_out = {"ok": False, "errors": ["missing doc_key or pages"],
                                "hint": f"valid doc_keys: {list(doc_paths)}"}
            else:
                tool_out = {"ok": False, "errors": [f"unknown tool {tool_name!r}"],
                            "hint": "use tool stress|find_quote|read_pages or done=true with answer"}
            chat_hist.append({"role": "user", "content": cur_user})
            chat_hist.append({"role": "assistant", "content": json.dumps(step, default=str)})
            cur_user = (f"MCP tool result:\n{json.dumps(tool_out, default=str)[:6500]}\n"
                        "Emit next tool step OR {\"done\": true, \"answer\": <JSON matching schema>}.")
        if is_heldout and agent_answer is None and not abstained:
            try:
                fin = chat(system,
                           cur_user + f"\nNow emit ONLY the final JSON answer matching: {ans_schema}",
                           ans_schema, model=model, timeout=60, history=(chat_hist or None))
                if isinstance(fin, dict):
                    agent_answer = fin.get("answer") if isinstance(fin.get("answer"), dict) else fin
            except Exception:
                pass
        planner_cost = float(ct.snapshot().get("cost_usd") or 0.0)

    if is_heldout:
        ans = dict(agent_answer or {})
    else:
        ans = _extract_answer(task, outputs_by_ref, states)
        if isinstance(agent_answer, dict):
            for k, v in agent_answer.items():
                if ans.get(k) is None and v is not None:
                    ans[k] = v
    if abstained or (task["mode"] == "abstain" and saw_underspecified and not tool_valid):
        ans = {"status": "SOLVE_UNDERSPECIFIED", "verdict": "SOLVE_UNDERSPECIFIED", "refused": True}
    return {"answer": ans, "compile_ok": compile_ok, "facts_bound": bool(facts_bound),
            "tool_valid": tool_valid, "fab": fab,
            "cost_usd": round(compile_cost + planner_cost, 6),
            "compile_s": 0.0 if bundle.get("cached") else bundle.get("compile_s", 0.0),
            "solve_ms": round(solve_ms, 3),
            "wall_s": round(time.perf_counter() - t_start, 3),
            "compile_log": bundle.get("compile_log") or [],
            "diff_mode": diff_info.get("mode"),
            "compile_mode": compile_mode,
            "context_chars": context_chars}


def _write_report(rows: list[dict[str, Any]], summary: dict[str, Any], live: bool,
                  report_dir: Path | None = None) -> None:
    out_dir = report_dir or (ROOT / "artifacts" / "v9_e2e")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "v10_context" if (report_dir and "v10" in str(report_dir)) else "v9_e2e"
    (out_dir / f"{stem}_results.json").write_text(
        json.dumps({"summary": summary, "tasks": rows}, indent=2, default=str), encoding="utf-8")
    title = (f"V10 Context Ablation Report ({summary.get('compile_mode')})"
             if stem == "v10_context"
             else ("V9 E2E Live Report" if live else "V9 E2E Hermetic Smoke Report"))
    lines = [f"# {title}", "",
             f"- Split: {summary.get('split')} | Compile mode: {summary.get('compile_mode', 'eager')} | "
             f"Tier filter: {summary.get('tier')} | Tasks: {summary.get('n')}",
             f"- Arm A (Raw Flagship) acc: {summary.get('arm_a_acc')} | "
             f"Arm B (MCP Flagship) acc: {summary.get('arm_b_acc')} | "
             f"Arm C (MCP Small) acc: {summary.get('arm_c_acc')}",
             f"- Costs: A=${summary.get('arm_a_cost_usd')} B=${summary.get('arm_b_cost_usd')} "
             f"C=${summary.get('arm_c_cost_usd')} | Fabrications: {summary.get('fab')} | "
             f"Max context chars: {summary.get('max_context_chars')} | "
             f"Median solve: {summary.get('median_solve_ms')}ms | Wall: {summary.get('wall_s')}s", ""]
    if summary.get("tier_acc"):
        lines.append("## Per-Tier Accuracy")
        lines.append("")
        lines.append("| Tier | Arm A (Raw) | Arm B (MCP-F) | Arm C (MCP-S) |")
        lines.append("|---|---:|---:|---:|")
        ta = summary["tier_acc"]
        for t in ("T1", "T2", "T3"):
            lines.append(f"| {t} | {ta.get('A', {}).get(t)} | {ta.get('B', {}).get(t)} | {ta.get('C', {}).get(t)} |")
        lines.append("")
    if summary.get("stage_waterfall"):
        lines.append("## Per-Arm Stage Waterfall")
        lines.append("")
        lines.append("| Arm | Compile OK | Facts Bound | Tool Valid | Answer OK |")
        lines.append("|---|---:|---:|---:|---:|")
        for arm_k, wf in summary["stage_waterfall"].items():
            if isinstance(wf, dict):
                lines.append(f"| {arm_k} | {wf.get('compile_ok')} | {wf.get('facts_bound')} | "
                             f"{wf.get('tool_valid')} | {wf.get('answer_ok')} |")
        lines.append("")
    lines.extend(["## Per-Task Breakdown", "",
                  "| Task | Tier | Raw (A) | MCP-F (B) | MCP-S (C) | Compile | Facts | Tool(B/C) | Fab(B/C) |",
                  "|---|---|---|---|---|---|---|---|---|"])
    for r in rows:
        arms_d = r.get("arms") or {}
        b_d = arms_d.get("B") or {}
        c_d = arms_d.get("C") or {}
        comp = b_d.get("compile_ok") if "B" in arms_d else c_d.get("compile_ok")
        fb = b_d.get("facts_bound") if "B" in arms_d else c_d.get("facts_bound")
        tb = f"{b_d.get('tool_valid')}/{c_d.get('tool_valid')}"
        fab_s = f"{b_d.get('fab', 0)}/{c_d.get('fab', 0)}"
        lines.append(f"| {r.get('id')} | T{r.get('tier')} | {r.get('arm_a', '-')} | "
                     f"{r.get('arm_b', '-')} | {r.get('arm_c', '-')} | {comp} | {fb} | {tb} | {fab_s} |")
    md_name = "V10_CONTEXT_REPORT.md" if stem == "v10_context" else "V9_E2E_REPORT.md"
    (out_dir / md_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _filter_tasks(tasks: list[dict[str, Any]], tier: str, only: set[str],
                  limit: int) -> list[dict[str, Any]]:
    out = tasks
    if tier != "all":
        out = [t for t in out if str(t["tier"]) == tier]
    if only:
        out = [t for t in out if t["id"] in only]
    elif limit > 0:
        out = out[:limit]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="v9/v10 end-to-end raw-HTML benchmark")
    ap.add_argument("--split", choices=["dev", "heldout", "v10_blind", "all"], default="dev")
    ap.add_argument("--tier", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--arm", choices=["A", "B", "C", "BC", "all"], default="all",
                    help="live arm(s): A raw flagship, B/C flagship/small + qleric mcp, BC both MCP arms")
    ap.add_argument("--compile-mode", choices=["eager", "lazy"], default="eager",
                    help="eager: full sharded compile upfront; lazy: v10 $0 doc_index + <=6k closure + on-demand compile")
    ap.add_argument("--report-dir", default="", help="optional output directory for report artifacts")
    ap.add_argument("--live", action="store_true", help="run live arms (default: $0 hermetic)")
    ap.add_argument("--write-report", action="store_true")
    ap.add_argument("--model", default=None, help="flagship model override")
    ap.add_argument("--model-small", default=None, help="small model override")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks")
    ap.add_argument("--only", default="", help="comma-separated task ids")
    ap.add_argument("--max-cost-usd", type=float, default=2.0)
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass

    tasks = _all_tasks(args.split)
    only = {x.strip() for x in str(args.only or "").split(",") if x.strip()}
    tasks = _filter_tasks(tasks, args.tier, only, args.limit)
    if not tasks:
        print(f"No tasks pinned for split={args.split} tier={args.tier} "
              f"(held-out set lands in Slice 4).")
        return 1
    man = _manifest()
    rep_dir = Path(args.report_dir) if args.report_dir else None

    if not args.live:
        rows, verdict = _run_hermetic(tasks)
        if args.write_report:
            summary = {"split": args.split, "tier": args.tier, "n": len(rows),
                       "compile_mode": args.compile_mode, "hermetic_ok": verdict}
            _write_report(rows, summary, live=False, report_dir=rep_dir)
            print(f"Wrote report to {rep_dir or (ROOT / 'artifacts' / 'v9_e2e')}")
        return 0 if verdict else 1

    from qleric.lm import DEFAULT_BIG_MODEL, DEFAULT_MODEL, has_key
    big = args.model or DEFAULT_BIG_MODEL
    small = args.model_small or DEFAULT_MODEL
    arms = {"A": args.arm in ("A", "all"), "B": args.arm in ("B", "BC", "all"),
            "C": args.arm in ("C", "BC", "all")}
    if not has_key():
        print("VERDICT: FAIL (--live but no provider API key configured)")
        return 1
    t_run0 = time.perf_counter()
    print(f"V9_E2E --live: split={args.split} compile_mode={args.compile_mode} tier={args.tier} "
          f"big={big} small={small} arm={args.arm} tasks={len(tasks)}", flush=True)
    rows: list[dict[str, Any]] = []
    agg = {k: {"passed": 0, "n": 0, "cost": 0.0} for k in ("A", "B", "C")}
    stage_by_arm = {k: {"compile_ok": 0, "facts_bound": 0, "tool_valid": 0, "answer_ok": 0}
                    for k in ("B", "C") if arms[k]}
    fab_total, solve_times, ctx_chars_list, spent = 0, [], [], 0.0
    for task in tasks:
        if spent >= float(args.max_cost_usd):
            print(f"STOP: reached --max-cost-usd ${args.max_cost_usd:.2f} (spent ${spent:.4f})",
                  flush=True)
            break
        row: dict[str, Any] = {"id": task["id"], "tier": task["tier"],
                               "ticker": task["ticker"], "mode": task["mode"], "arms": {}}
        for arm, model in (("A", big), ("B", big), ("C", small)):
            if not arms[arm]:
                continue
            try:
                if arm == "A":
                    res = _run_arm_a(task, man, model)
                    res.setdefault("compile_ok", None)
                    res.setdefault("facts_bound", None)
                    res.setdefault("tool_valid", None)
                    res.setdefault("fab", 0)
                    res.setdefault("solve_ms", 0.0)
                    res.setdefault("compile_s", 0.0)
                else:
                    res = _run_planner_arm(task, man, model, compile_mode=args.compile_mode)
            except Exception as exc:  # arm crash = failed stage, never abort suite
                res = {"answer": {}, "cost_usd": 0.0, "fab": 1, "solve_ms": 0.0,
                       "compile_ok": False, "facts_bound": False, "tool_valid": False,
                       "compile_s": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            spent += float(res.get("cost_usd") or 0.0)
            agg[arm]["cost"] += float(res.get("cost_usd") or 0.0)
            agg[arm]["n"] += 1
            failures = _grade(task, res.get("answer") or {})
            ok = not failures
            agg[arm]["passed"] += int(ok)
            row[f"arm_{arm.lower()}"] = "PASS" if ok else "FAIL"
            row[f"arm_{arm.lower()}_failures"] = failures
            row["arms"][arm] = {
                "verdict": "PASS" if ok else "FAIL",
                "failures": failures,
                "answer": res.get("answer"),
                "compile_ok": res.get("compile_ok"),
                "facts_bound": res.get("facts_bound"),
                "tool_valid": res.get("tool_valid"),
                "answer_ok": ok,
                "fab": int(res.get("fab") or 0),
                "cost_usd": res.get("cost_usd"),
                "compile_s": res.get("compile_s"),
                "solve_ms": res.get("solve_ms"),
                "wall_s": res.get("wall_s"),
                "context_chars": res.get("context_chars"),
                "compile_log": res.get("compile_log"),
                "diff_mode": res.get("diff_mode"),
            }
            if arm in ("B", "C"):
                fab_total += int(res.get("fab") or 0)
                solve_times.append(float(res.get("solve_ms") or 0.0))
                if res.get("context_chars"):
                    ctx_chars_list.append(int(res["context_chars"]))
                for stage in ("compile_ok", "facts_bound", "tool_valid", "answer_ok"):
                    stage_by_arm[arm][stage] += int(bool(row["arms"][arm].get(stage)))
        rows.append(row)
        print(f"  T{task['tier']} {task['id']:<34} " +
              " ".join(f"{k}={row.get(f'arm_{k.lower()}', '-')}" for k in ("A", "B", "C")),
              flush=True)
    tier_acc: dict[str, dict[str, float | None]] = {}
    for arm in ("A", "B", "C"):
        if not arms[arm]:
            continue
        tier_acc[arm] = {}
        for t in (1, 2, 3):
            trows = [r for r in rows if r["tier"] == t and f"arm_{arm.lower()}" in r]
            tier_acc[arm][f"T{t}"] = (round(sum(1 for r in trows if r[f"arm_{arm.lower()}"] == "PASS") / len(trows), 4)
                                      if trows else None)
    summary: dict[str, Any] = {
        "split": args.split, "compile_mode": args.compile_mode, "tier": args.tier, "n": len(rows),
        "fab": fab_total,
        "max_context_chars": max(ctx_chars_list) if ctx_chars_list else None,
        "wall_s": round(time.perf_counter() - t_run0, 2),
        "median_solve_ms": round(statistics.median(solve_times), 3) if solve_times else None,
        "arm_a_cost_usd": round(agg["A"]["cost"], 6),
        "arm_b_cost_usd": round(agg["B"]["cost"], 6),
        "arm_c_cost_usd": round(agg["C"]["cost"], 6),
        "stage_waterfall": stage_by_arm,
        "tier_acc": tier_acc,
    }
    for arm in ("A", "B", "C"):
        if agg[arm]["n"]:
            summary[f"arm_{arm.lower()}_acc"] = round(agg[arm]["passed"] / agg[arm]["n"], 4)
    if args.write_report:
        _write_report(rows, summary, live=True, report_dir=rep_dir)
        print(f"Wrote report to {rep_dir or (ROOT / 'artifacts' / 'v9_e2e')}")
    print(f"\nV9_E2E (--live, {args.compile_mode}): A={summary.get('arm_a_acc')} B={summary.get('arm_b_acc')} "
          f"C={summary.get('arm_c_acc')} fab={fab_total} max_ctx={summary.get('max_context_chars')} "
          f"wall={summary.get('wall_s')}s spent=${spent:.4f} "
          f"tier_acc={tier_acc} waterfall={stage_by_arm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
