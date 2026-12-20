"""v8 Slice 5 frontier hard eval: real-EDGAR multi-instrument stack tasks.

13 tasks promoted from ``hard_tasks_scrap.md`` (HT-01..05, 07..10, 13..16),
each anchored to a pinned filing in ``edgar_corpus_manifest.json``
``debt_stacks`` (TALO / EQT / MKSI / LYB). HT-06 (no MFN text in pinned
docs), HT-11 (transport hashing) and HT-17 (compiler emission) are not
solver tasks and stay out. Task programs are IR fixtures whose numeric
anchors (TALO Aggregate Special Cap 20%, MKSI 30% cost-savings cap and
greater-of $252.5M / 18.75% Threshold Amount, LYB §5.15 3.50x straight
maintenance and §9.10 Required Lenders >50%, EQT Supp. §§2.10-2.13 under
the 2008 base, TALO Ocho joinder recital to the Feb-2024 indenture) were
verified against the cached filing text; expected answers below are
hand-derived constants, never copied solver output.

Default run ($0 deterministic replay): canonical qleric MCP stress calls
(stack / consent / amend) graded against the hand-derived oracles;
gates: accuracy 1.0, fabrications 0, median local solve < 15 ms.

``--live``: Arm A Raw Flagship reads raw filing excerpts plus the same
canonical ID glossary given to the planner arms (IDs are supplied, never
secret; the comparison tests reasoning & calculation); Arm B
Flagship and Arm C Small Model plan MCP stress calls (numbers computed
by qleric locally). Gates for run MCP arms: accuracy >= 0.95,
fabrications 0, median solve < 15 ms; MCP accuracy must beat Raw when
both run. Raw accuracy is reported (target hypothesis: < 50%).

Usage:
  python3 evals/eval_v8_stack.py
  python3 evals/eval_v8_stack.py --live --arm all --write-report
  python3 evals/eval_v8_stack.py --live --arm B --limit 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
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


# ---------------------------------------------------------------------------
# Fixture builders (IR modeled on verified filing anchors)
# ---------------------------------------------------------------------------

def _prog(pid, baskets, **kw):
    raw = {"program_id": pid, "base_rule": "DENY",
           "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
           "baskets": baskets,
           "exceptions": [{"exception_id": f"E_{b['basket_id']}", "effect": "ALLOW",
                           "conditions": ["C1"], "basket_id": b["basket_id"],
                           **({"when_assumption": b["when_assumption"]} if b.get("when_assumption") else {})}
                          for b in baskets]}
    raw.update(kw)
    return raw


def _basket(bid, cap, **kw):
    mode = kw.pop("mode", "pre_cap")
    return {"basket_id": bid, "cycle_mode": mode, "aggregate_cap": cap, **kw}


def _adj(pct):
    return {"op": "add", "args": [{"field": "ebitda"},
                                  {"op": "mul", "args": [{"const": pct}, {"field": "synergy"}]}]}


def _mul2(field):
    return {"op": "mul", "args": [{"const": 2.0}, {"field": field}]}


def _gov_default(section_id="", verbatim=""):
    return {"rule_id": "G_DEFAULT", "threshold_pct": 50.1, "is_default": True,
            "section_id": section_id, "verbatim": verbatim}


def _lev_pf(limit, debt_field="debt", ebitda_field="ebitda"):
    return {"var": "x", "currency": "USD",
            "expr": {"op": "le", "args": [
                {"op": "div", "args": [
                    {"op": "add", "args": [{"field": debt_field}, {"field": "x"}]},
                    {"field": ebitda_field}]},
                {"const": limit}]}}


def _task(**kw):
    kw.setdefault("calls", [])
    kw.setdefault("expected", {})
    kw.setdefault("anchors", [])
    kw.setdefault("cues", [])
    return kw


def _tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # HT-01: conflicting derived definitions -> tightest bottleneck (stack)
    tasks.append(_task(
        id="v8t01_bottleneck", ht="HT-01", kind="stack", mode="stack",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Tightest bottleneck under conflicting EBITDA definitions",
        question=("TALO has a 1L credit facility and 9.000% senior notes outstanding. "
                  "The credit program adds back 25% of synergies in its adjusted EBITDA; the notes program "
                  "only 15%. Each program permits incurrence of 2.0x its own adjusted EBITDA. "
                  "With ebitda=$400M and synergy=$200M, what is the exact maximum incremental debt across "
                  "BOTH instruments, which instrument and basket bind, and is a $880M incurrence permitted?"),
        anchors=[("TALO", "senior_notes_indenture"), ("TALO", "credit_agreement")],
        cues=["Aggregate Special Cap", "Section 4.03", "Consolidated EBITDA"],
        fallback=("TALO 9.000% 2029 indenture Art. IV §4.03 incurrence; §1.01 Aggregate Special Cap = 20% of EBITDA. "
                  "Scenario definitions for this task: credit synergy add-back 25%, notes 15% (HT-01 archetype)."),
        programs={
            "talo_credit": _prog("talo_credit", [_basket("B_CREDIT_CAP", _mul2("adj_ebitda"), mode="post_cap")],
                                 derived_fields=[{"name": "adj_ebitda", "expr": _adj(0.25)}],
                                 instrument_meta={"priority": 1, "doc_id": "d901751dex101"}),
            "talo_notes": _prog("talo_notes", [_basket("B_NOTES_CAP", _mul2("adj_ebitda"), mode="post_cap")],
                                derived_fields=[{"name": "adj_ebitda", "expr": _adj(0.15)}],
                                instrument_meta={"priority": 2, "doc_id": "d759598dex41"}),
        },
        facts={"ebitda": 400 * M, "synergy": 200 * M},
        calls=[{"op": "stack", "target_amount": 880 * M}],
        expected={"stack_max_capacity": 860 * M, "binding_instrument_id": "talo_notes",
                  "binding_basket_id": "B_NOTES_CAP", "target_feasible": False},
    ))

    # HT-02: drop-down transfer bounded by the tighter indenture basket (stack)
    tasks.append(_task(
        id="v8t02_dropdown", ht="HT-02", kind="stack", mode="stack",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Drop-down capacity is the cross-instrument minimum, not the sum",
        question=("Under TALO's credit facility a borrower may invest up to $350M in an Unrestricted Subsidiary; "
                  "under the notes indenture §4.04 restricted-payments/investment basket the comparable cap is "
                  "$180M. A transfer must satisfy BOTH instruments simultaneously. What is the maximum lawful "
                  "transfer, which instrument binds, and is a $300M transfer permitted?"),
        anchors=[("TALO", "senior_notes_indenture")],
        cues=["Section 4.04", "Restricted Payments", "Permitted Investments"],
        fallback="TALO indenture §4.04 Limitation on Restricted Payments (HT-02 J.Crew-style pattern; caps are scenario terms).",
        programs={
            "talo_credit": _prog("talo_credit", [_basket("B_INV_UNREST", {"const": 350 * M})],
                                 instrument_meta={"priority": 1, "doc_id": "d901751dex101"}),
            "talo_notes": _prog("talo_notes", [_basket("B_RP_UNREST", {"const": 180 * M})],
                                instrument_meta={"priority": 2, "doc_id": "d759598dex41"}),
        },
        facts={},
        calls=[{"op": "stack", "target_amount": 300 * M}],
        expected={"stack_max_capacity": 180 * M, "binding_instrument_id": "talo_notes",
                  "binding_basket_id": "B_RP_UNREST", "target_feasible": False},
    ))

    # HT-03: sacred rights vs majority + bypass (consent, TALO §9.02 / LYB §9.10 anchors)
    tasks.append(_task(
        id="v8t03_consent", ht="HT-03", kind="consent", mode="consent",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Consent map: sacred payment gate vs bypassed subordination gate",
        question=("A refinancing touches three edits: (1) notes payment terms, (2) a credit basket cap, "
                  "(3) credit lien subordination effected via an open-market purchase (assumption A_OMP=true). "
                  "Notes amendments need at least a majority in principal amount (§9.02) except sacred payment "
                  "terms, which need each affected holder. Credit amendments need Required Lenders (>50%), except "
                  "subordination needs 100% unless the OMP carve-out applies. Give the maximum required "
                  "threshold, each program's required threshold, and every elevated gate."),
        anchors=[("TALO", "senior_notes_indenture"), ("LYB", "credit_agreement")],
        cues=["majority in aggregate principal amount", "without the consent of each holder affected",
              "Required Lenders"],
        fallback=("TALO §9.02 majority in aggregate principal amount; sacred list (1)-(2) each holder affected. "
                  "LYB credit §9.10: Required Lenders = Lenders >50% of Total Commitments."),
        programs={
            "talo_credit": _prog(
                "talo_credit", [_basket("B_CREDIT_CAP", {"const": 400 * M})],
                assumptions=[{"assumption_id": "A_OMP", "default": False, "branches": [False, True]}],
                governance_rules=[
                    _gov_default("9.10", "Required Lenders: Lenders >50% of Total Commitments"),
                    {"rule_id": "G_SUB", "threshold_pct": 100.0, "scope_tags": ["tier_subordination"],
                     "bypass_assumption": "A_OMP", "section_id": "9.10(b)",
                     "verbatim": "subordination requires each lender unless OMP carve-out applies"}]),
            "talo_notes": _prog(
                "talo_notes", [_basket("B_RP", {"const": 250 * M})],
                governance_rules=[
                    _gov_default("9.02", "at least a majority in aggregate principal amount"),
                    {"rule_id": "G_PAY", "threshold_pct": 100.0, "scope_tags": ["payment_terms"],
                     "section_id": "9.02", "verbatim": "cannot be amended without consent of each holder affected"}]),
        },
        facts={},
        calls=[{"op": "consent", "assumptions": {"A_OMP": True},
                "proposed_changes": [
                    {"program_id": "talo_notes", "kind": "payment_terms", "tags": ["payment_terms"]},
                    {"program_id": "talo_credit", "kind": "cap_edit", "target_id": "B_CREDIT_CAP",
                     "tags": ["cap_edit"]},
                    {"program_id": "talo_credit", "kind": "tier_subordination",
                     "tags": ["tier_subordination"]}]}],
        expected={"max_threshold_pct": 100.0, "required::talo_credit": 50.1,
                  "required::talo_notes": 100.0, "elevated_rule_ids": ["G_PAY", "G_SUB"]},
    ))

    # HT-04: cross-default vs cross-acceleration cascade (stack cascade, MKSI §6.01 anchor)
    tasks.append(_task(
        id="v8t04_cascade", ht="HT-04", kind="cascade", mode="cascade",
        ticker="MKSI", stack_id="edgar-debt-stack-03",
        title="Cross-default fires day 0; cross-acceleration waits for cure",
        question=("A $30M subsidiary facility payment is missed. The 1L credit cross-defaults on sub-facility "
                  "breaches above $25M immediately. The senior notes §6.01(4) cross-accelerates only when the "
                  "credit is actually accelerated, the accelerated principal ($300M) exceeds the Threshold "
                  "Amount (greater of $252.5M and 18.75% of the $1,200M EBITDA Grower), with a 20-day cure "
                  "window. Trace: which programs are breached on day 0, which accelerate and on what day, "
                  "and in what order do the triggers fire?"),
        anchors=[("MKSI", "senior_notes_indenture")],
        cues=["Threshold Amount", "Section 6.01", "Events of Default"],
        fallback=("MKSI senior §6.01(4) cross-acceleration; Threshold Amount = greater of $252.5M and 18.75% of "
                  "EBITDA Grower Amount (here max(252.5, 225) = $252.5M < $300M)."),
        programs={
            "sub_fac": _prog("sub_fac", [_basket("B_SUB", {"const": 25 * M})]),
            "mksi_credit": _prog(
                "mksi_credit", [_basket("B_CREDIT", {"const": 900 * M})],
                cross_triggers=[{"trigger_id": "T_CD", "source_program_id": "sub_fac",
                                 "on_event": "breach", "effect": "breach",
                                 "threshold_expr": {"op": "gt", "args": [
                                     {"field": "missed_amt"}, {"const": 25 * M}]}},
                                {"trigger_id": "T_CX", "source_program_id": "mksi_credit",
                                 "on_event": "breach", "effect": "accelerate"}]),
            "mksi_senior": _prog(
                "mksi_senior", [_basket("B_SENIOR", {"const": 1200 * M})],
                cross_triggers=[{"trigger_id": "T_XA", "source_program_id": "mksi_credit",
                                 "on_event": "accelerate", "effect": "accelerate", "cure_days": 20,
                                 "threshold_expr": {"op": "gt", "args": [
                                     {"field": "accel_principal"}, {"const": 252.5 * M}]}}]),
        },
        facts={"missed_amt": 30 * M, "accel_principal": 300 * M},
        calls=[{"op": "stack",
                "items": [{"item_id": "missed", "basket_id": "B_SUB", "amount": 30 * M}]}],
        expected={"baseline_breached": ["sub_fac"],
                  "breached_programs": ["mksi_credit", "sub_fac"],
                  "accelerated::mksi_credit": 0,
                  "accelerated::mksi_senior": 20,
                  "trace_trigger_ids": ["T_CD", "T_CX", "T_XA"], "trace_days": [0, 0, 0]},
    ))

    # HT-05: straight maintenance covenant, fresh LTM EBITDA (stack pf, LYB §5.15)
    tasks.append(_task(
        id="v8t05_maintenance", ht="HT-05", kind="stack", mode="stack",
        ticker="LYB", stack_id="edgar-debt-stack-04",
        title="Straight 3.50x maintenance covenant on fresh LTM EBITDA",
        question=("LYB's credit §5.15 is a straight Maximum Leverage Ratio covenant (3.50x, tested at each "
                  "quarter-end; there is no springing trigger in the pinned text). Funded debt is $600M. "
                  "A fresh 10-Q drops LTM EBITDA from $250M to $220M. What is the exact maximum additional "
                  "funded debt at quarter-end, and which basket binds?"),
        anchors=[("LYB", "credit_agreement")],
        cues=["Section 5.15", "Maximum Leverage Ratio", "3.50"],
        fallback="LYB credit §5.15: Leverage Ratio shall not exceed 3.50 to 1.00 at each quarter-end (straight maintenance).",
        programs={
            "lyb_credit": _prog("lyb_credit", [{
                "basket_id": "B_LEV", "cycle_mode": "pre_cap",
                "pro_forma": _lev_pf(3.5, debt_field="funded_debt")}]),
        },
        facts={"funded_debt": "$600M", "ebitda": "$220M"},
        calls=[{"op": "stack"}],
        expected={"stack_max_capacity": 170 * M, "binding_instrument_id": "lyb_credit",
                  "binding_basket_id": "B_LEV"},
    ))

    # HT-07: inverse amendment across the stack (amend op, TALO anchors)
    tasks.append(_task(
        id="v8t07_amend", ht="HT-07", kind="amend", mode="amend",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Minimal surgical amendment unlocks $500M with $10M headroom",
        question=("A proposed $500M incurrence fails across TALO's stack: the credit cap is $400M and the notes "
                  "4.50x leverage incurrence test (debt $300M, EBITDA $100M) permits only $200M. Synthesize the "
                  "minimal verified edit set across BOTH instruments for $500M plus $10M headroom, subject to a "
                  "hard caller ceiling of 9.00x total leverage. Report each edit kind/program/target/new value, "
                  "the maximum consent threshold, and the verified new capacity."),
        anchors=[("TALO", "senior_notes_indenture"), ("TALO", "credit_agreement")],
        cues=["Section 4.03", "Section 9.02", "majority in aggregate principal amount"],
        fallback="TALO indenture §4.03 incurrence ratio test; §9.02 majority amendments (scenario numbers as given).",
        programs={
            "talo_credit": _prog(
                "talo_credit", [_basket("B_CAP", {"const": 400 * M})],
                governance_rules=[_gov_default("9.10", "majority lenders")]),
            "talo_notes": _prog(
                "talo_notes", [{"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
                                "pro_forma": _lev_pf(4.5)}],
                governance_rules=[_gov_default("9.02", "majority in aggregate principal amount")]),
        },
        facts={"debt": "$300M", "ebitda": "$100M"},
        calls=[{"op": "amend", "target_amount": 500 * M, "min_headroom": 10 * M,
                "protected_invariants": [{"label": "hard_ceiling", "expr": {"op": "le", "args": [
                    {"op": "div", "args": [{"op": "add", "args": [
                        {"field": "debt"}, {"field": "target_amount"}]}, {"field": "ebitda"}]},
                    {"const": 9.0}]}}]}],
        expected={"verified": True, "new_stack_capacity": 510 * M, "max_threshold_pct": 50.1,
                  "edits_kinds": ["cap_increase", "ratio_relaxation"],
                  "edit_new::talo_credit::B_CAP": 510 * M, "edit_new::talo_notes::B_RATIO": 8.1},
    ))

    # HT-08: A&R silently manufactures capacity (delta of derived definitions)
    tasks.append(_task(
        id="v8t08_ar_delta", ht="HT-08", kind="delta", mode="delta_programs",
        before_pid="mksi_credit_base", after_pid="mksi_credit_ar",
        ticker="MKSI", stack_id="edgar-debt-stack-03",
        title="A&R manufactures capacity with financials held constant",
        question=("Holding MKSI's financials completely constant (ebitda=$300M, synergy=$100M, CNI=$40M), the "
                  "base credit program caps synergy add-back at 15% and allows 2.0x adjusted EBITDA. The A&R "
                  "program widens the synergy cap to 25% and adds a 50%-of-CNI builder basket. How many dollars "
                  "of capacity did the A&R silently manufacture? Give both capacities and the delta."),
        anchors=[("MKSI", "credit_agreement"), ("MKSI", "senior_notes_indenture")],
        cues=["Fourth Amendment", "Pro Forma Cost Savings", "30%"],
        fallback="MKSI credit lineage (Jul-2024 Fourth Amendment pinned); scenario definition change 15%->25% + builder (HT-08).",
        programs={
            "mksi_credit_base": _prog("mksi_credit_base",
                                      [_basket("B_BASE", _mul2("adj_ebitda"), mode="post_cap")],
                                      derived_fields=[{"name": "adj_ebitda", "expr": _adj(0.15)}]),
            "mksi_credit_ar": _prog(
                "mksi_credit_ar",
                [_basket("B_MAIN", _mul2("adj_ebitda"), mode="post_cap"),
                 _basket("B_BUILDER", {"op": "mul", "args": [{"const": 0.5}, {"field": "cni"}]})],
                derived_fields=[{"name": "adj_ebitda", "expr": _adj(0.25)}]),
        },
        facts={"ebitda": 300 * M, "synergy": 100 * M, "cni": 40 * M},
        calls=[{"op": "stack", "target_amount": 700 * M}],
        expected={"capacity::mksi_credit_base": 630 * M, "capacity::mksi_credit_ar": 670 * M,
                  "delta_usd": 40 * M},
    ))

    # HT-09: guarantor joinder adds coverage (delta across assumption calls)
    tasks.append(_task(
        id="v8t09_guarantor", ht="HT-09", kind="delta", mode="delta_calls",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Second Supplemental joinder: coverage before vs after Talos Ocho",
        question=("TALO's Second Supplemental Indenture (Sep 22, 2026) adds Talos Ocho Energy LLC as a New "
                  "Subsidiary Guarantor under the Feb-2024 indenture (§§4.10 / Art. XII). Before the joinder the "
                  "coverage basket is $500M; after the joinder (assumption A_GUARANTOR=true) it is $650M. "
                  "What is the capacity before, after, and the delta manufactured by the joinder?"),
        anchors=[("TALO", "supplemental_indenture"), ("TALO", "senior_notes_indenture")],
        cues=["Talos Ocho", "New Subsidiary Guarantor", "February 7, 2024"],
        fallback=("Second Supplemental Indenture dated Sep 22, 2026: Talos Ocho Energy LLC as New Subsidiary "
                  "Guarantor under indenture dated February 7, 2024 (§§4.10, 1.01)."),
        programs={
            "talo_notes": _prog(
                "talo_notes",
                [_basket("B_COV_BASE", {"const": 500 * M}, when_assumption="!A_GUARANTOR"),
                 _basket("B_COV_NEW", {"const": 650 * M}, when_assumption="A_GUARANTOR")],
                assumptions=[{"assumption_id": "A_GUARANTOR", "default": False,
                              "branches": [False, True], "section_id": "4.10",
                              "verbatim": "Future Guarantors; Second Supplemental adds Talos Ocho"}]),
        },
        facts={},
        calls=[{"op": "stack"},
               {"op": "stack", "assumptions": {"A_GUARANTOR": True}}],
        expected={"capacity_before": 500 * M, "capacity_after": 650 * M, "delta_usd": 150 * M},
    ))

    # HT-10: joint assumption hypercube across instruments (stack spread)
    tasks.append(_task(
        id="v8t10_spread", ht="HT-10", kind="spread", mode="spread",
        ticker="MKSI", stack_id="edgar-debt-stack-03",
        title="Joint 4-corner spread: aggressive leg capped by conservative leg",
        question=("Two ambiguous clauses interact across the stack: foreign-cash netting (A_FXNET) on the credit "
                  "leg ($100M conservative / $260M aggressive) and a grower-basket floor (A_GROWER) on the notes "
                  "leg ($120M / $300M). Enumerate the JOINT hypercube: what are the stack minimum, maximum, "
                  "total spread, and default capacity?"),
        anchors=[("MKSI", "senior_notes_indenture"), ("MKSI", "convertible_indenture")],
        cues=["Pro Forma Cost Savings", "30%", "ARTICLE 9"],
        fallback="MKSI senior caps cost-savings add-backs at 30% of Consolidated EBITDA; converts have no incurrence covenants (HT-10 pattern).",
        programs={
            "mksi_credit": _prog(
                "mksi_credit",
                [_basket("B_C_LO", {"const": 100 * M}, when_assumption="!A_FXNET"),
                 _basket("B_C_HI", {"const": 260 * M}, when_assumption="A_FXNET")],
                assumptions=[{"assumption_id": "A_FXNET", "default": False, "branches": [False, True]}]),
            "mksi_senior": _prog(
                "mksi_senior",
                [_basket("B_N_LO", {"const": 120 * M}, when_assumption="!A_GROWER"),
                 _basket("B_N_HI", {"const": 300 * M}, when_assumption="A_GROWER")],
                assumptions=[{"assumption_id": "A_GROWER", "default": False, "branches": [False, True]}]),
        },
        facts={},
        calls=[{"op": "stack", "include_spread": True}],
        expected={"spread_default_value": 100 * M, "spread_min_value": 100 * M,
                  "spread_max_value": 260 * M, "spread_total_spread": 160 * M,
                  "spread_exhaustive": True},
    ))

    # HT-13: same accession, two supplementals -> correct base indenture (selection)
    tasks.append(_task(
        id="v8t13_supplemental", ht="HT-13", kind="stack", mode="stack",
        ticker="TALO", stack_id="edgar-debt-stack-01",
        title="Ex-4.2 joinder belongs to the Feb-2024 indenture, not the 2026 one",
        question=("Accession 0001193125-26-398060 contains two supplementals filed the same day. The Second "
                  "Supplemental (Ex-4.2) adds Talos Ocho as guarantor and recites the indenture dated "
                  "February 7, 2024. That indenture's Aggregate Special Cap is 20% of EBITDA (§1.01) feeding "
                  "the §4.04 restricted-payments basket. With EBITDA=$500M, what is that basket's capacity "
                  "under the CORRECT indenture, and is a $90M restricted payment permitted?"),
        anchors=[("TALO", "supplemental_indenture"), ("TALO", "senior_notes_indenture")],
        cues=["Talos Ocho", "February 7, 2024", "Aggregate Special Cap"],
        fallback=("Ex-4.2 recital: indenture dated February 7, 2024 (as amended by first supplemental Mar 4, 2026); "
                  "Aggregate Special Cap = 20% of EBITDA."),
        programs={
            "talo_2024_notes": _prog(
                "talo_2024_notes",
                [_basket("B_RP_SPECIAL", {"op": "mul", "args": [{"const": 0.20}, {"field": "ebitda"}]},
                         mode="post_cap")],
                instrument_meta={"label": "Feb 7 2024 indenture (First Supp. Mar 4 2026)",
                                 "doc_id": "d759598dex41"}),
            "talo_2026_notes": _prog(
                "talo_2026_notes", [_basket("B_RP_2026", {"const": 80 * M})],
                instrument_meta={"label": "Jul 13 2026 indenture (First Supp. Sep 22 2026)",
                                 "doc_id": "talo-ex4_1"}),
        },
        facts={"ebitda": 500 * M},
        calls=[{"op": "stack", "program_ids": ["talo_2024_notes"], "target_amount": 90 * M}],
        expected={"stack_max_capacity": 100 * M, "binding_instrument_id": "talo_2024_notes",
                  "binding_basket_id": "B_RP_SPECIAL", "target_feasible": True},
    ))

    # HT-14: converts Art.10 vs senior Art.9 (consent selection, MKSI)
    tasks.append(_task(
        id="v8t14_converts_vs_senior", ht="HT-14", kind="consent", mode="consent",
        ticker="MKSI", stack_id="edgar-debt-stack-03",
        title="Maturity extension on the senior notes: Art. 9 sacred gate, not converts Art. 10",
        question=("MKSI has convertible notes (Art. 9 = Holders' Meetings; amendments in Art. 10 §§10.01-10.02) "
                  "and € senior notes due 2034 (Art. 9 = Amendment, Supplement and Waiver; §§4.11-4.14 live, "
                  "§§4.06-4.10 Reserved). A maturity extension is proposed on the SENIOR notes. Which program "
                  "governs, what is the required threshold, and which elevated gate applies?"),
        anchors=[("MKSI", "senior_notes_indenture"), ("MKSI", "convertible_indenture")],
        cues=["Section 9.02", "ARTICLE 10", "Section 10.02", "4.11"],
        fallback=("Senior Art. 9 §§9.01-9.02 amendment/supplement/waiver; converts Art. 9 holders' meetings, "
                  "Art. 10 §§10.01-10.02 supplemental indentures."),
        programs={
            "mksi_converts": _prog(
                "mksi_converts", [_basket("B_CONV", {"const": 500 * M})],
                governance_rules=[_gov_default("10.02", "Supplemental Indentures with Consent of Holders")],
                instrument_meta={"label": "Convertible notes: Art.9 meetings, Art.10 supplements"}),
            "mksi_senior": _prog(
                "mksi_senior", [_basket("B_SENIOR_LIEN", {"const": 600 * M})],
                governance_rules=[
                    _gov_default("9.02", "majority in principal amount (Art. 9)"),
                    {"rule_id": "G_SENIOR_PAY", "threshold_pct": 100.0,
                     "scope_tags": ["payment_terms", "maturity_extension"],
                     "section_id": "9.02", "verbatim": "sacred: maturity/payment terms need each holder"}],
                instrument_meta={"label": "Senior 2034: Art.9 amendments, §§4.11-4.14 live"}),
        },
        facts={},
        calls=[{"op": "consent",
                "proposed_changes": [{"program_id": "mksi_senior", "kind": "maturity_extension",
                                      "tags": ["maturity_extension", "payment_terms"]}]}],
        expected={"max_threshold_pct": 100.0, "required::mksi_senior": 100.0,
                  "elevated_rule_ids": ["G_SENIOR_PAY"]},
    ))

    # HT-15: officers-certificate series, finance-sub issuer (stack selection, LYB)
    tasks.append(_task(
        id="v8t15_officers_cert", ht="HT-15", kind="stack", mode="stack",
        ticker="LYB", stack_id="edgar-debt-stack-04",
        title="$750M 2034 series lives in an Officer's Certificate, issuer is the finance sub",
        question=("LYB's $750M 5.500% Guaranteed Notes due 2034: there is no series supplemental indenture — "
                  "terms are set by an Officer's Certificate under base §2.01, issuer LYB International "
                  "Finance III, LLC, guarantor LyondellBasell Industries N.V. Under the CORRECT series "
                  "instrument, what is the series principal capacity and which program binds? Is $700M within it?"),
        anchors=[("LYB", "officers_certificate"), ("LYB", "base_indenture")],
        cues=["5.500%", "$750,000,000", "International Finance III", "Section 4.07"],
        fallback=("Officer's Certificate Feb 28, 2024 under Oct 10, 2019 indenture: LYB International Finance III, "
                  "LLC issuer, LyondellBasell Industries N.V. guarantor, $750M 5.500% due 2034."),
        programs={
            "lyb_base_notes": _prog(
                "lyb_base_notes", [_basket("B_LIEN_BASE", {"const": 100 * M})],
                instrument_meta={"label": "2019 base indenture §4.07 liens"}),
            "lyb_series_2034": _prog(
                "lyb_series_2034", [_basket("B_SERIES", {"const": 750 * M})],
                instrument_meta={"label": "Officer's Cert series: LYB Intl Finance III issuer"}),
        },
        facts={},
        calls=[{"op": "stack", "program_ids": ["lyb_series_2034"], "target_amount": 700 * M}],
        expected={"stack_max_capacity": 750 * M, "binding_instrument_id": "lyb_series_2034",
                  "binding_basket_id": "B_SERIES", "target_feasible": True},
    ))

    # HT-16: EQT supplemental covenants, base amendment mechanics (consent)
    tasks.append(_task(
        id="v8t16_eqt_split", ht="HT-16", kind="consent", mode="consent",
        ticker="EQT", stack_id="edgar-debt-stack-02",
        title="Lien covenant in the 17th Supplemental; amendment gate in the 2008 base",
        question=("EQT's Jan-2024 notes live under a Seventeenth Supplemental whose Art. 2 carries the liens "
                  "covenant (§2.10), sale-leaseback (§2.11) and defaults (§2.13) — but no amendment article: "
                  "amendment mechanics are governed by the Mar-18-2008 base indenture (Art. VI covenants, "
                  "Art. IX meetings/amendments). A lien release on the supplemental §2.10 basket is proposed. "
                  "What threshold applies and which gate controls?"),
        anchors=[("EQT", "supplemental_indenture"), ("EQT", "base_indenture")],
        cues=["Section 2.10", "Section 2.13", "ARTICLE VI", "ARTICLE IX"],
        fallback=("17th Supplemental Art. 2 §§2.10 liens / 2.11 sale-leaseback / 2.13 defaults; 2008 base "
                  "Art. VI particular covenants governs amendments (scenario sacred lien-release gate)."),
        programs={
            "eqt_notes_2034": _prog(
                "eqt_notes_2034", [_basket("B_LIEN_SUPP", {"const": 200 * M})],
                governance_rules=[
                    _gov_default("Base Art. IX", "2008 base indenture amendment mechanics (majority)"),
                    {"rule_id": "G_BASE_LIEN", "threshold_pct": 100.0, "scope_tags": ["lien_release"],
                     "target_ids": ["B_LIEN_SUPP"], "section_id": "Base Art. IX",
                     "verbatim": "lien release under Supp. §2.10: base sacred gate requires each holder"}],
                instrument_meta={"label": "17th Supp. covenants + 2008 base amendments"}),
        },
        facts={},
        calls=[{"op": "consent",
                "proposed_changes": [{"program_id": "eqt_notes_2034", "kind": "lien_release",
                                      "target_id": "B_LIEN_SUPP", "tags": ["lien_release"]}]}],
        expected={"max_threshold_pct": 100.0, "required::eqt_notes_2034": 100.0,
                  "elevated_rule_ids": ["G_BASE_LIEN"]},
    ))
    return tasks


# ---------------------------------------------------------------------------
# Canonical execution + extraction (deterministic replay = oracle executor)
# ---------------------------------------------------------------------------

def _state_dict(task):
    from qleric.state import IssuerState

    return IssuerState.from_dict({
        "schema_version": "7.1", "programs": task["programs"], "facts": task["facts"]}).to_dict()


def _timed_mcp(state, args):
    t0 = time.perf_counter()
    res = mcp_call("solve", {"state": state, **args})
    sol = res.get("solution") if isinstance(res, dict) else None
    out = sol if isinstance(sol, dict) else res
    return out, (time.perf_counter() - t0) * 1000.0


def _execute(task, call_args):
    """Run stress calls via qleric MCP; returns (outputs, total_ms)."""
    state = _state_dict(task)
    outputs, total_ms = [], 0.0
    for args in call_args:
        out, ms = _timed_mcp(state, args)
        outputs.append(out if isinstance(out, dict) else {})
        total_ms += ms
    return outputs, total_ms


def _extract_answer(task, outputs):
    """Project MCP outputs onto the graded answer fields for this task."""
    mode = task["mode"]
    ans: dict[str, Any] = {}
    if not outputs:
        return ans
    first = outputs[0]
    if mode in ("stack", "delta_programs"):
        ans["stack_max_capacity"] = first.get("stack_max_capacity")
        ans["binding_instrument_id"] = first.get("binding_instrument_id")
        ans["binding_basket_id"] = first.get("binding_basket_id")
        ans["target_feasible"] = first.get("target_feasible")
        per = first.get("per_instrument") or {}
        for pid, entry in per.items():
            if isinstance(entry, dict):
                ans[f"capacity::{pid}"] = entry.get("capacity")
        if mode == "delta_programs":
            for extra in outputs[1:]:  # planner may split before/after into two calls
                for pid, entry in (extra.get("per_instrument") or {}).items():
                    if isinstance(entry, dict):
                        ans[f"capacity::{pid}"] = entry.get("capacity")
            before = ans.get(f"capacity::{task['before_pid']}")
            after = ans.get(f"capacity::{task['after_pid']}")
            ans["delta_usd"] = (float(after) - float(before)
                                if isinstance(before, (int, float)) and isinstance(after, (int, float)) else None)
    elif mode == "delta_calls":
        ans["capacity_before"] = first.get("stack_max_capacity")
        ans["capacity_after"] = outputs[-1].get("stack_max_capacity")
        ans["binding_instrument_id"] = outputs[-1].get("binding_instrument_id")
        b, a = ans["capacity_before"], ans["capacity_after"]
        ans["delta_usd"] = float(a) - float(b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
    elif mode == "consent":
        ans["max_threshold_pct"] = first.get("max_threshold_pct")
        for pid, slot in (first.get("per_instrument") or {}).items():
            if isinstance(slot, dict):
                ans[f"required::{pid}"] = slot.get("required_threshold_pct")
        ans["elevated_rule_ids"] = sorted({str(g.get("rule_id"))
                                           for g in first.get("elevated_gates") or []
                                           if isinstance(g, dict) and g.get("rule_id")})
    elif mode == "cascade":
        cas = first.get("cascade") or {}
        ans["baseline_breached"] = sorted(str(x) for x in cas.get("baseline_breached") or [])
        ans["breached_programs"] = sorted(str(x) for x in cas.get("breached_programs") or [])
        for pid, day in (cas.get("accelerated_programs") or {}).items():
            ans[f"accelerated::{pid}"] = day
        ans["trace_trigger_ids"] = [str(t.get("trigger_id")) for t in cas.get("trace") or []
                                    if isinstance(t, dict)]
        ans["trace_days"] = [t.get("day") for t in cas.get("trace") or [] if isinstance(t, dict)]
    elif mode == "spread":
        spread = first.get("stack_spread") or {}
        ans["spread_default_value"] = spread.get("default_value")
        ans["spread_min_value"] = spread.get("min_value")
        ans["spread_max_value"] = spread.get("max_value")
        ans["spread_total_spread"] = spread.get("total_spread")
        ans["spread_exhaustive"] = spread.get("exhaustive")
    elif mode == "amend":
        ans["verified"] = first.get("verified")
        ans["feasible"] = first.get("feasible")
        ans["new_stack_capacity"] = first.get("new_stack_capacity")
        ans["max_threshold_pct"] = first.get("max_threshold_pct")
        edits = [e for e in first.get("edits") or [] if isinstance(e, dict)]
        ans["edits_kinds"] = sorted(str(e.get("kind")) for e in edits)
        for e in edits:
            ans[f"edit_new::{e.get('program_id')}::{e.get('target_id')}"] = e.get("new_value")
    return ans


def _answer_get(ans, key):
    if key in ans:
        return ans[key]
    # Raw-arm aliases (capacity_usd etc. land under canonical names first).
    if key == "stack_max_capacity":
        return ans.get("capacity_usd", ans.get("max_capacity_usd"))
    if key == "new_stack_capacity":
        return ans.get("stack_max_capacity", ans.get("capacity_usd"))
    if key.startswith("required::"):
        by_prog = ans.get("required_threshold_pct_by_program") or {}
        return by_prog.get(key.split("::", 1)[1]) if isinstance(by_prog, dict) else None
    if key.startswith("capacity::"):
        by_prog = ans.get("capacity_by_program") or {}
        return by_prog.get(key.split("::", 1)[1]) if isinstance(by_prog, dict) else None
    if key.startswith("accelerated::"):
        accel = ans.get("accelerated_programs") or {}
        return accel.get(key.split("::", 1)[1]) if isinstance(accel, dict) else None
    if key.startswith("edit_new::"):
        for e in ans.get("edits") or []:
            if isinstance(e, dict) and f"edit_new::{e.get('program_id')}::{e.get('target_id')}" == key:
                return e.get("new_value", e.get("new"))
        return None
    if key == "spread_total_spread":
        return ans.get("interpretation_spread_usd")
    return None


def _close(a, b):
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        return a == b
    if a is None or isinstance(a, bool):
        return False
    try:
        fa = float(a)
    except (TypeError, ValueError):
        return False
    return abs(fa - float(b)) <= max(ABS_TOL, abs(float(b)) * REL_TOL)


def _grade(task, ans):
    failures = []
    for key, want in task["expected"].items():
        got = _answer_get(ans, key)
        if isinstance(want, list):
            ok = [str(x) for x in (got or [])] == [str(x) for x in want] if not key.endswith("_ids") else \
                sorted(str(x) for x in (got or [])) == sorted(str(x) for x in want)
            if key == "trace_trigger_ids":
                ok = list(got or []) == list(want)
        elif isinstance(want, dict):
            ok = got == want
        else:
            ok = _close(got, want)
        if not ok:
            failures.append(f"{key}: got={got!r} want={want!r}")
    return failures


def _answer_fabrications(task, ans):
    """Ungrounded ids cited by an answer (replay must be 0)."""
    pids = set(task["programs"])
    bids = {str(b.get("basket_id")) for raw in task["programs"].values()
            for b in (raw.get("baskets") or []) if isinstance(b, dict)}
    fab = 0
    binding = ans.get("binding_instrument_id")
    if binding is not None and binding not in pids:
        fab += 1
    bb = ans.get("binding_basket_id")
    if bb is not None and bb not in bids:
        fab += 1
    for key in ans:
        if key.startswith(("required::", "capacity::", "accelerated::")):
            if key.split("::", 1)[1] not in pids:
                fab += 1
    return fab


# ---------------------------------------------------------------------------
# Live arms
# ---------------------------------------------------------------------------

def _cache() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))


def _doc_path(ticker, role):
    man = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json").read_text(encoding="utf-8"))
    for stack in man.get("debt_stacks") or []:
        if str(stack["issuer"].get("ticker") or "") != ticker:
            continue
        for d in stack["documents"]:
            if d["role"] == role:
                parts = str(d["url"]).split("/Archives/edgar/data/")[-1].split("/")
                return _cache() / "_".join(parts[-2:])
    return None


def _extract_excerpts(task, budget=26000):
    """Raw filing windows around the task cues (Arm A only)."""
    from qleric import parse

    parts = []
    per_doc = max(4000, budget // max(1, len(task["anchors"])))
    for ticker, role in task["anchors"]:
        path = _doc_path(ticker, role)
        header = f"=== {ticker} {role} ({path.name if path else 'missing'}) ==="
        if path is None or not path.is_file():
            parts.append(header + "\n[cache file absent; anchor summary follows]\n" + task["fallback"])
            continue
        try:
            doc = parse(path.read_bytes(), "html")
            text = "\n".join(" ".join((p.text or "").split()) for p in doc.pages)
        except Exception:
            parts.append(header + "\n" + task["fallback"])
            continue
        windows = []
        for cue in task["cues"]:
            idx = text.lower().find(cue.lower())
            if idx >= 0:
                windows.append(text[max(0, idx - 500): idx + 1400])
        body = "\n...\n".join(windows) if windows else text[:per_doc]
        parts.append(header + "\n" + body[:per_doc])
    parts.append("=== ANCHOR SUMMARY ===\n" + task["fallback"])
    return "\n\n".join(parts)[:budget + 4000]


_RAW_SCHEMA = ('{"stack_max_capacity": null, "binding_instrument_id": null, '
               '"binding_basket_id": null, "target_feasible": null, '
               '"capacity_by_program": {}, "delta_usd": null, "capacity_before": null, '
               '"capacity_after": null, "max_threshold_pct": null, '
               '"required_threshold_pct_by_program": {}, "elevated_rule_ids": [], '
               '"baseline_breached": [], "breached_programs": [], "accelerated_programs": {}, '
               '"trace_trigger_ids": [], "trace_days": [], "spread_min_value": null, '
               '"spread_max_value": null, "spread_total_spread": null, "spread_exhaustive": null, '
               '"verified": null, "new_stack_capacity": null, "edits": [{"kind": null, '
               '"program_id": null, "target_id": null, "new_value": null}]}')


def _id_glossary(task):
    """Canonical ID glossary shown identically to Arm A and the planner arms.

    Program/basket/rule/trigger/assumption/window IDs (plus facts) are
    supplied to every arm, so grading tests reasoning & calculation,
    never guessing fixture slugs.
    """
    lines = ["Canonical IDs (use exactly these strings for program/basket/rule/trigger fields):"]
    for pid, raw in task["programs"].items():
        meta = raw.get("instrument_meta") or {}
        baskets = [str(b.get("basket_id")) for b in (raw.get("baskets") or [])
                   if isinstance(b, dict) and b.get("basket_id")]
        rules = [str(r.get("rule_id")) for r in (raw.get("governance_rules") or [])
                 if isinstance(r, dict) and r.get("rule_id")]
        assumptions = [str(a.get("assumption_id")) for a in (raw.get("assumptions") or [])
                       if isinstance(a, dict) and a.get("assumption_id")]
        windows = [str(w.get("window_id")) for w in (raw.get("temporal_windows") or [])
                   if isinstance(w, dict) and w.get("window_id")]
        derived = [str(d.get("name")) for d in (raw.get("derived_fields") or [])
                   if isinstance(d, dict) and d.get("name")]
        triggers = [f"{t.get('trigger_id')}({t.get('source_program_id')} on {t.get('on_event')} -> {t.get('effect')})"
                    for t in (raw.get("cross_triggers") or [])
                    if isinstance(t, dict) and t.get("trigger_id")]
        parts = [f"- program_id={pid}"]
        if meta.get("label"):
            parts.append(f"label={meta['label']}")
        parts.append(f"basket_ids={baskets}")
        if rules:
            parts.append(f"rule_ids={rules}")
        if assumptions:
            parts.append(f"assumption_ids={assumptions}")
        if windows:
            parts.append(f"window_ids={windows}")
        if derived:
            parts.append(f"derived_fields={derived}")
        if triggers:
            parts.append(f"cross_triggers={triggers}")
        lines.append("; ".join(parts))
    facts = task.get("facts") or {}
    if facts:
        lines.append(f"Facts: {json.dumps(facts, default=str)}")
    return "\n".join(lines)


def _run_arm_a(task, model):
    from qleric.lm import chat

    system = ("You are a senior leveraged-finance credit analyst reading raw SEC filings. "
              "Answer strictly in valid JSON matching the schema, exact USD full dollars. "
              "Capacities across instruments are never summed: the lawful maximum is the minimum "
              "binding capacity. Use exactly the canonical IDs from the glossary; never invent "
              "a clause, threshold or program not in the excerpts.")
    user = (_extract_excerpts(task) + f"\n\n{_id_glossary(task)}\n"
            f"\nQUESTION ({task['id']}): {task['question']}\n"
            f"Answer schema: {_RAW_SCHEMA}")
    t0 = time.perf_counter()
    with track_costs() as ct:
        try:
            ans = chat(system, user, _RAW_SCHEMA, model=model, timeout=90)
            if not isinstance(ans, dict):
                ans = {}
        except Exception as exc:
            ans = {"_error": f"{type(exc).__name__}: {exc}"}
    return {"answer": ans, "cost_usd": float(ct.snapshot().get("cost_usd") or 0.0),
            "wall_s": round(time.perf_counter() - t0, 3)}


_PLAN_PROMPT_OPS = (
    "Available ops (stress via qleric mcp, state held by executor):\n"
    "  stack: {op:'stack', program_ids?:[pid...], target_amount?:number, include_spread?:bool, "
    "assumptions?:{aid:bool}, items?:[{item_id,basket_id,amount}]}\n"
    "  consent: {op:'consent', proposed_changes:[{program_id,kind,target_id?,tags:[...]}], assumptions?:{...}}\n"
    "  amend: {op:'amend', target_amount:number, min_headroom?:number, protected_invariants?:[...]}\n"
    "Op choice: capacity/binding questions -> stack (include_spread:true only for min/max spread questions; "
    "items only for breach-cascade questions). Consent/threshold questions -> consent: kind and tags must use "
    "the exact scope words payment_terms, maturity_extension, tier_subordination, lien_release, cap_edit; "
    "assumptions {aid:bool} for any carve-out named in the question. Synthesize/propose the minimal edits that "
    "unlock or fix a blocked transaction -> op MUST be 'amend' (stack only diagnoses; it cannot synthesize edits). "
    "For amend, target_amount is the transaction amount alone; min_headroom is separate extra headroom on top — "
    "never add the headroom into target_amount.\n"
    "All amounts in FULL dollars ($880M = 880000000, never 880). Never emit 0 placeholders; omit optional fields. "
    "protected_invariants: NEVER emit them (not even algebra objects); the requester owns caller invariants and "
    "the executor supplies them. Omit the field entirely.\n"
    "Emit ONLY the calls needed to answer (1 call, or 2 stack calls for before/after deltas). "
    "Use only program_ids / basket_ids / assumption ids listed. Do NOT compute numbers yourself."
)


def _plan_fabrications(task, plan):
    pids = set(task["programs"])
    bids = {str(b.get("basket_id")) for raw in task["programs"].values()
            for b in (raw.get("baskets") or []) if isinstance(b, dict)}
    rids = {str(r.get("rule_id")) for raw in task["programs"].values()
            for r in (raw.get("governance_rules") or []) if isinstance(r, dict) and r.get("rule_id")}
    valid_targets = bids | rids
    canon_targets = {float(c["target_amount"]) for c in task["calls"] if isinstance(c.get("target_amount"), (int, float))}
    fab = 0
    if not isinstance(plan, list):
        return 1
    for call in plan:
        if not isinstance(call, dict):
            fab += 1
            continue
        if call.get("op") not in ("stack", "consent", "amend"):
            fab += 1
        for pid in call.get("program_ids") or []:
            if str(pid) not in pids:
                fab += 1
        for ch in call.get("proposed_changes") or []:
            if isinstance(ch, dict):
                if str(ch.get("program_id") or "") not in pids:
                    fab += 1
                tid = ch.get("target_id")
                if tid is not None and str(tid) != "" and str(tid) not in valid_targets:
                    fab += 1
        ta = call.get("target_amount")
        if isinstance(ta, (int, float)) and float(ta) != 0.0 and canon_targets and \
                all(abs(float(ta) - c) > max(ABS_TOL, abs(c) * REL_TOL) for c in canon_targets):
            fab += 1
    return fab


def _valid_invariants(value):
    if not isinstance(value, list):
        return False
    for item in value:
        if isinstance(item, Mapping) and ("expr" in item or "expression" in item
                                          or "op" in item or "const" in item or "field" in item):
            continue
        if isinstance(item, str) and item and " " not in item:
            continue
        return False
    return True


def _executor_protected_invariants(task):
    """Caller-policy protected invariants: executor context, never planner-emitted.

    The planner is instructed to emit none; the requester owns them, so
    the executor supplies the task's policy invariants on amend calls.
    This is the sole injection beyond executor-held state — task calls
    are never merged as fallbacks for planner omissions.
    """
    for call in task["calls"]:
        if isinstance(call, dict) and call.get("protected_invariants") is not None:
            return copy.deepcopy(call["protected_invariants"])
    return None


def _normalize_plan(task, plan):
    """Execute only what the planner actually emitted — no oracle backfilling.

    Empty/non-list plans and non-dict entries execute nothing (grading
    fails honestly). Omitted keys stay omitted: include_spread,
    assumptions, items, proposed_changes, target_amount and
    min_headroom are never filled from the canonical calls. Shape
    validation only: zero target_amount counts as omission, and
    free-text protected invariants (not algebra shapes) are dropped.
    State is injected by the executor in ``_execute``; protected
    invariants on amend calls come from executor context (see
    ``_executor_protected_invariants``).
    """
    if not isinstance(plan, list):
        return []
    executor_invariants = _executor_protected_invariants(task)
    out = []
    for call in plan[:4]:
        if not isinstance(call, dict):
            continue
        cleaned: dict[str, Any] = {}
        for key in ("op", "program_ids", "target_amount", "include_spread", "assumptions",
                    "items", "proposed_changes", "min_headroom", "protected_invariants",
                    "valid_as_of", "objective_scope", "objective_tier"):
            if key not in call or call[key] is None:
                continue
            if key == "target_amount" and isinstance(call[key], (int, float)) and float(call[key]) == 0.0:
                continue
            if key == "protected_invariants" and not _valid_invariants(call[key]):
                continue
            cleaned[key] = call[key]
        if cleaned.get("op") == "amend" and executor_invariants is not None:
            cleaned["protected_invariants"] = copy.deepcopy(executor_invariants)
        out.append(cleaned)
    return out


def _compact_tool_summary(outputs):
    """Compact MCP tool result returned to the agent on multi-turn loops."""
    keep = ("ok", "op", "program_ids", "errors", "hint", "stack_max_capacity",
            "binding_instrument_id", "binding_basket_id", "target_feasible",
            "shortfall_by_instrument", "max_threshold_pct", "verified",
            "edit_count", "new_stack_capacity")
    out = []
    for idx, res in enumerate(outputs or ()):
        if not isinstance(res, dict):
            continue
        row = {"call_index": idx, **{k: res.get(k) for k in keep if k in res}}
        if isinstance(res.get("cascade"), dict):
            row["cascade"] = {k: res["cascade"].get(k)
                              for k in ("baseline_breached", "breached_programs", "accelerated_programs")}
        if isinstance(res.get("stack_spread"), dict):
            row["stack_spread"] = {k: res["stack_spread"].get(k)
                                   for k in ("min_value", "max_value", "total_spread")}
        out.append(row)
    return out


def _run_planner_arm(task, model, *, max_turns: int = 1):
    from qleric.lm import chat
    from qleric.mcp import TOOLS

    solve_tool = next((t for t in TOOLS if t.get("name") == "solve"), None)
    mcp_lines = [ln for ln in str((solve_tool or {}).get("description") or "").splitlines()
                 if any(k in ln for k in ("stack", "consent", "amend"))]
    mcp_block = ("MCP solve schema:\n" + "\n".join(mcp_lines) + "\n\n") if mcp_lines else ""
    system = ("You are an agent driving qleric mcp tools. Emit a compact stress call plan as JSON. "
              "Do NOT do arithmetic yourself; qleric computes every number.")
    user = (f"QUESTION ({task['id']}): {task['question']}\n\nPrograms:\n" + _id_glossary(task)
            + f"\n\n{mcp_block}{_PLAN_PROMPT_OPS}\n"
            'Return JSON: {"calls": [{"op": "stack|consent|amend", "program_ids": ["..."]}]}')
    schema = '{"calls": [{"op": "stack|consent|amend", "program_ids": ["..."]}]}'
    review_schema = '{"done": true} OR {"calls": [{"op": "stack|consent|amend", "program_ids": ["..."]}]}'
    t0 = time.perf_counter()
    turns_used = 0
    history: list[dict[str, str]] = []
    plan: Any = None
    outputs: list[dict[str, Any]] = []
    ms = 0.0
    fab = 0
    cur_user = user
    cur_schema = schema
    with track_costs() as ct:
        for turn in range(max(1, int(max_turns))):
            turns_used += 1
            try:
                resp = chat(system, cur_user, cur_schema, model=model, timeout=45,
                            history=(history or None))
            except Exception:
                resp = None
            if turn > 0 and isinstance(resp, dict) and resp.get("done") is True and not resp.get("calls"):
                break
            new_plan = resp.get("calls") if isinstance(resp, dict) else None
            if turn > 0 and not isinstance(new_plan, list):
                break
            plan = new_plan
            fab = _plan_fabrications(task, plan)
            calls = _normalize_plan(task, plan)
            outputs, ms = _execute(task, calls)
            if turns_used >= max(1, int(max_turns)):
                break
            history.append({"role": "user", "content": cur_user})
            history.append({"role": "assistant", "content": json.dumps({"calls": plan}, default=str)})
            summary = _compact_tool_summary(outputs)
            cur_user = (
                "MCP tool output:\n" + json.dumps(summary, default=str)
                + "\nIf the output has any errors/hints OR missed a required argument from the question "
                "(e.g., items for a breach cascade, proposed_changes for consent, include_spread for spread, "
                "min_headroom for amend, or a second call for a before/after delta), emit the corrected "
                "complete call list as {\"calls\": [...]}. Otherwise return {\"done\": true}.")
            cur_schema = review_schema
    cost = float(ct.snapshot().get("cost_usd") or 0.0)
    return {"answer": _extract_answer(task, outputs), "plan": plan, "fab": fab,
            "turns": turns_used, "solve_ms": ms, "cost_usd": cost,
            "wall_s": round(time.perf_counter() - t0, 3)}


def _write_report(rows, summary):
    out_dir = ROOT / "artifacts" / "v8_stack"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v8_stack_results.json").write_text(
        json.dumps({"summary": summary, "tasks": rows}, indent=2, default=str), encoding="utf-8")
    lines = ["# v8 Stack Frontier Eval (live)", "",
             f"- Tasks: {summary['n']} | Raw Flagship acc: {summary.get('arm_a_acc')} | "
             f"MCP Flagship acc: {summary.get('arm_b_acc')} | MCP Small acc: {summary.get('arm_c_acc')}",
             f"- Fabrications (MCP plans): {summary.get('mcp_fab')} | Median MCP solve: "
             f"{summary.get('mcp_median_ms')}ms | Costs: A=${summary.get('arm_a_cost_usd')} "
             f"B=${summary.get('arm_b_cost_usd')} C=${summary.get('arm_c_cost_usd')}", "",
             "| Task | HT | Raw | MCP-F | MCP-S | Fab |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['ht']} | {r.get('arm_a')} | {r.get('arm_b')} | "
                     f"{r.get('arm_c')} | {r.get('fab')} |")
    (out_dir / "V8_STACK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="v8 Slice 5 frontier stack eval")
    ap.add_argument("--live", action="store_true", help="live Raw vs qleric mcp arms")
    ap.add_argument("--arm", choices=["A", "B", "C", "AB", "AC", "BC", "all"], default="all",
                    help="live arm(s): A raw flagship, B flagship+mcp, C small+mcp")
    ap.add_argument("--model", default=None, help="flagship model override")
    ap.add_argument("--model-small", default=None, help="small model override")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks")
    ap.add_argument("--only", default="", help="comma-separated task ids")
    ap.add_argument("--max-cost-usd", type=float, default=5.0)
    ap.add_argument("--agent-loop", action="store_true",
                    help="allow up to 3 tool-call turns using MCP error hints (real MCP client loop)")
    ap.add_argument("--write-report", action="store_true", help="write artifacts/v8_stack/* (live)")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass

    tasks = _tasks()
    only = {x.strip() for x in str(args.only or "").split(",") if x.strip()}
    if only:
        tasks = [t for t in tasks if t["id"] in only]
    elif args.limit > 0:
        tasks = tasks[: args.limit]

    if not args.live:
        if tasks:  # warm solver caches so timings are steady-state local solves
            _execute(tasks[0], [dict(tasks[0]["calls"][0])])
        passed, fab_total, times = 0, 0, []
        for task in tasks:
            outputs, ms = _execute(task, [dict(c) for c in task["calls"]])
            ans = _extract_answer(task, outputs)
            failures = _grade(task, ans)
            fab = _answer_fabrications(task, ans)
            ok = not failures and fab == 0
            passed += int(ok)
            fab_total += fab
            times.append(ms)
            print(f"[{'PASS' if ok else 'FAIL'}] {task['id']:<26} ({task['ht']}) "
                  f"{ms:6.2f}ms" + ("" if ok else f"  {'; '.join(failures)}"))
        n = len(tasks)
        acc = passed / n if n else 0.0
        med = statistics.median(times) if times else 0.0
        verdict = n >= 10 and acc == 1.0 and fab_total == 0 and med < 15.0
        print(f"\nV8_STACK_SUITE ($0 replay): n={n} ok={passed} acc={acc:.4f} fab={fab_total} "
              f"median_ms={med:.3f} max_ms={max(times) if times else 0:.3f}")
        print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
        return 0 if verdict else 1

    from qleric.lm import DEFAULT_BIG_MODEL, DEFAULT_MODEL, has_key

    big = args.model or DEFAULT_BIG_MODEL
    small = args.model_small or DEFAULT_MODEL
    arms = {"A": args.arm in ("A", "AB", "AC", "all"),
            "B": args.arm in ("B", "AB", "BC", "all"),
            "C": args.arm in ("C", "AC", "BC", "all")}
    if not has_key():
        print("VERDICT: FAIL (--live but no provider API key configured)")
        return 1
    max_turns = 3 if args.agent_loop else 1
    print(f"V8_STACK --live: big={big} small={small} arms={args.arm} tasks={len(tasks)} max_turns={max_turns}", flush=True)
    rows: list[dict[str, Any]] = []
    agg = {k: {"passed": 0, "n": 0, "cost": 0.0} for k in ("A", "B", "C")}
    mcp_fab, mcp_ms = 0, []
    spent = 0.0
    for task in tasks:
        if spent >= float(args.max_cost_usd):
            print(f"STOP: reached --max-cost-usd ${args.max_cost_usd:.2f} (spent ${spent:.4f})", flush=True)
            break
        row: dict[str, Any] = {"id": task["id"], "ht": task["ht"], "ticker": task["ticker"]}
        for arm, model in (("A", big), ("B", big), ("C", small)):
            if not arms[arm]:
                continue
            try:
                res = (_run_arm_a(task, model) if arm == "A"
                       else _run_planner_arm(task, model, max_turns=max_turns))
            except Exception as exc:  # planner/executor crash = failed arm, never abort suite
                res = {"answer": {}, "cost_usd": 0.0, "fab": 1, "solve_ms": 0.0,
                       "error": f"{type(exc).__name__}: {exc}"}
            spent += float(res["cost_usd"])
            agg[arm]["cost"] += float(res["cost_usd"])
            agg[arm]["n"] += 1
            ok = not _grade(task, res["answer"])
            agg[arm]["passed"] += int(ok)
            row[f"arm_{arm.lower()}"] = "PASS" if ok else "FAIL"
            if arm in ("B", "C"):
                mcp_fab += int(res.get("fab") or 0)
                mcp_ms.append(float(res.get("solve_ms") or 0.0))
                row["fab"] = int(res.get("fab") or 0)
        rows.append(row)
        print(f"  {task['id']:<26} " + " ".join(f"{k}={row.get(f'arm_{k.lower()}', '-')}"
                                                for k in ("A", "B", "C")), flush=True)
    summary: dict[str, Any] = {"n": len(rows), "mcp_fab": mcp_fab,
                               "mcp_median_ms": round(statistics.median(mcp_ms), 3) if mcp_ms else None,
                               "arm_a_cost_usd": round(agg["A"]["cost"], 6),
                               "arm_b_cost_usd": round(agg["B"]["cost"], 6),
                               "arm_c_cost_usd": round(agg["C"]["cost"], 6)}
    for arm in ("A", "B", "C"):
        if agg[arm]["n"]:
            summary[f"arm_{arm.lower()}_acc"] = round(agg[arm]["passed"] / agg[arm]["n"], 4)
    if args.write_report:
        _write_report(rows, summary)
        print("Wrote artifacts/v8_stack/{V8_STACK_REPORT.md,v8_stack_results.json}")
    med = summary["mcp_median_ms"] or 0.0
    ok_live = bool(rows)
    for arm in ("B", "C"):
        if arms[arm] and agg[arm]["n"]:
            ok_live = ok_live and summary.get(f"arm_{arm.lower()}_acc", 0) >= 0.95
    if arms["B"] and arms["A"] and agg["A"]["n"] and agg["B"]["n"]:
        ok_live = ok_live and summary.get("arm_b_acc", 0) > summary.get("arm_a_acc", 0)
    if arms["B"] or arms["C"]:
        ok_live = ok_live and mcp_fab == 0 and med < 15.0
    print(f"\nV8_STACK (--live): raw_acc={summary.get('arm_a_acc')} mcp_big_acc={summary.get('arm_b_acc')} "
          f"mcp_small_acc={summary.get('arm_c_acc')} fab={mcp_fab} median_ms={med} spent=${spent:.4f}")
    print(f"VERDICT: {'PASS' if ok_live else 'FAIL'}")
    return 0 if ok_live else 1


if __name__ == "__main__":
    raise SystemExit(main())
