"""Leg 42 agent-5 independent countercheck (solve.py 42.1 landed surface).

Oracles are derived from the hard exit criteria, not from solve.py's own
reporting: verdicts/cliffs are cross-checked against evaluate_program.

- bare numeric item_override must inherit the base item amount's kind/
  currency (as fact overrides do) instead of producing NEEDS_REVIEW;
- temporal cliffs must land exactly on waiver start (valid_from) and
  snap-back day (valid_to + 1), and on filed_as_of;
- 1-D sweep frontier must bracket the cap crossing.
"""
from __future__ import annotations

import pytest

from qleric.certify.logic import evaluate_program
from qleric.solve import (
    find_temporal_cliffs,
    sensitivity_sweep,
    simulate_program,
)

PRED = {"predicate_id": "p1",
        "statement": ("The general indebtedness basket permits incurrence up to "
                      "the operative cap when the leverage condition holds"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Indebtedness"],
        "deontic_scope": ["permission"],
        "as_of_date": "2025-06-01"}

FACTS = {"cap": {"value": "$25,000,000", "verbatim": "cap $25,000,000",
                 "grounded": True}}
ITEMS = [{"item_id": "i1", "amount": "$10,000,000", "basket_id": "B1"}]


def _prog(window=None):
    prog = {"program_id": "cc1", "predicate": dict(PRED), "base_rule": "DENY",
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "basket_id": "B1", "conditions": []}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "cap"}}],
            "conditions": [], "temporal_windows": []}
    if window:
        prog["temporal_windows"] = [window]
        prog["exceptions"][0]["temporal_window_id"] = "W1"
    return prog


def test_bare_item_override_inherits_money_kind():
    res = simulate_program(_prog(), FACTS, items=ITEMS,
                           item_overrides={"i1": 1_000_000})
    assert res["verdict"] == "COMPLIANT_CERTIFIED", res["trace"]["errors"]
    assert res["outcome"] == "ALLOW"


def test_bare_fact_override_inherits_and_currency_conflict_is_needs_review():
    # Ruling (contract §1/§2): type/currency conflicts return a
    # NEEDS_REVIEW-shaped dict with perturbation_errors; no raise, no eval.
    res = simulate_program(_prog(), FACTS, items=ITEMS,
                           overrides={"cap": 5_000_000})
    assert res["verdict"] == "BREACHED"
    bad = simulate_program(_prog(), FACTS, items=ITEMS,
                           overrides={"cap": "€30,000,000"})
    assert bad["verdict"] == "NEEDS_REVIEW"
    assert bad["trace"] is None and bad["outcome"] is None
    assert bad["perturbation_errors"], bad
    sweep = sensitivity_sweep(
        _prog(), FACTS, grid={"cap": ["€30,000,000", "$30,000,000"]},
        items=ITEMS)
    assert [p["verdict"] for p in sweep["points"]] == [
        "NEEDS_REVIEW", "COMPLIANT_CERTIFIED"]


def test_waiver_cliffs_exact_to_day():
    window = {"window_id": "W1", "field": "cap", "as_of": "2025-01-01",
              "valid_from": "2025-03-01", "valid_to": "2025-06-30"}
    res = find_temporal_cliffs(_prog(window), FACTS, items=ITEMS)
    assert [c["date"] for c in res["cliffs"]] == ["2025-03-01", "2025-07-01"]
    # independent day probes against evaluate_program
    expect = {"2025-02-28": "DENY", "2025-03-01": "ALLOW",
              "2025-06-30": "ALLOW", "2025-07-01": "DENY"}
    for day, outcome in expect.items():
        trace = evaluate_program(_prog(window), FACTS, items=ITEMS,
                                 valid_as_of=day, filed_as_of=day)
        assert trace.payload["outcome"] == outcome, day


def test_filed_as_of_cliff_exact():
    window = {"window_id": "W1", "field": "cap", "as_of": "2025-01-01",
              "filed_as_of": "2025-04-15"}
    res = find_temporal_cliffs(_prog(window), FACTS, items=ITEMS)
    assert [c["date"] for c in res["cliffs"]] == ["2025-04-15"]


def test_sweep_frontier_brackets_cap_crossing():
    sweep = sensitivity_sweep(
        _prog(), FACTS,
        grid={"cap": [5_000_000, 9_000_000, 10_000_000, 30_000_000]},
        items=ITEMS)
    verdicts = [p["verdict"] for p in sweep["points"]]
    assert verdicts == ["BREACHED", "BREACHED",
                        "COMPLIANT_CERTIFIED", "COMPLIANT_CERTIFIED"]
    assert len(sweep["frontier"]) == 1
    assert sweep["frontier"][0]["index"] == 2
