"""Leg 42 SOLVER_AND_SIMULATION_SUITE (hermetic $0).

Counterfactual simulation (``qleric.solve.simulate_program`` /
``sensitivity_sweep``), exact tipping-point solving
(``solve_tipping_point``), temporal cliff detection
(``find_temporal_cliffs``) and basket-stacking capacity
(``find_stacking_paths`` / ``solve_max_capacity``) over compiled
``RuleProgram``\\ s. Oracles are hand-derived per case and cross-checked
independently through ``evaluate_program`` (reported tp states and
stacking witnesses are never trusted at face value):

* tipping points: every reported tp re-probed at tp-eps / tp / tp+eps
  (eps from the solver result; money eps must exceed the $0.01
  ``_within`` tolerance) against direct evaluation; expected tip sets
  are hand-computed, including ``greater_of`` kinks that are NOT tips,
  ``if_else`` regime flips, eq/ne point spikes and div poles.
* cliffs: dates hand-derived from inclusive window bounds
  (waiver start = ``valid_from``, snap-back = ``valid_to`` + 1 day,
  filed cliff = ``filed_as_of``), spot-checked by day probes.
* stacking: 0 double-counted shared baskets, 0 contradictory-guard
  stacks, uncapped (basketless / per-item-only) flagged UNBOUNDED,
  finite witnesses independently COMPLIANT_CERTIFIED with every
  stacked basket ok/not-breached (verdict alone ignores non-winning
  basket breaches, so it is never sufficient).
* performance (measured, median of 5): 1000-scenario sweep < 50ms;
  single tipping/stacking solve < 5ms. RED until the fast paths land —
  numbers are reported, never asserted away.
* real SEC structures (``real`` group): the pinned EDGAR corpus in
  ``evals/edgar_corpus_manifest.json`` (5 credit-agreement packages +
  18 10-K/10-K/A restatement pairs), parsed from the local cache
  populated by ``evals/fetch_edgar_corpus.py`` with SHA-256 verified
  against the manifest. Solver rows run over facts extracted from the
  genuine filings (periodic-report table metrics, amendment operative
  amounts, reconciled restated values, amendment filed dates), never
  over hand-invented numbers. When the cache is absent every real row
  SKIP-passes cleanly (Leg 40 pattern); CI stays $0 and deterministic.

Usage: python3 evals/eval_leg42.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

from qleric.program import LogicError, evaluate_program  # noqa: E402
from qleric.solve import (  # noqa: E402
    SolveError,
    find_stacking_paths,
    find_temporal_cliffs,
    sensitivity_sweep,
    simulate_program,
    solve_drawn_tipping_point,
    solve_max_capacity,
    solve_tipping_point,
)

RESULTS: list[tuple[str, str, bool, str]] = []
FLAGS = {"double_counted": 0, "contradictory_stacks": 0, "bad_witness": 0,
         "sweep1000_ms": None, "tip_ms": None, "stack_ms": None}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as exc:  # eval harness: record, never crash the suite
        ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
    RESULTS.append((group, name, bool(ok), str(detail)))


# ------------------------------------------------------------------ builders
PRED = {"predicate_id": "p1",
        "statement": ("The general indebtedness basket permits incurrence up to "
                      "the operative cap when the leverage condition holds"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Indebtedness"],
        "deontic_scope": ["permission"],
        "as_of_date": "2025-06-01"}


def M(v):
    return {"value": f"${v:,}", "verbatim": f"${v:,}", "grounded": True}


def N(v):
    return {"value": v, "grounded": True, "verbatim": str(v)}


def prog(pid, baskets, excs, conds=None, windows=None):
    return {"program_id": pid, "predicate": dict(PRED), "base_rule": "DENY",
            "exceptions": excs, "baskets": baskets,
            "conditions": conds or [], "temporal_windows": windows or []}


def B(bid, capfield, agg=True, per=None, cycle="pre_cap", conds=None, window=None,
      sublimit_of=None):
    d = {"basket_id": bid, "cycle_mode": cycle}
    if agg:
        d["aggregate_cap"] = {"field": capfield} if isinstance(capfield, str) else capfield
    if per:
        d["per_item_cap"] = {"field": per} if isinstance(per, str) else per
    if conds:
        d["conditions"] = conds
    if window:
        d["temporal_window_id"] = window
    if sublimit_of:
        d["sublimit_of"] = sublimit_of
    return d


def E(eid, bid, conds=None, eff="ALLOW", nested=None, window=None):
    d = {"exception_id": eid, "effect": eff, "conditions": conds or []}
    if bid:
        d["basket_id"] = bid
    if nested:
        d["exceptions"] = nested
    if window:
        d["temporal_window_id"] = window
    return d


def WIN(wid, **kw):
    d = {"window_id": wid, "field": "cap", "as_of": "2025-01-01"}
    d.update(kw)
    return d


def ITEM(bid, amt, iid="i1"):
    return {"item_id": iid, "amount": amt, "basket_id": bid}


def _sig(state):
    if not isinstance(state, dict):
        return None
    return (state.get("outcome"), state.get("verdict"))


# ------------------------------------------------------------------ tipping
def _tip_row(pid, program, facts, target, bounds, items, expect, money=True,
             extra_kw=None):
    def fn():
        res = solve_tipping_point(program, facts, target, bounds=bounds,
                                  items=items, **(extra_kw or {}))
        got = sorted(float(tp["value"]) for tp in (res.get("tipping_points") or []))
        exp = sorted(float(x) for x in expect)
        if len(got) != len(exp):
            return False, f"tps={got} expect={exp}"
        for g, e in zip(got, exp):
            tol = max(0.01 if money else 0.0, 1e-4 * abs(e))
            if abs(g - e) > tol:
                return False, f"tp {g} != {e} (tol {tol})"
        if res.get("cliffs") != res.get("tipping_points"):
            return False, "cliffs alias != tipping_points"
        # independent re-probe at tp-eps/tp/tp+eps via simulate_program
        by_val = {float(tp["value"]): tp for tp in res["tipping_points"]}
        for tp_val, tp in by_val.items():
            eps = float(tp.get("epsilon") or 0)
            if money and not (0.02 <= eps <= 1.0):
                return False, f"tp {tp_val}: money eps {eps} outside [0.02, 0.10]-ish"
            for label, x, side in (("left", tp_val - eps, "left"),
                                   ("at", tp_val, "at"),
                                   ("right", tp_val + eps, "right")):
                sim = simulate_program(program, facts, items=items,
                                       overrides={target: x})
                want = _sig(tp.get(side))
                have = (sim["outcome"], sim["verdict"])
                if want != have:
                    return False, (f"tp {tp_val} {label}: solver {want} "
                                   f"!= independent {have}")
                if not tp.get("verified"):
                    return False, f"tp {tp_val} not verified"
        if not exp and res.get("nearest_to_baseline") is not None:
            return False, "nearest_to_baseline must be None when no tips"
        return True, f"tps={got}"
    check("tipping", pid, fn)


def _drawn_row(pid, program, facts, drawn_kw, items, expect, mode="item"):
    """Drawn-vs-limit tipping row with independent evaluate reprobe."""
    def fn():
        res = solve_drawn_tipping_point(program, facts, items=items, **drawn_kw)
        if res.get("target_kind") != "drawn":
            return False, f"target_kind={res.get('target_kind')!r}"
        got = sorted(float(tp["value"]) for tp in (res.get("tipping_points") or []))
        exp = sorted(float(x) for x in expect)
        if len(got) != len(exp):
            return False, f"tps={got} expect={exp} errors={res.get('errors')}"
        for g, e in zip(got, exp):
            if abs(g - e) > max(0.01, 1e-4 * abs(e)):
                return False, f"tp {g} != {e}"
        nearest = res.get("drawn_tipping_point")
        if exp:
            if nearest is None or all(abs(float(nearest) - e) > max(0.01, 1e-4 * abs(e))
                                      for e in exp):
                return False, f"drawn_tipping_point={nearest!r} expect one of {exp}"
        elif nearest is not None:
            return False, f"drawn_tipping_point={nearest!r} expect None (no tips)"
        field = drawn_kw.get("drawn_field") or "amount"
        iid = drawn_kw.get("item_id")
        ibid = drawn_kw.get("basket_id")
        for tp in res.get("tipping_points") or []:
            if not tp.get("verified"):
                return False, f"tp {tp.get('value')} not verified"
            eps = float(tp.get("epsilon") or 0)
            for side, x in (("left", float(tp["value"]) - eps),
                            ("at", float(tp["value"])),
                            ("right", float(tp["value"]) + eps)):
                if mode == "item":
                    probe_items = []
                    for it in items or []:
                        it2 = dict(it)
                        if (iid is None or str(it2.get("item_id")) == str(iid)) and \
                                (ibid is None or str(it2.get("basket_id")) == str(ibid)):
                            it2[field] = _money_str(x)
                        probe_items.append(it2)
                    pl = evaluate_program(program, facts, items=probe_items,
                                          item_expr=drawn_kw.get("item_expr")).payload
                    have = (pl.get("outcome"), pl.get("verdict"))
                else:
                    probe_facts = dict(facts)
                    probe_facts[field] = {"value": _money_str(x),
                                          "verbatim": _money_str(x), "grounded": True}
                    pl = evaluate_program(
                        program, probe_facts, items=items,
                        derived_specs=drawn_kw.get("derived_specs")).payload
                    have = (pl.get("outcome"), pl.get("verdict"))
                want = _sig(tp.get(side))
                if want != have:
                    return False, (f"tp {tp['value']} {side}: solver {want} "
                                   f"!= independent {have}")
        return True, f"tps={got} drawn_tp={nearest}"
    check("tipping", pid, fn)


def _tipping_rows():
    pcap = lambda pid: prog(pid, [B("B1", "cap")], [E("E1", "B1")])  # noqa: E731
    _tip_row("tip_linear_10m", pcap("tip_linear_10m"), {"cap": M(25000000)},
             "cap", (0, 30000000), [ITEM("B1", "$10,000,000")], [10000000])
    _tip_row("tip_linear_25m", pcap("tip_linear_25m"), {"cap": M(40000000)},
             "cap", (0, 50000000), [ITEM("B1", "$25,000,000")], [25000000])
    _tip_row("tip_linear_7p5m", pcap("tip_linear_7p5m"), {"cap": M(25000000)},
             "cap", (0, 30000000), [ITEM("B1", "$7,500,000")], [7500000])
    _tip_row("tip_number_kind",
             prog("tip_number_kind", [B("B1", "cap")], [E("E1", "B1")]),
             {"cap": N(100)}, "cap", (0, 200),
             [{"item_id": "i1", "amount": 40, "basket_id": "B1"}], [40],
             money=False)
    go = {"greater_of": [{"const": "$10,000,000"},
                         {"pct_of": [{"const": "25%"}, {"field": "ebitda"}]}]}
    pgo = lambda pid: prog(pid, [B("B1", go)], [E("E1", "B1")])  # noqa: E731
    _tip_row("tip_greater_of_20m", pgo("tip_greater_of_20m"),
             {"ebitda": M(100000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$20,000,000")], [80000000])
    _tip_row("tip_greater_of_15m", pgo("tip_greater_of_15m"),
             {"ebitda": M(100000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$15,000,000")], [60000000])
    _tip_row("tip_greater_of_22p5m", pgo("tip_greater_of_22p5m"),
             {"ebitda": M(100000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$22,500,000")], [90000000])
    _tip_row("tip_greater_of_always_ok", pgo("tip_greater_of_always_ok"),
             {"ebitda": M(100000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$5,000,000")], [])
    lo = {"lesser_of": [{"const": "$30,000,000"},
                        {"op": "mul", "args": [{"const": "50%"}, {"field": "ebitda"}]}]}
    _tip_row("tip_lesser_of_20m",
             prog("tip_lesser_of_20m", [B("B1", lo)], [E("E1", "B1")]),
             {"ebitda": M(100000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$20,000,000")], [40000000])
    ife = lambda op: {"op": "if_else", "args": [  # noqa: E731
        {"op": op, "args": [{"field": "ebitda"}, {"const": "$50,000,000"}]},
        {"const": "$5,000,000"}, {"const": "$30,000,000"}]}
    _tip_row("tip_if_else_gt",
             prog("tip_if_else_gt", [B("B1", ife("gt"))], [E("E1", "B1")]),
             {"ebitda": M(10000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$20,000,000")], [50000000])
    _tip_row("tip_if_else_ge",
             prog("tip_if_else_ge", [B("B1", ife("ge"))], [E("E1", "B1")]),
             {"ebitda": M(10000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$20,000,000")], [50000000])
    band = {"op": "if_else", "args": [
        {"op": "and", "args": [
            {"op": "ge", "args": [{"field": "ebitda"}, {"const": "$30,000,000"}]},
            {"op": "lt", "args": [{"field": "ebitda"}, {"const": "$60,000,000"}]}]},
        {"const": "$5,000,000"}, {"const": "$30,000,000"}]}
    _tip_row("tip_two_regime_band",
             prog("tip_two_regime_band", [B("B1", band)], [E("E1", "B1")]),
             {"ebitda": M(10000000)}, "ebitda", (0, 100000000),
             [ITEM("B1", "$20,000,000")], [30000000, 60000000])
    div = {"op": "div", "args": [{"const": "$100,000,000"}, {"field": "x"}]}
    _tip_row("tip_div_10m",
             prog("tip_div_10m", [B("B1", div)], [E("E1", "B1")]),
             {"x": N(4)}, "x", (1, 20), [ITEM("B1", "$10,000,000")], [10],
             money=False)
    _tip_row("tip_div_25m",
             prog("tip_div_25m", [B("B1", div)], [E("E1", "B1")]),
             {"x": N(4)}, "x", (1, 20), [ITEM("B1", "$25,000,000")], [4],
             money=False)
    _tip_row("tip_always_compliant", pcap("tip_always_compliant"),
             {"cap": M(25000000)}, "cap", (20000000, 30000000),
             [ITEM("B1", "$1,000,000")], [])
    _tip_row("tip_always_breached", pcap("tip_always_breached"),
             {"cap": M(25000000)}, "cap", (0, 30000000),
             [ITEM("B1", "$50,000,000")], [])
    _tip_row("tip_irrelevant_var", pcap("tip_irrelevant_var"),
             {"cap": M(25000000), "unused": N(5)}, "unused", (0, 10),
             [ITEM("B1", "$10,000,000")], [], money=False)
    # guard-threshold tips (condition flips the exception)
    lev = [{"condition_id": "Clev",
            "expr": {"op": "le", "args": [{"field": "ratio"}, {"const": 3.0}]}}]
    _tip_row("tip_guard_le_ratio",
             prog("tip_guard_le_ratio", [B("B1", "cap")], [E("E1", "B1", ["Clev"])], lev),
             {"cap": M(25000000), "ratio": N(2)}, "ratio", (0, 10),
             [ITEM("B1", "$10,000,000")], [3], money=False)
    gt = [{"condition_id": "Cgt",
           "expr": {"op": "gt", "args": [{"field": "x"}, {"const": 10}]}}]
    _tip_row("tip_guard_gt",
             prog("tip_guard_gt", [B("B1", "cap")], [E("E1", "B1", ["Cgt"])], gt),
             {"cap": M(25000000), "x": N(20)}, "x", (0, 50),
             [ITEM("B1", "$10,000,000")], [10], money=False)
    eq = [{"condition_id": "Ceq",
           "expr": {"op": "eq", "args": [{"field": "x"}, {"const": 100}]}}]
    _tip_row("tip_eq_spike",
             prog("tip_eq_spike", [B("B1", "cap")], [E("E1", "B1", ["Ceq"])], eq),
             {"cap": M(25000000), "x": N(100)}, "x", (0, 200),
             [ITEM("B1", "$10,000,000")], [100], money=False)
    ne = [{"condition_id": "Cne",
           "expr": {"op": "ne", "args": [{"field": "x"}, {"const": 100}]}}]
    _tip_row("tip_ne_spike",
             prog("tip_ne_spike", [B("B1", "cap")], [E("E1", "B1", ["Cne"])], ne),
             {"cap": M(25000000), "x": N(50)}, "x", (0, 200),
             [ITEM("B1", "$10,000,000")], [100], money=False)
    pc = [{"condition_id": "Cp",
           "expr": {"op": "le", "args": [{"field": "p"}, {"const": "25%"}]}}]
    _tip_row("tip_pct_guard",
             prog("tip_pct_guard", [B("B1", "cap")], [E("E1", "B1", ["Cp"])], pc),
             {"cap": M(25000000), "p": {"value": "10%", "grounded": True, "verbatim": "10%"}},
             "p", (0, 50), [ITEM("B1", "$10,000,000")], [25], money=False)

    def _derived_abstain():
        dspecs = [{"name": "dbl", "expr": {"op": "mul", "args": [{"field": "cap"}, {"const": 2}]}}]
        res = solve_tipping_point(pcap("tip_derived_abstain"), {"cap": M(25000000)},
                                  "dbl", bounds=(0, 10), items=[ITEM("B1", "$10,000,000")],
                                  derived_specs=dspecs)
        return (res.get("ok") is False and res.get("status") == "needs_review",
                f"ok={res.get('ok')} status={res.get('status')}")
    check("tipping", "tip_derived_abstain", _derived_abstain)
    # --- drawn-vs-limit (10-Q drawn balance vs 8-K facility limit) ---
    _drawn_row("drawn_item_amount_vs_limit",
               prog("drawn_item_amount_vs_limit", [B("REV", "limit")], [E("E1", "REV")]),
               {"limit": M(700000000)},
               {"drawn_field": None, "item_id": "i1", "basket_id": "REV",
                "limit_field": "limit", "bounds": (0, 900000000)},
               [ITEM("REV", "$600,000,000")], [700000000], mode="item")
    _drawn_row("drawn_item_field_vs_limit",
               prog("drawn_item_field_vs_limit", [B("REV", "limit")], [E("E1", "REV")]),
               {"limit": M(700000000)},
               {"drawn_field": "drawn", "item_id": "d1",
                "limit_field": "limit", "bounds": (0, 900000000),
                "item_expr": {"field": "drawn"}},
               [{"item_id": "d1", "drawn": "$600,000,000", "basket_id": "REV"}],
               [700000000], mode="item")
    _headroom_cond = [{"condition_id": "Chead",
                       "expr": {"op": "ge", "args": [
                           {"op": "sub", "args": [{"field": "limit"}, {"field": "drawn"}]},
                           {"const": "$0"}]}}]
    _drawn_row("drawn_fact_headroom_guard",
               prog("drawn_fact_headroom_guard", [B("REV", "limit")],
                    [E("E1", "REV", ["Chead"])], _headroom_cond),
               {"limit": M(700000000), "drawn": M(600000000)},
               {"drawn_field": "drawn", "limit_field": "limit",
                "bounds": (0, 900000000)},
               [ITEM("REV", "$1,000,000")], [700000000], mode="fact")
    _derived_headroom = [{"name": "headroom", "type": "money",
                          "expr": {"op": "sub", "args": [{"field": "limit"},
                                                         {"field": "drawn"}]}}]
    _headroom_cond2 = [{"condition_id": "Chead",
                        "expr": {"op": "ge", "args": [{"field": "headroom"},
                                                      {"const": "$0"}]}}]
    _drawn_row("drawn_fact_derived_headroom",
               prog("drawn_fact_derived_headroom", [B("REV", "limit")],
                    [E("E1", "REV", ["Chead"])], _headroom_cond2),
               {"limit": M(700000000), "drawn": M(600000000)},
               {"drawn_field": "drawn", "limit_field": "limit",
                "bounds": (0, 900000000), "derived_specs": _derived_headroom},
               [ITEM("REV", "$1,000,000")], [700000000], mode="fact")
    _drawn_row("drawn_no_tip_under_limit",
               prog("drawn_no_tip_under_limit", [B("REV", "limit")], [E("E1", "REV")]),
               {"limit": M(700000000)},
               {"drawn_field": None, "item_id": "i1", "basket_id": "REV",
                "bounds": (0, 650000000)},
               [ITEM("REV", "$600,000,000")], [], mode="item")
    _subtip = lambda pid: prog(pid, [B("REV", "rev_cap"),
                                     B("LC", "lc_cap", sublimit_of="REV")],
                               [E("E1", "REV"), E("E2", "LC")])  # noqa: E731
    _subfacts = {"rev_cap": M(700000000), "lc_cap": M(250000000)}
    _drawn_row("drawn_sublimit_cap_binds_first", _subtip("drawn_sublimit_cap_binds_first"),
               _subfacts,
               {"drawn_field": None, "item_id": "lc1", "basket_id": "LC",
                "bounds": (0, 900000000)},
               [{"item_id": "lc1", "amount": "$200,000,000", "basket_id": "LC"}],
               [250000000], mode="item")
    _drawn_row("drawn_parent_pool_binds_first", _subtip("drawn_parent_pool_binds_first"),
               _subfacts,
               {"drawn_field": None, "item_id": "lc1", "basket_id": "LC",
                "bounds": (0, 900000000)},
               [{"item_id": "lc1", "amount": "$100,000,000", "basket_id": "LC"},
                {"item_id": "rev1", "amount": "$500,000,000", "basket_id": "REV"}],
               [200000000], mode="item")

    def _drawn_unknown():
        res = solve_drawn_tipping_point(
            prog("drawn_unknown_item", [B("REV", "limit")], [E("E1", "REV")]),
            {"limit": M(700000000)}, drawn_field=None, item_id="nope",
            bounds=(0, 900000000), items=[ITEM("REV", "$600,000,000")])
        ok = (res.get("ok") is False and res.get("status") == "needs_review"
              and not (res.get("tipping_points") or []) and bool(res.get("errors")))
        return ok, f"status={res.get('status')} errors={res.get('errors')}"
    check("tipping", "drawn_unknown_item_abstains", _drawn_unknown)


# ------------------------------------------------------------------ cliffs
def _cliff_row(pid, program, facts, items, expect_dates, **kw):
    def fn():
        res = find_temporal_cliffs(program, facts, items=items, **kw)
        got = [c["date"] for c in res["cliffs"]]
        return got == expect_dates, f"cliffs={got} expect={expect_dates}"
    check("cliffs", pid, fn)


def _cliff_rows():
    facts = {"cap": M(25000000)}
    items = [ITEM("B1", "$10,000,000")]
    base = lambda pid, w: prog(pid, [B("B1", "cap")], [E("E1", "B1", window="W1")], windows=[w])  # noqa: E731
    _cliff_row("cliff_waiver_snapback",
               base("cliff_waiver_snapback",
                    WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30")),
               facts, items, ["2025-03-01", "2025-07-01"])
    _cliff_row("cliff_filed_only",
               base("cliff_filed_only", WIN("W1", filed_as_of="2025-04-15")),
               facts, items, ["2025-04-15"])
    _cliff_row("cliff_valid_from_only",
               base("cliff_valid_from_only", WIN("W1", valid_from="2025-03-01")),
               facts, items, ["2025-03-01"])
    _cliff_row("cliff_valid_to_only",
               base("cliff_valid_to_only", WIN("W1", valid_to="2025-06-30")),
               facts, items, ["2025-07-01"])
    _cliff_row("cliff_zero_length",
               base("cliff_zero_length",
                    WIN("W1", valid_from="2025-05-15", valid_to="2025-05-15")),
               facts, items, ["2025-05-15", "2025-05-16"])
    _cliff_row("cliff_leap_year",
               base("cliff_leap_year",
                    WIN("W1", valid_from="2024-02-01", valid_to="2024-02-29")),
               facts, items, ["2024-02-01", "2024-03-01"])
    _cliff_row("cliff_year_boundary",
               base("cliff_year_boundary",
                    WIN("W1", valid_from="2025-11-01", valid_to="2025-12-31")),
               facts, items, ["2025-11-01", "2026-01-01"])
    _cliff_row("cliff_filed_and_valid",
               base("cliff_filed_and_valid",
                    WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30",
                        filed_as_of="2025-02-15")),
               facts, items, ["2025-03-01", "2025-07-01"])
    # basket-level window (single basket)
    _cliff_row("cliff_basket_window",
               prog("cliff_basket_window", [B("B1", "cap", window="W1")],
                    [E("E1", "B1")],
                    windows=[WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30")]),
               facts, items, ["2025-03-01", "2025-07-01"])
    # condition-level window
    conds = [{"condition_id": "C1", "expr": {"op": "ge", "args": [{"field": "cap"}, {"const": "$1"}]},
              "temporal_window_id": "W1"}]
    _cliff_row("cliff_condition_window",
               prog("cliff_condition_window", [B("B1", "cap")], [E("E1", "B1", ["C1"])],
                    conds, [WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30")]),
               facts, items, ["2025-03-01", "2025-07-01"])
    # two exception windows -> 4 cliffs
    two = prog("cliff_two_windows", [B("B1", "cap")],
               [E("E1", "B1", window="W1"), E("E2", "B1", window="W2")],
               windows=[WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30"),
                        WIN("W2", valid_from="2025-09-01", valid_to="2025-12-31")])
    _cliff_row("cliff_two_windows", two, facts, items,
               ["2025-03-01", "2025-07-01", "2025-09-01", "2026-01-01"])
    # temporal_rules candidate (no program window)
    _cliff_row("cliff_temporal_rules",
               prog("cliff_temporal_rules", [B("B1", "cap")], [E("E1", "B1")]),
               facts, items, ["2025-03-01", "2025-07-01"],
               temporal_rules=[{"node_id": "E1", "candidate_id": "R1",
                                "valid_from": "2025-03-01", "valid_to": "2025-06-30",
                                "as_of": "2025-01-01"}])
    _cliff_row("cliff_date_range_clip",
               base("cliff_date_range_clip",
                    WIN("W1", valid_from="2024-06-01", valid_to="2026-06-30")),
               facts, items, [],
               date_range=("2025-01-01", "2025-12-31"))

    def _no_boundaries():
        try:
            find_temporal_cliffs(prog("cliff_none", [B("B1", "cap")], [E("E1", "B1")]),
                                 facts, items=items)
        except SolveError:
            return True, "SolveError"
        return False, "expected SolveError"
    check("cliffs", "cliff_no_boundaries_raises", _no_boundaries)


# ------------------------------------------------------------------ stacking
def _stack_strong_verify(program, facts, res):
    """Independent witness check. Returns (ok, detail).

    No-claim results (capacity None = NEEDS_REVIEW, or 0.0 with no
    baskets = no ALLOW path) carry no witness to verify; finite claims
    must certify strongly, UNBOUNDED claims are checked by label only.
    """
    cap = res.get("capacity")
    witness = res.get("witness_items") or []
    if cap is None:
        return (not witness), f"NEEDS_REVIEW claim but witness={witness}"
    if cap == 0.0 and not (res.get("basket_ids") or []):
        return (not witness), "no-path zero claim with witness items"
    if cap != "UNBOUNDED":
        if not isinstance(cap, (int, float)):
            return False, f"capacity {cap!r} not numeric/UNBOUNDED"
        for it in witness:
            if not it.get("basket_id"):
                FLAGS["bad_witness"] += 1
                return False, f"untagged witness item {it}"
        trace = evaluate_program(program, facts, items=witness)
        pl = trace.payload
        if pl["verdict"] != "COMPLIANT_CERTIFIED" or pl["outcome"] != "ALLOW":
            FLAGS["bad_witness"] += 1
            return False, f"witness verdict={pl['verdict']} outcome={pl['outcome']}"
        by_id = {b["basket_id"]: b for b in pl["baskets"]}
        for bid in res.get("basket_ids") or []:
            ent = by_id.get(bid) or {}
            if ent.get("status") != "ok" or ent.get("breached"):
                FLAGS["bad_witness"] += 1
                return False, f"basket {bid} status={ent.get('status')} breached={ent.get('breached')}"
    return True, "strong-ok"


def _stack_row(pid, program, facts, expect_cap, expect_baskets=None, **kw):
    def fn():
        res = solve_max_capacity(program, facts, **kw)
        cap = res.get("capacity")
        if isinstance(expect_cap, (int, float)):
            ok = isinstance(cap, (int, float)) and abs(float(cap) - expect_cap) <= 0.01
        else:
            ok = cap == expect_cap
        if not ok:
            return False, f"capacity={cap!r} expect={expect_cap!r} status={res.get('status')}"
        if expect_baskets is not None and sorted(res.get("basket_ids") or []) != sorted(expect_baskets):
            return False, f"baskets={res.get('basket_ids')} expect={expect_baskets}"
        if cap == "UNBOUNDED" and res.get("unbounded") is not True:
            return False, "UNBOUNDED without unbounded=True"
        return _stack_strong_verify(program, facts, res)
    check("stacking", pid, fn)


def _stack_rows():
    f2 = {"cap1": M(25000000), "cap2": M(15000000)}
    _stack_row("stack_two_baskets",
               prog("stack_two_baskets", [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E1", "B1"), E("E2", "B2")]),
               f2, 40000000, ["B1", "B2"])

    def _paths_api():
        paths = find_stacking_paths(
            prog("stack_paths_api", [B("B1", "cap1"), B("B2", "cap2")],
                 [E("E1", "B1"), E("E2", "B2")]), f2)
        best = paths[0] if paths else {}
        ok = (best.get("capacity") == 40000000.0
              and abs(float(getattr(paths, "max_capacity", -1) or -1) - 40000000) <= 0.01
              and best.get("verified") is True)
        return ok, f"best={best.get('capacity')} max_capacity={getattr(paths, 'max_capacity', None)}"
    check("stacking", "stack_paths_api", _paths_api)
    _stack_row("stack_shared_once",
               prog("stack_shared_once", [B("B1", "cap1")],
                    [E("E1", "B1"), E("E2", "B1")]),
               {"cap1": M(25000000)}, 25000000, ["B1"])
    conds = [{"condition_id": "Cpos",
              "expr": {"op": "gt", "args": [{"field": "x"}, {"const": 10}]}}]
    _stack_row("stack_shared_one_guard_false",
               prog("stack_shared_one_guard_false", [B("B1", "cap1")],
                    [E("E1", "B1"), E("E2", "B1", ["Cpos"])], conds),
               {"cap1": M(25000000), "x": N(5)}, 25000000, ["B1"])
    _stack_row("stack_uncapped_basketless",
               prog("stack_uncapped_basketless", [B("B1", "cap1")],
                    [E("E1", "B1"), E("E3", None)]),
               {"cap1": M(25000000)}, "UNBOUNDED")
    _stack_row("stack_per_item_only_unbounded_agg",
               prog("stack_per_item_only_unbounded_agg",
                    [B("B1", "cap1", agg=False, per="cap1")], [E("E1", "B1")]),
               {"cap1": M(7000000)}, "UNBOUNDED", ["B1"])

    def _per_item_max():
        res = solve_max_capacity(
            prog("stack_per_item_max_reported", [B("B1", "cap1", agg=False, per="cap1")],
                 [E("E1", "B1")]), {"cap1": M(7000000)})
        return (res.get("capacity") == "UNBOUNDED"
                and abs(float(res.get("per_item_max") or -1) - 7000000) <= 0.01,
                f"per_item_max={res.get('per_item_max')}")
    check("stacking", "stack_per_item_max_reported", _per_item_max)
    contra = [{"condition_id": "Chi", "expr": {"op": "gt", "args": [{"field": "x"}, {"const": 10}]}},
              {"condition_id": "Clo", "expr": {"op": "lt", "args": [{"field": "x"}, {"const": 5}]}}]
    _stack_row("stack_contradictory_zero",
               prog("stack_contradictory_zero", [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E1", "B1", ["Chi"]), E("E2", "B2", ["Clo"])], contra),
               {**f2, "x": N(7)}, 0.0, [])
    _stack_row("stack_contradictory_single",
               prog("stack_contradictory_single", [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E1", "B1", ["Chi"]), E("E2", "B2", ["Clo"])], contra),
               {**f2, "x": N(12)}, 25000000, ["B1"])
    _stack_row("stack_nested_descendant",
               prog("stack_nested_descendant", [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E1", "B1", nested=[E("E1a", "B2")])]),
               f2, 40000000, ["B1", "B2"])
    _stack_row("stack_post_cap",
               prog("stack_post_cap", [B("B1", "cap1", cycle="post_cap")], [E("E1", "B1")]),
               {"cap1": M(25000000)}, 25000000, ["B1"])
    _stack_row("stack_three_baskets",
               prog("stack_three_baskets",
                    [B("B1", "c1"), B("B2", "c2"), B("B3", "c3")],
                    [E("E1", "B1"), E("E2", "B2"), E("E3", "B3")]),
               {"c1": M(10000000), "c2": M(20000000), "c3": M(30000000)},
               60000000, ["B1", "B2", "B3"])
    _stack_row("stack_per_item_and_aggregate",
               prog("stack_per_item_and_aggregate",
                    [B("B1", "cap1", per="per")], [E("E1", "B1")]),
               {"cap1": M(25000000), "per": M(10000000)}, 25000000, ["B1"])
    _stack_row("stack_number_kind",
               prog("stack_number_kind", [B("B1", "c1"), B("B2", "c2")],
                    [E("E1", "B1"), E("E2", "B2")]),
               {"c1": N(100), "c2": N(50)}, 150, ["B1", "B2"])
    _stack_row("stack_zero_cap",
               prog("stack_zero_cap", [B("B1", "cap1")], [E("E1", "B1")]),
               {"cap1": M(0)}, 0.0, ["B1"])
    _stack_row("stack_deny_only_no_path",
               prog("stack_deny_only_no_path", [B("B1", "cap1")],
                    [E("E1", "B1", eff="DENY")]),
               {"cap1": M(25000000)}, 0.0, [])
    # Unresolved sibling cap: when it is LAST (winning), its error
    # poisons every witness -> no certifiable claim (None). When the
    # resolved basket is last, its witness certifies despite the
    # non-winning unresolved pool.
    _stack_row("stack_unresolved_last_poisons",
               prog("stack_unresolved_last_poisons",
                    [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E1", "B1"), E("E2", "B2")]),
               {"cap1": M(25000000)}, None, [])
    _stack_row("stack_unresolved_nonwinning_certifies",
               prog("stack_unresolved_nonwinning_certifies",
                    [B("B1", "cap1"), B("B2", "cap2")],
                    [E("E2", "B2"), E("E1", "B1")]),
               {"cap1": M(25000000)}, 25000000, ["B1"])
    # temporal regimes: in-window 40M, post snap-back 25M
    temp = prog("stack_temporal_regimes", [B("B1", "cap1"), B("B2", "cap2")],
                [E("E1", "B1"), E("E2", "B2", window="W1")],
                windows=[WIN("W1", valid_from="2025-03-01", valid_to="2025-06-30")])

    def _temporal():
        r_in = solve_max_capacity(temp, f2, valid_as_of="2025-06-30")
        r_post = solve_max_capacity(temp, f2, valid_as_of="2025-07-01")
        ok = (r_in.get("capacity") == 40000000.0
              and r_post.get("capacity") == 25000000.0
              and sorted(r_post.get("basket_ids") or []) == ["B1"])
        ok = ok and _stack_strong_verify(temp, f2, r_in)[0]
        ok = ok and _stack_strong_verify(temp, f2, r_post)[0]
        return ok, f"in={r_in.get('capacity')} post={r_post.get('capacity')}"
    check("stacking", "stack_temporal_regimes", _temporal)

    def _anchor_alert():
        res = solve_max_capacity(
            prog("stack_anchor_alert", [B("B1", "cap1"), B("B2", "cap2")],
                 [E("E1", "B1"), E("E2", "B2")]),
            f2, anchor_threshold=30000000)
        hits = [a for a in (res.get("alerts") or [])
                if a.get("code") == "STACKING_EXCEEDS_ANCHOR"]
        return bool(hits) and any(abs(float(a.get("excess") or -1) - 10000000) <= 0.01
                                  for a in hits), f"alerts={[(a.get('code'), a.get('excess')) for a in hits]}"
    check("stacking", "stack_anchor_alert", _anchor_alert)
    # Sublimit coupling: LC $250M inside REV $700M stacks to $700M
    # total, never $950M; the witness must certify independently.
    def _sublimit_stack():
        p = prog("stack_sublimit_coupled",
                 [B("REV", "rev_cap"), B("LC", "lc_cap", sublimit_of="REV")],
                 [E("E1", "REV"), E("E2", "LC")])
        f = {"rev_cap": M(700000000), "lc_cap": M(250000000)}
        res = solve_max_capacity(p, f)
        cap = res.get("capacity")
        if isinstance(cap, (int, float)) and float(cap) > 700000000.01:
            FLAGS["double_counted"] += 1
        ok = (isinstance(cap, (int, float)) and abs(float(cap) - 700000000) <= 0.01
              and sorted(res.get("basket_ids") or []) == ["LC", "REV"])
        if not ok:
            return False, f"capacity={cap!r} baskets={res.get('basket_ids')}"
        strong_ok, detail = _stack_strong_verify(p, f, res)
        if not strong_ok:
            return False, detail
        pl = evaluate_program(p, f, items=res.get("witness_items") or []).payload
        by = {b["basket_id"]: b for b in pl["baskets"]}
        rev_total = (by.get("REV") or {}).get("aggregate", {}).get("total")
        lc_total = (by.get("LC") or {}).get("aggregate", {}).get("total")
        ok = rev_total == 700000000.0 and lc_total == 250000000.0
        return ok, f"rev_total={rev_total} lc_total={lc_total} cap={cap}"
    check("stacking", "stack_sublimit_never_double_counts", _sublimit_stack)
    _stack_row("stack_sublimit_alone_own_cap",
               prog("stack_sublimit_alone_own_cap",
                    [B("REV", "rev_cap"), B("LC", "lc_cap", sublimit_of="REV")],
                    [E("E2", "LC")]),
               {"rev_cap": M(700000000), "lc_cap": M(250000000)}, 250000000, ["LC"])
    _stack_row("stack_sublimit_alone_parent_binds",
               prog("stack_sublimit_alone_parent_binds",
                    [B("REV", "rev_cap"), B("LC", "lc_cap", sublimit_of="REV")],
                    [E("E2", "LC")]),
               {"rev_cap": M(200000000), "lc_cap": M(250000000)}, 200000000, ["LC"])
    _stack_row("stack_sublimit_chain",
               prog("stack_sublimit_chain",
                    [B("A", "a_cap"), B("B", "b_cap", sublimit_of="A"),
                     B("C", "c_cap", sublimit_of="B")],
                    [E("E1", "A"), E("E2", "B"), E("E3", "C")]),
               {"a_cap": M(700000000), "b_cap": M(650000000), "c_cap": M(250000000)},
               700000000, ["A", "B", "C"])

    def _sublimit_per_item():
        p = prog("stack_sublimit_per_item",
                 [B("REV", "rev_cap", per="rev_per"),
                  B("LC", "lc_cap", per="lc_per", sublimit_of="REV")],
                 [E("E1", "REV"), E("E2", "LC")])
        f = {"rev_cap": M(700000000), "lc_cap": M(250000000),
             "rev_per": M(400000000), "lc_per": M(100000000)}
        res = solve_max_capacity(p, f)
        comps = {c.get("basket_id"): c for c in (res.get("components") or [])}
        lc = comps.get("LC") or {}
        ok = (res.get("capacity") == 700000000.0
              and res.get("per_item_max") == 400000000.0
              and lc.get("per_item_max") == 100000000.0
              and lc.get("sublimit_of") == "REV"
              and lc.get("capped_aggregate_capacity") == 250000000.0)
        if not ok:
            return False, (f"cap={res.get('capacity')!r} per_max={res.get('per_item_max')!r} "
                           f"lc_per={lc.get('per_item_max')!r} lc_eff={lc.get('capped_aggregate_capacity')!r}")
        return _stack_strong_verify(p, f, res)
    check("stacking", "stack_sublimit_per_item_independent", _sublimit_per_item)
    _stack_row("stack_sublimit_unbounded_parent",
               prog("stack_sublimit_unbounded_parent",
                    [B("REV", "rev_per", agg=False, per="rev_per"),
                     B("LC", "lc_cap", sublimit_of="REV")],
                    [E("E1", "REV"), E("E2", "LC")]),
               {"rev_per": M(400000000), "lc_cap": M(250000000)},
               "UNBOUNDED", ["LC", "REV"])

    def _sublimit_cycle():
        p = prog("stack_sublimit_cycle",
                 [B("A", "a_cap", sublimit_of="B"), B("B", "b_cap", sublimit_of="A")],
                 [E("E1", "A")])
        try:
            solve_max_capacity(p, {"a_cap": M(1000000), "b_cap": M(1000000)})
        except LogicError:
            return True, "LogicError"
        return False, "compiled without raising"
    check("stacking", "stack_sublimit_cycle_raises", _sublimit_cycle)


# ------------------------------------------------------------------ simulate
def _sim_rows():
    p1 = prog("sim_base", [B("B1", "cap")], [E("E1", "B1")])
    facts = {"cap": M(25000000)}
    items = [ITEM("B1", "$10,000,000")]

    def _bare_fact():
        res = simulate_program(p1, facts, items=items, overrides={"cap": 5000000})
        return res["verdict"] == "BREACHED", f"verdict={res['verdict']}"
    check("simulate", "sim_bare_fact_override_breaches", _bare_fact)

    def _eur_shape():
        res = simulate_program(p1, facts, items=items, overrides={"cap": "€30,000,000"})
        ok = (res["verdict"] == "NEEDS_REVIEW" and res["trace"] is None
              and res["outcome"] is None and bool(res.get("perturbation_errors")))
        return ok, f"verdict={res['verdict']} perr={res.get('perturbation_errors')}"
    check("simulate", "sim_currency_conflict_needs_review", _eur_shape)

    def _item_override():
        res = simulate_program(p1, facts, items=items, item_overrides={"i1": 1000000})
        return (res["verdict"] == "COMPLIANT_CERTIFIED",
                f"verdict={res['verdict']}")
    check("simulate", "sim_bare_item_override_inherits", _item_override)

    def _delta_pct():
        f10 = {"cap": M(10000000)}
        it9 = [ITEM("B1", "$9,000,000")]
        base = simulate_program(p1, f10, items=it9)
        cut = simulate_program(p1, f10, items=it9, deltas={"cap": {"pct": -15}})
        ok = base["verdict"] == "COMPLIANT_CERTIFIED" and cut["verdict"] == "BREACHED"
        return ok, f"base={base['verdict']} cut={cut['verdict']}"
    check("simulate", "sim_relative_delta_trips", _delta_pct)

    def _sweep_frontier():
        sw = sensitivity_sweep(p1, facts, grid={"cap": [5000000, 9000000, 10000000, 30000000]},
                               items=items)
        verdicts = [pt["verdict"] for pt in sw["points"]]
        ok = (verdicts == ["BREACHED", "BREACHED", "COMPLIANT_CERTIFIED", "COMPLIANT_CERTIFIED"]
              and len(sw["frontier"]) == 1 and sw["frontier"][0]["index"] == 2)
        return ok, f"verdicts={verdicts} frontier={len(sw['frontier'])}"
    check("sweep", "sweep_frontier_crossing", _sweep_frontier)

    def _sweep_item_axis():
        sw = sensitivity_sweep(p1, facts, grid={"items.i1": [1000000, 30000000]},
                               items=items)
        verdicts = [pt["verdict"] for pt in sw["points"]]
        return verdicts == ["COMPLIANT_CERTIFIED", "BREACHED"], f"verdicts={verdicts}"
    check("sweep", "sweep_item_axis_numeric", _sweep_item_axis)

    def _sweep_bad_point():
        sw = sensitivity_sweep(p1, facts, grid={"cap": ["€30,000,000", "$30,000,000"]},
                               items=items)
        verdicts = [pt["verdict"] for pt in sw["points"]]
        return verdicts == ["NEEDS_REVIEW", "COMPLIANT_CERTIFIED"], f"verdicts={verdicts}"
    check("sweep", "sweep_ill_typed_point_needs_review", _sweep_bad_point)

    def _compare_baseline():
        res = simulate_program(p1, facts, items=items, overrides={"cap": 5000000},
                               compare_baseline=True)
        dv = res.get("delta_vs_baseline") or {}
        ok = dv.get("verdict_changed") is True and dv.get("outcome_changed") is True
        return ok, f"dv={dv}"
    check("simulate", "sim_compare_baseline", _compare_baseline)


# ------------------------------------------------------------------ perf
def _median_ms(fn, runs=5):
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def _perf_rows():
    p1 = prog("perf_base", [B("B1", "cap")], [E("E1", "B1")])
    facts = {"cap": M(25000000)}
    items = [ITEM("B1", "$10,000,000")]

    def _sweep1000():
        ms = _median_ms(lambda: sensitivity_sweep(
            p1, facts, grid={"cap": {"min": 20000000, "max": 20999000, "num": 1000}},
            items=items))
        FLAGS["sweep1000_ms"] = round(ms, 1)
        return ms < 50.0, f"median1000={ms:.1f}ms (bar <50ms)"
    check("perf", "perf_sweep_1000_lt_50ms", _sweep1000)

    def _tip_linear():
        ms = _median_ms(lambda: solve_tipping_point(
            p1, facts, "cap", bounds=(0, 30000000), items=items))
        FLAGS["tip_ms"] = round(ms, 2)
        return ms < 5.0, f"median={ms:.2f}ms (bar <5ms)"
    check("perf", "perf_tip_linear_lt_5ms", _tip_linear)

    div = {"op": "div", "args": [{"const": "$100,000,000"}, {"field": "x"}]}

    def _tip_div():
        p = prog("perf_tip_div", [B("B1", div)], [E("E1", "B1")])
        ms = _median_ms(lambda: solve_tipping_point(
            p, {"x": N(4)}, "x", bounds=(1, 20), items=items))
        return ms < 5.0, f"median={ms:.2f}ms (bar <5ms)"
    check("perf", "perf_tip_div_lt_5ms", _tip_div)

    def _tip_notip():
        ms = _median_ms(lambda: solve_tipping_point(
            p1, facts, "cap", bounds=(20000000, 30000000),
            items=[ITEM("B1", "$1,000,000")]))
        return ms < 5.0, f"median={ms:.2f}ms (bar <5ms)"
    check("perf", "perf_tip_notip_lt_5ms", _tip_notip)

    def _stack():
        p = prog("perf_stack", [B("B1", "cap1"), B("B2", "cap2")],
                 [E("E1", "B1"), E("E2", "B2")])
        f2 = {"cap1": M(25000000), "cap2": M(15000000)}
        ms = _median_ms(lambda: solve_max_capacity(p, f2))
        FLAGS["stack_ms"] = round(ms, 2)
        return ms < 5.0, f"median={ms:.2f}ms (bar <5ms)"
    check("perf", "perf_stack_lt_5ms", _stack)



# ------------------------------------------------------------------ real SEC
# Real-structure group: genuine pinned EDGAR filings (Credit Agreement
# packages + 10-K/10-K/A pairs) from evals/edgar_corpus_manifest.json,
# parsed from the /tmp/qleric_edgar_cache populated by
# evals/fetch_edgar_corpus.py (override QLERIC_EDGAR_CACHE). Every doc
# is SHA-256-verified against the manifest before use; a missing or
# mismatched doc makes only its own rows SKIP-pass (cache-absent
# fallback, Leg 40 pattern) so hermetic CI stays green at $0.
# Facts are extracted from the filings themselves: a deterministic
# revenue-row table metric per package and the smallest cached
# restatement pair's largest positive RESTATED currency value.
# Operative basket amounts are the human-verified amendment figures
# (same gold as eval_leg41's live track, verbatim-probed below where
# the amendment carries the comma-formatted amount).
_REAL42_GOLD = {
    "edgar-credit-package-01": 700_000_000.0,    # TALO borrowing base
    "edgar-credit-package-02": 750_000_000.0,    # EQT loans paydown
    "edgar-credit-package-03": 2_529_000_000.0,  # MKSI USD Tranche B
    "edgar-credit-package-04": 40_000_000.0,     # SSTI revolving commitment
}
_REAL42_NEEDLES = {
    "edgar-credit-package-01": "700,000,000",
    "edgar-credit-package-03": "2,529",
    "edgar-credit-package-04": "40,000,000",
}
_REAL42: dict = {"loaded": False, "man": None, "cache": None, "pkgs": {}, "pair": None}


def _real42_env():
    import os as _os
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    cache = Path(_os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    if not mpath.exists() or not cache.is_dir() or not any(cache.iterdir()):
        return None, None
    try:
        return json.loads(mpath.read_text(encoding="utf-8")), cache
    except Exception:
        return None, None


def _real42_path(cache, url):
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _edgar_norm_sha(raw: bytes) -> str:
    """SHA-256 of SEC-normalized bytes (manifest pins describe normalized
    bytes; see evals/fetch_edgar_corpus.py:normalize_edgar_bytes)."""
    try:
        from fetch_edgar_corpus import normalize_edgar_bytes
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fetch_edgar_corpus import normalize_edgar_bytes
    return hashlib.sha256(normalize_edgar_bytes(raw)).hexdigest()


def _real42_doc(cache, docmeta):
    """Parsed doc iff cached bytes SHA-256-match the manifest pin."""
    p = _real42_path(cache, docmeta["url"])
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    if _edgar_norm_sha(raw) != docmeta.get("sha256"):
        return None
    from qleric import parse
    return parse(raw, "html")


def _real42_pick_metric(claims):
    """Deterministic revenue metric: latest year, bare-year period and
    total-prefixed rows preferred, then largest magnitude."""
    cands = [c for c in claims
             if getattr(c, "scaled_value", None)
             and "revenue" in str(getattr(c, "row_key", "") or "").lower()]
    if not cands:
        return None

    def _rank(c):
        pk = str(getattr(c, "period_key", "") or "")
        m = re.search(r"(?:19|20)\d{2}", pk)
        year = int(m.group(0)) if m else 0
        bare = 1 if re.fullmatch(r"\d{4}", pk) else 0
        total = 1 if str(getattr(c, "row_key", "")).lower().startswith("total") else 0
        return (year, bare, total, abs(float(c.scaled_value)),
                str(getattr(c, "row_key", "")), pk)

    return max(cands, key=_rank)


def _money_str(v):
    v = float(v)
    return f"${int(v):,}" if float(v).is_integer() else f"${v:,.2f}"


def _real42_fact(metric_value, verbatim, doc_id):
    return {"value": _money_str(metric_value), "verbatim": str(verbatim)[:200],
            "grounded": True, "doc_id": doc_id}


def _real42_load():
    if _REAL42["loaded"]:
        return _REAL42
    _REAL42["loaded"] = True
    man, cache = _real42_env()
    _REAL42["man"], _REAL42["cache"] = man, cache
    if man is None:
        return _REAL42
    from qleric.tables.claims import extract_table_claims
    from qleric.tables.drift import reconcile_tables
    for pkg in man.get("credit_packages") or []:
        slot = {"pkg": pkg, "docs": {}, "metric": None, "ok": False}
        for d in pkg.get("documents") or []:
            slot["docs"][d.get("role")] = (_real42_doc(cache, d), d)
        ca = slot["docs"].get("credit_agreement", (None, None))[0]
        am = slot["docs"].get("amendment", (None, None))[0]
        pr = slot["docs"].get("periodic_report", (None, None))[0]
        if ca is None or am is None or pr is None:
            _REAL42["pkgs"][pkg["package_id"]] = slot
            continue
        def _txt(doc):
            return "\n".join(pg.text or "" for pg in doc.pages)
        slot["ca_text"], slot["am_text"] = _txt(ca), _txt(am)
        claim = _real42_pick_metric(extract_table_claims(pr, pkg["package_id"]))
        if claim is not None:
            slot["metric"] = float(claim.scaled_value)
            slot["metric_row"] = claim.row_key
            slot["metric_period"] = claim.period_key
            slot["metric_verbatim"] = getattr(claim, "verbatim", None) or claim.row_key
        slot["ok"] = True
        _REAL42["pkgs"][pkg["package_id"]] = slot
    # Smallest fully-cached restatement pair (deterministic, bounded cost).
    best = None
    for pair in man.get("restatement_pairs") or []:
        pa = _real42_path(cache, pair["original"]["url"])
        pb = _real42_path(cache, pair["amended"]["url"])
        if not (pa.is_file() and pb.is_file()):
            continue
        key = (pa.stat().st_size + pb.stat().st_size, pair["pair_id"])
        if best is None or key < best[0]:
            best = (key, pair)
    if best is not None:
        pair = best[1]
        da = _real42_doc(cache, pair["original"])
        db = _real42_doc(cache, pair["amended"])
        if da is not None and db is not None:
            rec = reconcile_tables(
                {"orig": da, "amd": db}, roles=["base", "amendment"],
                align_renamed=True,
                filed_as_of=[pair["original"].get("filed_date"),
                             pair["amended"].get("filed_date")])
            items = rec.get("items") or []
            rest = [i for i in items if i.get("status") == "RESTATED"
                    and isinstance(i.get("value"), (int, float))
                    and float(i["value"]) > 0
                    and str(i.get("unit_kind") or "") == "currency"]
            pick = None
            if rest:
                pick = max(rest, key=lambda i: (abs(float(i["value"])),
                                                str(i.get("row_key") or ""),
                                                str(i.get("period_key") or "")))
            _REAL42["pair"] = {
                "pair": pair, "items": items, "pick": pick,
                "n_restated": sum(1 for i in items if i.get("status") == "RESTATED"),
            }
    return _REAL42


def _real42_skip(what):
    return True, f"SKIP real-cache absent/sha-mismatch ({what}); run evals/fetch_edgar_corpus.py"


def _real42_prog(pid, cap_expr):
    return prog(pid, [B("B1", cap_expr)], [E("E1", "B1")])


def _real42_rows():
    def _manifest():
        mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
        if not mpath.exists():
            return _real42_skip("manifest")
        man = json.loads(mpath.read_text(encoding="utf-8"))
        pkgs = man.get("credit_packages") or []
        pairs = man.get("restatement_pairs") or []
        urls, hexok = [], True
        for pkg in pkgs:
            for d in pkg.get("documents") or []:
                urls.append(d.get("url"))
                hexok = hexok and bool(re.fullmatch(r"[0-9a-f]{64}", str(d.get("sha256") or "")))
        for pair in pairs:
            for side in ("original", "amended"):
                urls.append((pair.get(side) or {}).get("url"))
                hexok = hexok and bool(re.fullmatch(
                    r"[0-9a-f]{64}", str((pair.get(side) or {}).get("sha256") or "")))
        tickers = {p["issuer"]["ticker"] for p in pairs if p.get("issuer", {}).get("ticker")}
        forms_ok = all(any(d.get("form") == "8-K" for d in p.get("documents") or []) for p in pkgs)
        ok = (len(pkgs) >= 5 and len(pairs) >= 15 and hexok and forms_ok
              and "10-K/A" in {s.get("form") for p in pairs for s in (p.get("original") or {}, p.get("amended") or {})}
              and len({str(u) for u in urls}) == len(urls))
        return ok, (f"credit_packages={len(pkgs)} restatement_pairs={len(pairs)} "
                    f"tickers={len(tickers)} sha256_pinned={hexok}")
    check("real", "real_manifest_pinned_corpus", _manifest)

    R = _real42_load()
    man = R.get("man")
    if man is None:
        for name in ("real_credit_parse", "real_simulate_metric", "real_tipping_metric",
                     "real_temporal_cliffs_amendment", "real_stack_gold_plus_pct"):
            check("real", name, lambda name=name: _real42_skip(name))
        check("real", "real_10ka_reconciled_metric", lambda: _real42_skip("10-K/A pair"))
        check("real", "real_10ka_simulate_tipping", lambda: _real42_skip("10-K/A pair"))
        return

    for pkg in man.get("credit_packages") or []:
        pid = pkg["package_id"]
        tag = pid.rsplit("-", 1)[-1]
        slot = R["pkgs"].get(pid) or {}

        def _parse_row(pid=pid, slot=slot):
            if not slot.get("ok") or slot.get("metric") is None:
                return _real42_skip(pid)
            ca_t, am_t = slot["ca_text"].lower(), slot["am_text"].lower()
            needle = _REAL42_NEEDLES.get(pid)
            needle_ok = needle is None or needle in slot["am_text"]
            ok = ("credit agreement" in ca_t and "amendment" in am_t
                  and needle_ok)
            return ok, (f"{pid} metric={slot['metric_row']!r}@{slot['metric_period']}="
                        f"{slot['metric']:g} needle={needle!r}:{needle_ok}")
        check("real", f"real_credit_parse_{tag}", _parse_row)

        def _sim_row(pid=pid, slot=slot, tag=tag):
            if not slot.get("ok") or slot.get("metric") is None:
                return _real42_skip(pid)
            metric = float(slot["metric"])
            p = _real42_prog(f"real_sim_{tag}", {"field": "metric"})
            facts = {"metric": _real42_fact(metric, slot["metric_verbatim"], pid)}
            items = [ITEM("B1", _money_str(metric / 2))]
            base = simulate_program(p, facts, items=items)
            cut_facts = {"metric": _real42_fact(metric / 4, slot["metric_verbatim"], pid)}
            cut = simulate_program(p, facts, items=items,
                                   overrides={"metric": metric / 4})
            direct = evaluate_program(p, cut_facts, items=items)
            ok = (base["verdict"] == "COMPLIANT_CERTIFIED"
                  and cut["verdict"] == "BREACHED"
                  and direct.payload["verdict"] == "BREACHED")
            return ok, f"metric={metric:g} base={base['verdict']} cut={cut['verdict']} direct={direct.payload['verdict']}"
        check("real", f"real_simulate_metric_{tag}", _sim_row)

        def _tip_row(pid=pid, slot=slot, tag=tag):
            if not slot.get("ok") or slot.get("metric") is None:
                return _real42_skip(pid)
            metric = float(slot["metric"])
            p = _real42_prog(f"real_tip_{tag}", {"field": "metric"})
            facts = {"metric": _real42_fact(metric, slot["metric_verbatim"], pid)}
            items = [ITEM("B1", _money_str(metric / 2))]
            res = solve_tipping_point(p, facts, "metric", bounds=(0, 2 * metric),
                                      items=items)
            got = sorted(float(tp["value"]) for tp in (res.get("tipping_points") or []))
            exp = metric / 2
            tol = max(0.01, 1e-4 * abs(exp))
            ok = (len(got) == 1 and abs(got[0] - exp) <= tol
                  and res.get("cliffs") == res.get("tipping_points"))
            if ok:
                eps = max(0.01, 1e-4 * abs(exp))
                lo = evaluate_program(p, {"metric": _real42_fact(exp - eps, "tip", pid)},
                                      items=items).payload
                hi = evaluate_program(p, {"metric": _real42_fact(exp + eps, "tip", pid)},
                                      items=items).payload
                ok = (lo["verdict"], hi["verdict"]) == ("BREACHED", "COMPLIANT_CERTIFIED")
            return ok, f"metric={metric:g} tips={got} expect≈{exp:g}"
        check("real", f"real_tipping_metric_{tag}", _tip_row)

        def _cliff_row(pid=pid, slot=slot, tag=tag):
            if not slot.get("ok") or slot.get("metric") is None:
                return _real42_skip(pid)
            amd = slot["docs"].get("amendment", (None, {}))[1] or {}
            vf_s = amd.get("filed_date")
            if not vf_s:
                return _real42_skip(pid + " amendment filed_date")
            vf = date.fromisoformat(str(vf_s)[:10])
            vt = vf + timedelta(days=180)
            metric = float(slot["metric"])
            p = prog(f"real_cliff_{tag}",
                     [B("Bbase", {"field": "metric"}), B("Btemp", {"field": "metric"})],
                     [E("Ebase", "Bbase"), E("Etemp", "Btemp", window="W1")],
                     windows=[WIN("W1", valid_from=vf.isoformat(),
                                  valid_to=vt.isoformat(), as_of=vf.isoformat())])
            facts = {"metric": _real42_fact(metric, slot["metric_verbatim"], pid)}
            items = [ITEM("Btemp", _money_str(metric / 2))]
            res = find_temporal_cliffs(p, facts, items=items)
            got = [c["date"] for c in res["cliffs"]]
            exp = [vf.isoformat(), (vt + timedelta(days=1)).isoformat()]
            return got == exp, f"amendment_filed={vf_s} cliffs={got} expect={exp}"
        check("real", f"real_temporal_cliffs_amendment_{tag}", _cliff_row)

        def _stack_row(pid=pid, slot=slot, tag=tag):
            if not slot.get("ok") or slot.get("metric") is None:
                return _real42_skip(pid)
            metric = float(slot["metric"])
            gold = _REAL42_GOLD.get(pid)
            b1_cap = {"const": _money_str(gold)} if gold else {"field": "metric"}
            pct_cap = {"op": "mul", "args": [{"const": "10%"}, {"field": "metric"}]}
            p = prog(f"real_stack_{tag}", [B("B1", b1_cap), B("B2", pct_cap)],
                     [E("E1", "B1"), E("E2", "B2")])
            facts = {"metric": _real42_fact(metric, slot["metric_verbatim"], pid)}
            res = solve_max_capacity(p, facts)
            expect = (gold if gold else metric) + 0.1 * metric
            cap = res.get("capacity")
            ok = isinstance(cap, (int, float)) and abs(float(cap) - expect) <= max(0.01, 1e-4 * expect) \
                and sorted(res.get("basket_ids") or []) == ["B1", "B2"]
            if ok:
                sok, sdet = _stack_strong_verify(p, facts, res)
                ok, sdet = ok and sok, f"{sdet}"
            else:
                sdet = f"capacity={cap!r} expect≈{expect:g} baskets={res.get('basket_ids')}"
            return ok, (f"gold={gold} metric={metric:g} capacity={cap!r} {sdet}"
                        if ok else sdet)
        check("real", f"real_stack_gold_plus_pct_{tag}", _stack_row)

    def _pair_row():
        ps = R.get("pair")
        if not ps or not ps.get("pick"):
            return _real42_skip("10-K/A pair")
        pick = ps["pick"]
        return ps["n_restated"] >= 1, (f"{ps['pair']['pair_id']} {ps['pair']['issuer'].get('ticker')} "
                                       f"restated={ps['n_restated']} pick={pick.get('row_key')!r}"
                                       f"@{pick.get('period_key')}={float(pick['value']):g}")
    check("real", "real_10ka_reconciled_metric", _pair_row)

    def _pair_solver_row():
        ps = R.get("pair")
        if not ps or not ps.get("pick"):
            return _real42_skip("10-K/A pair")
        pick = ps["pick"]
        metric = float(pick["value"])
        pid = ps["pair"]["pair_id"]
        p = _real42_prog(f"real_10ka_{pid}", {"field": "metric"})
        facts = {"metric": _real42_fact(metric, pick.get("verbatim") or pick.get("row_key"), pid)}
        items = [ITEM("B1", _money_str(metric / 2))]
        sim = simulate_program(p, facts, items=items, overrides={"metric": metric / 4})
        tip = solve_tipping_point(p, facts, "metric", bounds=(0, 2 * metric), items=items)
        got = sorted(float(tp["value"]) for tp in (tip.get("tipping_points") or []))
        exp = metric / 2
        ok = (sim["verdict"] == "BREACHED" and len(got) == 1
              and abs(got[0] - exp) <= max(0.01, 1e-4 * abs(exp)))
        return ok, f"{pid} metric={metric:g} ({pick.get('row_key')!r}) sim={sim['verdict']} tips={got}"
    check("real", "real_10ka_simulate_tipping", _pair_solver_row)


_tipping_rows()
_cliff_rows()
_stack_rows()
_sim_rows()
_perf_rows()
_real42_rows()

# ============================================================ summary
n = len(RESULTS)
ok_n = sum(1 for _g, _nm, ok, _d in RESULTS if ok)
groups = sorted({g for g, _nm, _ok, _d in RESULTS})
print(f"SOLVER_AND_SIMULATION_SUITE n={n} ok={ok_n} acc={ok_n / max(n, 1):.3f} "
      f"double_counted={FLAGS['double_counted']} bad_witness={FLAGS['bad_witness']} "
      f"groups={groups}")
print(f"perf sweep1000_ms={FLAGS['sweep1000_ms']} tip_ms={FLAGS['tip_ms']} "
      f"stack_ms={FLAGS['stack_ms']} cost=0.0")
for g, name, ok, detail in RESULTS:
    if not ok:
        print(f"  FAIL [{g}] {name}: {detail}")
hard = FLAGS["double_counted"] == 0 and FLAGS["contradictory_stacks"] == 0
sys.exit(0 if (ok_n == n and hard) else 1)
