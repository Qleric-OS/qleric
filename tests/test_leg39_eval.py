"""Hermetic $0 tests for Leg 39.2: deterministic evaluator, ProgramTrace, replay.

Covers bottom-up nested exceptions, per-item/aggregate baskets with
greater-of dynamic caps, aggregate hole gate (incl. amount_expr holes),
bitemporal window snap-back, struck exclusion (facts, items, spans),
currency mismatch, post_cap own-item cycles, scale handling, offline
replay (self + external facts), >=15 rehashed tamper vectors, and
cert_bundle program_trace wiring (back-compatible when absent).

23105 owns appended edge tests in tests/test_leg39.py and
evals/eval_leg39.py; this file is the slice-2 owner's suite.

Run: python3 -m unittest tests.test_leg39_eval -v
"""
from __future__ import annotations

import copy
import time
import unittest

from qleric.certify.logic import (
    ProgramCycleError,
    evaluate_program,
    program_trace_sha256,
    replay_program_trace,
    validate_program_trace,
)
from qleric.documents import Document, Page
from qleric.verify import (
    build_cert_bundle,
    cert_bundle_sha256,
    validate_cert_bundle,
    verify_cert_bundle,
)

PRED = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}


def _g(value, **kw):
    rec = {"value": value, "grounded": True, "verbatim": str(value),
           "page_number": 1, "doc_id": "d1"}
    rec.update(kw)
    return rec


def _prog(**over):
    raw = {"program_id": "prog1", "predicate": dict(PRED), "base_rule": "DENY"}
    raw.update(over)
    return raw


CAP_PROG = _prog(
    conditions=[{"condition_id": "C1", "expr": {"const": True}}],
    baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"greater_of": [
                  {"const": "$5M"},
                  {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]}}],
    exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                 "conditions": ["C1"], "basket_id": "B1"}])
CAP_FACTS = {"metric": _g("$100,000,000", verbatim="Metric $100,000,000")}
CAP_ITEMS = [{"item_id": "i1", "amount": "$6M"}, {"item_id": "i2", "amount": "$3M"}]


def _clean_trace():
    return evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS).to_dict()


def _rehash(trace):
    trace["trace_sha256"] = program_trace_sha256(trace)
    return trace


class TestEvaluatorCore(unittest.TestCase):
    def test_greater_of_aggregate_compliant(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS)
        self.assertEqual(tr.outcome, "ALLOW")
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        agg = tr.payload["baskets"][0]["aggregate"]
        self.assertEqual(agg["cap"]["value"], 10000000.0)
        self.assertEqual(agg["total"], 9000000.0)
        self.assertAlmostEqual(agg["utilization"], 0.9)
        self.assertEqual(agg["headroom"], 1000000.0)
        self.assertEqual(validate_program_trace(tr.to_dict()), [])

    def test_leaf_coordinates_recorded(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS)
        leaves = {leaf["ref"]: leaf for leaf in tr.payload["leaves"]}
        self.assertEqual(leaves["metric"]["doc_id"], "d1")
        self.assertEqual(leaves["metric"]["page_number"], 1)
        self.assertEqual(leaves["metric"]["raw_value"], "$100,000,000")

    def test_base_rule_when_no_exception(self):
        tr = evaluate_program(_prog(), {})
        self.assertEqual((tr.outcome, tr.verdict), ("DENY", "COMPLIANT_CERTIFIED"))

    def test_nested_double_negation_bottom_up(self):
        prog = _prog(
            conditions=[{"condition_id": c, "expr": {"field": f}}
                        for c, f in (("C1", "f1"), ("C2", "f2"), ("C3", "f3"))],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                         "exceptions": [
                             {"exception_id": "E1a", "effect": "DENY", "conditions": ["C2"],
                              "exceptions": [
                                  {"exception_id": "E1a1", "effect": "ALLOW",
                                   "conditions": ["C3"]}]}]}])
        t = evaluate_program(prog, {"f1": _g(True), "f2": _g(True), "f3": _g(True)})
        self.assertEqual(t.outcome, "ALLOW")
        t = evaluate_program(prog, {"f1": _g(True), "f2": _g(True), "f3": _g(False)})
        self.assertEqual(t.outcome, "DENY")
        t = evaluate_program(prog, {"f1": _g(False), "f2": _g(True), "f3": _g(True)})
        self.assertEqual(t.outcome, "DENY")
        statuses = {b["node_id"]: b["status"] for b in t.payload["branches"]}
        self.assertEqual(statuses["E1a"], "inactive")  # parent inactive: skipped, recorded
        self.assertEqual(statuses["E1a1"], "inactive")

    def test_later_active_sibling_wins(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]},
                        {"exception_id": "E2", "effect": "REQUIRE", "conditions": ["C1"]}])
        tr = evaluate_program(prog, {})
        self.assertEqual(tr.outcome, "REQUIRE")
        self.assertEqual(tr.payload["winning_node_id"], "E2")

    def test_ungrounded_guard_needs_review(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"field": "missing_flag"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        tr = evaluate_program(prog, {})
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertIsNone(tr.payload["branches"][0]["outcome_effect"])


class TestBaskets(unittest.TestCase):
    def test_aggregate_breach_flips_to_base(self):
        items = [{"item_id": "i1", "amount": "$7M"}, {"item_id": "i2", "amount": "$4M"}]
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=items)
        self.assertEqual(tr.verdict, "BREACHED")
        self.assertEqual(tr.outcome, "DENY")
        self.assertTrue(tr.payload["baskets"][0]["aggregate"]["breached"])

    def test_per_item_cap(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "per_item_cap": {"const": "$5M"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])
        tr = evaluate_program(prog, {}, items=[{"item_id": "i1", "amount": "$6M"}])
        self.assertEqual(tr.verdict, "BREACHED")
        sub = tr.payload["baskets"][0]["per_item"]
        self.assertFalse(sub["items"][0]["within_cap"])
        tr = evaluate_program(prog, {}, items=[{"item_id": "i1", "amount": "$4M"}])
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")

    def test_basket_id_items_routing(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"const": "$10M"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])
        items = [{"item_id": "i1", "amount": "$9M"},                      # unrouted: counts
                 {"item_id": "i2", "amount": "$9M", "basket_id": "OTHER"}]  # excluded here
        tr = evaluate_program(prog, {}, items=items)
        self.assertEqual(tr.payload["baskets"][0]["aggregate"]["total"], 9000000.0)
        self.assertEqual(tr.payload["baskets"][0]["excluded_items"],
                         [{"item_id": "i2", "reason": "basket_mismatch"}])

    def test_winning_basket_missing_items_needs_review(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS)
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertEqual(tr.payload["baskets"][0]["status"], "needs_review")

    def test_nonwinning_basket_does_not_poison(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": False}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"field": "missing_metric"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])
        tr = evaluate_program(prog, {}, items=[{"item_id": "i1", "amount": "$1M"}])
        self.assertEqual(tr.outcome, "DENY")
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        self.assertEqual(tr.payload["baskets"][0]["status"], "needs_review")
        self.assertTrue(tr.payload["baskets"][0]["errors"])

    def test_currency_mismatch_fails_closed(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS,
                              items=[{"item_id": "i1", "amount": "€7M"}])
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        codes = {e["code"] for e in tr.payload["errors"]}
        self.assertIn("UNIT_OR_CURRENCY_MISMATCH", codes)

    def test_item_scale_and_leaf_rate(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "per_item_cap": {"op": "mul", "args": [
                          {"const": 0.15},
                          {"field": "metric", "as": "money",
                           "currency": "USD", "rate": 1000}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])
        tr = evaluate_program(prog, {"metric": _g("$1,000")},
                              items=[{"item_id": "i1", "amount": "$100,000"}])
        # $1,000 at rate 1000 = $1,000,000; 15% = $150,000 cap.
        self.assertEqual(tr.payload["baskets"][0]["cap_value"], 150000.0)
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        tr = evaluate_program(CAP_PROG, CAP_FACTS,
                              items=[{"item_id": "i1", "amount": "$5M", "scale": 2}])
        self.assertEqual(tr.payload["baskets"][0]["aggregate"]["total"], 10000000.0)


class TestHoleGate(unittest.TestCase):
    def test_blocking_hole_needs_review(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS,
                              holes=[{"id": "h1", "kind": "BLOCKING_HOLE"}])
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertEqual(tr.payload["baskets"][0]["completeness"], "blocking_holes")

    def test_bounded_hole_within_headroom_passes(self):
        # Headroom is $1M; a $500k bounded hole still cannot breach.
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS,
                              holes=[{"id": "h1", "amount": "$500K"}])
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        self.assertEqual(tr.payload["baskets"][0]["completeness"],
                         "bounded_holes_within_headroom")

    def test_amount_expr_hole_over_headroom_blocks(self):
        tr = evaluate_program(CAP_PROG, {"metric": CAP_FACTS["metric"],
                                         "worst": _g("$5M")},
                              items=CAP_ITEMS,
                              holes=[{"id": "h1", "amount_expr": {"field": "worst"}}])
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")

    def test_amount_expr_hole_within_headroom_passes(self):
        tr = evaluate_program(CAP_PROG, {"metric": CAP_FACTS["metric"],
                                         "worst": _g("$500K")},
                              items=CAP_ITEMS,
                              holes=[{"id": "h1", "amount_expr": {"field": "worst"}}])
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")

    def test_non_blocking_hole_recorded_only(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS,
                              holes=[{"id": "h1", "blocking": False}])
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")


class TestTemporal(unittest.TestCase):
    SNAP = _prog(
        conditions=[{"condition_id": "C1", "expr": {"const": True}}],
        temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2025-03-01",
                           "valid_from": "2025-01-01", "valid_to": "2025-06-30",
                           "filed_as_of": "2025-01-01"}],
        exceptions=[{"exception_id": "Ebase", "effect": "ALLOW", "conditions": ["C1"]},
                    {"exception_id": "Ewaiver", "effect": "DENY", "conditions": ["C1"],
                     "temporal_window_id": "W1"}])

    def test_snap_back(self):
        tr = evaluate_program(self.SNAP, {}, valid_as_of="2025-03-01")
        self.assertEqual(tr.outcome, "DENY")
        tr = evaluate_program(self.SNAP, {}, valid_as_of="2025-09-01")
        self.assertEqual(tr.outcome, "ALLOW")  # snapped back to Ebase
        self.assertTrue(any(s["reason"] == "after_valid_to"
                            for s in tr.payload["superseded"]))

    def test_filed_as_of_hides_late_window(self):
        tr = evaluate_program(self.SNAP, {}, valid_as_of="2025-03-01",
                              filed_as_of="2024-12-01")
        self.assertEqual(tr.outcome, "ALLOW")

    def test_window_default_date_from_window_stamp(self):
        tr = evaluate_program(self.SNAP, {})
        self.assertEqual(tr.outcome, "DENY")  # window as_of 2025-03-01 is in-window

    def test_tied_windows_conflict_needs_review(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            temporal_windows=[{"window_id": "W1", "field": "m", "as_of": "2025-03-01",
                               "valid_from": "2025-01-01", "filed_as_of": "2025-01-01"}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                         "temporal_window_id": "W1"}])
        rules = [{"node_id": "E1", "candidate_id": "WX", "valid_from": "2025-01-01",
                  "filed_at": "2025-01-01", "as_of": "2025-03-01"}]
        tr = evaluate_program(prog, {}, temporal_rules=rules)
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertIn("TEMPORAL_CONFLICT", {e["code"] for e in tr.payload["errors"]})


class TestStruckAndGrounding(unittest.TestCase):
    def test_struck_fact_excluded(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"field": "flag"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        tr = evaluate_program(prog, {"flag": _g(True, struck=True)})
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertEqual(tr.payload["excluded_struck_spans"][0]["ref"], "flag")

    def test_struck_item_excluded_from_aggregate(self):
        items = [{"item_id": "i1", "amount": "$6M"},
                 {"item_id": "i2", "amount": "$9M", "struck": True}]
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=items)
        self.assertEqual(tr.payload["baskets"][0]["aggregate"]["total"], 6000000.0)
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        self.assertEqual(tr.payload["excluded_struck_spans"][0]["ref"], "i2")

    def test_caller_struck_spans_recorded(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS,
                              struck_spans=[{"ref": "s1", "doc_id": "d1",
                                             "page_number": 2, "verbatim": "old text"}])
        self.assertEqual(tr.payload["excluded_struck_spans"][0]["ref"], "s1")

    def test_docs_grounding(self):
        doc = Document(format="TXT",
                       pages=[Page(number=1, text="Metric $100,000,000 threshold set here.")],
                       meta={})
        docs = [("d1", doc, "base")]
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS, docs=docs)
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")
        bad = {"metric": _g("$100,000,000", verbatim="Metric $999 not present")}
        tr = evaluate_program(CAP_PROG, bad, items=CAP_ITEMS, docs=docs)
        self.assertEqual(tr.verdict, "NEEDS_REVIEW")
        self.assertTrue(any(e["code"] == "UNGROUNDED_GUARD" or e["code"] == "CAP_UNRESOLVED"
                            or "verbatim not located" in e["reason"]
                            for e in tr.payload["errors"]))

    def test_items_snapshot_preserves_raw_caller_items(self):
        doc = Document(format="TXT",
                       pages=[Page(number=1, text="Metric $100,000,000 threshold set here.")],
                       meta={})
        docs = [("d1", doc, "base")]
        items = [{"item_id": "i1", "amount": "$6M", "doc_id": "d1",
                  "verbatim": "Item span not in the doc"}]
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=items, docs=docs)
        # Prescan flags the working copy struck/unlocated...
        self.assertNotIn("struck", items[0])
        # ...but the trace input snapshot preserves the raw caller item.
        self.assertEqual(tr.payload["inputs"]["items"], items)
        self.assertNotIn("struck", tr.payload["inputs"]["items"][0])


class TestCycles(unittest.TestCase):
    def _cyc_prog(self, mode):
        return _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            baskets=[{"basket_id": "B1", "cycle_mode": mode,
                      "aggregate_cap": {"op": "mul", "args": [
                          {"const": "10%"}, {"field": "metric"}]}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])

    def test_post_cap_own_items_raises(self):
        facts = {"metric": {"value": "$100M", "grounded": True, "depends_on": ["items"]}}
        with self.assertRaises(ProgramCycleError):
            evaluate_program(self._cyc_prog("post_cap"), facts,
                             items=[{"item_id": "i1", "amount": "$1M"}])

    def test_pre_cap_cuts_basket_edge(self):
        facts = {"metric": {"value": "$100M", "grounded": True, "depends_on": ["items"]}}
        tr = evaluate_program(self._cyc_prog("pre_cap"), facts,
                              items=[{"item_id": "i1", "amount": "$1M"}])
        self.assertEqual(tr.payload["baskets"][0]["cap_value"], 10000000.0)
        self.assertEqual(tr.verdict, "COMPLIANT_CERTIFIED")

    def test_derived_spec_cycle_raises(self):
        specs = [{"name": "a", "expr": {"field": "b"}},
                 {"name": "b", "expr": {"field": "a"}}]
        with self.assertRaises(ProgramCycleError):
            evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS, derived_specs=specs)


class TestReplay(unittest.TestCase):
    def test_self_replay_ok(self):
        d = _clean_trace()
        rep = replay_program_trace(d)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertLess(rep["wall_ms"], 50.0)

    def test_external_facts_replay_ok(self):
        d = _clean_trace()
        rep = replay_program_trace(d, CAP_FACTS, items=CAP_ITEMS)
        self.assertTrue(rep["ok"], rep["errors"])

    def test_external_facts_tampered_value_caught(self):
        d = _clean_trace()
        bad_facts = {"metric": _g("$50,000,000")}  # cap becomes $5M < $9M total
        rep = replay_program_trace(d, bad_facts, items=CAP_ITEMS)
        self.assertFalse(rep["ok"])

    def test_program_first_calling_convention(self):
        d = _clean_trace()
        rep = replay_program_trace(CAP_PROG, d)
        self.assertTrue(rep["ok"], rep["errors"])

    def test_naive_tamper_sha_caught(self):
        d = _clean_trace()
        d["outcome"] = "DENY"
        rep = replay_program_trace(d)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("trace_sha256" in e for e in rep["errors"]))

    def test_rehashed_tamper_vectors(self):
        clean = _clean_trace()

        def mut(path, value):
            d = copy.deepcopy(clean)
            cur = d
            for p in path[:-1]:
                cur = cur[p]
            cur[path[-1]] = value
            return _rehash(d)

        vectors = [
            ("cap value", mut(("baskets", 0, "aggregate", "cap", "value"), 1.0)),
            ("outcome", mut(("outcome",), "DENY")),
            ("verdict", mut(("verdict",), "NEEDS_REVIEW")),
            ("branch status", mut(("branches", 0, "status"), "inactive")),
            ("branch effect", mut(("branches", 0, "effect"), "DENY")),
            ("basket total", mut(("baskets", 0, "aggregate", "total"), 1.0)),
            ("utilization", mut(("baskets", 0, "aggregate", "utilization"), 0.1)),
            ("headroom", mut(("baskets", 0, "aggregate", "headroom"), 999.0)),
            ("item amount", mut(("baskets", 0, "aggregate", "items", 0, "amount", "value"), 1.0)),
            ("leaf raw", mut(("leaves", 0, "raw_value"), "$1")),
            ("leaf doc", mut(("leaves", 0, "doc_id"), "dX")),
            ("winning node", mut(("winning_node_id",), "E9")),
            ("condition value", mut(("conditions", 0, "value"), False)),
            ("program base", mut(("program", "base_rule"), "ALLOW")),
            ("program effect", mut(("program", "exceptions", 0, "effect"), "DENY")),
            ("breached flag", mut(("baskets", 0, "breached"), True)),
        ]
        # Dropped aggregate item (inputs retained -> replay recomputes it).
        d = copy.deepcopy(clean)
        del d["baskets"][0]["aggregate"]["items"][0]
        vectors.append(("dropped basket item", _rehash(d)))
        # Dropped superseded entry on a snap-back trace.
        snap = evaluate_program(TestTemporal.SNAP, {}, valid_as_of="2025-09-01").to_dict()
        snap["superseded"] = []
        vectors.append(("dropped superseded", _rehash(snap)))
        # Cleared errors on a needs-review trace.
        nr = evaluate_program(CAP_PROG, CAP_FACTS,
                              items=[{"item_id": "i1", "amount": "€7M"}]).to_dict()
        nr["errors"] = []
        vectors.append(("cleared errors", _rehash(nr)))
        # Swapped cycle_mode on a post_cap derived-metric trace.
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            baskets=[{"basket_id": "B1", "cycle_mode": "post_cap",
                      "aggregate_cap": {"field": "cap_metric"}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW",
                         "conditions": ["C1"], "basket_id": "B1"}])
        specs = [{"name": "cap_metric", "type": "money", "currency": "USD",
                  "expr": {"const": "$10M"}}]
        post = evaluate_program(prog, {}, items=[{"item_id": "i1", "amount": "$1M"}],
                                derived_specs=specs).to_dict()
        self.assertEqual(post["verdict"], "COMPLIANT_CERTIFIED", post["errors"])
        post["program"]["baskets"][0]["cycle_mode"] = "pre_cap"  # derived metric invisible pre_cap
        vectors.append(("swapped cycle_mode", _rehash(post)))
        self.assertGreaterEqual(len(vectors), 15)
        for name, bad in vectors:
            with self.subTest(vector=name):
                self.assertFalse(replay_program_trace(bad)["ok"], name)

    def test_dropped_item_external_facts_caught(self):
        d = _clean_trace()
        # Forge consistently: drop item from both baskets and inputs, fix totals.
        d["inputs"]["items"] = d["inputs"]["items"][:1]
        d["baskets"][0]["aggregate"]["items"] = d["baskets"][0]["aggregate"]["items"][:1]
        d["baskets"][0]["aggregate"]["total"] = 6000000.0
        d["baskets"][0]["aggregate"]["utilization"] = 0.6
        d["baskets"][0]["aggregate"]["headroom"] = 4000000.0
        d["baskets"][0]["total"] = 6000000.0
        d["baskets"][0]["utilization"] = 0.6
        d["baskets"][0]["headroom"] = 4000000.0
        _rehash(d)
        # Self-replay cannot see it (inputs were forged too)...
        # ...but replay against the true external facts can.
        self.assertFalse(replay_program_trace(d, CAP_FACTS, items=CAP_ITEMS)["ok"])

    def test_temporal_rules_self_replay(self):
        prog = _prog(
            conditions=[{"condition_id": "C1", "expr": {"const": True}}],
            exceptions=[{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"]}])
        rules = [{"node_id": "E1", "candidate_id": "WX", "valid_from": "2025-01-01",
                  "valid_to": "2025-06-30", "as_of": "2025-03-01"}]
        tr = evaluate_program(prog, {}, valid_as_of="2025-09-01", temporal_rules=rules)
        self.assertEqual(tr.outcome, "DENY")  # external window lapsed: E1 inactive
        self.assertTrue(tr.payload["inputs"]["temporal_rules"])
        rep = replay_program_trace(tr.to_dict())
        self.assertTrue(rep["ok"], rep["errors"])
        rep_ext = replay_program_trace(tr.to_dict(), temporal_rules=rules)
        self.assertTrue(rep_ext["ok"], rep_ext["errors"])


class TestCertBundleWiring(unittest.TestCase):
    def _docs(self):
        texts = ["Section 9 Fee.\nThe Company shall not restrict assignment.\n"
                 "Metric $100,000,000 threshold set here.\n"]
        doc = Document(format="TXT", pages=[Page(number=1, text=texts[0])], meta={})
        return [("d1", doc, "base")]

    def test_bundle_with_rule_program(self):
        bundle = build_cert_bundle(
            self._docs(), PRED, rule_program=CAP_PROG,
            program_facts=CAP_FACTS, program_items=CAP_ITEMS)
        self.assertIn("program_trace", bundle)
        self.assertEqual(validate_cert_bundle(bundle), [])
        rep = verify_cert_bundle(bundle)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertIs(rep["checks"]["program_trace"], True)
        rep_docs = verify_cert_bundle(bundle, self._docs())
        self.assertTrue(rep_docs["ok"], rep_docs["errors"])

    def test_bundle_with_trace_object(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS)
        bundle = build_cert_bundle(self._docs(), PRED, program_trace=tr)
        self.assertTrue(verify_cert_bundle(bundle)["ok"])

    def test_legacy_bundle_unchanged(self):
        bundle = build_cert_bundle(self._docs(), PRED)
        self.assertNotIn("program_trace", bundle)
        self.assertEqual(validate_cert_bundle(bundle), [])
        rep = verify_cert_bundle(bundle)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertIsNone(rep["checks"]["program_trace"])

    def test_rehashed_bundle_tamper_caught(self):
        bundle = build_cert_bundle(
            self._docs(), PRED, rule_program=CAP_PROG,
            program_facts=CAP_FACTS, program_items=CAP_ITEMS)
        bad = copy.deepcopy(bundle)
        bad["program_trace"]["baskets"][0]["aggregate"]["cap"]["value"] = 1.0
        bad["program_trace"]["trace_sha256"] = program_trace_sha256(bad["program_trace"])
        bad["bundle_sha256"] = cert_bundle_sha256(bad)
        rep = verify_cert_bundle(bad)
        self.assertFalse(rep["ok"])
        self.assertIs(rep["checks"]["program_trace"], False)
        self.assertTrue(rep["errors"])  # never ok=False with empty errors

    def test_build_rejects_invalid_trace(self):
        tr = evaluate_program(CAP_PROG, CAP_FACTS, items=CAP_ITEMS).to_dict()
        tr["outcome"] = "DENY"  # sha now stale
        with self.assertRaises(ValueError):
            build_cert_bundle(self._docs(), PRED, program_trace=tr)

    def test_rehashed_fabricated_verbatim_caught_with_docs(self):
        bundle = build_cert_bundle(
            self._docs(), PRED, rule_program=CAP_PROG,
            program_facts=CAP_FACTS, program_items=CAP_ITEMS)
        bad = copy.deepcopy(bundle)
        bad["program_trace"]["inputs"]["fields"]["metric"]["verbatim"] = \
            "Metric $999 fabricated span"
        bad["program_trace"]["trace_sha256"] = program_trace_sha256(bad["program_trace"])
        bad["bundle_sha256"] = cert_bundle_sha256(bad)
        rep = verify_cert_bundle(bad, self._docs())
        self.assertFalse(rep["ok"])
        self.assertIs(rep["checks"]["program_trace"], False)
        self.assertTrue(rep["errors"])


class TestPerfSanity(unittest.TestCase):
    def test_evaluate_replay_fast(self):
        t0 = time.perf_counter()
        for _ in range(20):
            d = _clean_trace()
            self.assertTrue(replay_program_trace(d)["ok"])
        self.assertLess(time.perf_counter() - t0, 2.0)


if __name__ == "__main__":
    unittest.main()
