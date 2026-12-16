"""Hermetic $0 tests for Leg 46.2: covenant capacity economic diff.

Program-mode fixtures (diff_program_capacity) cover loosenings,
tightenings, locator-grounded deletions, newly uncapped carve-outs,
temporary waiver arbitrage, greater-of flips, cosmetic no-ops, the
locator-required hard reject, and both asymmetric-compile traps.
Docs-mode fixtures (diff_covenant_capacity) prove the shared-AST lock:
pre compiles once, post splices only mutated components (unchanged
BasketSpec identity shared), mutated compilation sees mutated texts
only, and cosmetic amendments short-circuit at $0.

Sign convention throughout: delta = after - before (post minus pre).
"""
from __future__ import annotations

import copy
import unittest

from qleric import diff_covenant_capacity, diff_program_capacity
from qleric.documents import Document, Page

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


def _allow_exc(eid, basket_id, conditions=("C1",), **kw):
    exc = {"exception_id": eid, "effect": "ALLOW", "conditions": list(conditions)}
    if basket_id is not None:
        exc["basket_id"] = basket_id
    exc.update(kw)
    return exc


def _basket(bid, per=None, agg=None, mode="pre_cap", **kw):
    b = {"basket_id": bid, "cycle_mode": mode}
    if per is not None:
        b["per_item_cap"] = per
    if agg is not None:
        b["aggregate_cap"] = agg
    b.update(kw)
    return b


COND_TRUE = [{"condition_id": "C1", "expr": {"const": True}}]
METRIC_FACTS = {"metric": _g("$100,000,000", verbatim="Metric $100,000,000")}

TWO_BASKET_BEFORE = _prog(
    conditions=COND_TRUE,
    baskets=[_basket("B1", agg={"const": "$25M"}),
             _basket("B2", agg={"const": "$15M"})],
    exceptions=[_allow_exc("E1", "B1"), _allow_exc("E2", "B2")])

TWO_BASKET_WIDE = _prog(
    conditions=COND_TRUE,
    baskets=[_basket("B1", agg={"const": "$40M"}),
             _basket("B2", agg={"const": "$15M"})],
    exceptions=[_allow_exc("E1", "B1"), _allow_exc("E2", "B2")])

LOC_WIDE = {"mutated": ["B1"], "unchanged": ["B2", "E1", "E2", "C1"]}


class TestProgramDiff(unittest.TestCase):
    def test_widen_delta_card_and_tipping(self):
        res = diff_program_capacity(
            TWO_BASKET_BEFORE, TWO_BASKET_WIDE, METRIC_FACTS,
            locator=LOC_WIDE, target_field="metric")
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], 40_000_000.0)
        self.assertEqual(res["capacity_after"], 55_000_000.0)
        # sign convention: post minus pre
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertEqual(res["delta_pct"], 37.5)
        self.assertEqual(res["direction"], "LOOSENED")
        self.assertIn("after - before", res["sign_convention"])
        card = res["economic_impact_card"]
        self.assertEqual(card["delta_usd"], 15_000_000.0)
        by_bid = {e["basket_id"]: e for e in res["per_basket"]}
        self.assertEqual(by_bid["B1"]["change"], "WIDENED")
        self.assertEqual(by_bid["B2"]["change"], "UNCHANGED")
        self.assertEqual(res["new_unbounded_loopholes"], [])

    def test_tighten_delta(self):
        res = diff_program_capacity(
            TWO_BASKET_WIDE, TWO_BASKET_BEFORE, METRIC_FACTS,
            locator=LOC_WIDE, include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], -15_000_000.0)
        self.assertEqual(res["direction"], "TIGHTENED")

    def test_tipping_point_inferred_moves_with_cap(self):
        # Condition metric >= cap tips when metric crosses the cap value.
        prog_b = _prog(
            conditions=[{"condition_id": "C1",
                         "expr": {"op": "ge", "args": [{"field": "metric"},
                                                       {"const": "$25M"}]}}],
            baskets=[_basket("B1", agg={"const": "$25M"})],
            exceptions=[_allow_exc("E1", "B1")])
        prog_a = copy.deepcopy(prog_b)
        prog_a["conditions"][0]["expr"]["args"][1] = {"const": "$40M"}
        prog_a["baskets"][0]["aggregate_cap"] = {"const": "$40M"}
        res = diff_program_capacity(
            prog_b, prog_a, METRIC_FACTS,
            locator={"mutated": ["B1", "C1"], "unchanged": ["E1"]})
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["tipping_target_field"], "metric")
        self.assertAlmostEqual(res["tipping_point_before"], 25_000_000.0, delta=1.0)
        self.assertAlmostEqual(res["tipping_point_after"], 40_000_000.0, delta=1.0)
        self.assertAlmostEqual(res["tipping_delta"], 15_000_000.0, delta=2.0)

    def test_locator_required_hard_reject(self):
        res = diff_program_capacity(TWO_BASKET_BEFORE, TWO_BASKET_WIDE, {})
        self.assertEqual(res["status"], "UNRESOLVED_CLAUSE_DIFF")
        self.assertEqual(res["code"], "LOCATOR_REQUIRED")
        self.assertIsNone(res["delta_usd"])
        self.assertIsNone(res["capacity_before"])
        self.assertIsNone(res["capacity_after"])
        self.assertEqual(res["new_unbounded_loopholes"], [])
        self.assertEqual(res["new_temporal_arbitrage"], [])

    def test_asymmetric_omission_rejected_e01(self):
        after = _prog(conditions=COND_TRUE,
                      baskets=[_basket("B1", agg={"const": "$25M"})],
                      exceptions=[_allow_exc("E1", "B1")])
        res = diff_program_capacity(
            TWO_BASKET_BEFORE, after, {},
            locator={"unchanged": ["B1", "B2", "E1", "E2", "C1"]})
        self.assertEqual(res["status"], "UNRESOLVED_CLAUSE_DIFF")
        self.assertEqual(res["code"], "ASYMMETRIC_COMPILATION")
        # never a fabricated -$15M tightening
        self.assertIsNone(res["delta_usd"])
        self.assertEqual(res["new_unbounded_loopholes"], [])

    def test_asymmetric_reverse_rejected_e02(self):
        before = _prog(conditions=COND_TRUE,
                       baskets=[_basket("B1", agg={"const": "$25M"})],
                       exceptions=[_allow_exc("E1", "B1")])
        res = diff_program_capacity(
            before, TWO_BASKET_BEFORE, {},
            locator={"unchanged": ["B1", "E1", "C1"]})
        self.assertEqual(res["status"], "UNRESOLVED_CLAUSE_DIFF")
        self.assertEqual(res["code"], "ASYMMETRIC_COMPILATION")
        self.assertIsNone(res["delta_usd"])

    def test_grounded_deletion_emits_tightening(self):
        after = _prog(conditions=COND_TRUE,
                      baskets=[_basket("B1", agg={"const": "$25M"})],
                      exceptions=[_allow_exc("E1", "B1")])
        res = diff_program_capacity(
            TWO_BASKET_BEFORE, after, {},
            locator={"deleted": ["B2", "E2"], "unchanged": ["B1", "E1", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], -15_000_000.0)
        self.assertEqual(res["direction"], "TIGHTENED")
        by_bid = {e["basket_id"]: e for e in res["per_basket"]}
        self.assertEqual(by_bid["B2"]["change"], "REMOVED")

    def test_new_unbounded_loophole_e03(self):
        after = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("B1", agg={"const": "$25M"}),
                     _basket("B3", per={"const": "$5M"},
                             label="B3 uncapped carve-out presence")],
            exceptions=[_allow_exc("E1", "B1"), _allow_exc("E3", "B3")])
        before = _prog(conditions=COND_TRUE,
                       baskets=[_basket("B1", agg={"const": "$25M"})],
                       exceptions=[_allow_exc("E1", "B1")])
        res = diff_program_capacity(
            before, after, {},
            locator={"added": ["B3", "E3"], "unchanged": ["B1", "E1", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], 25_000_000.0)
        self.assertEqual(res["capacity_after"], "UNBOUNDED")
        self.assertIsNone(res["delta_usd"])  # both-finite rule, never coerced
        self.assertTrue(res["unbounded_after"])
        loopholes = res["new_unbounded_loopholes"]
        self.assertEqual([x["basket_id"] for x in loopholes], ["B3"])
        self.assertEqual(res["direction"], "LOOSENED")

    def test_closed_unbounded_loophole(self):
        after = _prog(conditions=COND_TRUE,
                      baskets=[_basket("B1", agg={"const": "$25M"})],
                      exceptions=[_allow_exc("E1", "B1")])
        before = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("B1", agg={"const": "$25M"}),
                     _basket("B3", per={"const": "$5M"},
                             label="B3 uncapped carve-out presence")],
            exceptions=[_allow_exc("E1", "B1"), _allow_exc("E3", "B3")])
        res = diff_program_capacity(
            before, after, {},
            locator={"deleted": ["B3", "E3"], "unchanged": ["B1", "E1", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], "UNBOUNDED")
        self.assertEqual(res["capacity_after"], 25_000_000.0)
        self.assertIsNone(res["delta_usd"])
        self.assertEqual([x["basket_id"] for x in res["closed_unbounded_loopholes"]],
                         ["B3"])
        self.assertEqual(res["direction"], "TIGHTENED")

    def test_cosmetic_identical_programs_zero_delta(self):
        res = diff_program_capacity(
            TWO_BASKET_BEFORE, copy.deepcopy(TWO_BASKET_BEFORE), {},
            locator={"unchanged": ["B1", "B2", "E1", "E2", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 0.0)
        self.assertEqual(res["delta_pct"], 0.0)
        self.assertEqual(res["direction"], "UNCHANGED")

    def test_temporal_waiver_arbitrage(self):
        before = _prog(
            conditions=COND_TRUE,
            baskets=[_basket("Bbase", agg={"const": "$5M"})],
            exceptions=[_allow_exc("Ebase", "Bbase")])
        after = _prog(
            conditions=COND_TRUE,
            temporal_windows=[{"window_id": "W1", "field": "m",
                               "as_of": "2026-03-01",
                               "valid_from": "2026-01-01",
                               "valid_to": "2026-06-30",
                               "filed_as_of": "2026-01-01"}],
            baskets=[_basket("Bbase", agg={"const": "$5M"}),
                     _basket("Btemp", agg={"const": "$9M"})],
            exceptions=[_allow_exc("Ebase", "Bbase"),
                        _allow_exc("Etemp", "Btemp", temporal_window_id="W1")])
        res = diff_program_capacity(
            before, after, {},
            locator={"added": ["Btemp", "W1", "Etemp"],
                     "unchanged": ["Bbase", "Ebase", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        arb = res["new_temporal_arbitrage"]
        self.assertEqual(len(arb), 1, arb)
        self.assertEqual(arb[0]["window_id"], "W1")
        self.assertEqual(arb[0]["valid_to"], "2026-06-30")
        self.assertEqual(arb[0]["post_snapback_date"], "2026-07-01")
        self.assertEqual(arb[0]["capacity_in_window"], 14_000_000.0)
        self.assertEqual(arb[0]["capacity_post_snapback"], 5_000_000.0)
        cliff_dates = [c["date"] for c in (res["temporal_cliffs_after"] or [])]
        self.assertIn("2026-07-01", cliff_dates)

    def test_greater_of_flip_loosens(self):
        facts = {"metric": _g("$50,000,000", verbatim="Metric $50,000,000")}
        cap_expr = [{"const": "$10M"},
                    {"pct_of": [{"const": "10%"}, {"field": "metric"}]}]
        before = _prog(conditions=COND_TRUE,
                       baskets=[_basket("B1", agg={"lesser_of": copy.deepcopy(cap_expr)})],
                       exceptions=[_allow_exc("E1", "B1")])
        after = _prog(conditions=COND_TRUE,
                      baskets=[_basket("B1", agg={"greater_of": copy.deepcopy(cap_expr)})],
                      exceptions=[_allow_exc("E1", "B1")])
        res = diff_program_capacity(
            before, after, facts,
            locator={"mutated": ["B1"], "unchanged": ["E1", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], 5_000_000.0)
        self.assertEqual(res["capacity_after"], 10_000_000.0)
        self.assertEqual(res["delta_usd"], 5_000_000.0)
        self.assertEqual(res["direction"], "LOOSENED")

    def test_both_unbounded_no_delta(self):
        prog = _prog(conditions=COND_TRUE,
                     exceptions=[_allow_exc("E1", None)])
        res = diff_program_capacity(
            prog, copy.deepcopy(prog), {},
            locator={"unchanged": ["E1", "C1"]}, include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], "UNBOUNDED")
        self.assertEqual(res["capacity_after"], "UNBOUNDED")
        self.assertIsNone(res["delta_usd"])
        self.assertEqual(res["direction"], "UNCHANGED")
        self.assertEqual(res["new_unbounded_loopholes"], [])


class TestCovenantProgramEntry(unittest.TestCase):
    def test_program_pair_via_temporal_wrapper(self):
        res = diff_covenant_capacity(
            before_program=TWO_BASKET_BEFORE, after_program=TWO_BASKET_WIDE,
            locator=LOC_WIDE, include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertEqual(res["source"], "programs")
        self.assertEqual(res["llm_calls"], 0)
        self.assertEqual(res["post_compilations"], 0)

    def test_program_pair_without_locator_rejected(self):
        res = diff_covenant_capacity(
            before_program=TWO_BASKET_BEFORE, after_program=TWO_BASKET_WIDE)
        self.assertEqual(res["status"], "UNRESOLVED_CLAUSE_DIFF")
        self.assertEqual(res["code"], "LOCATOR_REQUIRED")
        self.assertIsNone(res["delta_usd"])


# --- docs-mode fixtures -----------------------------------------------------

METRIC_SENT = "The Consolidated EBITDA is $100,000,000 for the period."
CAP_OLD = ("The Company may incur Indebtedness under the general basket "
           "in an aggregate principal amount not to exceed $25,000,000.")
CAP_NEW = ("The Company may incur Indebtedness under the general basket "
           "in an aggregate principal amount not to exceed $40,000,000.")
CAP2_SENT = ("The Company may incur Indebtedness under the builder basket "
             "in an aggregate principal amount not to exceed $15,000,000.")
E1_LABEL = ("Exception E1 permits Indebtedness under the General Basket "
            "when the Leverage Condition holds.")
E2_LABEL = ("Exception E2 permits Indebtedness under the Builder Basket "
            "when the Leverage Condition holds.")
ADDR_OLD = "Notices to the Administrative Agent at 100 Old Street."
ADDR_NEW = "Notices to the Administrative Agent at 200 New Avenue."

DPRED = {"predicate_id": "p1",
         "statement": ("The general indebtedness basket permits incurrence up to "
                       "the operative cap when the leverage condition holds"),
         "polarity_mode": "absence",
         "target_entities": ["Company", "Indebtedness"],
         "deontic_scope": ["permission"],
         "as_of_date": "2025-06-01"}


def _doc(text):
    return Document(format="TXT", pages=[Page(number=1, text=text)])


def _old_doc(addr=ADDR_OLD, cap=CAP_OLD):
    return _doc("\n".join([
        "Section 5.01 Indebtedness Baskets.",
        METRIC_SENT,
        cap,
        E1_LABEL,
        "Section 5.02 Builder Basket.",
        CAP2_SENT,
        E2_LABEL,
        "Section 8.01 Notices.",
        addr,
    ]))


def _new_doc(addr=ADDR_OLD, cap=CAP_NEW):
    return _doc("\n".join([
        "Section 5.01 Indebtedness Baskets.",
        METRIC_SENT,
        cap,
        E1_LABEL,
        "Section 5.02 Builder Basket.",
        CAP2_SENT,
        E2_LABEL,
        "Section 8.01 Notices.",
        addr,
    ]))


def _bind(value, verbatim):
    return {"value": value, "verbatim": verbatim, "doc_id": "base"}


def _full_candidate(cap_value, cap_sent):
    prog = {
        "program_id": "prog1", "predicate": dict(DPRED), "base_rule": "DENY",
        "conditions": [{"condition_id": "C1",
                        "expr": {"op": "ge", "args": [{"field": "metric"},
                                                      {"field": "cap"}]}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "cap"}},
                    {"basket_id": "B2", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "cap2"}}],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
             "basket_id": "B1", "label": E1_LABEL},
            {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
             "basket_id": "B2", "label": E2_LABEL}],
    }
    bindings = {"metric": _bind("$100,000,000", METRIC_SENT),
                "cap": _bind(cap_value, cap_sent),
                "cap2": _bind("$15,000,000", CAP2_SENT)}
    items = [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"},
             {"item_id": "i2", "amount": "$10M", "basket_id": "B2"}]
    return {"rule_program": prog, "bindings": bindings, "items": items}


def _partial_candidate():
    prog = {
        "program_id": "prog1", "predicate": dict(DPRED), "base_rule": "DENY",
        "conditions": [{"condition_id": "C1",
                        "expr": {"op": "ge", "args": [{"field": "metric"},
                                                      {"field": "cap"}]}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                     "aggregate_cap": {"field": "cap"}}],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
             "basket_id": "B1", "label": E1_LABEL}],
    }
    bindings = {"metric": _bind("$100,000,000", METRIC_SENT),
                "cap": _bind("$40,000,000", CAP_NEW)}
    items = [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"}]
    return {"rule_program": prog, "bindings": bindings, "items": items}


class DocProposer:
    """Prompt-keyed mock: widened partial iff $40M in input, else full pre."""

    def __init__(self):
        self.prompts = []

    def __call__(self, system, user, schema_hint=""):
        self.prompts.append(str(user))
        blob = str(user)
        if "amended clause" in blob or "$40,000,000" in blob:
            return copy.deepcopy(_partial_candidate())
        return copy.deepcopy(_full_candidate("$25,000,000", CAP_OLD))


class TestDocsMode(unittest.TestCase):
    def test_docs_widen_shared_ast_identity_and_mutated_only(self):
        prop = DocProposer()
        res = diff_covenant_capacity(
            _old_doc(), _new_doc(), proposer_fn=prop)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_before"], 40_000_000.0)
        self.assertEqual(res["capacity_after"], 55_000_000.0)
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertEqual(res["direction"], "LOOSENED")
        # shared AST: unchanged B2/C1/E2 objects identical by `is`
        pre, post = res["program_before"], res["program_after"]
        self.assertIs(post.basket_by_id("B2"), pre.basket_by_id("B2"))
        self.assertIs(post.condition_by_id("C1"), pre.condition_by_id("C1"))
        # B1's spec is binding-driven ({"field": "cap"} on both sides), so
        # the spec object itself is also shared; the economics move via
        # the rebound cap fact ($25M -> $40M), proven by the delta above.
        self.assertIs(post.basket_by_id("B1"), pre.basket_by_id("B1"))
        # cost accounting: exactly one pre compile round, mutated-only post
        self.assertEqual(res["pre_compilations"], 1)
        self.assertEqual(res["post_compilations"], 1)
        self.assertEqual(res["proposer_calls_after"], 1)
        self.assertIn("B2", res["reused_baskets"])
        post_prompts = prop.prompts[1:]
        self.assertTrue(any("amended clause" in p for p in post_prompts))
        for p in post_prompts:
            self.assertNotIn(CAP2_SENT, p)  # unchanged clause never re-proposed

    def test_docs_partial_omission_never_drops_unchanged_basket(self):
        # The partial candidate omits B2 entirely (asymmetric-compile
        # trap shape); the splice must carry B2 over, not tighten.
        prop = DocProposer()
        res = diff_covenant_capacity(_old_doc(), _new_doc(), proposer_fn=prop)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["capacity_after"], 55_000_000.0)  # includes B2 $15M
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertIs(res["program_after"].basket_by_id("B2"),
                      res["program_before"].basket_by_id("B2"))

    def test_docs_cosmetic_address_only_zero_post_calls(self):
        prop = DocProposer()
        res = diff_covenant_capacity(
            _old_doc(addr=ADDR_OLD), _old_doc(addr=ADDR_NEW), proposer_fn=prop)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 0.0)
        self.assertEqual(res["mutated_clauses"], 0)
        self.assertEqual(res["post_compilations"], 0)
        self.assertEqual(res["proposer_calls_after"], 0)
        self.assertEqual(res["capacity_before"], res["capacity_after"])

    def test_docs_cosmetic_without_proposer_zero_calls(self):
        res = diff_covenant_capacity(
            _old_doc(addr=ADDR_OLD), _old_doc(addr=ADDR_NEW))
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 0.0)
        self.assertEqual(res["llm_calls"], 0)
        self.assertEqual(res["pre_compilations"], 0)
        self.assertEqual(res["post_compilations"], 0)

    def test_docs_widen_deterministic_path_no_proposer(self):
        # Offline $0 path: deterministic extractor forced.
        res = diff_covenant_capacity(_old_doc(), _new_doc(), deterministic=True)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertGreaterEqual(res["proposer_calls_after"], 1)

    def test_docs_explicit_deltas_entry(self):
        prop = DocProposer()
        deltas = [{"kind": "modified", "doc_id": "v2", "section_id": "5.01",
                   "old_verbatim": CAP_OLD, "new_verbatim": CAP_NEW,
                   "new_text": "\n".join([
                       "Section 5.01 Indebtedness Baskets.",
                       METRIC_SENT, CAP_NEW, E1_LABEL])}]
        res = diff_covenant_capacity(
            _old_doc(), _new_doc(), proposer_fn=prop, deltas=deltas)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertEqual(res["locator_source"], "explicit")


if __name__ == "__main__":
    unittest.main()
