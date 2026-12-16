"""Hermetic $0 tests for Leg 46 temporal fixes (2a/2b/3/4 + Fix1/redline).

- F2a: splice cascaded removals (exceptions/conditions/windows) forward
  into guard deleted_component_ids and section_components slots.
- F2b: attested inherited facts union-ground in the guard; mutated-
  referencer facts are never attested by the temporal caller.
- F3: content-based basket pairing (amount+currency/Jaccard); unpaired
  extracted baskets from modified clauses never become deltas.
- F4: one batched post compile under one ledger; no-binding clauses
  skip (recorded) in live mode instead of aborting the package.
- Fix1/redline: struck spans excluded from extraction/compare; struck
  + inserted amount pairs emit one redline modified delta (+25M).
"""
from __future__ import annotations

import copy
import unittest

from qleric import diff_covenant_capacity, grounding, locate_covenant_deltas
from qleric.documents import Document, Page
from qleric.program import compile_rule_program
from qleric.temporal import (
    _dc_added_renames,
    _dc_attribution,
    _dc_deltas_represented,
    _dc_det_proposer,
    _dc_pair_baskets,
)

METRIC_SENT = "The Consolidated EBITDA is $100,000,000 for the period."
CAP_OLD = ("The Company may incur Indebtedness under the general basket "
           "in an aggregate principal amount not to exceed $25,000,000.")
CAP_NEW = ("The Company may incur Indebtedness under the general basket "
           "in an aggregate principal amount not to exceed $40,000,000.")
CAP2_SENT = ("The Company may incur Indebtedness under the builder basket "
             "in an aggregate principal amount not to exceed $15,000,000.")
CAP2_NEW = ("The Company may incur Indebtedness under the builder basket "
            "in an aggregate principal amount not to exceed $30,000,000.")
E1_LABEL = ("Exception E1 permits Indebtedness under the General Basket "
            "when the Leverage Condition holds.")
E2_LABEL = ("Exception E2 permits Indebtedness under the Builder Basket "
            "when the Leverage Condition holds.")
DPRED = {"predicate_id": "p1",
         "statement": ("The general indebtedness basket permits incurrence up to "
                       "the operative cap when the leverage condition holds"),
         "polarity_mode": "absence",
         "target_entities": ["Company", "Indebtedness"],
         "deontic_scope": ["permission"],
         "as_of_date": "2025-06-01"}


def _doc(text, meta=None):
    return Document(format="TXT", pages=[Page(number=1, text=text)],
                    meta=meta or {})


def _bind(value, verbatim, doc_id="base"):
    return {"value": value, "verbatim": verbatim, "doc_id": doc_id}


def _prog_dict(baskets, exceptions, conditions=None, windows=None):
    return {
        "program_id": "prog1", "predicate": dict(DPRED), "base_rule": "DENY",
        "conditions": conditions or [
            {"condition_id": "C1",
             "expr": {"op": "ge", "args": [{"field": "metric"}, {"field": "cap"}]}}],
        "baskets": baskets,
        "exceptions": exceptions,
        "temporal_windows": windows or [],
    }


def _full_candidate():
    prog = _prog_dict(
        [{"basket_id": "B1", "cycle_mode": "pre_cap",
          "aggregate_cap": {"field": "cap"}},
         {"basket_id": "B2", "cycle_mode": "pre_cap",
          "aggregate_cap": {"field": "cap2"}}],
        [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
          "basket_id": "B1", "label": E1_LABEL},
         {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
          "basket_id": "B2", "label": E2_LABEL}])
    bindings = {"metric": _bind("$100,000,000", METRIC_SENT),
                "cap": _bind("$25,000,000", CAP_OLD),
                "cap2": _bind("$15,000,000", CAP2_SENT)}
    items = [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"},
             {"item_id": "i2", "amount": "$10M", "basket_id": "B2"}]
    return {"rule_program": prog, "bindings": bindings, "items": items}


def _both_candidate():
    prog = _prog_dict(
        [{"basket_id": "B1", "cycle_mode": "pre_cap",
          "aggregate_cap": {"field": "cap"}},
         {"basket_id": "B2", "cycle_mode": "pre_cap",
          "aggregate_cap": {"field": "cap2"}}],
        [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
          "basket_id": "B1", "label": E1_LABEL},
         {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
          "basket_id": "B2", "label": E2_LABEL}])
    bindings = {"metric": _bind("$100,000,000", METRIC_SENT),
                "cap": _bind("$40,000,000", CAP_NEW),
                "cap2": _bind("$30,000,000", CAP2_NEW)}
    items = [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"},
             {"item_id": "i2", "amount": "$10M", "basket_id": "B2"}]
    return {"rule_program": prog, "bindings": bindings, "items": items}


class BatchProposer:
    """Returns the both-widened partial when amended clauses are batched."""

    def __init__(self):
        self.prompts = []

    def __call__(self, system, user, schema_hint=""):
        self.prompts.append(str(user))
        if "amended clauses" in str(user):
            return copy.deepcopy(_both_candidate())
        return copy.deepcopy(_full_candidate())


def _old_both():
    return _doc("\n".join([
        "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_OLD, E1_LABEL,
        "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]))


def _new_both():
    return _doc("\n".join([
        "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_NEW, E1_LABEL,
        "Section 5.02 Builder Basket.", CAP2_NEW, E2_LABEL]))


class TestF4Batch(unittest.TestCase):
    def test_two_clauses_one_post_compile_under_ledger(self):
        prop = BatchProposer()
        res = diff_covenant_capacity(_old_both(), _new_both(),
                                     proposer_fn=prop, max_cost_usd=0.05)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["post_compilations"], 1)
        self.assertEqual(res["pre_compilations"], 1)
        self.assertEqual(res["proposer_calls_after"], 1)
        self.assertLessEqual(res["cost_usd"], 0.05)
        self.assertEqual(res["capacity_before"], 40_000_000.0)
        self.assertEqual(res["capacity_after"], 70_000_000.0)
        self.assertEqual(res["delta_usd"], 30_000_000.0)
        # attribution provenance recorded per basket (evidence, not fallback)
        for bid in ("B1", "B2"):
            prov = res["attribution"][bid]["provenance"]
            self.assertTrue(prov.startswith("evidence:"), (bid, prov))

    def test_noisy_clause_skips_not_aborts_live(self):
        full = _full_candidate()
        pre_prog = compile_rule_program(copy.deepcopy(full["rule_program"]))
        old = _old_both()
        new_text = ("Section 9.01 Reference Fee.\n"
                    "The reference fee is $5,000,000 noted for the record.")
        new = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_OLD, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL,
            "Section 9.01 Reference Fee.",
            "The reference fee is $5,000,000 noted for the record."]))

        def _bad_proposer(system, user, schema_hint=""):
            return {"rule_program": {"program_id": "bogus"}, "bindings": {},
                    "items": []}

        deltas = [{"kind": "added", "doc_id": "v2", "section_id": "9.01",
                   "new_verbatim": "The reference fee is $5,000,000 noted for the record.",
                   "new_text": new_text}]
        facts_b = {"metric": _bind("$100,000,000", METRIC_SENT, "v1"),
                   "cap": _bind("$25,000,000", CAP_OLD, "v1"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v1")}
        facts_a = {"metric": _bind("$100,000,000", METRIC_SENT, "v2"),
                   "cap": _bind("$25,000,000", CAP_OLD, "v2"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v2")}
        res = diff_covenant_capacity(
            {"v1": old}, {"v2": new}, before_program=pre_prog,
            proposer_fn=_bad_proposer,
            deltas=deltas, facts_before=facts_b, facts_after=facts_a)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 0.0)
        self.assertEqual(res["post_compilations"], 1)
        self.assertIn("v2#9.01", res["skipped_no_amount_clauses"])


class TestF3Pairing(unittest.TestCase):
    def test_cross_format_tranche_pairing_by_amount_currency(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "USD revolving tranche",
              "aggregate_cap": {"field": "usd"}},
             {"basket_id": "B2", "cycle_mode": "pre_cap", "label": "Euro term tranche",
              "aggregate_cap": {"field": "eur"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "USD revolving tranche permission"},
             {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B2", "label": "Euro term tranche permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "Euro term tranche",
              "aggregate_cap": {"field": "eur2"}},
             {"basket_id": "B2", "cycle_mode": "pre_cap", "label": "USD revolving tranche",
              "aggregate_cap": {"field": "usd2"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "Euro term tranche permission"},
             {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B2", "label": "USD revolving tranche permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        pre_facts = {
            "usd": {"value": "$700,000,000",
                    "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."},
            "eur": {"value": "€500,000,000",
                    "verbatim": "Euro term tranche aggregate principal amount not to exceed €500,000,000."}}
        part_facts = {
            "usd2": {"value": "$700,000,000",
                     "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."},
            "eur2": {"value": "€500,000,000",
                     "verbatim": "Euro term tranche aggregate principal amount not to exceed €500,000,000."}}
        renamed, info = _dc_pair_baskets(partial, pre, part_facts, pre_facts)
        self.assertEqual(info["paired"], {"B1": "B2", "B2": "B1"})
        by_id = {b.basket_id: b for b in renamed.baskets}
        self.assertEqual(by_id["B1"].aggregate_cap, {"field": "usd2"})
        self.assertEqual(by_id["B2"].aggregate_cap, {"field": "eur2"})

    def test_unpaired_extracted_basket_dropped_not_delta(self):
        lender_sent = "The lender schedule lists commitments of $999,000,000 for Lender X."
        full = _full_candidate()
        pre_prog = compile_rule_program(copy.deepcopy(full["rule_program"]))
        old = _old_both()
        new = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_NEW, E1_LABEL,
            lender_sent,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]))
        clause_text = "\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_NEW, E1_LABEL,
            lender_sent])

        def _prop(system, user, schema_hint=""):
            prog = _prog_dict(
                [{"basket_id": "B1", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "cap"}},
                 {"basket_id": "B9", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "noise"}}],
                [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                  "basket_id": "B1", "label": E1_LABEL},
                 {"exception_id": "E9", "effect": "ALLOW", "conditions": ["C1"],
                  "basket_id": "B9", "label": lender_sent}])
            return {"rule_program": prog,
                    "bindings": {"metric": _bind("$100,000,000", METRIC_SENT, "v2"),
                                 "cap": _bind("$40,000,000", CAP_NEW, "v2"),
                                 "noise": _bind("$999,000,000", lender_sent, "v2")},
                    "items": [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"}]}

        deltas = [{"kind": "modified", "doc_id": "v2", "section_id": "5.01",
                   "old_verbatim": CAP_OLD, "new_verbatim": CAP_NEW,
                   "new_text": clause_text}]
        facts_b = {"metric": _bind("$100,000,000", METRIC_SENT, "v1"),
                   "cap": _bind("$25,000,000", CAP_OLD, "v1"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v1")}
        facts_a = {"metric": _bind("$100,000,000", METRIC_SENT, "v2"),
                   "cap": _bind("$40,000,000", CAP_NEW, "v2"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v2")}
        res = diff_covenant_capacity(
            {"v1": old}, {"v2": new}, before_program=pre_prog, proposer_fn=_prop,
            deltas=deltas, facts_before=facts_b, facts_after=facts_a)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["unpaired_extracted_baskets"], ["B9"])
        self.assertIsNone(res["program_after"].basket_by_id("B9"))
        self.assertEqual(res["delta_usd"], 15_000_000.0)


class TestF2aCascadeForwarding(unittest.TestCase):
    def test_deleted_basket_cascade_forwarded_to_guard(self):
        prog = _prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "cap"}},
             {"basket_id": "B2", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "cap2"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C9"],
              "basket_id": "B1", "label": E1_LABEL},
             {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B2", "label": E2_LABEL}],
            conditions=[{"condition_id": "C1",
                         "expr": {"op": "ge", "args": [{"field": "metric"},
                                                       {"field": "cap2"}]}},
                        {"condition_id": "C9",
                         "expr": {"op": "ge", "args": [{"field": "metric"},
                                                       {"field": "cap"}]}}],
            windows=[{"window_id": "W1", "field": {"name": "metric"},
                      "as_of": "2025-06-01", "valid_from": "2024-01-01",
                      "valid_to": "2026-12-31"}])
        pre_prog = compile_rule_program(prog)
        old = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_OLD, E1_LABEL,
            "Baskets B1 under condition C9 window W1.",
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]))
        new = _doc("\n".join([
            "Section 5.02 Builder Basket.", METRIC_SENT, CAP2_SENT, E2_LABEL]))
        deltas = [{"kind": "deleted", "doc_id": "v1", "section_id": "Section 5.01",
                   "old_verbatim": CAP_OLD}]
        facts_before = {"metric": _bind("$100,000,000", METRIC_SENT, "v1"),
                        "cap": _bind("$25,000,000", CAP_OLD, "v1"),
                        "cap2": _bind("$15,000,000", CAP2_SENT, "v1")}
        facts_after = {"metric": _bind("$100,000,000", METRIC_SENT, "v2"),
                       "cap2": _bind("$15,000,000", CAP2_SENT, "v2")}
        res = diff_covenant_capacity(
            {"v1": old}, {"v2": new}, before_program=pre_prog, deltas=deltas,
            facts_before=facts_before, facts_after=facts_after)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["removed_baskets"], ["B1"])
        slot = res["section_components"].get("v1#Section 5.01") or \
            res["section_components"].get("Section 5.01") or \
            res["section_components"].get("5.01") or []
        for cid in ("B1", "E1", "C9", "W1"):
            self.assertIn(cid, slot, (cid, res["section_components"]))
        post = res["program_after"]
        self.assertIsNone(post.basket_by_id("B1"))
        self.assertIsNotNone(post.condition_by_id("C1"))
        self.assertEqual(post.temporal_windows, ())
        self.assertEqual(res["delta_usd"], -25_000_000.0)


class TestF2bAttestation(unittest.TestCase):
    def test_incremental_amendment_union_grounds_sibling_fact(self):
        old = _old_both()
        amend_text = "\n".join([
            "Amendment No. 1",
            "Section 5.01 Indebtedness Baskets.", CAP_NEW, E1_LABEL])
        new = _doc(amend_text)
        deltas = [{"kind": "modified", "doc_id": "v2", "section_id": "5.01",
                   "old_verbatim": CAP_OLD, "new_verbatim": CAP_NEW,
                   "new_text": amend_text}]
        res = diff_covenant_capacity({"v1": old}, {"v2": new},
                                     deltas=deltas, deterministic=True)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 15_000_000.0)
        self.assertIn("cap2", res["attested_inherited_facts"])
        # Negative control (caller side): the mutated cap fact is
        # overridden by the partial, never attested for union grounding.
        self.assertNotIn("cap1", res["attested_inherited_facts"])


class TestStruckAndRedline(unittest.TestCase):
    def test_det_proposer_excludes_struck_amount(self):
        text = ("Section 1. Cap\n"
                "The aggregate principal amount shall not exceed $ 175,000,000 $200,000,000.\n")
        doc = _doc(text, meta={"struck_spans": [
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        cand = _dc_det_proposer({"v2": doc})()
        vals = sorted(b["value"] for b in cand["bindings"].values())
        self.assertEqual(vals, ["$200,000,000"])

    def test_redline_pair_plus25m(self):
        base = ("Credit Agreement\nDated January 1, 2024\n"
                "1. Material Indebtedness\nThe Borrower shall not incur Material "
                "Indebtedness in excess of the committed amount.\n")
        amd_text = ("Third Amendment\n"
                    "1. Material Indebtedness\nThe Borrower shall not incur Material "
                    "Indebtedness in excess of $ 175,000,000 200,000,000.\n")
        amd = _doc(amd_text, meta={"struck_spans": [
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        docs = {"base.txt": _doc(base), "amd.txt": amd}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1)
        d = res["deltas"][0]
        self.assertEqual(d["kind"], "modified")
        self.assertIn("numeric_cap", d["categories"])
        hits = [n for n in d["numeric_deltas"] if n.get("provenance") == "redline"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["old_value"], 175_000_000.0)
        self.assertEqual(hits[0]["new_value"], 200_000_000.0)
        self.assertEqual(hits[0]["delta"], 25_000_000.0)
        self.assertEqual(d["struck_old_verbatim"], "175,000,000")
        self.assertIn("200,000,000", d["inserted_new_verbatim"])
        self.assertIsNotNone(grounding.locate(
            d["struck_old_verbatim"], amd.pages, exact=True))
        part = res["partition"]
        union = set().union(*[set(v) for v in part.values()])
        self.assertEqual(set(res["checked_section_ids"]),
                         union | set(res["dropped_section_ids"]))

    def test_redline_dedupe_doc_a_provenance_wins(self):
        base = ("Credit Agreement\nDated January 1, 2024\n"
                "1. Material Indebtedness\nThe Borrower shall not incur Material "
                "Indebtedness in excess of $175,000,000.\n")
        amd_text = ("Amended and Restated Credit Agreement\n"
                    "1. Material Indebtedness\nThe Borrower shall not incur Material "
                    "Indebtedness in excess of $ 175,000,000 200,000,000.\n")
        amd = _doc(amd_text, meta={"struck_spans": [
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        res = locate_covenant_deltas({"base.txt": _doc(base), "amd.txt": amd})
        self.assertEqual(len(res["deltas"]), 1)
        ents = res["deltas"][0]["numeric_deltas"]
        self.assertTrue(any(
            e["old_value"] == 175_000_000.0 and e["new_value"] == 200_000_000.0
            and e.get("provenance") != "redline" for e in ents), ents)


class TestRedlineProximityAndCollision(unittest.TestCase):
    def test_proximity_pairs_only_adjacent_siblings(self):
        base = ("Credit Agreement\nDated January 1, 2024\n"
                "1. Definitions\nMaterial Indebtedness means obligations exceeding "
                "the committed amount. Material Obligations means obligations "
                "exceeding the committed amount.\n")
        amd_text = ("Third Amendment\n"
                    "1. Definitions\nMaterial Indebtedness means obligations exceeding "
                    "$ 175,000,000 200,000,000. Unrestricted JV investments up to "
                    "$250,000,000. Material Obligations means obligations exceeding "
                    "$ 175,000,000 200,000,000.\n")
        amd = _doc(amd_text, meta={"struck_spans": [
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0},
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        res = locate_covenant_deltas({"base.txt": _doc(base), "amd.txt": amd})
        self.assertEqual(len(res["deltas"]), 1)
        ents = res["deltas"][0]["numeric_deltas"]
        red = [e for e in ents if e.get("provenance") == "redline"]
        self.assertEqual(len(red), 2)
        self.assertTrue(all(e["delta"] == 25_000_000.0 for e in red), red)
        self.assertFalse(any(e["delta"] == 75_000_000.0 for e in ents), ents)
        jv = [e for e in ents if e.get("new_value") == 250_000_000.0]
        self.assertEqual(len(jv), 1)
        self.assertEqual(jv[0]["change"], "added")
        self.assertNotEqual(jv[0].get("provenance"), "redline")

    def test_pairing_rename_collision_never_raises(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "USD revolving tranche",
              "aggregate_cap": {"field": "usd"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "USD revolving tranche permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "other facility commitment",
              "aggregate_cap": {"field": "other"}},
             {"basket_id": "B2", "cycle_mode": "pre_cap", "label": "USD revolving tranche",
              "aggregate_cap": {"field": "usd2"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "other facility permission"},
             {"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B2", "label": "USD revolving tranche permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        pre_facts = {"usd": {"value": "$700,000,000",
                             "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."}}
        part_facts = {
            "other": {"value": "$50,000,000",
                      "verbatim": "other facility commitment amount not to exceed $50,000,000."},
            "usd2": {"value": "$700,000,000",
                     "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."}}
        renamed, info = _dc_pair_baskets(partial, pre, part_facts, pre_facts)
        ids = [b.basket_id for b in renamed.baskets]
        # Staged-rename contract: the paired rename actually lands
        # (B2 -> B1) and the unpaired blocker is staged aside, instead
        # of silently skipping the pair (positional splice merge).
        self.assertEqual(sorted(ids), ["B1", "B1__unpaired"])
        self.assertEqual(info["paired"], {"B2": "B1"})
        self.assertEqual(info["blocked"], {"B1": "B1__unpaired"})
        by_id = {b.basket_id: b for b in renamed.baskets}
        self.assertEqual(by_id["B1"].aggregate_cap, {"field": "usd2"})
        self.assertEqual(by_id["B1__unpaired"].aggregate_cap,
                         {"field": "other"})


class TestA2RedlineInjection(unittest.TestCase):
    def test_redline_prefact_injected_and_counted(self):
        metric1b = "The Consolidated EBITDA is $1,000,000,000 for the period."
        cap150 = ("The Company may incur Indebtedness under the general basket "
                  "in an aggregate principal amount not to exceed $150,000,000.")
        cap200 = ("The Company may incur Indebtedness under the general basket "
                  "in an aggregate principal amount not to exceed $ 175,000,000 200,000,000.")
        old = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", metric1b, cap150, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]))
        new = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", metric1b, cap200, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]),
            meta={"struck_spans": [
                {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        pre_prog = compile_rule_program(copy.deepcopy(_full_candidate()["rule_program"]))

        cap200_clean = cap200.replace("175,000,000 ", "")

        def _prop(system, user, schema_hint=""):
            prog = _prog_dict(
                [{"basket_id": "B1", "cycle_mode": "pre_cap",
                  "aggregate_cap": {"field": "cap"}}],
                [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                  "basket_id": "B1", "label": E1_LABEL}])
            return {"rule_program": prog,
                    "bindings": {"metric": _bind("$1,000,000,000", metric1b, "v2"),
                                 "cap": _bind("$200,000,000", cap200_clean, "v2")},
                    "items": [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"}]}

        deltas = [{"kind": "modified", "doc_id": "v2", "section_id": "Section 5.01",
                   "old_verbatim": cap150, "new_verbatim": cap200,
                   "new_text": "\n".join([
                       "Section 5.01 Indebtedness Baskets.", metric1b, cap200, E1_LABEL]),
                   "numeric_deltas": [{
                       "unit": "money", "change": "modified",
                       "old_value": 175_000_000.0, "new_value": 200_000_000.0,
                       "delta": 25_000_000.0, "provenance": "redline",
                       "struck_old_verbatim": "175,000,000",
                       "inserted_new_verbatim": cap200,
                       "old_doc_id": "v2"}]}]
        facts_b = {"metric": _bind("$1,000,000,000", metric1b, "v1"),
                   "cap": _bind("$150,000,000", cap150, "v1"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v1")}
        facts_a = {"metric": _bind("$1,000,000,000", metric1b, "v2"),
                   "cap": _bind("$200,000,000", cap200, "v2"),
                   "cap2": _bind("$15,000,000", CAP2_SENT, "v2")}
        captured: dict = {}

        def _capture_diff(before_arg, post_prog, **kw):
            captured.update(kw)
            return {"status": "VERIFIED", "ok": True}

        import qleric.solve as _solve_mod
        _orig = _solve_mod.diff_program_capacity
        _solve_mod.diff_program_capacity = _capture_diff
        try:
            res = diff_covenant_capacity(
                {"v1": old}, {"v2": new}, before_program=pre_prog, proposer_fn=_prop,
                deltas=deltas, facts_before=facts_b, facts_after=facts_a)
        finally:
            _solve_mod.diff_program_capacity = _orig
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        fb = captured.get("facts_before") or {}
        self.assertEqual(fb.get("cap", {}).get("value"), "$175,000,000")
        self.assertEqual(fb.get("cap", {}).get("verbatim"), "175,000,000")
        self.assertEqual(fb.get("cap", {}).get("doc_id"), "v2")


class TestSubSegmentation(unittest.TestCase):
    def _giant(self, cap_a: str) -> str:
        filler = "\n".join(
            f"“Filler Term {i:02d}” means ordinary course filler provision "
            f"number {i} with standard terms and conditions apply."
            for i in range(160))
        return ("Credit Agreement\nDated January 1, 2024\n"
                "1. Definitions\n" + filler + "\n"
                f"“Material Indebtedness” means obligations exceeding {cap_a}.\n"
                "“Material Obligations” means obligations exceeding $50,000,000.\n")

    def test_giant_definitions_split_same_term_matching(self):
        self.assertGreater(len(self._giant("$100,000,000")), 15000)
        amd = self._giant("$125,000,000").replace(
            "Credit Agreement", "Amended and Restated Credit Agreement", 1)
        res = locate_covenant_deltas(
            {"base.txt": _doc(self._giant("$100,000,000")), "amd.txt": _doc(amd)})
        mod_ids = {d["partition_id"] for d in res["deltas"]}
        self.assertEqual(mod_ids, {"base.txt#Material Indebtedness"})
        self.assertTrue(any(
            pid.endswith("Material Obligations")
            for pid in res["partition"]["unchanged"]), res["partition"])
        part = res["partition"]
        union = set().union(*[set(v) for v in part.values()])
        self.assertEqual(set(res["checked_section_ids"]),
                         union | set(res["dropped_section_ids"]))

    def test_det_long_sentence_semicolon_split(self):
        filler = ("additional contingent obligations arising from ordinary "
                  "course operations and permitted investments " * 8)
        text = ("1. Definitions\n"
                "“Material Indebtedness” means obligations arising from "
                f"borrowings; {filler}; guarantees; in an aggregate principal "
                "amount not to exceed $200,000,000 in total.\n")
        self.assertGreater(len(text.splitlines()[1]), 600)
        cand = _dc_det_proposer({"v2": _doc(text)})()
        vals = [b["value"] for b in cand["bindings"].values()]
        self.assertIn("$200,000,000", vals)

    def test_attribution_smallest_containing_clause(self):
        sent = ("The Company may incur Indebtedness under the general basket "
                "in an aggregate principal amount not to exceed $200,000,000.")
        prog = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "cap"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": E1_LABEL}]))
        facts = {"cap": {"value": "$200,000,000", "verbatim": sent}}
        clauses = {
            "v2#h_5": "Item 1.01 Entry into agreement. " + sent + (" cover boilerplate filler" * 120),
            "v2#Item 1.01": "Item 1.01 Entry into agreement. " + sent,
        }
        attr, prov = _dc_attribution(prog, facts, clauses)
        self.assertEqual(attr["B1"], "v2#Item 1.01")
        self.assertTrue(prov["B1"].startswith("evidence_ambiguous:"))


class TestStruckOnlyNegativeControl(unittest.TestCase):
    def test_struck_only_amount_rejects(self):
        cap150 = ("The Company may incur Indebtedness under the general basket "
                  "in an aggregate principal amount not to exceed $150,000,000.")
        struck_only = ("The Company may incur Indebtedness under the general basket "
                       "in an aggregate principal amount not to exceed $ 175,000,000.")
        old = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, cap150, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]))
        new = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, struck_only, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL]),
            meta={"struck_spans": [
                {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        deltas = [{"kind": "modified", "doc_id": "v2", "section_id": "Section 5.01",
                   "old_verbatim": cap150, "new_verbatim": struck_only,
                   "new_text": "\n".join([
                       "Section 5.01 Indebtedness Baskets.", METRIC_SENT,
                       struck_only, E1_LABEL])}]
        res = diff_covenant_capacity(
            {"v1": old}, {"v2": new}, deltas=deltas, deterministic=True)
        self.assertNotEqual(res["status"], "VERIFIED")
        self.assertEqual(res.get("code"), "COMPILE_NOT_CLEAN")


class TestPkg03CacheDet(unittest.TestCase):
    def test_pkg03_det_no_item101_mapping_failure(self):
        import json as _json
        from pathlib import Path as _Path
        cache = _Path("/tmp/qleric_edgar_cache")
        mpath = _Path("evals/edgar_corpus_manifest.json")
        if not cache.is_dir() or not mpath.exists():
            self.skipTest("EDGAR cache absent")
        man = _json.loads(mpath.read_text(encoding="utf-8"))
        pkg = next(p for p in man["credit_packages"]
                   if p["package_id"] == "edgar-credit-package-03")
        docs = {}
        for dm in pkg["documents"]:
            if dm.get("role") == "periodic_report":
                continue
            parts = dm["url"].split("/Archives/edgar/data/")[-1].split("/")
            path = cache / "_".join(parts[-2:])
            if not path.exists():
                self.skipTest(f"cached file absent {path.name}")
            from qleric import parse as _parse
            docs[dm["role"]] = _parse(path.read_bytes(), "html")
        res = diff_covenant_capacity(
            docs["credit_agreement"], docs["amendment"], deterministic=True)
        reasons_text = str(res.get("reasons") or [])
        self.assertNotIn("Item 1.01' maps to no program component", reasons_text)


class TestEnvelopeIdentity(unittest.TestCase):
    def test_tampered_envelope_checked_rejected_by_guard(self):
        enrol = [{"kind": "modified", "doc_id": "v2", "section_id": "Section 5.01",
                  "old_verbatim": CAP_OLD, "new_verbatim": CAP_NEW,
                  "new_text": "\n".join([
                      "Section 5.01 Indebtedness Baskets.", METRIC_SENT,
                      CAP_NEW, E1_LABEL])}]
        env = {"deltas": enrol,
               "partition": {"modified": ["v2#Section 5.01"]},
               "checked_section_ids": ["v2#Section 5.01", "bogus#99"],
               "dropped_section_ids": [],
               "dropped_ungrounded": 0, "ungrounded_dropped": 0}

        def _prop1(system, user, schema_hint=""):
            if "amended clauses" in str(user):
                prog = _prog_dict(
                    [{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"field": "cap"}}],
                    [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                      "basket_id": "B1", "label": E1_LABEL}])
                return {"rule_program": prog,
                        "bindings": {"metric": _bind("$100,000,000", METRIC_SENT),
                                     "cap": _bind("$40,000,000", CAP_NEW)},
                        "items": [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"}]}
            return copy.deepcopy(_full_candidate())

        res = diff_covenant_capacity(
            _old_both(), _new_both(), proposer_fn=_prop1, deltas=env)
        self.assertNotEqual(res["status"], "VERIFIED")
        self.assertEqual(res.get("code"), "PARTITION_MISMATCH")
        self.assertIn("accounting", str(res.get("reasons") or ""))


class TestAddedCollisionRename(unittest.TestCase):
    def test_identical_spec_added_exception_renamed_unit(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "cap"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": E1_LABEL}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "cap9"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": E1_LABEL}]))
        ren = _dc_added_renames(partial, pre, {}, {}, {"E1", "B1"})
        self.assertEqual(ren.get("E1"), "E1__added")
        self.assertEqual(ren.get("B1"), "B1__added")
        # Control: reused (non-added) attribution keeps identical ids.
        self.assertEqual(_dc_added_renames(partial, pre, {}, {}, set()), {})

    def test_added_clause_identical_exception_renamed_integration(self):
        cap9_sent = ("The Company may incur Indebtedness under the incremental "
                     "basket in an aggregate principal amount not to exceed $40,000,000.")
        old = _old_both()
        new = _doc("\n".join([
            "Section 5.01 Indebtedness Baskets.", METRIC_SENT, CAP_OLD, E1_LABEL,
            "Section 5.02 Builder Basket.", CAP2_SENT, E2_LABEL,
            "Section 5.03 Incremental Basket.", METRIC_SENT, cap9_sent, E1_LABEL]))

        def _prop(system, user, schema_hint=""):
            if "amended clauses" in str(user):
                prog = _prog_dict(
                    [{"basket_id": "B1", "cycle_mode": "pre_cap",
                      "aggregate_cap": {"field": "cap9"}}],
                    [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                      "basket_id": "B1", "label": E1_LABEL}],
                    conditions=[{"condition_id": "C1",
                                 "expr": {"op": "ge", "args": [{"field": "metric"},
                                                               {"field": "cap9"}]}}])
                return {"rule_program": prog,
                        "bindings": {"metric": _bind("$100,000,000", METRIC_SENT, "v2"),
                                     "cap9": _bind("$40,000,000", cap9_sent, "v2")},
                        "items": [{"item_id": "i1", "amount": "$10M", "basket_id": "B1"}]}
            return copy.deepcopy(_full_candidate())

        deltas = [{"kind": "added", "doc_id": "v2", "section_id": "Section 5.03",
                   "new_verbatim": cap9_sent,
                   "new_text": "\n".join([
                       "Section 5.03 Incremental Basket.", METRIC_SENT,
                       cap9_sent, E1_LABEL])}]
        res = diff_covenant_capacity(
            {"v1": old}, {"v2": new}, proposer_fn=_prop, deltas=deltas)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 40_000_000.0)
        post = res["program_after"]
        self.assertIsNotNone(post.basket_by_id("B1__added"))
        self.assertIsNotNone(post.basket_by_id("B1"))
        self.assertIn("E1__added", res["splice"]["added_exceptions"])


class TestF1StruckStrip(unittest.TestCase):
    def test_punctuation_spans_never_global_subbed(self):
        from qleric.temporal import _dc_strip_struck
        text = ("The Borrower shall not incur Indebtedness, or guarantees, "
                "in excess of $ 175,000,000 200,000,000.")
        doc = _doc(text, meta={"struck_spans": [
            {"page_number": 1, "bbox": None, "text": ",", "coverage": 1.0},
            {"page_number": 1, "bbox": None, "text": "or", "coverage": 1.0},
            {"page_number": 1, "bbox": None, "text": "175,000,000", "coverage": 1.0}]})
        out = _dc_strip_struck(text, doc)
        self.assertIn("Borrower", out)
        self.assertIn("or guarantees", out.replace("  ", " "))
        self.assertIn("$200,000,000", out.replace(" ", ""))
        self.assertNotIn("175,000,000", out)
        self.assertIn(",", out)

    def test_pkg02_inserted_amount_retained_verbatim(self):
        import json as _json
        from pathlib import Path as _Path
        cache = _Path("/tmp/qleric_edgar_cache")
        mpath = _Path("evals/edgar_corpus_manifest.json")
        if not cache.is_dir() or not mpath.exists():
            self.skipTest("EDGAR cache absent")
        man = _json.loads(mpath.read_text(encoding="utf-8"))
        pkg = next(p for p in man["credit_packages"]
                   if p["package_id"] == "edgar-credit-package-02")
        dm = next(d for d in pkg["documents"] if d.get("role") == "amendment")
        parts = dm["url"].split("/Archives/edgar/data/")[-1].split("/")
        path = cache / "_".join(parts[-2:])
        if not path.exists():
            self.skipTest("cached amendment absent")
        from qleric import parse as _parse
        from qleric.temporal import _dc_strip_struck
        doc = _parse(path.read_bytes(), "html")
        full = "\n".join(p.text or "" for p in doc.pages)
        self.assertIn("$ 175,000,000 200,000,000", full.replace("\xa0", " "))
        out = _dc_strip_struck(full, doc)
        self.assertIn("200,000,000", out)
        self.assertNotIn("175,000,000", out)


class TestF2PairingAndDet(unittest.TestCase):
    def test_pairing_amount_equal_disjoint_labels_no_inherit(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B4", "cycle_mode": "pre_cap", "label": "Schedule revolving commitments",
              "aggregate_cap": {"field": "sched"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B4", "label": "schedule permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "unrelated facility tranche",
              "aggregate_cap": {"field": "other"}}],
            [{"exception_id": "E9", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "unrelated permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        pre_facts = {"sched": {"value": "$750,000,000",
                               "verbatim": "Schedule revolving commitments aggregate principal amount $750,000,000."}}
        part_facts = {"other": {"value": "$750,000,000",
                                "verbatim": "unrelated facility tranche aggregate principal amount $750,000,000."}}
        _renamed, info = _dc_pair_baskets(partial, pre, part_facts, pre_facts)
        self.assertEqual(info["paired"], {})

    def test_det_multi_currency_same_sentence(self):
        text = ("1. Cap\nAggregate principal amount not to exceed $200,000,000 "
                "and €150,000,000 in respective currencies.\n")
        cand = _dc_det_proposer({"v2": _doc(text)})()
        vals = sorted(b["value"] for b in cand["bindings"].values())
        self.assertEqual(vals, ["$200,000,000", "€150,000,000"])


class TestF3BudgetCap(unittest.TestCase):
    def test_pre_compile_capped_half_ledger(self):
        import qleric.synth as _synth_mod
        calls: list = []
        _orig = _synth_mod.compile_from_docs

        def _wrap(*args, **kw):
            calls.append(kw.get("max_cost_usd"))
            return _orig(*args, **kw)

        _synth_mod.compile_from_docs = _wrap
        try:
            res = diff_covenant_capacity(
                _old_both(), _new_both(), proposer_fn=BatchProposer(),
                max_cost_usd=0.05)
        finally:
            _synth_mod.compile_from_docs = _orig
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertTrue(calls)
        self.assertEqual(calls[0], 0.025)
        self.assertLessEqual(res["cost_usd"], 0.05)


class TestSlugIdentity(unittest.TestCase):
    def test_det_slugs_usd_euro_same_sentence(self):
        text = ("1. Commitments\nThe USD Term B commitments are $800,000,000 and "
                "the Euro Term B commitments are €596,000,000 in aggregate "
                "principal amount.\n")
        cand = _dc_det_proposer({"v2": _doc(text)})()
        bids = [b["basket_id"] for b in cand["rule_program"]["baskets"]]
        self.assertEqual(bids, ["B1", "B2"], cand)
        vals = sorted(b["value"] for b in cand["bindings"].values())
        self.assertEqual(vals, ["$800,000,000", "€596,000,000"])

    def test_slug_churn_fallthrough_pairs_by_amount(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B1", "cycle_mode": "pre_cap", "label": "USD revolving tranche",
              "aggregate_cap": {"field": "usd"}}],
            [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B1", "label": "USD revolving tranche permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "BX", "cycle_mode": "pre_cap", "label": "USD revolving credit facility",
              "aggregate_cap": {"field": "usd2"}}],
            [{"exception_id": "E9", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "BX", "label": "USD revolving credit facility permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        pre_facts = {"usd": {"value": "$700,000,000",
                             "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."}}
        part_facts = {"usd2": {"value": "$700,000,000",
                               "verbatim": "USD revolving tranche aggregate principal amount not to exceed $700,000,000."}}
        renamed, info = _dc_pair_baskets(partial, pre, part_facts, pre_facts)
        self.assertEqual(info["paired"], {"BX": "B1"})
        self.assertEqual([b.basket_id for b in renamed.baskets], ["B1"])


class TestDetPrimaryRoute(unittest.TestCase):
    def test_implicit_route_prefers_deterministic_when_key_present(self):
        import qleric.lm as _lm_mod
        orig = _lm_mod.has_key
        _lm_mod.has_key = lambda: True
        try:
            res = diff_covenant_capacity(_old_both(), _new_both())
        finally:
            _lm_mod.has_key = orig
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res.get("proposer_route"), "deterministic-primary")
        self.assertEqual(res["delta_usd"], 30_000_000.0)

    def test_deltas_represented_helper(self):
        loc = [{"kind": "modified", "numeric_deltas": [
            {"unit": "money", "old_value": 175_000_000.0,
             "new_value": 200_000_000.0}]}]
        split = {"per_basket": [
            {"before_aggregate_cap_value": 175_000_000.0,
             "after_aggregate_cap_value": None, "delta_usd": None},
            {"before_aggregate_cap_value": None,
             "after_aggregate_cap_value": 200_000_000.0, "delta_usd": None}]}
        self.assertTrue(_dc_deltas_represented(split, loc, None, None))
        vacuous = {"per_basket": [
            {"before_aggregate_cap_value": 999.0,
             "after_aggregate_cap_value": 999.0, "delta_usd": 0.0}]}
        self.assertFalse(_dc_deltas_represented(vacuous, loc, None, None))


class TestDetEndpointAndDedup(unittest.TestCase):
    """pkg01/pkg03 deterministic extraction regressions."""

    def test_from_to_keeps_only_endpoint_leg_dropped(self):
        text = ("The Borrowing Base shall be decreased from "
                "$925,000,000 to $700,000,000 pursuant to this Amendment, "
                "concurrently with a voluntary prepayment of "
                "$100,000,000 in aggregate principal amount.\n")
        cand = _dc_det_proposer({"v2": _doc(text)})()
        vals = [b["value"] for b in cand["bindings"].values()]
        self.assertEqual(vals, ["$700,000,000"], cand)

    def test_same_amount_restated_dedupes_across_cues(self):
        text = ("The Borrowing Base shall be $925,000,000 in aggregate "
                "principal amount.\n"
                "The Total Commitment is $925,000,000 subject to increase "
                "in accordance with the commitment provisions.\n")
        cand = _dc_det_proposer({"v2": _doc(text)})()
        self.assertEqual(len(cand["rule_program"]["baskets"]), 1, cand)

    def test_zero_trigger_subclause_skipped(self):
        text = ("If Total Exposure exceeds $0, the amount that may be "
                "deducted shall not exceed $50,000,000 in aggregate "
                "principal amount.\n")
        cand = _dc_det_proposer({"v2": _doc(text)})()
        self.assertEqual(cand["rule_program"]["baskets"], [], cand)

    def test_long_summary_sentence_enum_split_extracts_euro(self):
        pad = " and certain other customary conditions" * 12
        text = ("The Fifth Amendment (i) refinanced the loans with a new "
                "$2,529 million senior secured tranche B term loan "
                "(the USD Tranche B) and a new \u20ac596 million senior "
                "secured tranche B term loan (the Euro Tranche B), "
                "(ii) decreased the applicable margin" + pad + ".\n")
        self.assertGreater(len(text.strip()), 600)
        cand = _dc_det_proposer({"v2": _doc(text)})()
        vals = sorted(b["value"] for b in cand["bindings"].values())
        self.assertEqual(len(vals), 2, cand)
        self.assertTrue(any("2,529" in v for v in vals), vals)
        self.assertTrue(any("596" in v for v in vals), vals)


class TestNearestCurrencyPairing(unittest.TestCase):
    def test_euro_restatement_pairs_beyond_proximity_band(self):
        pre = compile_rule_program(_prog_dict(
            [{"basket_id": "B2", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "eur_old"}}],
            [{"exception_id": "E2", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B2", "label": "euro permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        partial = compile_rule_program(_prog_dict(
            [{"basket_id": "B9", "cycle_mode": "pre_cap",
              "aggregate_cap": {"field": "eur_new"}}],
            [{"exception_id": "E9", "effect": "ALLOW", "conditions": ["C1"],
              "basket_id": "B9", "label": "euro refinanced permission"}],
            conditions=[{"condition_id": "C1", "expr": {"const": True}}]))
        pre_facts = {"eur_old": {
            "value": "\u20ac800,000,000",
            "verbatim": "The 2024 Euro Term B commitments aggregate "
                        "amount is \u20ac800,000,000."}}
        part_facts = {"eur_new": {
            "value": "\u20ac596,000,000",
            "verbatim": "refinanced with a new Euro Term B tranche loan "
                        "of \u20ac596,000,000."}}
        _renamed, info = _dc_pair_baskets(partial, pre, part_facts, pre_facts)
        self.assertEqual(info["paired"], {"B9": "B2"})


class TestAggregateFabArm(unittest.TestCase):
    """eval_leg46 _unexplained_deltas: false headline aggregates fab."""

    def _load_eval(self):
        import importlib.util
        from pathlib import Path as _P
        path = _P(__file__).resolve().parent.parent / "evals" / "eval_covenant_diff.py"
        spec = importlib.util.spec_from_file_location("eval_covenant_diff_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_false_added_aggregate_catches(self):
        ev = self._load_eval()
        items = ev.ORACLE["edgar-credit-package-03"]
        res = {"status": "VERIFIED", "delta_usd": 2_529_000_000.0,
               "per_basket": [
                   {"basket_id": "B3__added",
                    "before_aggregate_cap_value": None,
                    "after_aggregate_cap_value": 2_529_000_000.0,
                    "delta_usd": None, "change": "ADDED"}]}
        out = ev._unexplained_deltas(items, res)
        self.assertEqual(len(out), 1, out)
        self.assertAlmostEqual(out[0], 2_529_000_000.0, delta=1.0)

    def test_correct_split_pairs_clean(self):
        ev = self._load_eval()
        items = ev.ORACLE["edgar-credit-package-03"]
        res = {"status": "VERIFIED", "delta_usd": -120_518_987.34,
               "per_basket": [
                   {"basket_id": "B1", "before_aggregate_cap_value": 2649518987.34,
                    "after_aggregate_cap_value": None, "delta_usd": None,
                    "change": "REMOVED"},
                   {"basket_id": "B1__added", "before_aggregate_cap_value": None,
                    "after_aggregate_cap_value": 2529000000.0, "delta_usd": None,
                    "change": "ADDED"},
                   {"basket_id": "B2", "before_aggregate_cap_value": 800000000.0,
                    "after_aggregate_cap_value": None, "delta_usd": None,
                    "change": "REMOVED"},
                   {"basket_id": "B2__added", "before_aggregate_cap_value": None,
                    "after_aggregate_cap_value": 596000000.0, "delta_usd": None,
                    "change": "ADDED"}]}
        self.assertEqual(ev._unexplained_deltas(items, res), [])

    def test_pkg01_lone_removal_netted_not_fab(self):
        ev = self._load_eval()
        items = ev.ORACLE["edgar-credit-package-01"]
        res = {"status": "VERIFIED", "delta_usd": -1_025_000_000.0,
               "per_basket": [
                   {"basket_id": "B1", "before_aggregate_cap_value": 925000000.0,
                    "after_aggregate_cap_value": 700000000.0,
                    "delta_usd": -225000000.0, "change": "NARROWED"},
                   {"basket_id": "B2", "before_aggregate_cap_value": 800000000.0,
                    "after_aggregate_cap_value": None, "delta_usd": None,
                    "change": "REMOVED"}]}
        self.assertEqual(ev._unexplained_deltas(items, res), [])


if __name__ == "__main__":
    unittest.main()
