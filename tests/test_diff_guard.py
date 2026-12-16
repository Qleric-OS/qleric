"""Hermetic $0 tests for Leg 46.3: grounding & symmetry guard.

Covers guard_program_diff (qleric/solve.py): locator partition enforcement
(ASYMMETRIC_COMPILATION on omitted/drifted unchanged components, legit
locator-deleted path, LOCATOR_REQUIRED, PARTITION_MISMATCH on malformed
records), grounding symmetry (exact locate + struck + numeric parity per
side doc, one-sided grounding rejects), evaluate_program-verified
witnesses (incl. the non-winning breached-basket trap), uncapped-basket
presence evidence, stale waiver windows, fact kind/currency drift, the
$0 cost-leak audit, synthesized-envelope inputs, and a digit-tamper
battery. Integration checks confirm 61173's diff_program_capacity
surfaces the guard verdict with no delta on failure.
"""
from __future__ import annotations

import copy
import unittest

from qleric import guard_program_diff
from qleric.solve import UNRESOLVED_CLAUSE_DIFF
from qleric.documents import Document, Page
from qleric.solve import guard_program_diff as solve_guard_program_diff
from qleric.solve import solve_max_capacity
from qleric.synth import compile_from_docs

TAMPER_CAUGHT: list[str] = []

CAP_G_SENT = "The general basket cap is $25,000,000 per the credit agreement."
CAP_B_PRE = "The builder basket cap is $15,000,000 per the credit agreement."
CAP_B_POST = "The builder basket cap is $25,000,000 per the credit agreement."
METRIC_SENT = "Consolidated EBITDA is $100,000,000 for the test period."
WAIVER_SENT = "The temporary waiver runs through June 30, 2026 for the test period."
UNCAPPED_SENT = ("The incremental basket permits uncapped incremental loans "
                 "subject to the per-item limit.")

PRE_TEXT = "\n".join([CAP_G_SENT, CAP_B_PRE, METRIC_SENT, WAIVER_SENT,
                      UNCAPPED_SENT])
POST_TEXT = "\n".join([CAP_G_SENT, CAP_B_POST, METRIC_SENT, WAIVER_SENT,
                       UNCAPPED_SENT])

COND_TRUE = [{"condition_id": "C1", "expr": {"const": True}}]


def _doc(text, doc_id="d1"):
    return {doc_id: Document(format="TXT", pages=[Page(number=1, text=text)],
                             meta={})}


def _g(value, verbatim, doc_id="pre", **kw):
    rec = {"value": value, "grounded": True, "verbatim": verbatim,
           "page_number": 1, "doc_id": doc_id}
    rec.update(kw)
    return rec


def _allow(eid, bid, **kw):
    exc = {"exception_id": eid, "effect": "ALLOW", "conditions": ["C1"]}
    if bid is not None:
        exc["basket_id"] = bid
    exc.update(kw)
    return exc


def _prog(baskets, exceptions, **kw):
    prog = {"program_id": "p1", "base_rule": "DENY",
            "conditions": copy.deepcopy(COND_TRUE),
            "baskets": baskets, "exceptions": exceptions}
    prog.update(kw)
    return prog


def _basket(bid, agg=None, per=None, **kw):
    b = {"basket_id": bid, "cycle_mode": "pre_cap"}
    if agg is not None:
        b["aggregate_cap"] = agg
    if per is not None:
        b["per_item_cap"] = per
    b.update(kw)
    return b


def _loc(unchanged=(), mutated=(), added=(), deleted=()):
    return {"partition": {"unchanged": list(unchanged),
                          "modified": list(mutated),
                          "added": list(added), "deleted": list(deleted)}}


def _codes(res):
    return [str(r.get("code")) for r in res.get("reasons") or []]


# Field-cap pair: B1 $25M unchanged, B2 builder mutated via its fact.
def _field_pair():
    before = _prog([_basket("B1", agg={"field": "cap_general"}),
                    _basket("B2", agg={"field": "cap_builder"})],
                   [_allow("E1", "B1"), _allow("E2", "B2")])
    after = copy.deepcopy(before)
    facts_b = {"cap_general": _g("$25,000,000", CAP_G_SENT, "pre"),
               "cap_builder": _g("$15,000,000", CAP_B_PRE, "pre"),
               "metric": _g("$100,000,000", METRIC_SENT, "pre")}
    facts_a = {"cap_general": _g("$25,000,000", CAP_G_SENT, "post"),
               "cap_builder": _g("$25,000,000", CAP_B_POST, "post"),
               "metric": _g("$100,000,000", METRIC_SENT, "post")}
    loc = _loc(unchanged=["C1", "B1", "E1", "E2"], mutated=["B2"])
    return before, after, facts_b, facts_a, loc


def _field_pair_solved():
    before, after, facts_b, facts_a, loc = _field_pair()
    wit_b = solve_max_capacity(before, facts_b)
    wit_a = solve_max_capacity(after, facts_a)
    return before, after, facts_b, facts_a, loc, wit_b, wit_a


class TestGuardExports(unittest.TestCase):
    def test_lazy_exports_match_solve(self):
        self.assertIs(guard_program_diff, solve_guard_program_diff)
        self.assertEqual(UNRESOLVED_CLAUSE_DIFF, "UNRESOLVED_CLAUSE_DIFF")


class TestHappyAndPartition(unittest.TestCase):
    def test_happy_path_verified(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        self.assertEqual((wb["capacity"], wa["capacity"]), (40000000.0, 50000000.0))
        res = guard_program_diff(before, after, locator=loc, facts_before=fb,
                                 facts_after=fa, docs_before=_doc(PRE_TEXT, "pre"),
                                 docs_after=_doc(POST_TEXT, "post"),
                                 witness_before=wb, witness_after=wa)
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["code"], "OK")
        self.assertEqual(res["partition"]["mutated"], ["B2"])
        self.assertEqual(res["partition"]["unchanged"], ["B1", "C1", "E1", "E2"])
        self.assertTrue(res["before"]["grounded"])
        self.assertTrue(res["after"]["witness_verified"])
        self.assertEqual(res["delta_usd"], None)
        self.assertEqual(res["capacity_after"], None)
        self.assertEqual(res["cost_usd"], 0.0)

    def test_asymmetric_omission_rejects_no_alert(self):
        # Post program omits unchanged $25M basket B1 (pre total $40M):
        # the -$15M false-tightening trap must fail closed.
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        after_bad = _prog([_basket("B2", agg={"field": "cap_builder"})],
                          [_allow("E2", "B2")])
        res = guard_program_diff(before, after_bad, locator=loc, facts_before=fb,
                                 facts_after=fa, witness_before=wb, witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], UNRESOLVED_CLAUSE_DIFF)
        self.assertIn("ASYMMETRIC_COMPILATION", _codes(res))
        self.assertIsNone(res["delta_usd"])
        self.assertIsNone(res["capacity_before"])
        for key in ("alerts", "loophole_alerts", "new_unbounded_loopholes",
                    "new_temporal_arbitrage", "tightening"):
            self.assertNotIn(key, res)

    def test_unchanged_cap_drift_rejects(self):
        before = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        after = _prog([_basket("B1", agg={"const": "$26M"})], [_allow("E1", "B1")])
        loc = _loc(unchanged=["C1", "B1", "E1"])
        res = guard_program_diff(
            before, after, locator=loc,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(after, {}))
        self.assertFalse(res["ok"])
        self.assertIn("ASYMMETRIC_COMPILATION", _codes(res))
        TAMPER_CAUGHT.append("unchanged-cap-digit")

    def test_locator_none_rejected(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        res = guard_program_diff(before, after, locator=None, facts_before=fb,
                                 facts_after=fa, witness_before=wb, witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "LOCATOR_REQUIRED")
        self.assertIsNone(res["delta_usd"])

    def test_cosmetic_empty_locator_strict(self):
        before = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        empty = _loc()
        res = guard_program_diff(
            before, copy.deepcopy(before), locator=empty,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(before, {}))
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["unchanged"], [])
        # Any drift under an empty (cosmetic-only) locator rejects.
        drifted = _prog([_basket("B1", agg={"const": "$26M"})], [_allow("E1", "B1")])
        res2 = guard_program_diff(
            before, drifted, locator=empty,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(drifted, {}))
        self.assertFalse(res2["ok"])
        self.assertIn("ASYMMETRIC_COMPILATION", _codes(res2))

    def test_locator_deleted_legit_path(self):
        before = _prog([_basket("B1", agg={"const": "$25M"}),
                        _basket("B2", agg={"const": "$15M"})],
                       [_allow("E1", "B1"), _allow("E2", "B2")])
        after = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        loc = _loc(unchanged=["C1", "B1", "E1"], deleted=["B2", "E2"])
        res = guard_program_diff(
            before, after, locator=loc,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(after, {}))
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["deleted"], ["B2", "E2"])

    def test_malformed_locator_records(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        base_kw = dict(facts_before=fb, facts_after=fa,
                       witness_before=wb, witness_after=wa)
        res = guard_program_diff(before, after, locator={
            "deltas": [{"section_id": "7.02"}]}, **base_kw)
        self.assertIn("PARTITION_MISMATCH", _codes(res))
        res = guard_program_diff(before, after, locator={
            "deltas": [{"section_id": "7.02", "kind": "modified"}]}, **base_kw)
        self.assertIn("PARTITION_MISMATCH", _codes(res))
        res = guard_program_diff(before, after, locator={
            "deltas": [{"doc_id": "pre", "section_id": "7.02", "kind": "modified",
                        "old_verbatim": CAP_B_PRE, "new_verbatim": CAP_B_POST}]},
            **base_kw)
        self.assertIn("PARTITION_MISMATCH", _codes(res))  # unmapped section id

    def test_section_record_with_component_map(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        locator = {
            "deltas": [{"doc_id": "pre", "section_id": "7.02", "kind": "modified",
                        "old_verbatim": CAP_B_PRE, "new_verbatim": CAP_B_POST}],
            "partition": {"modified": [], "added": [], "deleted": [],
                          "unchanged": ["pre#C1", "pre#B1", "pre#E1", "pre#E2"]},
            "unchanged_section_ids": [],
        }
        res = guard_program_diff(
            before, after, locator=locator, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"),
            witness_before=wb, witness_after=wa,
            section_components={"pre#7.02": ["B2"]})
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["mutated"], ["B2"])

    def test_dropped_ungrounded_locator_not_certifiable(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        loc2 = dict(loc, dropped_ungrounded=2)
        res = guard_program_diff(before, after, locator=loc2, facts_before=fb,
                                 facts_after=fa, witness_before=wb, witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertIn("PARTITION_MISMATCH", _codes(res))

    def test_vacuous_program_rejected(self):
        empty = {"program_id": "x1", "base_rule": "DENY"}
        res = guard_program_diff(empty, empty, locator=_loc())
        self.assertFalse(res["ok"])
        self.assertIn("VACUOUS_PROGRAM", _codes(res))


class TestGroundingSymmetry(unittest.TestCase):
    def test_fabricated_post_verbatim_rejects(self):
        before, after, fb, fa, loc, wb, _wa = _field_pair_solved()
        fa_bad = dict(fa)
        fa_bad["cap_builder"] = _g(
            "$99,000,000",
            "The builder basket cap is $99,000,000 per the credit agreement.",
            "post")
        wa_bad = solve_max_capacity(after, fa_bad)
        self.assertTrue(wa_bad["ok"])  # witness legal; grounding must still reject
        res = guard_program_diff(before, after, locator=loc, facts_before=fb,
                                 facts_after=fa_bad,
                                 docs_before=_doc(PRE_TEXT, "pre"),
                                 docs_after=_doc(POST_TEXT, "post"),
                                 witness_before=wb, witness_after=wa_bad)
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        self.assertTrue(res["before"]["grounded"])
        self.assertFalse(res["after"]["grounded"])
        TAMPER_CAUGHT.append("fabricated-post-verbatim")

    def test_ungrounded_flag_rejects(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        fa_bad = dict(fa)
        fa_bad["cap_builder"] = _g("$25,000,000", CAP_B_POST, "post", grounded=False)
        res = guard_program_diff(before, after, locator=loc, facts_before=fb,
                                 facts_after=fa_bad, witness_before=wb,
                                 witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))

    def test_value_digit_tamper_vs_verbatim_rejects(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        fa_bad = dict(fa)
        fa_bad["cap_builder"] = _g("$35,000,000", CAP_B_POST, "post")
        res = guard_program_diff(before, after, locator=loc, facts_before=fb,
                                 facts_after=fa_bad,
                                 docs_before=_doc(PRE_TEXT, "pre"),
                                 docs_after=_doc(POST_TEXT, "post"),
                                 witness_before=wb, witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        TAMPER_CAUGHT.append("fact-value-digit")

    def test_fact_currency_drift_on_unchanged_cap(self):
        prog = _prog([_basket("B1", agg={"field": "cap"})], [_allow("E1", "B1")])
        fb = {"cap": _g("$25,000,000",
                        "The general basket cap is $25,000,000.", "pre")}
        fa = {"cap": _g("€25,000,000",
                        "The general basket cap is €25,000,000.", "post")}
        docs_b = _doc("The general basket cap is $25,000,000.", "pre")
        docs_a = _doc("The general basket cap is €25,000,000.", "post")
        res = guard_program_diff(
            prog, copy.deepcopy(prog), locator=_loc(unchanged=["C1", "B1", "E1"]),
            facts_before=fb, facts_after=fa, docs_before=docs_b, docs_after=docs_a,
            witness_before=solve_max_capacity(prog, fb),
            witness_after=solve_max_capacity(prog, fa))
        self.assertFalse(res["ok"])
        self.assertIn("FACT_KIND_DRIFT", _codes(res))


class TestWitnessGate(unittest.TestCase):
    def _stack(self):
        prog = _prog([_basket("B1", agg={"const": "$6M"}),
                      _basket("B2", agg={"const": "$7M"})],
                     [_allow("E1", "B1"), _allow("E2", "B2")])
        return prog

    def test_nonwinning_breach_trap_rejects(self):
        # Verdict alone is COMPLIANT_CERTIFIED here (B1 is not winning);
        # the breached non-winning basket must still reject the witness.
        prog = self._stack()
        bad_wit = [{"item_id": "x", "amount": "$99M", "basket_id": "B1"}]
        res = guard_program_diff(
            prog, copy.deepcopy(prog),
            locator=_loc(unchanged=["C1", "B1", "B2", "E1", "E2"]),
            witness_before=bad_wit, witness_after=bad_wit)
        self.assertFalse(res["ok"])
        self.assertIn("WITNESS_UNVERIFIED", _codes(res))
        details = " ".join(r["detail"] for r in res["reasons"])
        self.assertIn("breach", details)
        TAMPER_CAUGHT.append("witness-overcap-nonwinning")

    def test_solve_witnesses_accept(self):
        prog = self._stack()
        res = guard_program_diff(
            prog, copy.deepcopy(prog),
            locator=_loc(unchanged=["C1", "B1", "B2", "E1", "E2"]),
            witness_before=solve_max_capacity(prog, {}),
            witness_after=solve_max_capacity(prog, {}))
        self.assertTrue(res["ok"], res["reasons"])

    def test_missing_witness_rejects(self):
        prog = self._stack()
        res = guard_program_diff(
            prog, copy.deepcopy(prog),
            locator=_loc(unchanged=["C1", "B1", "B2", "E1", "E2"]))
        self.assertFalse(res["ok"])
        self.assertIn("WITNESS_UNVERIFIED", _codes(res))

    def test_uncapped_added_accepts_no_finite_number(self):
        before = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        after = _prog([_basket("B1", agg={"const": "$25M"}),
                       _basket("B3", per={"const": "$10M"}, label=UNCAPPED_SENT)],
                      [_allow("E1", "B1"), _allow("E3", "B3")])
        loc = _loc(unchanged=["C1", "B1", "E1"], added=["B3", "E3"])
        wa = solve_max_capacity(after, {})
        self.assertEqual(wa["capacity"], "UNBOUNDED")
        res = guard_program_diff(
            before, after, locator=loc,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"),
            witness_before=solve_max_capacity(before, {}), witness_after=wa)
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["after"]["unbounded_baskets"], ["B3"])
        self.assertIsNone(res["capacity_after"])  # no finite number on uncapped claim
        self.assertIsNone(res["delta_usd"])

    def test_uncapped_without_presence_evidence_rejects(self):
        before = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        after = _prog([_basket("B1", agg={"const": "$25M"}),
                       _basket("B3", per={"const": "$10M"},
                               label="A fabricated presence sentence, nowhere.")],
                      [_allow("E1", "B1"), _allow("E3", "B3")])
        loc = _loc(unchanged=["C1", "B1", "E1"], added=["B3", "E3"])
        res = guard_program_diff(
            before, after, locator=loc,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"),
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(after, {}))
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        TAMPER_CAUGHT.append("uncapped-label-tamper")

    def _temporal_prog(self, valid_to="2026-06-30"):
        return _prog(
            [_basket("Bbase", agg={"const": "$5M"}),
             _basket("Btemp", agg={"const": "$9M"},
                     temporal_window_id="W1")],
            [_allow("Ebase", "Bbase"),
             _allow("Etemp", "Btemp", temporal_window_id="W1")],
            temporal_windows=[{
                "window_id": "W1",
                "field": {"name": "waiver_until", "verbatim": WAIVER_SENT},
                "as_of": "2026-01-01", "valid_from": "2026-01-01",
                "valid_to": valid_to, "filed_as_of": "2026-01-01"}])

    def test_stale_window_witness_rejects(self):
        prog = self._temporal_prog()
        wit = [{"item_id": "w1", "amount": "$9M", "basket_id": "Btemp"}]
        loc = _loc(unchanged=["C1", "W1", "Bbase", "Btemp", "Ebase", "Etemp"])
        res = guard_program_diff(prog, copy.deepcopy(prog), locator=loc,
                                 witness_before=wit, witness_after=wit,
                                 docs_before=_doc(PRE_TEXT, "pre"),
                                 docs_after=_doc(POST_TEXT, "post"),
                                 valid_as_of="2026-09-01")
        self.assertFalse(res["ok"])
        self.assertIn("WITNESS_UNVERIFIED", _codes(res))
        res_ok = guard_program_diff(prog, copy.deepcopy(prog), locator=loc,
                                    witness_before=wit, witness_after=wit,
                                    docs_before=_doc(PRE_TEXT, "pre"),
                                    docs_after=_doc(POST_TEXT, "post"),
                                    valid_as_of="2026-03-01")
        self.assertTrue(res_ok["ok"], res_ok["reasons"])

    def test_window_date_digit_tamper_rejects(self):
        before = self._temporal_prog()
        after = self._temporal_prog(valid_to="2026-06-13")
        loc = _loc(unchanged=["C1", "W1", "Bbase", "Btemp", "Ebase", "Etemp"],
                   mutated=["W1"])
        wit = [{"item_id": "w1", "amount": "$9M", "basket_id": "Btemp"}]
        res = guard_program_diff(before, after, locator=loc,
                                 witness_before=wit, witness_after=wit,
                                 docs_before=_doc(PRE_TEXT, "pre"),
                                 docs_after=_doc(POST_TEXT, "post"),
                                 valid_as_of="2026-03-01")
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        TAMPER_CAUGHT.append("window-date-digit")


class TestCostAudit(unittest.TestCase):
    def test_leak_of_unchanged_text_rejects(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        leak = ("Please compile this prompt. " + CAP_G_SENT
                + " Return JSON now.")
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"),
            witness_before=wb, witness_after=wa,
            proposer_inputs=[{"user": leak}], mutated_texts=[CAP_B_POST])
        self.assertFalse(res["ok"])
        self.assertIn("COST_LEAK", _codes(res))
        self.assertEqual(res["cost_audit"]["leaks"], 1)

    def test_mutated_only_input_passes(self):
        before, after, fb, fa, loc, wb, wa = _field_pair_solved()
        ok_input = "Compile only this clause: " + CAP_B_POST
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            witness_before=wb, witness_after=wa,
            proposer_inputs=[{"user": ok_input}], mutated_texts=[CAP_B_POST])
        self.assertTrue(res["ok"], res["reasons"])
        self.assertTrue(res["cost_audit"]["audited"])
        self.assertEqual(res["cost_audit"]["calls"], 1)

    def test_cosmetic_only_any_call_leaks(self):
        prog = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        res = guard_program_diff(
            prog, copy.deepcopy(prog), locator=_loc(),
            witness_before=solve_max_capacity(prog, {}),
            witness_after=solve_max_capacity(prog, {}),
            proposer_inputs=[CAP_G_SENT], mutated_texts=[])
        self.assertFalse(res["ok"])
        self.assertIn("COST_LEAK", _codes(res))
        res_ok = guard_program_diff(
            prog, copy.deepcopy(prog), locator=_loc(),
            witness_before=solve_max_capacity(prog, {}),
            witness_after=solve_max_capacity(prog, {}),
            proposer_inputs=[], mutated_texts=[])
        self.assertTrue(res_ok["ok"], res_ok["reasons"])


# --- synthesized envelopes via compile_from_docs with a mock proposer ---
_METRIC_SENT = "The Consolidated EBITDA is $100,000,000 for the test period."
_E1_LABEL = ("Exception E1 permits Indebtedness under the General Basket "
             "when the Leverage Condition holds.")
_PRED = {"predicate_id": "p1",
         "statement": ("The general indebtedness basket permits incurrence up to "
                       "the operative cap when the leverage condition holds"),
         "polarity_mode": "absence", "target_entities": ["Company", "Indebtedness"],
         "deontic_scope": ["permission"], "as_of_date": "2025-06-01"}


def _synth_prog():
    return {"program_id": "prog1", "predicate": dict(_PRED), "base_rule": "DENY",
            "conditions": [{"condition_id": "C1",
                            "expr": {"op": "ge", "args": [{"field": "metric"},
                                                          {"field": "cap"}]}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1",
                            "label": _E1_LABEL}]}


def _synth_candidate(cap_value, cap_sent):
    return {"rule_program": _synth_prog(),
            "bindings": {
                "metric": {"value": "$100,000,000",
                           "verbatim": _METRIC_SENT, "doc_id": "pre"},
                "cap": {"value": cap_value, "verbatim": cap_sent, "doc_id": "pre"}},
            "items": [{"item_id": "i1", "amount": "$10M"}]}


class _Mock:
    def __init__(self, cand):
        self.cand = cand

    def __call__(self, system, user, schema_hint=""):
        return copy.deepcopy(self.cand)


def _synth_pair():
    cap_b = "The Company may incur Indebtedness under the general basket in an aggregate principal amount not to exceed $25,000,000."
    cap_a = "The Company may incur Indebtedness under the general basket in an aggregate principal amount not to exceed $40,000,000."
    text_b = "\n".join([cap_b, _METRIC_SENT, _E1_LABEL])
    text_a = "\n".join([cap_a, _METRIC_SENT, _E1_LABEL])
    doc_b = Document(format="TXT", pages=[Page(number=1, text=text_b)], meta={})
    doc_a = Document(format="TXT", pages=[Page(number=1, text=text_a)], meta={})
    cand_b = _synth_candidate("$25,000,000", cap_b)
    cand_b["bindings"]["cap"]["doc_id"] = "pre"
    cand_a = _synth_candidate("$40,000,000", cap_a)
    cand_a["bindings"]["cap"]["doc_id"] = "post"
    cand_a["bindings"]["metric"]["doc_id"] = "post"
    env_b = compile_from_docs([("pre", doc_b, "base")], "general basket cap?",
                              proposer_fn=_Mock(cand_b))
    env_a = compile_from_docs([("post", doc_a, "amend")], "general basket cap?",
                              proposer_fn=_Mock(cand_a))
    return env_b, env_a, {"pre": doc_b}, {"post": doc_a}


class TestSynthEnvelopes(unittest.TestCase):
    def test_compiled_envelopes_verified(self):
        env_b, env_a, docs_b, docs_a = _synth_pair()
        self.assertEqual(env_b.status, "COMPILED", env_b.diagnostics_history)
        self.assertEqual(env_a.status, "COMPILED", env_a.diagnostics_history)
        res = guard_program_diff(
            env_b, env_a, locator=_loc(unchanged=["C1", "B1", "E1"]),
            docs_before=docs_b, docs_after=docs_a,
            witness_before=solve_max_capacity(env_b.program, env_b.facts),
            witness_after=solve_max_capacity(env_a.program, env_a.facts))
        self.assertTrue(res["ok"], res["reasons"])

    def test_compile_failed_envelope_rejected(self):
        env_b, _env_a, docs_b, _docs_a = _synth_pair()
        bad = _synth_candidate(
            "$25,000,000",
            "The cap is ninety-nine billion dollars, trust me, no such words.")
        doc_b = docs_b["pre"]
        env_bad = compile_from_docs([("pre", doc_b, "base")], "general basket cap?",
                                    proposer_fn=_Mock(bad), max_rounds=2)
        self.assertEqual(env_bad.status, "COMPILE_FAILED")
        res = guard_program_diff(
            env_b, env_bad, locator=_loc(unchanged=["C1", "B1", "E1"]),
            docs_before=docs_b,
            witness_before=solve_max_capacity(env_b.program, env_b.facts))
        self.assertFalse(res["ok"])
        self.assertIn("COMPILE_NOT_CLEAN", _codes(res))


class TestDiffIntegration(unittest.TestCase):
    """61173's diff_program_capacity must surface guard failures bare."""

    def test_diff_happy_delta(self):
        from qleric.solve import diff_program_capacity

        before, after, fb, fa, loc, _wb, _wa = _field_pair_solved()
        res = diff_program_capacity(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"))
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 10000000.0)

    def test_diff_phantom_basket_filtered(self):
        # Orphan added basket (no exception, absent from solve caps)
        # must not emit a both-None per_basket phantom entry.
        from qleric.solve import diff_program_capacity

        before = _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])
        after = _prog([_basket("B1", agg={"const": "$25M"}),
                       _basket("B9", agg={"const": "$5M"})],
                      [_allow("E1", "B1")])
        loc = _loc(unchanged=["C1", "B1", "E1"], added=["B9"])
        res = diff_program_capacity(before, after, locator=loc,
                                    include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        bids = [e.get("basket_id") for e in (res.get("per_basket") or [])]
        self.assertEqual(bids, ["B1"])
        self.assertEqual(res["delta_usd"], 0.0)

    def test_diff_asymmetric_no_delta(self):
        from qleric.solve import diff_program_capacity

        before, after, fb, fa, loc, _wb, _wa = _field_pair_solved()
        after_bad = _prog([_basket("B2", agg={"field": "cap_builder"})],
                          [_allow("E2", "B2")])
        res = diff_program_capacity(
            before, after_bad, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(POST_TEXT, "post"))
        self.assertEqual(res["status"], UNRESOLVED_CLAUSE_DIFF)
        self.assertIsNone(res["delta_usd"])
        self.assertIsNone(res["capacity_after"])
        self.assertFalse(res.get("new_unbounded_loopholes"))


class TestLineageJoin(unittest.TestCase):
    def _lineage_locator(self, partition_id="base#7.02"):
        return {
            "deltas": [{"doc_id": "amend", "section_id": "7.09",
                        "old_doc_id": "base", "new_doc_id": "amend",
                        "old_section_id": "7.02", "new_section_id": "7.09",
                        "partition_id": partition_id, "kind": "modified",
                        "old_verbatim": CAP_B_PRE, "new_verbatim": CAP_B_POST}],
            "partition": {"modified": ["base#7.02"], "added": [], "deleted": [],
                          "unchanged": ["base#B1", "base#C1", "base#E1",
                                        "base#E2"]},
            "checked_section_ids": ["base#7.02", "base#B1", "base#C1",
                                    "base#E1", "base#E2"],
            "dropped_section_ids": [], "dropped_ungrounded": 0,
            "ungrounded_dropped": 0,
        }

    def test_partition_id_lineage_join_verified(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        res = guard_program_diff(
            before, after, locator=self._lineage_locator(), facts_before=fb,
            facts_after=fa, docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(POST_TEXT, "post"), witness_before=wb,
            witness_after=wa, section_components={"base#7.02": ["B2"]})
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["mutated"], ["B2"])

    def test_wrong_lineage_not_rescued_by_new_side_sec(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        # Trap map keyed by the NEW-side section must not rescue a
        # partition_id that points at no mapped lineage section.
        res = guard_program_diff(
            before, after,
            locator=self._lineage_locator(partition_id="base#7.99"),
            facts_before=fb, facts_after=fa, witness_before=wb, witness_after=wa,
            section_components={"7.09": ["B2"], "amend#7.09": ["B2"]})
        self.assertFalse(res["ok"])
        self.assertIn("PARTITION_MISMATCH", _codes(res))

    def test_accounting_identity_enforced(self):
        before, after, fb, fa, _loc, wb, wa = _field_pair_solved()
        loc = self._lineage_locator()
        loc["checked_section_ids"] = ["base#7.02", "base#B1"]  # truncated
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            witness_before=wb, witness_after=wa,
            section_components={"base#7.02": ["B2"]})
        self.assertFalse(res["ok"])
        self.assertIn("PARTITION_MISMATCH", _codes(res))
        loc2 = self._lineage_locator()
        loc2["dropped_ungrounded"] = 0
        loc2["ungrounded_dropped"] = 3
        res2 = guard_program_diff(
            before, after, locator=loc2, facts_before=fb, facts_after=fa,
            witness_before=wb, witness_after=wa,
            section_components={"base#7.02": ["B2"]})
        self.assertFalse(res2["ok"])
        self.assertIn("PARTITION_MISMATCH", _codes(res2))

    def test_revert_to_base_mutated_equal_tolerated(self):
        before, after, fb, fa, _unused_loc, wb, wa = _field_pair_solved()
        res = guard_program_diff(
            before, copy.deepcopy(before),
            locator=_loc(unchanged=["C1", "B1", "E1", "E2"], mutated=["B2"]),
            facts_before=fb, facts_after=fb,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(PRE_TEXT, "pre"),
            witness_before=wb, witness_after=wb)
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["mutated"], ["B2"])


class TestPerHopDeltas(unittest.TestCase):
    def _perhop_locator(self, hop2_new=CAP_B_PRE):
        hop2 = {"partition_id": "base#7.02", "section_id": "7.02",
                "doc_id": "amend", "kind": "modified",
                "old_verbatim": CAP_B_POST}
        if hop2_new is not None:
            hop2["new_verbatim"] = hop2_new
        return {
            "deltas": [
                {"partition_id": "base#7.02", "section_id": "7.02",
                 "doc_id": "base", "kind": "modified",
                 "old_verbatim": CAP_B_PRE, "new_verbatim": CAP_B_POST},
                hop2,
            ],
            "partition": {"modified": ["base#7.02"], "added": [],
                          "deleted": [],
                          "unchanged": ["base#B1", "base#C1", "base#E1",
                                        "base#E2"]},
            "checked_section_ids": ["base#7.02", "base#B1", "base#C1",
                                    "base#E1", "base#E2"],
            "dropped_section_ids": [], "dropped_ungrounded": 0,
            "ungrounded_dropped": 0,
        }

    def test_perhop_revert_dedupes_by_partition_id(self):
        before, _after, fb, _fa, _loc, wb, _wa = _field_pair_solved()
        res = guard_program_diff(
            before, copy.deepcopy(before),
            locator=self._perhop_locator(), facts_before=fb, facts_after=fb,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after=_doc(PRE_TEXT, "pre"),
            witness_before=wb, witness_after=wb,
            section_components={"base#7.02": ["B2"]})
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["mutated"], ["B2"])

    def test_perhop_group_missing_text_rejects_once(self):
        before, _after, fb, _fa, _loc, wb, _wa = _field_pair_solved()
        loc = self._perhop_locator(hop2_new=None)
        loc["deltas"][0] = {"partition_id": "base#7.02", "section_id": "7.02",
                            "doc_id": "base", "kind": "modified",
                            "old_verbatim": CAP_B_PRE}
        res = guard_program_diff(
            before, copy.deepcopy(before), locator=loc, facts_before=fb,
            facts_after=fb, witness_before=wb, witness_after=wb,
            section_components={"base#7.02": ["B2"]})
        self.assertFalse(res["ok"])
        lacks = [r for r in res["reasons"] if "lacks" in r["detail"]]
        self.assertEqual(len(lacks), 1)
        self.assertIn("PARTITION_MISMATCH", _codes(res))


class TestInheritedUnionGrounding(unittest.TestCase):
    # facts_after inherits the cap_general record verbatim (pre doc);
    # the post doc no longer carries that sentence.
    POST_UNION_TEXT = "\n".join([CAP_B_POST, METRIC_SENT])

    def _pair(self):
        before, after, fb, fa, loc = _field_pair()
        fa_inherited = dict(fa)
        fa_inherited["cap_general"] = _g("$25,000,000", CAP_G_SENT, "pre")
        wb = solve_max_capacity(before, fb)
        wa = solve_max_capacity(after, fa_inherited)
        return before, after, fb, fa_inherited, loc, wb, wa

    def test_attested_unchanged_only_in_old_accepts_counted(self):
        before, after, fb, fa, loc, wb, wa = self._pair()
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(self.POST_UNION_TEXT, "post"),
            witness_before=wb, witness_after=wa,
            attested_inherited_facts=["cap_general"])
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["after"]["union_grounded_facts"], ["cap_general"])
        self.assertEqual(res["after"]["union_grounded_count"], 1)
        self.assertEqual(res["union_grounded_facts"], ["cap_general"])
        self.assertEqual(res["before"]["union_grounded_facts"], [])

    def test_unattested_only_in_old_rejects(self):
        before, after, fb, fa, loc, wb, wa = self._pair()
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(self.POST_UNION_TEXT, "post"),
            witness_before=wb, witness_after=wa)
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        self.assertEqual(res["union_grounded_facts"], [])

    def test_mutated_fact_only_in_old_rejects_strict(self):
        before, after, fb, fa, loc, wb, _wa = _field_pair_solved()
        fa_bad = dict(fa)
        fa_bad["cap_builder"] = _g("$15,000,000", CAP_B_PRE, "pre")
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa_bad,
            docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(self.POST_UNION_TEXT, "post"),
            witness_before=wb, witness_after=solve_max_capacity(after, fa_bad))
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))

    def test_attested_but_locator_modified_rejects(self):
        before, after, fb, fa, loc, wb, _wa = _field_pair_solved()
        fa_bad = dict(fa)
        fa_bad["cap_builder"] = _g("$15,000,000", CAP_B_PRE, "pre")
        res = guard_program_diff(
            before, after, locator=loc, facts_before=fb, facts_after=fa_bad,
            docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(self.POST_UNION_TEXT, "post"),
            witness_before=wb, witness_after=solve_max_capacity(after, fa_bad),
            attested_inherited_facts=["cap_builder"])
        self.assertFalse(res["ok"])
        self.assertIn("PARTITION_MISMATCH", _codes(res))
        details = " ".join(r["detail"] for r in res["reasons"])
        self.assertIn("cap_builder", details)
        self.assertIn("B2", details)

    def test_diff_forwards_attested_inherited(self):
        from qleric.solve import diff_program_capacity

        before, after, fb, fa, loc, _wb, _wa = self._pair()
        res = diff_program_capacity(
            before, after, locator=loc, facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"),
            docs_after=_doc(self.POST_UNION_TEXT, "post"),
            attested_inherited_facts=["cap_general"])
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 10000000.0)


class TestCascadedDeleted(unittest.TestCase):
    def _before(self):
        return _prog(
            [_basket("B1", agg={"const": "$25M"}),
             _basket("B2", agg={"const": "$15M"}, conditions=["C1", "Cdel"],
                     temporal_window_id="Wdel")],
            [_allow("E1", "B1"), _allow("E2", "B2", temporal_window_id="Wdel")],
            conditions=[{"condition_id": "C1", "expr": {"const": True}},
                        {"condition_id": "Cdel", "expr": {"const": True}}],
            temporal_windows=[{"window_id": "Wdel", "field": "m",
                               "as_of": "2026-01-01",
                               "valid_from": "2026-01-01",
                               "valid_to": "2026-12-31",
                               "filed_as_of": "2026-01-01"}])

    def _after(self):
        return _prog([_basket("B1", agg={"const": "$25M"})], [_allow("E1", "B1")])

    def test_forwarded_cascade_passes(self):
        before, after = self._before(), self._after()
        loc = _loc(unchanged=["B1", "C1", "E1"],
                   deleted=["B2", "E2", "Cdel", "Wdel"])
        res = guard_program_diff(
            before, after, locator=loc,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(after, {}))
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["partition"]["deleted"],
                         ["B2", "Cdel", "E2", "Wdel"])

    def test_unforwarded_cascade_rejects(self):
        before, after = self._before(), self._after()
        loc = _loc(unchanged=["B1", "C1", "E1"], deleted=["B2"])
        res = guard_program_diff(
            before, after, locator=loc,
            witness_before=solve_max_capacity(before, {}),
            witness_after=solve_max_capacity(after, {}))
        self.assertFalse(res["ok"])
        self.assertIn("ASYMMETRIC_COMPILATION", _codes(res))


class TestStruckMetaGrounding(unittest.TestCase):
    STRUCK_SENT = "The prior basket cap was $175,000,000 before this restatement."

    def _prog1(self):
        return _prog([_basket("B1", agg={"field": "cap"})], [_allow("E1", "B1")])

    def test_struck_only_numeric_does_not_ground(self):
        prog = self._prog1()
        fb = {"cap": _g("$25,000,000", CAP_G_SENT, "pre")}
        fa = {"cap": _g("$175,000,000", self.STRUCK_SENT, "post")}
        struck_doc = Document(
            format="TXT",
            pages=[Page(number=1, text=self.STRUCK_SENT + "\n" + CAP_G_SENT)],
            meta={"struck_spans": [{"page_number": 1, "bbox": None,
                                    "text": self.STRUCK_SENT, "coverage": 1.0}]})
        res = guard_program_diff(
            prog, copy.deepcopy(prog),
            locator=_loc(unchanged=["C1", "B1", "E1"]),
            facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after={"post": struck_doc},
            witness_before=solve_max_capacity(prog, fb),
            witness_after=solve_max_capacity(prog, fa))
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        # Control: identical doc without struck meta grounds cleanly.
        clean_doc = Document(
            format="TXT",
            pages=[Page(number=1, text=self.STRUCK_SENT + "\n" + CAP_G_SENT)],
            meta={})
        res_ok = guard_program_diff(
            prog, copy.deepcopy(prog),
            locator=_loc(unchanged=["C1", "B1", "E1"]),
            facts_before=fb, facts_after=fa,
            docs_before=_doc(PRE_TEXT, "pre"), docs_after={"post": clean_doc},
            witness_before=solve_max_capacity(prog, fb),
            witness_after=solve_max_capacity(prog, fa))
        self.assertTrue(res_ok["ok"], res_ok["reasons"])


class TestRedlineBeforeGrounding(unittest.TestCase):
    # Pkg02 topology: old $175M survives only as struck text in the
    # after (redline) doc; before doc lacks it entirely.
    STRUCK_SENT = "The prior basket cap was $175,000,000 before this restatement."
    INSERTED_SENT = "The prior basket cap was $200,000,000 before this restatement."
    AFTER_TEXT = ("The prior basket cap was $ 175,000,000 200,000,000 "
                  "before this restatement.\n" + CAP_G_SENT)
    PROV = {"parser": "html", "version": 1, "ocr_pages": [],
            "ocr_attempted": [], "ocr_rotated": [], "ocr_engine": "none",
            "ocr_ms": 0, "sparse_pages": [], "reading_order": [],
            "images": [], "scripts": [], "cjk_share": []}

    def _after_doc(self, forged=False):
        meta = {"struck_spans": [{"page_number": 1, "bbox": None,
                                  "text": "175,000,000", "coverage": 1.0}]}
        if not forged:
            meta["ingest"] = dict(self.PROV)
        return {"post": Document(format="HTML" if not forged else "TXT",
                                 pages=[Page(number=1, text=self.AFTER_TEXT)],
                                 meta=meta)}

    def _prog1(self):
        return _prog([_basket("B1", agg={"field": "cap"})], [_allow("E1", "B1")])

    def _locator(self, kind="modified", inserted="200,000,000"):
        return {
            "deltas": [{"partition_id": "base#7.02", "section_id": "7.02",
                        "doc_id": "post", "kind": kind,
                        "old_verbatim": "175,000,000",
                        "new_verbatim": inserted,
                        "struck_old_verbatim": "175,000,000",
                        "inserted_new_verbatim": inserted,
                        "numeric_deltas": [{
                            "provenance": "redline",
                            "struck_old_verbatim": "175,000,000",
                            "inserted_new_verbatim": inserted,
                            "old_value": "175,000,000",
                            "new_value": inserted}]}],
            "partition": {"modified": ["base#7.02"] if kind == "modified" else [],
                          "added": [], "deleted": [],
                          "unchanged": ["base#C1", "base#E1"]
                          + ([] if kind == "modified" else ["base#B1"])},
            "checked_section_ids": ["base#7.02", "base#C1", "base#E1"]
            + ([] if kind == "modified" else ["base#B1"]),
            "dropped_section_ids": [], "dropped_ungrounded": 0,
            "ungrounded_dropped": 0,
        }

    def _run(self, loc, docs_after, fb=None):
        prog = self._prog1()
        fb = fb or {"cap": _g("$175,000,000", self.STRUCK_SENT, "pre")}
        fa = {"cap": _g("$25,000,000", CAP_G_SENT, "post")}
        docs_before = _doc(CAP_G_SENT, "pre")  # no $175M sentence at all
        return guard_program_diff(
            prog, copy.deepcopy(prog), locator=loc, facts_before=fb,
            facts_after=fa, docs_before=docs_before, docs_after=docs_after,
            witness_before=solve_max_capacity(prog, fb),
            witness_after=solve_max_capacity(prog, fa),
            section_components={"base#7.02": ["B1"]})

    def test_pkg02_redline_before_grounded_counted(self):
        res = self._run(self._locator(), self._after_doc())
        self.assertTrue(res["ok"], res["reasons"])
        self.assertEqual(res["before"]["redline_grounded_before_facts"], ["cap"])
        self.assertEqual(res["before"]["redline_grounded_before_count"], 1)
        self.assertEqual(res["redline_grounded_before_facts"], ["cap"])
        self.assertEqual(res["after"]["redline_grounded_before_facts"], [])

    def test_kind_not_modified_rejects(self):
        res = self._run(self._locator(kind="unchanged"), self._after_doc())
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        self.assertEqual(res["redline_grounded_before_facts"], [])

    def test_inserted_missing_rejects(self):
        res = self._run(self._locator(inserted="999,000,000"), self._after_doc())
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))

    def test_forged_spans_without_ingest_meta_reject(self):
        # Hand-built doc + forged struck_spans, no ingest provenance:
        # may not self-attest redline grounding.
        res = self._run(self._locator(), self._after_doc(forged=True))
        self.assertFalse(res["ok"])
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))
        self.assertEqual(res["redline_grounded_before_facts"], [])


class TestSynthContextSurfacing(unittest.TestCase):
    def _derived_cand(self, cap_value, cap_sent, doc_id):
        prog = {
            "program_id": "prog1", "predicate": dict(_PRED), "base_rule": "DENY",
            "conditions": [{"condition_id": "C1",
                            "expr": {"op": "ge",
                                     "args": [{"field": "double_metric"},
                                              {"const": "$100M"}]}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1",
                            "label": _E1_LABEL}],
        }
        return {"rule_program": prog,
                "bindings": {
                    "metric": {"value": "$100,000,000",
                               "verbatim": _METRIC_SENT, "doc_id": doc_id},
                    "double_metric": {
                        "verbatim": _METRIC_SENT, "doc_id": doc_id,
                        "derivation": {"expr": {"op": "add",
                                                "args": [{"field": "metric"},
                                                         {"field": "metric"}]}}},
                    "cap": {"value": cap_value, "verbatim": cap_sent,
                            "doc_id": doc_id}},
                "items": [{"item_id": "i1", "amount": "$10M"}],
                "derived_specs": [{"name": "double_metric", "type": "money",
                                   "expr": {"op": "add",
                                            "args": [{"field": "metric"},
                                                     {"field": "metric"}]}}]}

    def _derived_pair(self):
        cap_b = ("The Company may incur Indebtedness under the general basket "
                 "in an aggregate principal amount not to exceed $25,000,000.")
        cap_a = ("The Company may incur Indebtedness under the general basket "
                 "in an aggregate principal amount not to exceed $40,000,000.")
        doc_b = Document(format="TXT", pages=[Page(
            number=1, text="\n".join([cap_b, _METRIC_SENT, _E1_LABEL]))], meta={})
        doc_a = Document(format="TXT", pages=[Page(
            number=1, text="\n".join([cap_a, _METRIC_SENT, _E1_LABEL]))], meta={})
        env_b = compile_from_docs(
            [("pre", doc_b, "base")], "general basket cap?",
            proposer_fn=_Mock(self._derived_cand("$25,000,000", cap_b, "pre")))
        env_a = compile_from_docs(
            [("post", doc_a, "amend")], "general basket cap?",
            proposer_fn=_Mock(self._derived_cand("$40,000,000", cap_a, "post")))
        return env_b, env_a, {"pre": doc_b}, {"post": doc_a}

    def test_derived_specs_surfaced_and_guard_fallback(self):
        env_b, env_a, docs_b, docs_a = self._derived_pair()
        self.assertEqual(env_b.status, "COMPILED", env_b.diagnostics_history)
        self.assertEqual(env_a.status, "COMPILED", env_a.diagnostics_history)
        self.assertEqual(env_b.derived_specs,
                         [{"name": "double_metric", "type": "money",
                           "expr": {"op": "add",
                                    "args": [{"field": "metric"},
                                             {"field": "metric"}]}}])
        self.assertIsNone(env_b.tables_reconciliation)
        self.assertIn("derived_specs", env_b.to_dict())
        self.assertIn("tables_reconciliation", env_b.to_dict())
        loc = _loc(unchanged=["C1", "B1", "E1"])
        wit_b = solve_max_capacity(env_b.program, env_b.facts,
                                   derived_specs=env_b.derived_specs)
        wit_a = solve_max_capacity(env_a.program, env_a.facts,
                                   derived_specs=env_a.derived_specs)
        self.assertTrue(wit_b["ok"] and wit_a["ok"], (wit_b["status"], wit_a["status"]))
        res = guard_program_diff(env_b, env_a, locator=loc,
                                 docs_before=docs_b, docs_after=docs_a,
                                 witness_before=wit_b, witness_after=wit_a)
        self.assertTrue(res["ok"], res["reasons"])
        # Stripping the surfaced context must fail witness re-verification:
        # the derived-field guard becomes unresolvable.
        stripped_b = copy.copy(env_b)
        stripped_b.derived_specs = None
        stripped_a = copy.copy(env_a)
        stripped_a.derived_specs = None
        res_bad = guard_program_diff(stripped_b, stripped_a, locator=loc,
                                     docs_before=docs_b, docs_after=docs_a,
                                     witness_before=wit_b, witness_after=wit_a)
        self.assertFalse(res_bad["ok"])
        self.assertIn(res_bad["code"], ("WITNESS_UNVERIFIED", "SOLVE_UNVERIFIED"))

    def test_diff_envelope_context_injection(self):
        from qleric.solve import diff_program_capacity

        env_b, env_a, _db, _da = self._derived_pair()
        res = diff_program_capacity(env_b, env_a,
                                    locator=_loc(unchanged=["C1", "B1", "E1"]),
                                    include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        self.assertEqual(res["delta_usd"], 15000000.0)

    def test_tables_reconciliation_surfaced(self):
        env_b, _env_a, docs_b, _da = _synth_pair()
        dossier = {"table_catalog": [{
            "row_key": "total revenues", "period_key": "2024",
            "latest_value": 120000000.0, "value": 120000000.0,
            "raw_value": "$120,000", "scale_multiplier": 1000,
            "unit_kind": "currency", "basis": "gaap", "grounded": True,
            "status": "RESTATED", "decision": "VERIFIED",
            "superseded_values": [100000000.0], "doc_id": "pre",
            "page_number": 1, "verbatim": "Total revenues 120,000"}],
            "overrides": [], "sections": [], "text": ""}
        cap_b = ("The Company may incur Indebtedness under the general basket "
                 "in an aggregate principal amount not to exceed $25,000,000.")
        cand = _synth_candidate("$25,000,000", cap_b)
        cand["bindings"]["cap"]["doc_id"] = "pre"
        cand["bindings"]["metric"]["doc_id"] = "pre"
        res = compile_from_docs([("pre", docs_b["pre"], "base")], "cap?",
                                dossier=dossier, proposer_fn=_Mock(cand))
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertIsNotNone(res.tables_reconciliation)
        items = (res.tables_reconciliation or {}).get("items") or []
        self.assertTrue(items)
        self.assertEqual(items[0]["row_key"], "total revenues")
        self.assertEqual(res.to_dict()["tables_reconciliation"], res.tables_reconciliation)


class TestTamperBattery(unittest.TestCase):
    def test_zz_tamper_battery_count(self):
        self.assertGreaterEqual(len(TAMPER_CAUGHT), 4, TAMPER_CAUGHT)
        self.assertEqual(len(TAMPER_CAUGHT), len(set(TAMPER_CAUGHT)))


if __name__ == "__main__":
    unittest.main()
