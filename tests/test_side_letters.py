"""Side letters & omnibus amendments (F-SL1..F-SL4), hermetic $0.

F-SL1  Waiver suspension + expiry snap-back: a pure suspension letter
       emits one temporal_window delta on the named section only (no
       spurious deletions of unmentioned sections), and the temporary
       capacity it grants snaps back the day after ``valid_to``.
F-SL2  Sequential per-facility omnibus propagate: facility-by-facility
       omnibus amendments applied in order, each hop touching only its
       own facility, via both the locator chain and ``propagate_filing``
       state threading.
F-SL3  Springing-covenant side letter: honest outcome pinned is a bound
       mutation at the locator (the springing ratio bound is emitted);
       never a silent no-op (zero deltas / zero sections checked while
       operative text changed). The conditional trigger amount is NOT
       pinned as a money pairing -- it is a trigger, not a cap.
F-SL4  "shall not be deemed a waiver" negation guard: negated boilerplate
       never suspends, and a negation sentence does not block an
       affirmative suspension in the same instrument.
"""
from __future__ import annotations

import unittest

from qleric import (
    IssuerState,
    compile_rule_program,
    diff_program_capacity,
    evaluate_program,
    grounding,
    locate_covenant_deltas,
    parse,
    propagate_filing,
)
from qleric.documents import Document, Page
from qleric.temporal.validity import _suspension_targets, extract_validity


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(1, text)])


BASE2 = (
    "Credit Agreement\nDated January 1, 2024\n"
    "1. Cap\nIndebtedness shall not exceed $100,000,000.\n"
    "2. Other Cap\nOther Indebtedness shall not exceed $50,000,000.\n"
)

WAIVER = (
    "Temporary Waiver\nDated June 1, 2025\n"
    "Section 1 is suspended from June 1, 2025 through December 31, 2026.\n"
)


def _assert_grounded(tc, res, docs):
    tc.assertTrue(res["grounded"])
    tc.assertEqual(res["false_grounds"], 0)
    tc.assertEqual(res["cost_usd"], 0.0)
    tc.assertEqual(res["llm_calls"], 0)
    for d in res["deltas"]:
        if d["old_verbatim"]:
            tc.assertIsNotNone(grounding.locate(
                d["old_verbatim"], docs[d["old_doc_id"]].pages, exact=True))
        if d["new_verbatim"]:
            tc.assertIsNotNone(grounding.locate(
                d["new_verbatim"], docs[d["new_doc_id"]].pages, exact=True))
        for n in d["numeric_deltas"]:
            if n.get("new_verbatim"):
                tc.assertIsNotNone(grounding.locate(
                    n["new_verbatim"], docs[d["new_doc_id"]].pages, exact=True))


def _assert_accounting(tc, res):
    part = res["partition"]
    union = set().union(*[set(v) for v in part.values()])
    tc.assertEqual(set(res["checked_section_ids"]),
                   union | set(res["dropped_section_ids"]))
    tc.assertFalse(union & set(res["dropped_section_ids"]))


class TestWaiverSuspensionSnapback(unittest.TestCase):
    """F-SL1: suspension window at the locator; expiry snap-back in code."""

    def test_f_sl1_waiver_suspension_temporal_window(self):
        docs = {"base.txt": _doc(BASE2), "waiver.txt": _doc(WAIVER)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1, res["deltas"])
        d = res["deltas"][0]
        self.assertEqual(d["kind"], "modified")
        self.assertEqual(d["section_id"], "1")
        self.assertEqual(d["via_doc_id"], "waiver.txt")
        self.assertIn("temporal_window", d["categories"])
        win = d["temporal_window"]["new"]
        self.assertEqual(win["valid_from"], "2025-06-01")
        self.assertEqual(win["valid_to"], "2026-12-31")
        self.assertTrue(win["is_temp"])
        # Unmentioned Section 2 survives untouched -- never deleted.
        self.assertEqual(res["partition"]["deleted"], [])
        self.assertIn("base.txt#2", res["partition"]["unchanged"])
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)

    def test_f_sl1_expiry_snapback_capacity(self):
        pred = {"predicate_id": "p1", "statement": "x",
                "polarity_mode": "absence", "target_entities": ["Company"],
                "deontic_scope": ["permission"], "as_of_date": "2026-06-30",
                "threshold_ast": {"op": "gt", "args": [
                    {"field": "amount"}, {"const": "$5M"}]}}
        cond = [{"condition_id": "C1", "expr": {"const": True}}]
        before = {"program_id": "prog1", "predicate": dict(pred),
                  "base_rule": "DENY", "conditions": cond,
                  "baskets": [{"basket_id": "Bbase", "cycle_mode": "pre_cap",
                               "aggregate_cap": {"const": "$100M"}}],
                  "exceptions": [{"exception_id": "Ebase", "effect": "ALLOW",
                                  "conditions": ["C1"], "basket_id": "Bbase"}]}
        after = {"program_id": "prog1", "predicate": dict(pred),
                 "base_rule": "DENY", "conditions": cond,
                 "temporal_windows": [{
                     "window_id": "W1", "field": "m", "as_of": "2026-03-01",
                     "valid_from": "2025-06-01", "valid_to": "2026-12-31",
                     "filed_as_of": "2025-06-01"}],
                 "baskets": [{"basket_id": "Bbase", "cycle_mode": "pre_cap",
                              "aggregate_cap": {"const": "$100M"}},
                             {"basket_id": "Btemp", "cycle_mode": "pre_cap",
                              "aggregate_cap": {"const": "$25M"}}],
                 "exceptions": [{"exception_id": "Ebase", "effect": "ALLOW",
                                 "conditions": ["C1"], "basket_id": "Bbase"},
                                {"exception_id": "Etemp", "effect": "ALLOW",
                                 "conditions": ["C1"], "basket_id": "Btemp",
                                 "temporal_window_id": "W1"}]}
        res = diff_program_capacity(
            before, after, {},
            locator={"added": ["Btemp", "W1", "Etemp"],
                     "unchanged": ["Bbase", "Ebase", "C1"]},
            include_tipping=False)
        self.assertEqual(res["status"], "VERIFIED", res.get("reasons"))
        arb = res["new_temporal_arbitrage"]
        self.assertEqual(len(arb), 1, arb)
        self.assertEqual(arb[0]["valid_to"], "2026-12-31")
        self.assertEqual(arb[0]["post_snapback_date"], "2027-01-01")
        self.assertEqual(arb[0]["capacity_in_window"], 125_000_000.0)
        self.assertEqual(arb[0]["capacity_post_snapback"], 100_000_000.0)
        self.assertIn("Btemp", arb[0]["basket_ids_in_window"])
        self.assertNotIn("Btemp", arb[0]["basket_ids_post_snapback"])
        cliff_dates = [c["date"] for c in (res["temporal_cliffs_after"] or [])]
        self.assertIn("2027-01-01", cliff_dates)

    def test_f_sl1_expiry_snapback_evaluation(self):
        prog = compile_rule_program({
            "predicate": {"predicate_id": "p1", "statement": "x",
                          "polarity_mode": "absence",
                          "target_entities": ["Company"],
                          "deontic_scope": ["permission"],
                          "as_of_date": "2026-06-30",
                          "threshold_ast": {"op": "gt", "args": [
                              {"field": "amount"}, {"const": "$5M"}]}},
            "base_rule": "DENY",
            "temporal_windows": [{
                "window_id": "W1", "field": "m", "as_of": "2025-06-01",
                "filed_as_of": "2025-06-01",
                "valid_from": "2025-06-01", "valid_to": "2026-12-31"}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "temporal_window_id": "W1"}],
        })

        def outcome(as_of):
            return evaluate_program(prog, {}, valid_as_of=as_of).to_dict()["outcome"]

        self.assertEqual(outcome("2025-06-01"), "ALLOW")   # window opens
        self.assertEqual(outcome("2026-12-31"), "ALLOW")   # last day in window
        self.assertEqual(outcome("2027-01-01"), "DENY")    # expiry: snapped back
        self.assertEqual(outcome("2025-05-31"), "DENY")    # before window


class TestOmnibusSequential(unittest.TestCase):
    """F-SL2: per-facility omnibus amendments applied sequentially."""

    def test_f_sl2_sequential_omnibus_locator(self):
        omni_a = (
            "Omnibus Amendment No. 1\nDated June 1, 2025\n"
            "Section 1 is deleted in its entirety and replaced to read as "
            "follows: Indebtedness shall not exceed $125,000,000.\n"
        )
        omni_b = (
            "Omnibus Amendment No. 2\nDated September 1, 2025\n"
            "Section 2 is deleted in its entirety and replaced to read as "
            "follows: Other Indebtedness shall not exceed $75,000,000.\n"
        )
        docs = {"base.txt": _doc(BASE2), "omniA.txt": _doc(omni_a),
                "omniB.txt": _doc(omni_b)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(res["counts"]["transitions"], 2)
        seq = [(d["section_id"], d["via_doc_id"]) for d in res["deltas"]]
        self.assertEqual(seq, [("1", "omniA.txt"), ("2", "omniB.txt")])
        by_sec = {d["section_id"]: d["numeric_deltas"][0] for d in res["deltas"]}
        self.assertEqual((by_sec["1"]["old_value"], by_sec["1"]["new_value"]),
                         (100_000_000.0, 125_000_000.0))
        self.assertEqual((by_sec["2"]["old_value"], by_sec["2"]["new_value"]),
                         (50_000_000.0, 75_000_000.0))
        self.assertEqual(res["partition"]["modified"],
                         ["base.txt#1", "base.txt#2"])
        self.assertEqual(res["partition"]["deleted"], [])
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)

    def test_f_sl2_sequential_omnibus_propagate(self):
        def full_doc(cap_a, cap_b):
            return parse(f"""<html><body><h2>CREDIT AGREEMENT</h2>
<h3>Section 5.01 Facility A Basket.</h3><p>The Company may incur Indebtedness under Facility A in an aggregate principal amount not to exceed {cap_a}.</p>
<p>Exception E1 permits Indebtedness under Facility A when conditions hold.</p>
<h3>Section 5.02 Facility B Basket.</h3><p>The Company may incur Indebtedness under Facility B in an aggregate principal amount not to exceed {cap_b}.</p>
<p>Exception E2 permits Indebtedness under Facility B when conditions hold.</p></body></html>""".encode(), "html")

        base = full_doc("$100,000,000", "$50,000,000")
        after_a = full_doc("$125,000,000", "$50,000,000")   # Facility A omnibus step
        after_b = full_doc("$125,000,000", "$75,000,000")   # Facility B omnibus step

        st0 = IssuerState(issuer_id="ACME")
        out1 = propagate_filing(st0, {"omniA": after_a},
                                prior_docs={"base": base}, no_llm=True)
        self.assertTrue(out1["ok"])
        self.assertEqual(out1["covenant_delta"]["status"], "VERIFIED")
        tr1 = out1["program_transitions"][0]
        self.assertEqual(tr1["capacity_before"], 150_000_000.0)
        self.assertEqual(tr1["capacity_after"], 175_000_000.0)
        self.assertEqual(tr1["capacity_delta"], 25_000_000.0)

        # Thread the returned state into the next facility's hop.
        out2 = propagate_filing(out1["state"], {"omniB": after_b},
                                prior_docs={"base": base, "omniA": after_a},
                                no_llm=True)
        self.assertTrue(out2["ok"])
        self.assertEqual(out2["covenant_delta"]["status"], "VERIFIED")
        tr2 = out2["program_transitions"][0]
        self.assertEqual(tr2["capacity_before"], 175_000_000.0)
        self.assertEqual(tr2["capacity_after"], 200_000_000.0)
        self.assertEqual(tr2["capacity_delta"], 25_000_000.0)
        self.assertEqual(out2["cost_usd"], 0.0)
        self.assertEqual(list(out2["state"]["programs"]), ["det1"])
        propagates = [h for h in out2["state"]["history"] if h.get("op") == "propagate"]
        self.assertEqual(len(propagates), 2)


class TestSpringingCovenant(unittest.TestCase):
    """F-SL3: springing covenant must mutate a bound or fail explicitly."""

    def test_f_sl3_springing_bound_mutation_not_silent(self):
        side = (
            "Side Letter\nDated June 1, 2025\n"
            "Section 1 is hereby amended and restated in its entirety as "
            "follows: If Total Revolving Indebtedness exceeds $35,000,000, "
            "Leverage shall not exceed 4.00x.\n"
        )
        docs = {"base.txt": _doc(BASE2), "side.txt": _doc(side)}
        res = locate_covenant_deltas(docs)
        # Never a silent no-op: operative text changed and was checked.
        self.assertGreater(res["counts"]["sections_checked"], 0)
        self.assertEqual(len(res["deltas"]), 1, res["deltas"])
        d = res["deltas"][0]
        self.assertEqual(d["kind"], "modified")
        self.assertEqual(d["section_id"], "1")
        self.assertIn("ratio_threshold", d["categories"])
        ratio_bounds = [n for n in d["numeric_deltas"]
                        if n["unit"] == "ratio" and n["change"] == "added"]
        self.assertEqual([n["new_raw"] for n in ratio_bounds], ["4.00x"])
        # Trigger amount is grounded in the new text; not pinned as a cap.
        self.assertIn("$35,000,000", docs["side.txt"].pages[0].text)
        self.assertIn("4.00x", ratio_bounds[0]["new_verbatim"])
        self.assertIn("base.txt#2", res["partition"]["unchanged"])
        _assert_grounded(self, res, docs)


class TestDeemedWaiverNegation(unittest.TestCase):
    """F-SL4: negated boilerplate must never read as a suspension."""

    NEG = (
        "Side Letter\nDated June 1, 2025\n"
        "No failure or delay in exercising any right shall be deemed a "
        "waiver thereof, and nothing herein shall be deemed a waiver of "
        "Section 1.\n"
        "Section 1 shall not be deemed waived by any course of dealing.\n"
    )

    def test_f_sl4_negation_never_suspends(self):
        res = locate_covenant_deltas(
            {"base.txt": _doc(BASE2), "side.txt": _doc(self.NEG)})
        self.assertEqual(res["deltas"], [])
        cats = {c for d in res["deltas"] for c in d["categories"]}
        self.assertNotIn("temporal_window", cats)
        self.assertEqual(res["partition"]["modified"], [])
        self.assertEqual(res["partition"]["deleted"], [])

        vw = extract_validity(_doc(self.NEG), "side.txt")
        self.assertFalse(vw["is_temp"])
        self.assertIsNone(vw["valid_to"])
        self.assertEqual(_suspension_targets(_doc(self.NEG)), [])

        # The non-waiver noun phrase is guarded too.
        non_waiver = ("Side Letter\nDated June 1, 2025\n"
                      "This letter is a non-waiver of rights under "
                      "Section 1.\n")
        self.assertEqual(_suspension_targets(_doc(non_waiver)), [])
        self.assertFalse(extract_validity(_doc(non_waiver), "s.txt")["is_temp"])

    def test_f_sl4_negation_does_not_block_affirmative_suspension(self):
        mixed = (
            "Temporary Waiver\nDated June 1, 2025\n"
            "Nothing herein shall be deemed a waiver except as expressly "
            "stated in this letter. Section 1 is suspended from June 1, "
            "2025 through December 31, 2026.\n"
        )
        targets = _suspension_targets(_doc(mixed))
        self.assertEqual([t["canon_id"] for t in targets], ["1"])
        vw = extract_validity(_doc(mixed), "waiver.txt")
        self.assertTrue(vw["is_temp"])
        self.assertEqual(vw["valid_to"], "2026-12-31")

        docs = {"base.txt": _doc(BASE2), "waiver.txt": _doc(mixed)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1, res["deltas"])
        d = res["deltas"][0]
        self.assertEqual(d["section_id"], "1")
        self.assertIn("temporal_window", d["categories"])
        self.assertEqual(d["temporal_window"]["new"]["valid_to"], "2026-12-31")
        self.assertIn("base.txt#2", res["partition"]["unchanged"])
        _assert_grounded(self, res, docs)


if __name__ == "__main__":
    unittest.main()
