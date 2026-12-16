"""Hermetic $0 tests for Leg 46.1: covenant-delta locator.

``locate_covenant_deltas`` walks base -> amendment -> ... via CorpusGraph
incoming overrides (with an ordered-predecessor fallback for restated
forms that emit no override edge) and emits only clauses whose operative
numeric caps, ratio thresholds, basket structures, temporal windows, or
deontic polarity changed. Cosmetic-only edits (address/email/LIBOR swaps,
whitespace, running headers, renumbering) yield zero deltas; the same
edits coinciding with a numeric change must emit.
"""
from __future__ import annotations

import unittest

from qleric import grounding, locate_covenant_deltas
from qleric.documents import Document, Page


def _doc(text: str, pages: list[Page] | None = None) -> Document:
    return Document(format="TXT", pages=pages or [Page(1, text)])


def _assert_grounded(tc: unittest.TestCase, res: dict, docs: dict[str, Document]) -> None:
    tc.assertTrue(res["grounded"])
    tc.assertEqual(res["false_grounds"], 0)
    tc.assertEqual(res["cost_usd"], 0.0)
    tc.assertEqual(res["llm_calls"], 0)
    for d in res["deltas"]:
        if d["old_verbatim"]:
            tc.assertIsNotNone(
                grounding.locate(d["old_verbatim"], docs[d["old_doc_id"]].pages, exact=True),
                f"old verbatim ungrounded: {d['old_verbatim']!r}",
            )
        if d["new_verbatim"]:
            tc.assertIsNotNone(
                grounding.locate(d["new_verbatim"], docs[d["new_doc_id"]].pages, exact=True),
                f"new verbatim ungrounded: {d['new_verbatim']!r}",
            )
        for n in d["numeric_deltas"]:
            if n["old_verbatim"]:
                tc.assertIsNotNone(grounding.locate(
                    n["old_verbatim"], docs[d["old_doc_id"]].pages, exact=True))
            if n["new_verbatim"]:
                tc.assertIsNotNone(grounding.locate(
                    n["new_verbatim"], docs[d["new_doc_id"]].pages, exact=True))


def _assert_accounting(tc: unittest.TestCase, res: dict) -> None:
    part = res["partition"]
    union = set().union(*[set(v) for v in part.values()])
    tc.assertEqual(set(res["checked_section_ids"]), union | set(res["dropped_section_ids"]))
    total = sum(len(v) for v in part.values())
    tc.assertEqual(total, len(union))
    tc.assertFalse(union & set(res["dropped_section_ids"]))
    tc.assertEqual(res["dropped_ungrounded"], res["ungrounded_dropped"])
    tc.assertEqual(res["dropped_ungrounded"], len(res["dropped_section_ids"]))


BASE = (
    "Credit Agreement\nDated January 1, 2024\n"
    "1. Purpose\nThis agreement sets forth the terms of the facility.\n"
    "2. Maximum Indebtedness\nThe Borrower shall not incur Indebtedness in excess of $500,000,000.\n"
    "3. Leverage Ratio\nThe Borrower shall not permit the Leverage Ratio to exceed 4.00x.\n"
    "4. Baskets\nThe Borrower may incur (a) capital leases, (b) purchase money obligations and (c) overdrafts up to $50,000,000.\n"
    "5. Waiver Period\nAny waiver under this Section 5 runs through December 31, 2025.\n"
    "6. Notices\nAll notices shall be given in writing.\n"
)
AMD1 = (
    "Amendment No. 1\nDated June 1, 2025\n"
    "Section 2 is deleted in its entirety and replaced to read as follows: The Borrower shall not incur Indebtedness in excess of $625,000,000.\n"
    "Section 3 is deleted in its entirety and replaced to read as follows: The Borrower shall not permit the Leverage Ratio to exceed 3.50x.\n"
    "Section 5 is deleted in its entirety and replaced to read as follows: Any waiver under this Section 5 runs through December 31, 2026.\n"
    "Section 6 is deleted in its entirety and replaced to read as follows: All notices shall be given in writing to the Administrative Agent.\n"
)


class TestPatchChain(unittest.TestCase):
    def test_cap_ratio_temporal_emit_cosmetic_suppressed(self):
        docs = {"base.txt": _doc(BASE), "amd1.txt": _doc(AMD1)}
        res = locate_covenant_deltas(docs)
        by_sec = {d["section_id"]: d for d in res["deltas"]}
        self.assertEqual(set(by_sec), {"2", "3", "5"})
        self.assertEqual(by_sec["2"]["categories"], ["numeric_cap"])
        self.assertEqual(
            by_sec["2"]["numeric_deltas"][0]["delta"], 125_000_000.0)
        self.assertEqual(by_sec["3"]["categories"], ["ratio_threshold"])
        self.assertEqual(by_sec["5"]["categories"], ["temporal_window"])
        self.assertEqual(
            res["deltas"][2]["temporal_window"]["new"]["dates"], ["2026-12-31"])
        self.assertEqual(res["cosmetic_suppressed"], 1)  # Section 6 notices
        self.assertIn("base.txt#6", res["unchanged_section_ids"])
        self.assertIn("base.txt#1", res["unchanged_section_ids"])
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)

    def test_positive_control_cap_shrink_exactly_one(self):
        base = ("Credit Agreement\nDated January 1, 2024\n"
                "1. Cap\nObligations shall not exceed $40,000,000.\n")
        amd = ("Amendment No. 1\n"
               "Section 1 is deleted in its entirety and replaced to read as follows: "
               "Obligations shall not exceed $25,000,000.\n")
        docs = {"base.txt": _doc(base), "amd1.txt": _doc(amd)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1)
        d = res["deltas"][0]
        self.assertEqual(d["kind"], "modified")
        self.assertEqual(d["old_section_id"], "1")
        self.assertEqual(d["new_section_id"], "1")
        self.assertEqual(d["numeric_deltas"][0]["delta"], -15_000_000.0)
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)


class TestCosmeticSuppression(unittest.TestCase):
    CB = (
        "Credit Agreement\nDated January 1, 2024\n"
        "1. Agent\nNotices shall be sent to the Agent at 100 Main Street.\n"
        "2. Pricing\nLoans bear interest at LIBOR plus 2.00% per annum.\n"
        "3. Cap\nIndebtedness shall not exceed $40,000,000.\n"
    )
    CA = (
        "Amended and Restated Credit Agreement\nDated June 1, 2025\n"
        "1. Agent\nNotices shall be sent to the Agent at 200 Oak Avenue, Attention Credit Department, or by email to agent@example.com.\n"
        "2. Pricing\nLoans bear interest at SOFR plus 2.00% per annum.\n"
        "3. Cap\nIndebtedness shall not exceed $40,000,000.\n"
    )

    def test_cosmetic_only_three_shapes_no_deltas(self):
        docs = {"base.txt": _doc(self.CB), "restated.txt": _doc(self.CA)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(res["deltas"], [])
        self.assertEqual(res["cosmetic_suppressed"], 2)
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertEqual(res["llm_calls"], 0)
        for sid in ("base.txt#1", "base.txt#2", "base.txt#3"):
            self.assertIn(sid, res["unchanged_section_ids"])
        _assert_accounting(self, res)

    def test_libor_sofr_with_changed_spread_emits(self):
        docs = {"base.txt": _doc(self.CB),
                "restated.txt": _doc(self.CA.replace("2.00%", "3.25%"))}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1)
        d = res["deltas"][0]
        self.assertEqual(d["section_id"], "2")
        self.assertEqual(d["categories"], ["numeric_cap"])
        self.assertEqual(d["numeric_deltas"][0]["new_value"], 3.25)
        _assert_grounded(self, res, docs)

    def test_whitespace_only_no_deltas(self):
        base = ("Credit Agreement\n1. Cap\nIndebtedness shall not exceed $40,000,000.\n")
        amd = ("Amended and Restated Credit Agreement\n"
               "1. Cap\nIndebtedness   shall   not   exceed   $40,000,000.\n\n\n")
        res = locate_covenant_deltas({"base.txt": _doc(base), "restated.txt": _doc(amd)})
        self.assertEqual(res["deltas"], [])

    def test_renumbered_identical_is_unchanged(self):
        base = ("Credit Agreement\n"
                "7.09 Existing Liens\nLiens shall not exceed $10,000,000.\n"
                "7.10 Notices\nAll notices shall be given in writing.\n")
        amd = ("Amended and Restated Credit Agreement\n"
               "7.10 Existing Liens\nLiens shall not exceed $10,000,000.\n"
               "7.11 Notices\nAll notices shall be given in writing.\n")
        res = locate_covenant_deltas({"base.txt": _doc(base), "restated.txt": _doc(amd)})
        self.assertEqual(res["deltas"], [])
        self.assertIn("base.txt#7.09", res["unchanged_section_ids"])
        self.assertIn("base.txt#7.10", res["unchanged_section_ids"])
        _assert_accounting(self, res)

    def test_running_header_only_no_deltas(self):
        p1 = "Credit Agreement\n1. Cap\nIndebtedness shall not exceed $40,000,000.\n"
        p2_base = "ACME CORPORATION — CREDIT AGREEMENT\n2. Notices\nAll notices shall be given in writing.\n"
        p2_amd = "ACME CORP. — CREDIT AGREEMENT (AMENDED)\n2. Notices\nAll notices shall be given in writing.\n"
        base = _doc("", pages=[Page(1, p1), Page(2, p2_base)])
        amd = _doc("", pages=[Page(1, "Amended and Restated Credit Agreement\n" + p1.split("\n", 1)[1]),
                              Page(2, p2_amd)])
        docs = {"base.txt": base, "restated.txt": amd}
        res = locate_covenant_deltas(docs)
        self.assertEqual(res["deltas"], [])


class TestRestatedWalk(unittest.TestCase):
    def test_added_basket_and_enum_growth(self):
        restated = BASE.replace(
            "Dated January 1, 2024", "Dated June 1, 2025").replace(
            "$500,000,000", "$625,000,000").replace(
            "(c) overdrafts up to $50,000,000",
            "(c) overdrafts and (d) hedging obligations up to $75,000,000",
        ) + "7. Incremental\nThe Borrower may incur incremental term loans up to $100,000,000.\n"
        restated = "Amended and Restated Credit Agreement\n" + restated.split("\n", 1)[1]
        docs = {"base.txt": _doc(BASE), "restated.txt": _doc(restated)}
        res = locate_covenant_deltas(docs)
        kinds = {d["section_id"]: d["kind"] for d in res["deltas"]}
        self.assertEqual(kinds.get("7"), "added")
        basket = next(d for d in res["deltas"] if d["section_id"] == "4")
        self.assertIn("basket_structure", basket["categories"])
        self.assertEqual(basket["structure_changes"]["enum_count_old"], 3)
        self.assertEqual(basket["structure_changes"]["enum_count_new"], 4)
        self.assertEqual(res["transitions"][0]["kind"], "ordered_predecessor")
        self.assertGreater(res["transitions"][0]["sections_checked"], 0)
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)


class TestMultiHop(unittest.TestCase):
    def test_revert_and_delete_across_hops(self):
        base = (
            "Credit Agreement\nDated January 1, 2024\n"
            "1. Cap\nIndebtedness shall not exceed $500,000,000.\n"
            "2. Ratio\nLeverage shall not exceed twenty percent of assets.\n"
            "3. Old Basket\nGeneral basket up to $10,000,000.\n"
        )
        a1 = (
            "Amendment No. 1\nDated June 1, 2025\n"
            "Section 1 is deleted in its entirety and replaced to read as follows: Indebtedness shall not exceed $625,000,000.\n"
            "Section 2 is deleted in its entirety and replaced to read as follows: Leverage shall not exceed fifteen percent of assets.\n"
        )
        a2 = (
            "Amendment No. 2\nDated June 1, 2026\n"
            "Section 1 is deleted in its entirety and replaced to read as follows: Indebtedness shall not exceed $500,000,000.\n"
            "Section 3 is deleted in its entirety.\n"
        )
        docs = {"base.txt": _doc(base), "amd1.txt": _doc(a1), "amd2.txt": _doc(a2)}
        res = locate_covenant_deltas(docs)
        seq = [(d["section_id"], d["kind"], d["via_doc_id"]) for d in res["deltas"]]
        self.assertEqual(seq, [
            ("1", "modified", "amd1.txt"),
            ("2", "modified", "amd1.txt"),   # spelled twenty -> fifteen percent
            ("1", "modified", "amd2.txt"),   # revert vs current operative text
            ("3", "deleted", "amd2.txt"),
        ])
        deleted = res["deltas"][-1]
        self.assertEqual(deleted["new_verbatim"], "")
        self.assertIsNone(deleted["new_page_number"])
        self.assertEqual(res["partition"]["modified"], ["base.txt#1", "base.txt#2"])
        self.assertEqual(res["partition"]["deleted"], ["base.txt#3"])
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)

    def test_suspension_waiver_window(self):
        base = ("Credit Agreement\nDated January 1, 2024\n"
                "1. Cap\nIndebtedness shall not exceed $100,000,000.\n")
        waiver = ("Temporary Waiver\nDated June 1, 2025\n"
                  "Section 1 is suspended from June 1, 2025 through December 31, 2026.\n")
        docs = {"base.txt": _doc(base), "waiver.txt": _doc(waiver)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(len(res["deltas"]), 1)
        d = res["deltas"][0]
        self.assertIn("temporal_window", d["categories"])
        self.assertEqual(d["temporal_window"]["new"]["valid_to"], "2026-12-31")
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)


class TestPolarityAndEmpty(unittest.TestCase):
    def test_polarity_flip_same_amount_emits(self):
        base = ("Credit Agreement\n1. Debt\nThe Borrower may incur Indebtedness up to $30,000,000.\n")
        amd = ("Amended and Restated Credit Agreement\n"
               "1. Debt\nThe Borrower shall not incur Indebtedness up to $30,000,000.\n")
        res = locate_covenant_deltas({"base.txt": _doc(base), "restated.txt": _doc(amd)})
        self.assertEqual(len(res["deltas"]), 1)
        self.assertIn("polarity_flip", res["deltas"][0]["categories"])
        self.assertEqual(res["deltas"][0]["old_polarity"], "positive")
        self.assertEqual(res["deltas"][0]["new_polarity"], "negative")

    def test_empty_and_single_document(self):
        self.assertEqual(locate_covenant_deltas({})["deltas"], [])
        single = locate_covenant_deltas(_doc(BASE))
        self.assertEqual(single["deltas"], [])
        self.assertEqual(single["counts"]["transitions"], 0)
        _assert_accounting(self, single)


class TestPadding200pp(unittest.TestCase):
    def test_200_page_package_emits_only_mutated_clauses(self):
        def pages(cap: str, ratio: str) -> list[Page]:
            out = []
            for i in range(1, 199):
                body = (f"7.{i:02d} Padding{i}\n"
                        f"Ordinary course covenant text for schedule item {i} with no operative figures.\n")
                if i == 1:
                    body = "Credit Agreement\nArticle 7. Covenants\n" + body
                out.append(Page(i, body))
            out.append(Page(199, f"7.199 Cap\nIndebtedness shall not exceed {cap}.\n"))
            out.append(Page(200, f"7.200 Ratio\nLeverage shall not exceed {ratio}.\n"))
            return out

        base_pages = pages("$500,000,000", "4.00x")
        amd_pages = pages("$625,000,000", "3.50x")
        amd_pages[0] = Page(1, amd_pages[0].text.replace(
            "Credit Agreement", "Amended and Restated Credit Agreement", 1))
        docs = {"base.txt": _doc("", pages=base_pages),
                "restated.txt": _doc("", pages=amd_pages)}
        res = locate_covenant_deltas(docs)
        self.assertLessEqual(len(res["deltas"]), 4)
        self.assertEqual({d["section_id"] for d in res["deltas"]}, {"7.199", "7.200"})
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertEqual(res["llm_calls"], 0)
        self.assertGreater(len(res["unchanged_section_ids"]), 150)
        _assert_grounded(self, res, docs)
        _assert_accounting(self, res)


if __name__ == "__main__":
    unittest.main()
