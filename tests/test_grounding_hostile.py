"""Hostile grounding suite: red pairs for bag-of-words, decoy pages, digits, negation, and rules.

Run: python3 -m unittest tests.test_grounding_hostile -v
Keyless, no CUAD, no LLM.
"""
from __future__ import annotations

import unittest

from qleric import grounding
from qleric.documents import Page


class TestHostileGrounding(unittest.TestCase):
    def test_scattered_words_page_soup_rejected(self):
        page_text = (
            "Section 1. Definitions. The aggregate revenue of the company is reviewed quarterly. "
            + ("This commercial agreement governs routine operational reporting between parties. " * 25)
            + "Section 5. Insurance. Each party carries general liability coverage. "
            + ("Standard commercial boilerplate regarding notices and counterparts applies here. " * 20)
            + "Section 9. Fees. Invoices shall be paid promptly and must not exceed $5,000,000."
        )
        needle = "aggregate liability shall exceed $5,000,000"
        self.assertFalse(grounding.fuzzy_text_exists(needle, page_text))
        self.assertIsNone(grounding.locate(needle, [Page(number=1, text=page_text)]))

    def test_toc_decoy_vs_operative_page_disambiguation(self):
        toc = Page(
            number=1,
            text=(
                "TABLE OF CONTENTS\n"
                "1. Definitions ... 2\n"
                "14. Governing Law ... 12\n"
                "Delaware corporate filings summary\n"
            ),
        )
        filler = [Page(number=i, text=f"Page {i} standard operational covenants.") for i in range(2, 12)]
        operative_clause = (
            "14. Governing Law.\n"
            "This Agreement shall be governed by the laws of the State of Delaware."
        )
        operative_page = Page(number=12, text=operative_clause)
        pages = [toc, *filler, operative_page]

        hit = grounding.locate("Delaware", pages, context=operative_clause)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["page_number"], 12)

    def test_mutated_digit_and_currency_rejected(self):
        page_50m = "In no event shall aggregate liability exceed $50,000,000 under this agreement."
        self.assertFalse(grounding.fuzzy_text_exists("aggregate liability shall exceed $5,000,000", page_50m))
        self.assertIsNone(grounding.locate("aggregate liability shall exceed $5,000,000", [Page(number=1, text=page_50m)]))

        # Short numeric token must not prefix-match inside a larger figure.
        self.assertFalse(grounding.fuzzy_text_exists("$5,000", page_50m.replace("$50,000,000", "$5,000,000")))
        self.assertIsNone(grounding.locate("$5,000", [Page(number=1, text="Cap is $5,000,000.")], exact=True))

        # Valid second occurrence still matches even when $5,000,000 appears earlier.
        page_both = "Cap is $5,000,000 and filing fee is $5,000."
        self.assertTrue(grounding.fuzzy_text_exists("$5,000", page_both))
        self.assertIsNotNone(grounding.locate("$5,000", [Page(number=1, text=page_both)], exact=True))

    def test_inserted_or_dropped_negation_rejected(self):
        neg_page = "Party A shall not terminate this Agreement prior to closing."
        pos_needle = "Party A shall terminate this Agreement"
        self.assertFalse(grounding.fuzzy_text_exists(pos_needle, neg_page))
        self.assertIsNone(grounding.locate(pos_needle, [Page(number=1, text=neg_page)]))

        pos_page = "Party A shall terminate this Agreement prior to closing."
        neg_needle = "Party A shall not terminate this Agreement"
        self.assertFalse(grounding.fuzzy_text_exists(neg_needle, pos_page))
        self.assertIsNone(grounding.locate(neg_needle, [Page(number=1, text=pos_page)]))

        # Negation outside the matched span must not cause a false rejection.
        outside_neg = "No delay permitted. Party A shall terminate this Agreement."
        self.assertTrue(grounding.fuzzy_text_exists(pos_needle, outside_neg))

    def test_horizontal_rule_and_reassembled_section_grounded(self):
        raw = (
            "Aisha Novak\n"
            "---\n"
            "  \n"
            "Qualifications\n"
            "Questions? Call support.\n"
            "bsc computer science, mit 2019\n"
            "Experience\n"
            "DevOps Lead at Hooli (2021-2026)"
        )
        normed = grounding.normalize_text_for_matching(raw)
        self.assertNotIn("--qualifications", normed)
        self.assertIn("qualifications", normed)

    def test_positive_controls_hyphenation_ligature_and_ocr(self):
        self.assertTrue(grounding.fuzzy_text_exists(
            "automatic renewal period",
            "The automatic re-\nnewal period is one year.",
        ))
        self.assertTrue(grounding.fuzzy_text_exists(
            "financial statements",
            "Annual ﬁnancial statements are due.",
        ))
        self.assertTrue(grounding.fuzzy_text_exists(
            "Section 7 now reads: aggregate liability shall not exceed $3,000,000.",
            "Sect1on 7 now reads: aggregate liability shall not exceed $3,000,000.",
        ))


if __name__ == "__main__":
    unittest.main()
