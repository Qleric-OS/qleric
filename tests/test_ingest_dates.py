"""Unit tests for Phase 5 Leg 16: DocumentGraph DAG, override closure, defined terms, and external gaps."""
from __future__ import annotations

import unittest

from qleric import grounding
from qleric.documents import Document, Page
from qleric.layout.graph import build_graph, expand_dependency_closure


class TestDocumentGraphDAG(unittest.TestCase):
    def test_incoming_override_deferral_and_subsection_parent_fallback(self):
        pages = [
            Page(
                number=1,
                text=(
                    "Section 4.1 General Liability Cap.\n"
                    "Subject to Section 14.3, total liability of Provider shall not exceed $500,000.\n"
                    "4.1(a) Standard services follow baseline tier limits."
                ),
            ),
            Page(
                number=2,
                text=(
                    "Section 14.3 Special Carve-Out.\n"
                    "Notwithstanding Section 4.1(a), willful misconduct has a separate $5,000,000 ceiling."
                ),
            ),
        ]
        doc = Document(format="TXT", pages=pages)
        g = build_graph(doc)

        # Active override in 14.3 creates incoming_overrides on 4.1
        self.assertTrue(g.incoming_overrides.get("section 4.1") or g.incoming_overrides.get("4.1"))
        # Deferral in 4.1 creates override-kind outgoing edge to 14.3
        out_41 = g.outgoing.get("section 4.1") or g.outgoing.get("4.1") or []
        self.assertTrue(any(e.kind == "override" and "14.3" in e.target_id for e in out_41))
        for edges in list(g.incoming_overrides.values()) + list(g.outgoing.values()):
            for e in edges:
                self.assertIsNotNone(grounding.locate(e.verbatim, doc.pages, exact=True))

        # Closure expansion from seed "Section 4.1" pulls buried Section 14.3 with Override priority
        closure = expand_dependency_closure(
            g,
            ["Section 4.1"],
            seed_texts=["Subject to Section 14.3, total liability shall not exceed $500,000."],
            seen_node_ids={"section 4.1"},
            max_chars=1500,
        )
        self.assertTrue(any("14.3" in oid for oid in closure["overrides"]))
        self.assertTrue(any("$5,000,000" in txt for _, _, txt in closure["entries"]))

    def test_foregoing_local_guard_and_global_stem_gate(self):
        pages = [
            Page(
                number=1,
                text=(
                    "Section 2.1 General Rules.\n"
                    "Notwithstanding the foregoing, internal memos require sign-off.\n\n"
                    "Section 5.1 Delivery Schedule.\n"
                    "All goods arrive within five business days."
                ),
            ),
            Page(
                number=2,
                text=(
                    "Section 12.1 Broad Override Clause.\n"
                    "Notwithstanding anything to the contrary herein, tax indemnification transfers carry zero penalty."
                ),
            ),
        ]
        doc = Document(format="TXT", pages=pages)
        g = build_graph(doc)

        # Unrelated query for Delivery Schedule must NOT pull Section 2.1 "foregoing" or unrelated Section 12.1
        c_unrelated = expand_dependency_closure(
            g,
            ["Section 5.1"],
            seed_texts=["All goods arrive within five business days."],
            seen_node_ids={"section 5.1"},
            query_terms=["delivery", "arrive", "business"],
            max_chars=1200,
        )
        self.assertEqual(c_unrelated["entries"], [])

        # Stem-matching query for "indemnification" pulls relevant global override 12.1
        c_match = expand_dependency_closure(
            g,
            ["Section 5.1"],
            seed_texts=["Section 5.1"],
            seen_node_ids={"section 5.1"},
            query_terms=["indemnification", "tax"],
            max_chars=1200,
        )
        self.assertTrue(any("12.1" in hid for hid in c_match["overrides"]))

    def test_defined_term_frequency_filter_budget_cap_and_cycle_safety(self):
        pages = [
            Page(
                number=1,
                text=(
                    "Section 1.1 Definitions.\n"
                    '"Outside Cutoff Date" means December 31, 2028 unless extended.\n'
                    '"Affiliate" means any controlled entity.'
                ),
            ),
            Page(
                number=2,
                text=(
                    "Section 2.1 Mutual Reference A.\n"
                    "See Section 2.2 regarding the Outside Cutoff Date.\n\n"
                    "Section 2.2 Mutual Reference B.\n"
                    "See Section 2.1 for cross-reference continuity and Affiliate."
                ),
            ),
            *[
                Page(number=i + 3, text=f"Section {i + 3}.1 Filler Clause.\nThe Affiliate adheres to general reporting rule {i}.")
                for i in range(8)
            ],
        ]
        doc = Document(format="TXT", pages=pages)
        g = build_graph(doc)
        self.assertIn("outside cutoff date", g.definitions)
        # Affiliate is already stoplisted AND/OR >25% doc_freq
        closure = expand_dependency_closure(
            g,
            ["Section 2.1"],
            seed_texts=["See Section 2.2 regarding the Outside Cutoff Date."],
            seen_node_ids={"section 2.1"},
            max_chars=800,
            max_def_chars=160,
            max_depth=2,
        )
        self.assertIn("Outside Cutoff Date", closure["definitions"])
        def_chars = sum(len(txt) for k, _, txt in closure["entries"] if k == "definition")
        self.assertLessEqual(def_chars, 160)
        # Depth-2 mutual cycle completes cleanly without infinite loop
        self.assertTrue(any("2.2" in h for h in closure["hops"]))

    def test_external_gap_detection_vs_attached_and_statutory_refs(self):
        doc = Document(
            format="TXT",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Section 3.1 Pricing and Regulatory Compliance.\n"
                        "Rates are set forth on Schedule A attached hereto.\n"
                        "Disclosures follow Exhibit B and 17 C.F.R. Section 240.10b-5 and Schedule 13D.\n"
                        "Additional rules apply under 42 U.S.C. 1983."
                    ),
                ),
                Page(
                    number=2,
                    text=(
                        "Exhibit B — Detailed Specifications\n"
                        "1. Specification details covered here."
                    ),
                ),
            ],
        )
        g = build_graph(doc)
        refs = [gap.ref for gap in g.external_gaps]
        self.assertEqual(refs, ["Schedule A"])
        gap = g.external_gaps[0]
        self.assertEqual(gap.citing_page, 1)
        self.assertIsNotNone(grounding.locate(gap.citing_verbatim, doc.pages, exact=True))

    def test_defined_term_doc_freq_counts_overlapping_terms(self):
        pages = [
            Page(number=1, text='Section 1.1 Definitions.\n"Alpha Threshold" means $100 limit.\n"Threshold" means baseline level.'),
            Page(number=2, text="Section 2.1 Operations.\nPayments above Alpha Threshold settle at Threshold close."),
        ]
        doc = Document(format="TXT", pages=pages)
        g = build_graph(doc)
        self.assertIn("alpha threshold", g.definitions)
        self.assertIn("threshold", g.definitions)
        # both terms occur in the §2.1 body: overlap must not swallow either count
        self.assertGreaterEqual(g.definitions["alpha threshold"].doc_freq, 1)
        self.assertGreaterEqual(g.definitions["threshold"].doc_freq, 1)


if __name__ == "__main__":
    unittest.main()
