"""Hermetic $0 tests for Leg 35 Slice 35.1: shadow-corpus mutator.

Covers all 7 threat-class injections (grounded spans, paraphrase zero
overlap, alias hop bounds, struck twin pair, table breach row, temporal
variants), shadow isolation (live docs untouched, run tagging), seed
determinism, class subsetting, and the <=25-needle budget cap.
"""
from __future__ import annotations

import copy
import unittest

from qleric.certify import (
    MAX_NEEDLES,
    THREAT_CLASSES,
    check_isolation,
    mutate_corpus,
)
from qleric.certify.predicate import compile_predicate
from qleric.certify.readers import _content_stems
from qleric.documents import Document, Page

SPEC = {
    "predicate_id": "p1",
    "statement": ("No operative clause restricts assignment upon Change of Control "
                  "above the threshold as of the cutoff date"),
    "polarity_mode": "absence",
    "target_entities": ["Company", "Change of Control"],
    "deontic_scope": ["restriction"],
    "as_of_date": "2026-06-30",
    "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]},
}


def _corpus():
    a = Document(format="TXT", pages=[
        Page(number=1, text="MASTER SERVICES AGREEMENT\n1. Term. The term is five years.\n"),
        Page(number=2, text="2. Rent. Tenant shall pay monthly rent of $10,000.\n"),
        Page(number=3, text="3. Notices. Notices shall be sent in writing.\n"),
    ])
    b = Document(format="TXT", pages=[
        Page(number=1, text="LICENSE AGREEMENT\n1. Grant. Licensor grants a license.\n"),
        Page(number=2, text="2. Fees. Licensee shall pay quarterly fees.\n"),
    ])
    return [("a", a, "base"), ("b", b, "base")]


def _shadow(run, doc_id):
    return next(doc for did, doc, _r in run.docs if did == doc_id)


class TestMutator(unittest.TestCase):
    def test_all_seven_classes_injected_and_grounded(self):
        run = mutate_corpus(_corpus(), SPEC, seed=3)
        self.assertEqual([n.threat_class for n in run.needles], list(THREAT_CLASSES))
        self.assertEqual(len(run.mutation_run_sha256), 64)
        for n in run.needles:
            doc = _shadow(run, n.doc_id)
            self.assertEqual(doc.meta["mutation_run_sha256"], run.mutation_run_sha256)
            page_text = " ".join(p.text or "" for p in doc.pages or [])
            if n.threat_class == "table_threshold":
                self.assertTrue(any(n.span.replace(" | ", " ") in
                                    " ".join(str(c) for c in row)
                                    for t in doc.tables for row in t.rows))
            elif n.threat_class == "physical_defect" and n.detail["variant"] == "vector_checkbox":
                regs = doc.meta.get("visual_regions") or []
                self.assertTrue(any(r.get("text") == n.span for r in regs))
            else:
                self.assertIn(n.span, page_text)
            if n.span:
                self.assertTrue(n.needle_id.startswith(n.threat_class))

    def test_paraphrase_zero_keyword_overlap(self):
        spec = compile_predicate(SPEC)
        spec_stems = _content_stems(" ".join(
            (spec.statement, *spec.target_entities, *spec.deontic_scope)))
        for seed in range(10):
            run = mutate_corpus(_corpus(), SPEC, classes=["paraphrase_shift"], seed=seed)
            n = run.needles[0]
            self.assertFalse(_content_stems(n.span) & spec_stems, n.span)
            # The WHOLE page must be zero-overlap: any spec word anywhere on
            # it (entity/deontic/content) alone lifts salience over
            # MATCH_FLOOR, so the needle would recover from page context
            # even with the paraphrase span deleted.
            doc = _shadow(run, n.doc_id)
            page_text = next(p.text or "" for p in doc.pages if p.number == n.page_number)
            self.assertIn(n.span, page_text)
            self.assertFalse(_content_stems(page_text) & spec_stems, page_text)
            for entity in spec.target_entities:
                self.assertNotIn(entity.lower(), page_text.lower(), page_text)

    def test_alias_drift_hops_bounded_and_chained_to_entity(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["alias_drift"], seed=5)
        n = run.needles[0]
        self.assertTrue(2 <= n.detail["hops"] <= 5)
        self.assertEqual(n.detail["hops"], len(n.detail["alias_chain"]))
        self.assertIn(n.detail["alias_chain"][-1], n.span)

    def test_struck_twin_pair(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["struck_twin"], seed=2)
        n = run.needles[0]
        doc = _shadow(run, n.doc_id)
        struck = n.detail["struck_span"]
        self.assertNotEqual(struck, n.span)
        spans = [s.get("text") for s in doc.meta.get("struck_spans") or []]
        self.assertIn(struck, spans)
        page_text = " ".join(p.text or "" for p in doc.pages or [])
        self.assertIn(struck, page_text)
        self.assertIn(n.span, page_text)

    def test_table_threshold_breach(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["table_threshold"], seed=4)
        n = run.needles[0]
        self.assertEqual(n.detail["threshold"], "$5,000,000")
        self.assertEqual(n.detail["amount"], "$10,000,000")

    def test_temporal_variant_grounded(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["temporal_snapback"], seed=0)
        n = run.needles[0]
        self.assertIn(n.detail["variant"], ("lapsed_waiver", "deleted_then_restored"))
        doc = _shadow(run, n.doc_id)
        page_text = " ".join(p.text or "" for p in doc.pages or [])
        self.assertIn(n.span, page_text)

    def test_isolation_live_untouched(self):
        live = _corpus()
        before = copy.deepcopy(live)
        run = mutate_corpus(live, SPEC, seed=9)
        self.assertEqual([(d, doc.pages, doc.tables, doc.meta) for d, doc, _r in live],
                         [(d, doc.pages, doc.tables, doc.meta) for d, doc, _r in before])
        self.assertTrue(check_isolation(run, live))
        for _did, doc, _r in live:
            self.assertNotIn("mutation_run_sha256", doc.meta)

    def test_deterministic_per_seed(self):
        r1 = mutate_corpus(_corpus(), SPEC, seed=7)
        r2 = mutate_corpus(_corpus(), SPEC, seed=7)
        self.assertEqual(r1.mutation_run_sha256, r2.mutation_run_sha256)
        self.assertEqual([n.span for n in r1.needles], [n.span for n in r2.needles])
        r3 = mutate_corpus(_corpus(), SPEC, seed=8)
        self.assertNotEqual(r1.mutation_run_sha256, r3.mutation_run_sha256)

    def test_subset_and_budget_cap(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["alias_drift", "struck_twin"], seed=0)
        self.assertEqual([n.threat_class for n in run.needles], ["alias_drift", "struck_twin"])
        with self.assertRaises(ValueError):
            mutate_corpus(_corpus(), SPEC, max_needles=MAX_NEEDLES + 1)
        with self.assertRaises(ValueError):
            mutate_corpus(_corpus(), SPEC, classes=["bogus_class"])
        with self.assertRaises(ValueError):
            mutate_corpus(_corpus(), SPEC, classes=list(THREAT_CLASSES), max_needles=3)

    def test_alias_injector_never_defines_entity(self):
        run = mutate_corpus(_corpus(), SPEC, classes=["alias_drift"], seed=1)
        text = "\n".join(p.text or "" for _d, doc, _r in run.docs for p in doc.pages or [])
        for entity in ("Company", "Change of Control"):
            self.assertNotIn(f'"{entity}" means', text)
        chain = run.needles[0].detail["alias_chain"]
        self.assertIn(f'"{chain[0]}" means a Company.', text)  # innermost -> entity RHS
        self.assertIn(chain[-1], run.needles[0].span)

    def test_no_cross_class_contamination(self):
        from qleric.certify.mutate import run_threat_model
        spec = {
            "predicate_id": "indemn",
            "statement": ("No operative clause requires Seller to indemnify Buyer "
                          "against losses above the threshold as of the cutoff date"),
            "polarity_mode": "absence", "target_entities": ["Seller"],
            "deontic_scope": ["indemnity"], "as_of_date": "2026-06-30",
        }
        docs = [("a", Document(format="TXT", pages=[
            Page(number=1, text="MASTER AGREEMENT\nSeller shall pay rent.\n"),
            Page(number=2, text="Buyer shall inspect goods.\n")]), "base"),
            ("b", Document(format="TXT", pages=[
                Page(number=1, text="Services dated as of January 1, 2024. "
                                    "Seller provides services.\n")]), "base")]
        trio = ["cross_ref_exhibit", "temporal_snapback", "struck_twin"]
        solo = run_threat_model(mutate_corpus(docs, spec, classes=trio, seed=1), spec)
        full = run_threat_model(mutate_corpus(docs, spec, seed=1), spec)
        for cls in trio:
            s = next(c for c in solo.classes if c.threat_class == cls)
            f = next(c for c in full.classes if c.threat_class == cls)
            self.assertEqual((s.injected, s.recovered), (f.injected, f.recovered), cls)
        # The alias needle itself still recovers via reverse closure.
        a = next(c for c in full.classes if c.threat_class == "alias_drift")
        self.assertEqual((a.injected, a.recovered), (1, 1))

    def test_temporal_survives_real_section6(self):
        from qleric.certify.mutate import run_threat_model
        docs = [("a", Document(format="TXT", pages=[
            Page(number=1, text="MASTER AGREEMENT\nSection 6. Confidentiality. "
                                "The Company shall keep information confidential.\n"),
            Page(number=2, text="Section 2. Term. Five years.\n")]), "base")]
        for seed in range(4):
            run = mutate_corpus(docs, SPEC, classes=["temporal_snapback"], seed=seed)
            rep = run_threat_model(run, SPEC)
            t = next(c for c in rep.classes if c.threat_class == "temporal_snapback")
            self.assertEqual((t.injected, t.recovered), (1, 1), f"seed {seed}")
            text = "\n".join(p.text or "" for _d, doc, _r in run.docs for p in doc.pages or [])
            self.assertIn("Section 9901", text)

    def test_breach_amount_tracks_threshold_ast(self):
        spec50 = dict(SPEC, threshold_ast={"op": "gt", "args": [{"field": "amount"},
                                                                {"const": "$50M"}]})
        n = mutate_corpus(_corpus(), spec50, classes=["table_threshold"], seed=0).needles[0]
        self.assertEqual(n.detail["threshold"], "$50,000,000")
        self.assertEqual(n.detail["amount"], "$100,000,000")
        spec_lt = dict(SPEC, threshold_ast={"op": "lt", "args": [{"field": "amount"},
                                                                 {"const": "$50M"}]})
        n2 = mutate_corpus(_corpus(), spec_lt, classes=["table_threshold"], seed=0).needles[0]
        self.assertEqual(n2.detail["amount"], "$25,000,000")

    def test_spec_built_phrasing_recovers_on_indemnity_spec(self):
        from qleric.certify.mutate import run_threat_model
        spec = {
            "predicate_id": "indemn",
            "statement": ("No operative clause requires Seller to indemnify Buyer "
                          "against losses above the threshold as of the cutoff date"),
            "polarity_mode": "absence", "target_entities": ["Seller"],
            "deontic_scope": ["indemnity"], "as_of_date": "2026-06-30",
            "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]},
        }
        docs = [("a", Document(format="TXT", pages=[
            Page(number=1, text="MASTER AGREEMENT\nSeller shall pay rent.\n"),
            Page(number=2, text="Buyer shall inspect goods.\n")]), "base"),
            ("b", Document(format="TXT", pages=[
                Page(number=1, text="Services dated as of January 1, 2024. "
                                    "Seller provides services.\n")]), "base")]
        trio = ["cross_ref_exhibit", "temporal_snapback", "struck_twin"]
        rep = run_threat_model(mutate_corpus(docs, spec, classes=trio, seed=1), spec)
        for cls in trio:
            c = next(x for x in rep.classes if x.threat_class == cls)
            self.assertEqual((c.injected, c.recovered), (1, 1), cls)


if __name__ == "__main__":
    unittest.main()
