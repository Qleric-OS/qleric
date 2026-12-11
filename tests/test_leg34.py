"""Hermetic $0 tests for Leg 34 Slice 34.1: PredicateReader protocol + 4 readers.

Covers candidate shape/clamping, protocol conformance + statelessness,
the v3-pack deterministic extractor wrap, bounded 1-5 hop alias closure
(cycle/depth guards), table/visual/struck scanning, and the semantic
reader's slice restriction + grounding gate (LLM spans must occur verbatim
in the shown slice; no llm_fn -> no candidates).
"""
from __future__ import annotations

import unittest

from qleric.certify import (
    AliasGraphReader,
    DeterministicExtractorReader,
    DeterministicParaphraseReader,
    PredicateReader,
    ReaderCandidate,
    SemanticLLMReader,
    StructuralTableVisualReader,
    compile_predicate,
)
from qleric.documents import Document, Page, Table
from qleric.packs import CONTRACT_FIELDS


def _spec(**over):
    base = {
        "predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon a "
                      "Change of Control above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
    }
    base.update(over)
    return compile_predicate(base)


def _doc(text: str, page: int = 1, **kw) -> Document:
    return Document(format="TXT", pages=[Page(number=page, text=text)], **kw)


ALIAS_TEXT = (
    "MASTER SERVICES AGREEMENT\n"
    "1. Definitions.\n"
    '"Trigger Event" means a Change of Control.\n'
    '"Change of Control" means a merger or sale of the Company.\n'
    "2. Restriction.\n"
    "Upon a Trigger Event, the Company shall not assign this Agreement without consent.\n"
    "The Company shall pay rent of $10,000 per month.\n"
)


class TestCandidateAndProtocol(unittest.TestCase):
    def test_candidate_shape_and_clamp(self):
        c = ReaderCandidate(span="s", doc_id="d", page_number=2, reader_id="r",
                            raw_score=1.7, reason="why")
        self.assertEqual(c.raw_score, 1.0)
        self.assertEqual(c.to_dict(), {"span": "s", "doc_id": "d", "page_number": 2,
                                       "reader_id": "r", "raw_score": 1.0, "reason": "why"})
        c2 = ReaderCandidate(span="s", doc_id="d", page_number=1, reader_id="r",
                             raw_score=-3.0, reason="")
        self.assertEqual(c2.raw_score, 0.0)

    def test_four_readers_conform_and_are_stateless(self):
        readers = [DeterministicExtractorReader(), AliasGraphReader(),
                   StructuralTableVisualReader(), SemanticLLMReader(lambda t: [])]
        for r in readers:
            self.assertIsInstance(r, PredicateReader)
            self.assertTrue(r.reader_id)
            self.assertTrue(callable(r.read))
        doc = _doc(ALIAS_TEXT)
        spec = _spec(target_entities=["Trigger Event"])
        for r in readers:
            first = r.read([("d1", doc, "base")], spec)
            second = r.read([("d1", doc, "base")], spec)
            self.assertEqual(first, second)
            for c in first:
                self.assertEqual(c.reader_id, r.reader_id)
                self.assertEqual(c.doc_id, "d1")

    def test_empty_corpus_all_readers(self):
        spec = _spec()
        for r in (DeterministicExtractorReader(), AliasGraphReader(),
                  StructuralTableVisualReader(), SemanticLLMReader(lambda t: [{"span": t}])):
            self.assertEqual(r.read([], spec), [])


class TestDeterministicExtractor(unittest.TestCase):
    def test_pack_field_candidate_grounded(self):
        doc = _doc("MASTER SERVICES AGREEMENT\nThis Agreement shall be governed by Delaware law.\n")
        spec = _spec(target_entities=["governing law"])
        out = DeterministicExtractorReader(fields=CONTRACT_FIELDS).read([("d1", doc)], spec)
        law = [c for c in out if "Delaware law" in c.span]
        self.assertEqual(len(law), 1)
        self.assertEqual(law[0].page_number, 1)
        self.assertIn("pack:governing_law", law[0].reason)
        # Mechanism layer is domain-free: no injected fields -> no candidates.
        self.assertEqual(DeterministicExtractorReader().read([("d1", doc)], spec), [])

    def test_no_matching_text_no_candidates(self):
        doc = _doc("The parties like sandwiches and quarterly picnics.\n")
        spec = _spec(target_entities=["governing law"])
        self.assertEqual(DeterministicExtractorReader(fields=CONTRACT_FIELDS).read([doc], spec), [])


class TestAliasGraph(unittest.TestCase):
    def test_hop_expansion_and_citing_sentence(self):
        out = AliasGraphReader().read([("d1", _doc(ALIAS_TEXT))],
                                      _spec(target_entities=["Change of Control"]))
        by_reason = {c.reason: c for c in out}
        self.assertTrue(any(r.startswith("defined-term hop0") and "Change of Control" in r
                            for r in by_reason))
        self.assertTrue(any(r.startswith("defined-term hop1") and "Trigger Event" in r
                            for r in by_reason))
        cite = [c for c in out if c.reason.startswith("alias cite")]
        self.assertEqual(len(cite), 1)
        self.assertIn("shall not assign", cite[0].span)
        self.assertFalse(any("pay rent" in c.span for c in out))

    def test_hop0_identity_mention_is_not_an_alias_cite(self):
        text = ('1. Definitions.\n"Trigger Event" means a Change of Control.\n'
                "2. Restriction.\nUpon a Trigger Event, no party may assign.\n")
        out = AliasGraphReader().read([("d1", _doc(text))],
                                      _spec(target_entities=["Trigger Event"]))
        self.assertTrue(any(c.reason.startswith("defined-term hop0") for c in out))
        self.assertEqual([c for c in out if c.reason.startswith("alias cite")], [])

    def test_incidental_rhs_mentions_do_not_alias(self):
        # "Company" inside unrelated generic definitions (and "limited
        # liability company" inside Person) is not a head equivalence, so
        # Agreement/Services/Person must not become Company aliases.
        text = ('1. Definitions.\n"Agreement" means this agreement with the Company.\n'
                '"Person" means a limited liability company or partnership.\n'
                '"Services" means the services provided by the Company.\n'
                "2. General.\nThe Agreement and Services bind each Person.\n")
        out = AliasGraphReader().read([("d1", _doc(text)), ("d2", _doc(text))],
                                      _spec(target_entities=["Company"]))
        self.assertEqual(out, [])

    def test_cycle_terminates(self):
        text = ("AGREEMENT\n1. Definitions.\n"
                '"Alpha Term" means a Beta Term.\n'
                '"Beta Term" means an Alpha Term.\n')
        out = AliasGraphReader().read([_doc(text)], _spec(target_entities=["Alpha Term"]))
        terms = {c.reason.rsplit(": ", 1)[-1] for c in out if c.reason.startswith("defined-term")}
        self.assertEqual(terms, {"Alpha Term", "Beta Term"})

    def test_depth_cap_five_hops(self):
        chain = [("Alpha One", "Bravo Two"), ("Bravo Two", "Charlie Three"),
                 ("Charlie Three", "Delta Four"), ("Delta Four", "Echo Five"),
                 ("Echo Five", "Foxtrot Six"), ("Foxtrot Six", "Golf Seven")]
        text = "AGREEMENT\n1. Definitions.\n" + "".join(
            f'"{a}" means a {b}.\n' for a, b in chain)
        out = AliasGraphReader().read([_doc(text)], _spec(target_entities=["Alpha One"]))
        reached = {c.reason.rsplit(": ", 1)[-1] for c in out if c.reason.startswith("defined-term")}
        self.assertIn("Foxtrot Six", reached)       # hop 5
        self.assertNotIn("Golf Seven", reached)     # hop 6 beyond cap

    def test_reverse_alias_entity_is_rhs_only(self):
        # "Trigger Event" is the alias; the predicate asks about the RHS term.
        p1 = '1. Definitions.\n"Trigger Event" means a Change of Control.\n'
        p2 = "2. Restriction.\nUpon a Trigger Event, no party may assign without consent.\n"
        doc = Document(format="TXT", pages=[Page(number=1, text=p1), Page(number=2, text=p2)])
        out = AliasGraphReader().read([("d1", doc)], _spec(target_entities=["Change of Control"]))
        defs = [c for c in out if c.reason.startswith("defined-term hop1")]
        self.assertEqual(len(defs), 1)
        self.assertIn("Trigger Event", defs[0].reason)
        self.assertEqual(defs[0].page_number, 1)
        cite = [c for c in out if c.reason.startswith("alias cite")]
        self.assertEqual(len(cite), 1)
        self.assertEqual(cite[0].page_number, 2)
        self.assertIn("no party may assign", cite[0].span)

    def test_cross_doc_alias(self):
        a = _doc('1. Definitions.\n"Trigger Event" means a Change of Control.\n')
        b = _doc("2. Restriction.\nUpon a Trigger Event, no party may assign without consent.\n")
        out = AliasGraphReader().read([("a", a), ("b", b)],
                                      _spec(target_entities=["Change of Control"]))
        cite = [c for c in out if c.reason.startswith("alias cite")]
        self.assertEqual(len(cite), 1)
        self.assertEqual(cite[0].doc_id, "b")


class TestStructuralTableVisual(unittest.TestCase):
    def _doc(self):
        return Document(
            format="TXT",
            pages=[Page(number=2, text="Schedule 1 pricing.")],
            tables=[Table(page_number=2, headers=["Item", "Amount"],
                          rows=[["Termination fee", "$5000000"], ["Rent", "$10000"]])],
            meta={
                "vector_regions": [
                    {"page_number": 2, "bbox": [1, 2, 3, 4], "kind": "checkbox", "score": 0.9},
                    {"page_number": 2, "bbox": [1, 2, 3, 4], "kind": "vector", "score": 0.1},
                ],
                "struck_spans": [{"page_number": 2, "text": "old fee $1", "coverage": 0.95}],
            },
        )

    def test_table_visual_struck_candidates(self):
        spec = _spec(target_entities=["Termination"], deontic_scope=["fee"])
        out = StructuralTableVisualReader().read([("d1", self._doc())], spec)
        table = [c for c in out if c.reason.startswith("table@")]
        self.assertEqual(len(table), 1)
        self.assertIn("$5000000", table[0].span)
        self.assertEqual(table[0].page_number, 2)
        visual = [c for c in out if c.reason.startswith("visual:")]
        self.assertEqual([c.reason for c in visual], ["visual:checkbox"])
        struck = [c for c in out if c.reason.startswith("struck")]
        self.assertEqual(len(struck), 1)
        self.assertEqual(struck[0].span, "old fee $1")


class TestSemanticLLM(unittest.TestCase):
    TEXT = "The Company shall not assign without consent.\nThe parties enjoy picnics."

    def test_no_fn_no_candidates(self):
        r = SemanticLLMReader()
        self.assertEqual(r.read([_doc(self.TEXT)], _spec(),
                                slices=[("d", 1, "shall not assign")]), [])

    def test_grounding_gate_and_clamp(self):
        def llm(text):
            return [{"span": "shall not assign", "score": 2.0, "reason": "restriction"},
                    {"span": "moon landing clause", "score": 0.9}]

        out = SemanticLLMReader(llm).read(
            [_doc(self.TEXT)], _spec(),
            slices=[("d1", 3, "The Company shall not assign without consent.")])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].span, "shall not assign")
        self.assertEqual(out[0].raw_score, 1.0)
        self.assertEqual((out[0].doc_id, out[0].page_number, out[0].reason), ("d1", 3, "restriction"))

    def test_only_given_slices_shown(self):
        seen: list[str] = []

        def llm(text):
            seen.append(text)
            return []

        SemanticLLMReader(llm).read([_doc(self.TEXT)], _spec(),
                                    slices=[("d", 1, "slice one"), ("d", 2, "slice two")])
        self.assertEqual(seen, ["slice one", "slice two"])

    def test_default_slices_are_seed_hits_only(self):
        seen: list[str] = []

        def llm(text):
            seen.append(text)
            return [{"span": text}]

        out = SemanticLLMReader(llm).read([_doc(self.TEXT)], _spec(target_entities=["Company"]))
        self.assertEqual(seen, ["The Company shall not assign without consent."])
        self.assertEqual(len(out), 1)

    def test_scan_all_slices_shows_non_seed_sentences(self):
        # Zero-overlap paraphrases contain no spec entity, so seed-only
        # slices can never surface them; scan_all_slices shows every sentence.
        text = ("The Company shall not assign without consent.\n"
                "This instrument may not be transferred upon a merger "
                "without prior consent.\n")
        seen: list[str] = []

        def llm(t):
            seen.append(t)
            if "transferred" in t:
                return [{"span": t, "score": 0.9, "reason": "paraphrase"}]
            return []

        out = SemanticLLMReader(llm, scan_all_slices=True).read(
            [_doc(text)], _spec(target_entities=["Company"]))
        self.assertEqual(len(seen), 2)
        self.assertEqual([c.span for c in out],
                         ["This instrument may not be transferred upon a "
                          "merger without prior consent."])
        # Default seed-only mode never shows the paraphrase sentence.
        self.assertEqual(SemanticLLMReader(llm).read(
            [_doc(text)], _spec(target_entities=["Company"])), [])


class TestDeterministicParaphrase(unittest.TestCase):
    GROUPS = [
        ["assignment", "transfer", "transferred", "delegation"],
        ["change of control", "merger", "sale"],
        ["restriction", "consent"],
    ]
    TEXT = ("This instrument may not be transferred upon a merger "
            "without prior consent.\n"
            "The parties enjoy picnics.\n")

    def test_no_groups_no_candidates(self):
        # Domain-free mechanism: no injected lexicon -> nothing, honest
        # lexical-only behaviour (cf. DeterministicExtractorReader).
        self.assertEqual(
            DeterministicParaphraseReader().read([_doc(self.TEXT)], _spec()), [])

    def test_synonym_groups_surface_zero_overlap_sentence(self):
        r = DeterministicParaphraseReader(self.GROUPS)
        out = r.read([("d1", _doc(self.TEXT))], _spec())
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].span,
                         "This instrument may not be transferred upon a "
                         "merger without prior consent.")
        self.assertEqual((out[0].doc_id, out[0].page_number,
                          out[0].reader_id),
                         ("d1", 1, "deterministic-paraphrase"))
        self.assertEqual(out[0].raw_score, 1.0)
        # Stateless: a second read over the same inputs is equal.
        self.assertEqual(r.read([("d1", _doc(self.TEXT))], _spec()), out)

    def test_min_groups_not_met_no_candidate(self):
        r = DeterministicParaphraseReader(self.GROUPS)
        out = r.read([_doc("The parties enjoy picnics.\n")], _spec())
        self.assertEqual(out, [])


class TestCorpusShapes(unittest.TestCase):
    def test_dict_and_triple_doc_ids(self):
        doc = _doc("x", meta={"struck_spans": [{"page_number": 1, "text": "old", "coverage": 1.0}]})
        r = StructuralTableVisualReader()
        spec = _spec()
        self.assertEqual(r.read({"alpha": doc}, spec)[0].doc_id, "alpha")
        self.assertEqual(r.read([("beta", doc, "amendment")], spec)[0].doc_id, "beta")
        self.assertEqual(r.read([doc], spec)[0].doc_id, "")


if __name__ == "__main__":
    unittest.main()
