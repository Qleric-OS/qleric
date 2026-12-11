"""Hermetic $0 tests for Leg 35 Slice 35.2: ThreatModelReport & gate.

Covers full-stack recovery per threat class, fail-closed partial plans,
crippled-component detection (alias closure / struck detector / table
scanner / OCR path), shadow-to-live leakage proof, and determinism.
(Slice 35.1 mutator contract lives in tests/test_leg35.py.)
"""
from __future__ import annotations

import copy
import unittest

from qleric.certify import (
    MUTATION_GATE_FAILED,
    MUTATION_GATE_PASSED,
    THREAT_CLASSES,
    assert_no_shadow_leakage,
    mutate_corpus,
    run_threat_model,
)
from qleric.documents import Document, Page
from qleric.certify.readers import (
    AliasGraphReader,
    DeterministicParaphraseReader,
    ReaderCandidate,
    SemanticLLMReader,
    _reader_docs,
    _sentences,
)


class _SemanticStubReader:
    """Hermetic SemanticLLMReader stand-in: surfaces zero-overlap paraphrase
    sentences (transfer/delegation + consent) the lexical stack cannot see."""

    reader_id = "semantic-stub"

    def read(self, docs, spec, slices=None):
        out = []
        for doc_id, doc in _reader_docs(docs):
            for page in doc.pages or []:
                for sent in _sentences(page.text or ""):
                    low = sent.lower()
                    if "consent" in low and ("transfer" in low or "delegat" in low
                                             or "successor" in low):
                        out.append(ReaderCandidate(
                            span=sent, doc_id=doc_id, page_number=int(page.number),
                            reader_id=self.reader_id, raw_score=0.9,
                            reason="semantic:paraphrase"))
        return out


def _full_readers():
    return [AliasGraphReader(), _SemanticStubReader()]


_PARAPHRASE_GROUPS = [
    ["assignment", "transfer", "transferred", "delegation", "delegate",
     "successor", "take over"],
    ["change of control", "merger", "sale", "acquisition"],
    ["restriction", "consent"],
]


def _fake_llm(text):
    low = text.lower()
    if "consent" in low and ("merger" in low or "sale" in low) and (
            "transfer" in low or "delegation" in low or "successor" in low):
        return [{"span": text, "score": 0.9, "reason": "paraphrase"}]
    return []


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


def _row(report, cls):
    return next(c for c in report.classes if c.threat_class == cls)


class TestGateFullStack(unittest.TestCase):
    def test_full_stack_passes_all_classes(self):
        for seed in (0, 1, 2, 3):
            live = _corpus()
            run = mutate_corpus(live, SPEC, seed=seed)
            rep = run_threat_model(run, SPEC, live_docs=live, readers=_full_readers())
            self.assertEqual(rep.status, MUTATION_GATE_PASSED, (seed, rep.to_dict()))
            self.assertFalse(rep.blocks_absent_certified)
            self.assertEqual([c.threat_class for c in rep.classes], list(THREAT_CLASSES))
            for c in rep.classes:
                self.assertGreaterEqual(c.injected, 1)
                self.assertEqual(c.status, "PASS")
            self.assertEqual(rep.leakage, [])
            self.assertTrue(rep.live_partition_sha256)

    def test_deterministic_report(self):
        live = _corpus()
        r1 = run_threat_model(mutate_corpus(live, SPEC, seed=5), SPEC, live_docs=live, readers=_full_readers())
        r2 = run_threat_model(mutate_corpus(live, SPEC, seed=5), SPEC, live_docs=live, readers=_full_readers())
        self.assertEqual(r1.to_dict(), r2.to_dict())

    def test_lexical_only_stack_misses_paraphrase(self):
        # Zero-overlap paraphrase is invisible to the lexical stack by design;
        # the gate must fail it (semantic reader required, sibling 35.1 note).
        live = _corpus()
        rep = run_threat_model(mutate_corpus(live, SPEC, seed=0), SPEC)
        self.assertEqual(_row(rep, "paraphrase_shift").status, "FAIL")
        self.assertEqual(rep.status, MUTATION_GATE_FAILED)

    def test_paraphrase_recovery_requires_reader_and_span(self):
        # Regression: paraphrase must not pass on page context alone.
        # Intact span + semantic/paraphrase reader -> PASS; lexical-only,
        # reader without fn/lexicon, or span deleted -> FAIL.
        for seed in range(6):
            run = mutate_corpus(_corpus(), SPEC,
                                classes=["paraphrase_shift"], seed=seed)
            n = run.needles[0]
            stacks = [
                (None, "FAIL"),
                ((), "FAIL"),
                ((AliasGraphReader(),
                  DeterministicParaphraseReader(_PARAPHRASE_GROUPS)), "PASS"),
                ((AliasGraphReader(), SemanticLLMReader(_fake_llm)), "PASS"),
                ((SemanticLLMReader(),), "FAIL"),
                ((DeterministicParaphraseReader(),), "FAIL"),
            ]
            for readers, expected in stacks:
                kw = {} if readers is None else {"readers": readers}
                rep = run_threat_model(copy.deepcopy(run), SPEC, **kw)
                self.assertEqual(_row(rep, "paraphrase_shift").status, expected,
                                 (seed, readers))
            deleted = copy.deepcopy(run)
            doc = next(d for did, d, _r in deleted.docs if did == n.doc_id)
            idx = next(i for i, p in enumerate(doc.pages)
                       if p.number == n.page_number)
            doc.pages[idx] = Page(
                number=n.page_number,
                text=doc.pages[idx].text.replace(n.span, ""))
            self.assertNotIn(n.span, doc.pages[idx].text)
            for readers, _expected in stacks[2:4]:
                rep = run_threat_model(deleted, SPEC, readers=readers)
                self.assertEqual(_row(rep, "paraphrase_shift").status, "FAIL",
                                 (seed, readers))

    def test_partial_plan_fails_closed(self):
        live = _corpus()
        run = mutate_corpus(live, SPEC, classes=["alias_drift"], seed=0)
        rep = run_threat_model(run, SPEC)
        self.assertEqual(rep.status, MUTATION_GATE_FAILED)
        self.assertTrue(rep.blocks_absent_certified)
        self.assertEqual(_row(rep, "alias_drift").status, "PASS")
        self.assertEqual(_row(rep, "table_threshold").status, "FAIL")  # injected=0

    def test_impossible_threshold_fails(self):
        live = _corpus()
        rep = run_threat_model(mutate_corpus(live, SPEC, seed=0), SPEC, threshold=1.1)
        self.assertEqual(rep.status, MUTATION_GATE_FAILED)


class TestCrippledDetection(unittest.TestCase):
    def _run(self, seed=3):
        return mutate_corpus(_corpus(), SPEC, seed=seed)

    def test_alias_closure_cripple_caught(self):
        run = self._run()
        rep = run_threat_model(run, SPEC, readers=())
        self.assertEqual(_row(rep, "alias_drift").status, "FAIL")
        self.assertEqual(rep.status, MUTATION_GATE_FAILED)

    # Cripples disable pipeline components (toggles), never the needle data:
    # each run below partitions the intact shadow corpus.
    def test_struck_detector_cripple_caught(self):
        run = self._run()
        rep = run_threat_model(run, SPEC, check_struck=False)
        self.assertEqual(_row(rep, "struck_twin").recovered, 0)
        self.assertEqual(_row(rep, "struck_twin").status, "FAIL")

    def test_table_scanner_cripple_caught(self):
        run = self._run()
        rep = run_threat_model(run, SPEC, include_tables=False)
        self.assertEqual(_row(rep, "table_threshold").status, "FAIL")

    def test_ocr_path_cripple_caught(self):
        run = self._run()
        rep = run_threat_model(run, SPEC, check_holes=False)
        self.assertEqual(_row(rep, "physical_defect").status, "FAIL")


class TestLeakage(unittest.TestCase):
    def test_clean_live_no_leakage(self):
        live = _corpus()
        run = mutate_corpus(live, SPEC, seed=1)
        rep = run_threat_model(run, SPEC, live_docs=live)
        self.assertEqual(rep.leakage, [])
        assert_no_shadow_leakage(rep)  # must not raise

    def test_tampered_live_detected(self):
        live = _corpus()
        run = mutate_corpus(live, SPEC, seed=1)
        tampered = copy.deepcopy(live)
        needle = run.needles[0]
        tampered[0][1].pages.append(Page(number=99, text=needle.span + "\n"))
        rep = run_threat_model(run, SPEC, live_docs=tampered)
        self.assertTrue(rep.leakage)
        self.assertEqual(rep.status, MUTATION_GATE_FAILED)
        with self.assertRaises(AssertionError):
            assert_no_shadow_leakage(rep)


if __name__ == "__main__":
    unittest.main()
