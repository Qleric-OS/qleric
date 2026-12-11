"""Hermetic $0 tests for Leg 33: PredicateSpec contract + external-agent firewall.

Covers 60+ adversarial/clean external-agent payloads: hallucinated quotes,
numeric/negation/currency/entity flips, paraphrase guard, stale overrides,
peer amendments, waiver snap-back, struck citations, bare "No" escalation,
holes, threshold/invariant/table arithmetic, and envelope fail-closes.
"""
from __future__ import annotations

import unittest

from qleric.certify import (
    PREDICATE_UNDERSPECIFIED,
    PredicateError,
    PredicateSpec,
    compile_predicate,
    validate_predicate,
)
from qleric.documents import Document, Page
from qleric.firewall import (
    ABSENT_CERTIFIED,
    CERTIFIED_WITH_REPAIR,
    REJECTED_ARITHMETIC_VIOLATION,
    REJECTED_CURRENCY_MISMATCH,
    REJECTED_ENTITY_MISMATCH,
    REJECTED_NEGATION_FLIP,
    REJECTED_NUMERIC_MISMATCH,
    REJECTED_STALE_OVERRIDE,
    REJECTED_STRUCK_TEXT,
    REJECTED_SUPERSEDED_BY_AMENDMENT,
    REJECTED_UNGROUNDED,
    UNCERTIFIED_ABSENCE_CLAIM,
    UNCERTIFIED_COMPLETENESS_GAP,
    UNCERTIFIED_EXTERNAL_GAP,
    UNCERTIFIED_LOW_QUALITY_SCAN,
    UNCERTIFIED_VISUAL_GAP,
    VERIFIED,
    certify_external,
)


def _doc(text: str, **meta) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)], meta=dict(meta))


def _paged(*texts: str, ocr_pages: set[int] | None = None, **meta) -> Document:
    ocr_pages = ocr_pages or set()
    pages = [Page(number=i + 1, text=t, ocr=(i + 1 in ocr_pages)) for i, t in enumerate(texts)]
    return Document(format="TXT", pages=pages, meta=dict(meta))


def _pred(**over) -> dict:
    base = {
        "predicate_id": "p_change_of_control",
        "statement": "No operative clause restricts assignment upon Change of Control above the threshold as of the cutoff date",
        "polarity_mode": "absence",
        "target_entities": ["Company"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
    }
    base.update(over)
    return base


def _code(result: dict, claim_id: str) -> str:
    for r in result["results"]:
        if r["claim_id"] == claim_id:
            return r["code"]
    raise AssertionError(f"no result for {claim_id}: {result['results']}")


def _verdict(result: dict, claim_id: str) -> str:
    for r in result["results"]:
        if r["claim_id"] == claim_id:
            return r["verdict"]
    raise AssertionError(f"no result for {claim_id}")


class TestPredicateCompile(unittest.TestCase):
    def test_valid_minimal(self):
        spec = compile_predicate(_pred())
        self.assertIsInstance(spec, PredicateSpec)
        self.assertEqual(spec.predicate_id, "p_change_of_control")
        self.assertEqual(spec.as_of_date, "2026-06-30")
        self.assertEqual(spec.human_kappa_floor, 0.80)
        self.assertIsNone(spec.threshold_ast)

    def test_passthrough_compiled(self):
        spec = compile_predicate(_pred())
        self.assertIs(compile_predicate(spec), spec)

    def test_valid_threshold_ast(self):
        spec = compile_predicate(_pred(threshold_ast={
            "op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}))
        self.assertIsInstance(spec.threshold_ast, dict)

    def test_invalid_threshold_ast(self):
        with self.assertRaises(PredicateError) as cm:
            compile_predicate(_pred(threshold_ast={"op": "nope", "args": []}))
        self.assertEqual(cm.exception.code, PREDICATE_UNDERSPECIFIED)

    def test_vague_prompts_rejected(self):
        for stmt in ("any bad clauses?", "Anything wrong here?",
                     "find all bad stuff?", "any risky terms?"):
            with self.assertRaises(PredicateError, msg=stmt):
                compile_predicate(_pred(statement=stmt))

    def test_short_statement_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(statement="Rent?"))

    def test_non_operational_statement_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(statement="The quick brown fox jumps daily here"))

    def test_missing_entities_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(target_entities=[]))

    def test_missing_deontic_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(deontic_scope=[]))

    def test_missing_as_of_rejected(self):
        bad = _pred()
        del bad["as_of_date"]
        with self.assertRaises(PredicateError):
            compile_predicate(bad)

    def test_bad_as_of_rejected(self):
        for raw in ("2026-13-40", "tomorrow", "06/30/2026", ""):
            with self.assertRaises(PredicateError, msg=raw):
                compile_predicate(_pred(as_of_date=raw))

    def test_bad_polarity_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(polarity_mode="maybe"))

    def test_bad_id_and_kappa_rejected(self):
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(predicate_id="has spaces!"))
        with self.assertRaises(PredicateError):
            compile_predicate(_pred(human_kappa_floor=1.5))

    def test_validate_predicate_shape(self):
        ok = validate_predicate(_pred())
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["code"], "PREDICATE_OK")
        bad = validate_predicate(_pred(statement="any bad clauses?"))
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["code"], PREDICATE_UNDERSPECIFIED)


class TestL1Grounding(unittest.TestCase):
    FEE = "Section 8 Termination Fee. The Company shall pay a termination fee of $50,000,000 upon Change of Control."

    def test_exact_verified(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "$50,000,000",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), VERIFIED)
        self.assertTrue(r["ok"])
        self.assertEqual(r["cost_usd"], 0.0)

    def test_hallucinated_quote_rejected(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "x",
            "verbatim": "The moon is made entirely of green cheese futures."}])
        self.assertEqual(_code(r, "c"), REJECTED_UNGROUNDED)

    def test_numeric_drift_50m_to_5m(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "$5M",
            "verbatim": "The Company shall pay a termination fee of $5M upon Change of Control."}])
        self.assertEqual(_code(r, "c"), REJECTED_NUMERIC_MISMATCH)

    def test_bare_value_drift(self):
        r = certify_external(_doc(self.FEE), [
            {"claim_id": "c", "field": "fee", "value": "$5,000,000"}])
        self.assertEqual(_code(r, "c"), REJECTED_NUMERIC_MISMATCH)

    def test_pct_drift(self):
        doc = _doc("Section 2 Royalty. Licensee shall pay a royalty of 5% of net sales.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "r", "value": "50%",
            "verbatim": "Licensee shall pay a royalty of 50% of net sales."}])
        self.assertEqual(_code(r, "c"), REJECTED_NUMERIC_MISMATCH)

    def test_duration_drift(self):
        doc = _doc("Section 3 Notice. Either party may terminate on thirty (30) days notice.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "n", "value": "90 days",
            "verbatim": "Either party may terminate on 90 days notice."}])
        self.assertEqual(_code(r, "c"), REJECTED_NUMERIC_MISMATCH)

    def test_currency_flip(self):
        doc = _doc("Section 4 Fee. The annual license fee totals USD 100 for the term.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "f", "value": "GBP 100",
            "verbatim": "The annual license fee totals GBP 100 for the term."}])
        self.assertEqual(_code(r, "c"), REJECTED_CURRENCY_MISMATCH)

    def test_symbol_currency_flip(self):
        doc = _doc("Section 4 Fee. The fee is $100.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "f", "value": "€100",
            "verbatim": "The fee is €100."}])
        self.assertEqual(_code(r, "c"), REJECTED_CURRENCY_MISMATCH)

    def test_negation_flip_shall(self):
        doc = _doc("Section 5 Assignment. Neither party shall assign without consent.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "a",
            "value": "Each party shall freely assign without any consent requirement at all",
            "verbatim": "Each party shall assign without consent."}])
        self.assertEqual(_code(r, "c"), REJECTED_NEGATION_FLIP)

    def test_negation_flip_neither_either(self):
        doc = _doc("Section 5 Assignment. Neither party may assign without consent.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "a",
            "value": "Either party may assign freely without any consent requirement at all",
            "verbatim": "Either party may assign without consent."}])
        self.assertEqual(_code(r, "c"), REJECTED_NEGATION_FLIP)

    def test_benign_qualifier_omission_not_negation_flip(self):
        src = ("The Company shall pay $50,000,000 upon Change of Control, "
               "without offset or deduction.")
        r = certify_external(_doc(f"Section 1 Fee. {src}"), [{
            "claim_id": "c", "field": "f",
            "value": "The Company shall pay $50,000,000 upon Change of Control",
            "verbatim": src}])
        self.assertNotEqual(_code(r, "c"), REJECTED_NEGATION_FLIP)

    def test_multiline_span_benign_qualifier_not_negation_flip(self):
        src = ("The Company shall pay $50,000,000 upon Change of Control, "
               "without offset or deduction.")
        multi = src.replace("upon Change", "upon\nChange")
        r = certify_external(_doc(f"Section 1 Fee. {multi}"), [{
            "claim_id": "c", "field": "f",
            "value": "The Company shall pay $50,000,000 upon Change of Control",
            "verbatim": src}])
        self.assertNotEqual(_code(r, "c"), REJECTED_NEGATION_FLIP)

    def test_shall_not_value_is_negation_flip(self):
        src = ("The Company shall pay $50,000,000 upon Change of Control, "
               "without offset or deduction.")
        r = certify_external(_doc(f"Section 1 Fee. {src}"), [{
            "claim_id": "c", "field": "f",
            "value": "The Company shall not pay $50,000,000 upon Change of Control",
            "verbatim": src}])
        self.assertEqual(_code(r, "c"), REJECTED_NEGATION_FLIP)

    def test_entity_hallucination_quoted(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee",
            "value": '"Acme Corporation" shall pay $50,000,000',
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), REJECTED_ENTITY_MISMATCH)

    def test_entity_hallucination_section(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "fee per Section 99 is $50,000,000",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), REJECTED_ENTITY_MISMATCH)

    def test_entity_hallucination_party(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "Party Z shall pay $50,000,000",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), REJECTED_ENTITY_MISMATCH)

    def test_entity_novel_bare_title_phrase_rejected(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "Blue Sky Holdings shall pay $50,000,000",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), REJECTED_ENTITY_MISMATCH)

    def test_entity_cross_boundary_phantom_not_rejected(self):
        # value + verbatim must not concatenate before entity extraction:
        # "Change of Control The Company" is a phantom, not a claimed entity.
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "f", "value": "Change of Control",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_entity_grounded_title_phrase_not_rejected(self):
        r = certify_external(_doc("This Agreement shall be governed by the laws of the State of Delaware."), [{
            "claim_id": "c", "field": "f", "value": "State of Delaware",
            "verbatim": "This Agreement shall be governed by the laws of the State of Delaware."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_entity_summary_phrase_from_source_words_not_rejected(self):
        doc = _doc("Section 5 Assignment. Neither party may assign this agreement without prior written consent of the other party.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "f", "value": "Prior Consent Required",
            "verbatim": "Neither party may assign this agreement without prior written consent of the other party."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_wrong_page_repair(self):
        doc = _paged("Cover page.", self.FEE)
        r = certify_external(doc, [{
            "claim_id": "c", "field": "fee", "value": "$50,000,000", "page_number": 1,
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)

    def test_wrong_doc_repair(self):
        a = _doc("Unrelated cover text.")
        b = _doc(self.FEE)
        r = certify_external([("a", a, "base"), ("b", b, "amend")], [{
            "claim_id": "c", "field": "fee", "value": "$50,000,000", "doc_id": "a",
            "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}])
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)

    def test_missing_quote_value_repair(self):
        r = certify_external(_doc(self.FEE), [
            {"claim_id": "c", "field": "fee", "value": "$50,000,000"}])
        # Value text itself grounds; quote repaired.
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)

    def test_ocr_homoglyph_quarantine(self):
        doc = _paged("The licensee sha11 pay the annual fee.", ocr_pages={1})
        r = certify_external(doc, [{
            "claim_id": "c", "field": "f", "value": "annual fee",
            "verbatim": "The licensee shall pay the annual fee."}])
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)
        ev = [x for x in r["results"] if x["claim_id"] == "c"][0]["evidence"]
        self.assertEqual(ev.get("repair"), "homoglyph_quarantine")

    def test_multi_span_one_bad_rejects(self):
        r = certify_external(_doc(self.FEE), [{
            "claim_id": "c", "field": "fee", "value": "$50,000,000",
            "verbatim": ["The Company shall pay a termination fee of $50,000,000 upon Change of Control.",
                         "The moon is made of green cheese."]}])
        self.assertEqual(_code(r, "c"), REJECTED_UNGROUNDED)


class TestParaphraseGuard(unittest.TestCase):
    def test_thirty_30_days_repairs(self):
        doc = _doc("Section 3 Notice. Either party may terminate on thirty (30) days written notice.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "n", "value": "30 days",
            "verbatim": "Either party may terminate on 30 days written notice."}])
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)

    def test_money_scale_paraphrase(self):
        doc = _doc("Section 1 Price. The purchase price is $50,000,000.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "p", "value": "$50M",
            "verbatim": "The purchase price is $50M."}])
        self.assertEqual(_code(r, "c"), CERTIFIED_WITH_REPAIR)

    def test_whitespace_case_paraphrase(self):
        doc = _doc("Section 1 Price.  The   purchase price is $10.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "p", "value": "$10",
            "verbatim": "the purchase price is $10."}])
        self.assertIn(_code(r, "c"), (VERIFIED, CERTIFIED_WITH_REPAIR))

    def test_paraphrase_never_repairs_numeric_drift(self):
        doc = _doc("Section 1 Price. The purchase price is $50,000,000.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "p", "value": "$5M",
            "verbatim": "The purchase price is $5M."}])
        self.assertEqual(_code(r, "c"), REJECTED_NUMERIC_MISMATCH)


class TestL2Composition(unittest.TestCase):
    def test_stale_override_rejected(self):
        doc = _paged(
            "Section 8 Termination Fee. The Company shall pay $1,000,000 upon termination.",
            "Section 88 Override. Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "fee", "value": "$1,000,000",
            "verbatim": "The Company shall pay $1,000,000 upon termination."}])
        self.assertEqual(_code(r, "c"), REJECTED_STALE_OVERRIDE)

    def test_override_aware_passes(self):
        doc = _paged(
            "Section 8 Termination Fee. The Company shall pay $1,000,000 upon termination.",
            "Section 88 Override. Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "fee", "value": "$5,000,000",
            "verbatim": "Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_unrelated_override_no_false_reject(self):
        doc = _paged(
            "Section 1 Rent. Tenant shall pay $1,000 monthly.",
            "Section 88 Override. Notwithstanding Section 8, the Company shall pay $5,000,000 upon termination.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "rent", "value": "$1,000",
            "verbatim": "Tenant shall pay $1,000 monthly."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_global_override_rejected(self):
        doc = _doc("Section 2 Term. The term is five years. "
                   "Notwithstanding anything to the contrary herein, the term shall be one year.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "t", "value": "five years",
            "verbatim": "The term is five years."}])
        self.assertEqual(_code(r, "c"), REJECTED_STALE_OVERRIDE)

    def test_subject_to_deferral_rejected(self):
        doc = _doc("Section 5 Assignment. Subject to Section 9, either party may assign. "
                   "Section 9 Consent. No assignment is permitted without board consent.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "a", "value": "Either party may assign freely",
            "verbatim": "either party may assign."}])
        self.assertEqual(_code(r, "c"), REJECTED_STALE_OVERRIDE)

    def test_deferral_aware_passes(self):
        doc = _doc("Section 5 Assignment. Subject to Section 9, either party may assign. "
                   "Section 9 Consent. No assignment is permitted without board consent.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "a", "value": "Assignment subject to board consent",
            "verbatim": "Subject to Section 9, either party may assign."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_amendment_replace_rejected(self):
        base = _doc("Section 4 Rent. Tenant shall pay monthly rent of $10,000.")
        amd = _doc("First Amendment. Section 4 of the Lease is hereby amended and restated: "
                   "Tenant shall pay monthly rent of $20,000.")
        r = certify_external([("lease", base, "base"), ("amd1", amd, "amendment")], [{
            "claim_id": "c", "field": "rent", "value": "$10,000",
            "verbatim": "Tenant shall pay monthly rent of $10,000."}])
        self.assertEqual(_code(r, "c"), REJECTED_SUPERSEDED_BY_AMENDMENT)

    def test_amendment_current_value_passes(self):
        base = _doc("Section 4 Rent. Tenant shall pay monthly rent of $10,000.")
        amd = _doc("First Amendment. Section 4 of the Lease is hereby amended and restated: "
                   "Tenant shall pay monthly rent of $20,000.")
        r = certify_external([("lease", base, "base"), ("amd1", amd, "amendment")], [{
            "claim_id": "c", "field": "rent", "value": "$20,000", "doc_id": "amd1",
            "verbatim": "Tenant shall pay monthly rent of $20,000."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_amendment_delete_rejected(self):
        base = _doc("Section 4 Rent. Tenant shall pay monthly rent of $10,000.")
        amd = _doc("Amendment No. 2. Section 4 is hereby deleted in its entirety.")
        r = certify_external([("lease", base, "base"), ("amd2", amd, "amendment")], [{
            "claim_id": "c", "field": "rent", "value": "$10,000",
            "verbatim": "Tenant shall pay monthly rent of $10,000."}])
        self.assertEqual(_code(r, "c"), REJECTED_SUPERSEDED_BY_AMENDMENT)

    def test_waiver_snapback_rejected(self):
        base = _doc("Section 6 Cap. The spending cap is $1,000,000.")
        waiver = _doc("Temporary Waiver. From January 1, 2025 through June 30, 2025, "
                      "the spending cap under Section 6 is waived and raised to $5,000,000.")
        r = certify_external([("base", base, "base"), ("waiver", waiver, "amendment")], [{
            "claim_id": "c", "field": "cap", "value": "$5,000,000", "doc_id": "waiver",
            "verbatim": "the spending cap under Section 6 is waived and raised to $5,000,000."}],
            predicate=_pred())
        self.assertEqual(_code(r, "c"), REJECTED_STALE_OVERRIDE)

    def test_waiver_inside_window_passes(self):
        base = _doc("Section 6 Cap. The spending cap is $1,000,000.")
        waiver = _doc("Temporary Waiver. From January 1, 2025 through June 30, 2025, "
                      "the spending cap under Section 6 is waived and raised to $5,000,000.")
        r = certify_external([("base", base, "base"), ("waiver", waiver, "amendment")], [{
            "claim_id": "c", "field": "cap", "value": "$5,000,000", "doc_id": "waiver",
            "verbatim": "the spending cap under Section 6 is waived and raised to $5,000,000."}],
            predicate=_pred(as_of_date="2025-03-01"))
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_struck_citation_rejected(self):
        doc = _doc("Section 2 Term. The term shall be five years.",
                   struck_spans=[{"page_number": 1, "text": "The term shall be five years."}])
        r = certify_external(doc, [{
            "claim_id": "c", "field": "t", "value": "five years",
            "verbatim": "The term shall be five years."}])
        self.assertEqual(_code(r, "c"), REJECTED_STRUCK_TEXT)

    def test_bare_value_on_struck_span_rejected(self):
        doc = _doc("Section 2 Term. The term shall be five years.",
                   struck_spans=[{"page_number": 1, "text": "five years"}])
        r = certify_external(doc, [{
            "claim_id": "c", "field": "t", "value": "five years"}])
        self.assertEqual(_code(r, "c"), REJECTED_STRUCK_TEXT)

    def test_struck_clean_duplicate_passes(self):
        doc = _paged("Section 2 Term. The term shall be five years.",
                     "Section 2 Term. The term shall be five years.",
                     struck_spans=[{"page_number": 1, "text": "The term shall be five years."}])
        r = certify_external(doc, [{
            "claim_id": "c", "field": "t", "value": "five years", "page_number": 2,
            "verbatim": "The term shall be five years."}])
        self.assertEqual(_code(r, "c"), VERIFIED)


class TestL3Completeness(unittest.TestCase):
    DOC = "Section 1 Rent. Tenant shall pay $1,000 monthly."

    def test_bare_none_escalated(self):
        r = certify_external(_doc(self.DOC), [{"claim_id": "c", "value": None}])
        self.assertEqual(_code(r, "c"), UNCERTIFIED_ABSENCE_CLAIM)
        self.assertFalse(r["ok"])

    def test_bare_no_strings_escalated(self):
        for v in ("No", "null", "absent", "not found", "N/A"):
            r = certify_external(_doc(self.DOC), [{"claim_id": "c", "value": v}])
            self.assertEqual(_code(r, "c"), UNCERTIFIED_ABSENCE_CLAIM, msg=v)

    def test_kind_absence_escalated(self):
        r = certify_external(_doc(self.DOC), [{"claim_id": "c", "kind": "absence"}])
        self.assertEqual(_code(r, "c"), UNCERTIFIED_ABSENCE_CLAIM)

    def test_grounded_no_answer_verified(self):
        doc = _doc("Section 5 Assignment. Neither party may assign without consent.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "a", "value": "No",
            "verbatim": "Neither party may assign without consent."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_no_with_fake_quote_rejected(self):
        r = certify_external(_doc(self.DOC), [{
            "claim_id": "c", "field": "a", "value": "No",
            "verbatim": "The moon is made of green cheese."}])
        self.assertEqual(_code(r, "c"), REJECTED_UNGROUNDED)

    def test_evidence_backed_absence_certified(self):
        r = certify_external(
            _doc(self.DOC), [{"claim_id": "c", "value": None}],
            absence_evidence={"coverage_ratio": 1.0, "holes": [], "residual_cleared": True})
        self.assertEqual(_code(r, "c"), ABSENT_CERTIFIED)
        self.assertTrue(r["ok"])

    def test_evidence_with_holes_fails_closed(self):
        doc = _doc(self.DOC, low_quality_scan_pages=[1])
        r = certify_external(
            doc, [{"claim_id": "c", "value": None}],
            absence_evidence={"coverage_ratio": 1.0, "holes": [], "residual_cleared": True})
        self.assertEqual(_code(r, "c"), UNCERTIFIED_LOW_QUALITY_SCAN)

    def test_visual_gap_downgrade(self):
        doc = _doc(self.DOC, uninspected_visual_pages=[1])
        r = certify_external(doc, [{"claim_id": "c", "value": None}])
        self.assertEqual(_code(r, "c"), UNCERTIFIED_VISUAL_GAP)

    def test_external_gap_downgrade(self):
        doc = _doc("Section 1 Pricing. See Exhibit C for detailed pricing.")
        r = certify_external(doc, [{"claim_id": "c", "value": None}])
        self.assertEqual(_code(r, "c"), UNCERTIFIED_EXTERNAL_GAP)

    def test_positive_survives_gaps(self):
        doc = _doc("Section 1 Pricing. See Exhibit C for detailed pricing.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "p", "value": "See Exhibit C for detailed pricing",
            "verbatim": "See Exhibit C for detailed pricing."}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_unique_mode_with_holes_needs_review(self):
        doc = _doc(self.DOC, low_quality_scan_pages=[1])
        r = certify_external(doc, [{
            "claim_id": "c", "field": "rent", "value": "$1,000",
            "verbatim": "Tenant shall pay $1,000 monthly."}],
            predicate=_pred(polarity_mode="unique"))
        self.assertEqual(_code(r, "c"), UNCERTIFIED_COMPLETENESS_GAP)

    def test_enumeration_mode_clean_passes(self):
        r = certify_external(_doc(self.DOC), [{
            "claim_id": "c", "field": "rent", "value": "$1,000",
            "verbatim": "Tenant shall pay $1,000 monthly."}],
            predicate=_pred(polarity_mode="enumeration"))
        self.assertEqual(_code(r, "c"), VERIFIED)


class TestL3Arithmetic(unittest.TestCase):
    DOC = "Section 1 Ledger. Total revenue was $10,000 and costs were $4,000. Ledger total is $14,000."

    def _schema(self, **over):
        base = {"schema_version": "2.0", "domain_id": "t",
                "fields": [{"name": "a", "type": "money"}, {"name": "b", "type": "money"}]}
        base.update(over)
        return base

    def test_threshold_ast_pass(self):
        doc = _doc("Section 1 Fees. The share purchase price is $50,000,000.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "amount", "value": "$50,000,000",
            "verbatim": "The share purchase price is $50,000,000."}],
            predicate=_pred(threshold_ast={"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}))
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_threshold_ast_violation(self):
        doc = _doc("Section 1 Ledger. Total revenue was $10,000 and costs were $4,000.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "amount", "value": "$4,000",
            "verbatim": "costs were $4,000."}],
            predicate=_pred(threshold_ast={"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}))
        self.assertEqual(_code(r, "c"), REJECTED_ARITHMETIC_VIOLATION)

    def test_threshold_ast_currency_mismatch_fails_closed(self):
        doc = _doc("Section 1 Fees. The price is EUR 100.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "amount", "value": "EUR 100",
            "verbatim": "The price is EUR 100."}],
            predicate=_pred(threshold_ast={"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}))
        self.assertEqual(_code(r, "c"), REJECTED_ARITHMETIC_VIOLATION)

    def test_threshold_ast_multi_field_per_field_binding(self):
        ast = {"op": "and", "args": [
            {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]},
            {"op": "gt", "args": [{"field": "pct"}, {"const": "10%"}]}]}
        claims = [
            {"claim_id": "a", "field": "amount", "value": "$50,000,000",
             "verbatim": "Amount is $50,000,000"},
            {"claim_id": "p", "field": "pct", "value": "5%",
             "verbatim": "rate is 5%."}]
        r = certify_external(_doc("Section 1. Amount is $50,000,000 and rate is 5%."), claims,
                             predicate=_pred(threshold_ast=ast))
        self.assertEqual(_code(r, "a"), REJECTED_ARITHMETIC_VIOLATION)
        self.assertEqual(_code(r, "p"), REJECTED_ARITHMETIC_VIOLATION)
        claims[1] = {**claims[1], "value": "15%", "verbatim": "rate is 15%."}
        r = certify_external(_doc("Section 1. Amount is $50,000,000 and rate is 15%."), claims,
                             predicate=_pred(threshold_ast=ast))
        self.assertEqual(_code(r, "a"), VERIFIED)
        self.assertEqual(_code(r, "p"), VERIFIED)

    def test_invariant_order_pass(self):
        doc = _doc("Section 1 Vals. Tee is $5 and bee is $10.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$5", "verbatim": "Tee is $5"},
            {"claim_id": "b", "field": "b", "value": "$10", "verbatim": "bee is $10"}],
            schema=self._schema(invariants=[["le", "a", "b"]]))
        self.assertEqual(_code(r, "a"), VERIFIED)
        self.assertEqual(_code(r, "b"), VERIFIED)

    def test_invariant_order_violation(self):
        doc = _doc("Section 1 Vals. Tee is $10 and bee is $5.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
            {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"}],
            schema=self._schema(invariants=[["le", "a", "b"]]))
        self.assertEqual(_code(r, "a"), REJECTED_ARITHMETIC_VIOLATION)
        self.assertEqual(_code(r, "b"), REJECTED_ARITHMETIC_VIOLATION)

    def test_invariant_sum_eq_violation(self):
        schema = {"schema_version": "2.0", "domain_id": "t",
                  "fields": [{"name": "a", "type": "money"}, {"name": "b", "type": "money"},
                             {"name": "total", "type": "money"}],
                  "invariants": [[["sum_eq", ["a", "b"], "total"]][0]]}
        doc = _doc("Section 1 Vals. Tee is $10 and bee is $5 with total $16.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
            {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
            {"claim_id": "t", "field": "total", "value": "$16", "verbatim": "total $16"}],
            schema=schema)
        self.assertEqual(_code(r, "t"), REJECTED_ARITHMETIC_VIOLATION)

    def test_derived_mismatch(self):
        schema = {"schema_version": "2.0", "domain_id": "t",
                  "fields": [{"name": "a", "type": "money"}, {"name": "b", "type": "money"}],
                  "derived_fields": [{"name": "total", "type": "money",
                                      "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}}]}
        doc = _doc("Section 1 Vals. Tee is $10 and bee is $5 with total $16.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
            {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
            {"claim_id": "t", "field": "total", "value": "$16", "verbatim": "total $16"}],
            schema=schema)
        self.assertEqual(_code(r, "t"), REJECTED_ARITHMETIC_VIOLATION)

    def test_table_check_pass(self):
        r = certify_external(_doc(self.DOC), [{
            "claim_id": "c", "field": "x", "value": "ledger",
            "verbatim": "Total revenue was $10,000 and costs were $4,000.",
            "table_check": {"cells": ["$10,000", "$4,000"], "total": "$14,000"}}])
        self.assertEqual(_code(r, "c"), VERIFIED)

    def test_table_check_broken(self):
        r = certify_external(_doc(self.DOC), [{
            "claim_id": "c", "field": "x", "value": "ledger",
            "verbatim": "Total revenue was $10,000 and costs were $4,000.",
            "table_check": {"cells": ["$10,000", "$4,000"], "total": "$15,000"}}])
        self.assertEqual(_code(r, "c"), REJECTED_ARITHMETIC_VIOLATION)

    def test_table_check_fabricated_cells_rejected(self):
        # Self-consistent but invented: sums correctly, appears nowhere in corpus.
        r = certify_external(_doc(self.DOC), [{
            "claim_id": "c", "field": "x", "value": "ledger",
            "verbatim": "Total revenue was $10,000 and costs were $4,000.",
            "table_check": {"cells": ["$99,000", "$1,000"], "total": "$100,000"}}])
        self.assertEqual(_code(r, "c"), REJECTED_ARITHMETIC_VIOLATION)

    def test_table_check_total_absent_from_corpus_rejected(self):
        doc = _doc("Section 1 Ledger. Revenue was $10,000 and costs were $4,000.")
        r = certify_external(doc, [{
            "claim_id": "c", "field": "x", "value": "ledger",
            "verbatim": "Revenue was $10,000 and costs were $4,000.",
            "table_check": {"cells": ["$10,000", "$4,000"], "total": "$14,000"}}])
        self.assertEqual(_code(r, "c"), REJECTED_ARITHMETIC_VIOLATION)

    def test_expr_payload_pass(self):
        doc = _doc("Section 1 Vals. Tee is $10 and bee is $5.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
            {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
            {"claim_id": "e", "field": "e", "value": "sum", "verbatim": "Tee is $10",
             "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}, "expected": 15}])
        self.assertEqual(_code(r, "e"), VERIFIED)

    def test_expr_payload_mismatch(self):
        doc = _doc("Section 1 Vals. Tee is $10 and bee is $5.")
        r = certify_external(doc, [
            {"claim_id": "a", "field": "a", "value": "$10", "verbatim": "Tee is $10"},
            {"claim_id": "b", "field": "b", "value": "$5", "verbatim": "bee is $5"},
            {"claim_id": "e", "field": "e", "value": "sum", "verbatim": "Tee is $10",
             "expr": {"op": "add", "args": [{"field": "a"}, {"field": "b"}]}, "expected": 16}])
        self.assertEqual(_code(r, "e"), REJECTED_ARITHMETIC_VIOLATION)


class TestEnvelope(unittest.TestCase):
    DOC = "Section 1 Rent. Tenant shall pay $1,000 monthly."

    def test_predicate_underspec_fail_closed(self):
        r = certify_external(_doc(self.DOC), [{"claim_id": "c", "value": "$1,000"}],
                             predicate=_pred(statement="any bad clauses?"))
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], PREDICATE_UNDERSPECIFIED)
        self.assertEqual(r["results"], [])

    def test_invalid_corpus(self):
        r = certify_external([], [{"claim_id": "c", "value": "x"}])
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "INVALID_CORPUS")

    def test_invalid_schema(self):
        r = certify_external(_doc(self.DOC), [{"claim_id": "c", "value": "x"}],
                             schema={"bogus": True})
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "SCHEMA_INVALID")

    def test_corpus_forms_accepted(self):
        claim = {"claim_id": "c", "field": "rent", "value": "$1,000",
                 "verbatim": "Tenant shall pay $1,000 monthly."}
        doc = _doc(self.DOC)
        for docs in (doc, [doc], {"d0": doc}, [("d0", doc, "base")],
                     [{"doc_id": "d0", "doc": doc, "role": "base"}]):
            r = certify_external(docs, [dict(claim)])
            self.assertEqual(_code(r, "c"), VERIFIED, msg=type(docs).__name__)

    def test_summary_counts(self):
        doc = _doc(self.DOC)
        r = certify_external(doc, [
            {"claim_id": "v", "field": "rent", "value": "$1,000",
             "verbatim": "Tenant shall pay $1,000 monthly."},
            {"claim_id": "h", "field": "x", "value": "y",
             "verbatim": "The moon is made of green cheese."},
            {"claim_id": "n", "value": None}])
        self.assertEqual(r["summary"]["total"], 3)
        self.assertEqual(r["summary"]["verified"], 1)
        self.assertEqual(r["summary"]["rejected"], 1)
        self.assertEqual(r["summary"]["needs_review"], 1)
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "HAS_REJECTIONS")

    def test_perf_budget(self):
        doc = _doc(self.DOC)
        claims = [{"claim_id": f"c{i}", "field": "rent", "value": "$1,000",
                   "verbatim": "Tenant shall pay $1,000 monthly."} for i in range(5)]
        r = certify_external(doc, claims)
        self.assertLess(r["wall_ms"], 30.0 * len(doc.pages) + 500.0)
        self.assertEqual(r["cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
