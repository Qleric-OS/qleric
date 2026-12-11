"""Hermetic $0 tests for Leg 34 Slice 34.2: deterministic risk-surface
partitioner + ExclusionWitness emitter (``qleric/certify/eliminate.py``).

Covers the 4-way classification (OPERATIVE_POSITIVE / RULED_OUT_WITNESS /
UNCERTIFIED_HOLE / RESIDUAL_BOUNDARY), every witness reason, hole forcing
ABSENT_CONDITIONAL, residual-queue exactness, witness determinism, and
reader plug-in conformance.
"""
from __future__ import annotations

import json
import unittest

from qleric.certify.eliminate import (
    BELOW_AST_THRESHOLD,
    CLASSIFICATIONS,
    LOW_QUALITY_SCAN,
    NON_CANDIDATE,
    NON_MATCHING_DEFINED_TERM_DEF,
    OPERATIVE_POSITIVE,
    OUT_OF_PARTY_SCOPE,
    RESIDUAL_BOUNDARY,
    RULED_OUT_WITNESS,
    STRUCK_THROUGH,
    SUPERSEDED_BY_AMENDMENT,
    UNCERTIFIED_HOLE,
    UNINSPECTED_VISUAL_REGION,
    UNRESOLVED_EXTERNAL_REF,
    WAIVER_INACTIVE_ON_DATE,
    WAIVED_ON_DATE,
    partition_corpus,
)
from qleric.certify.readers import PredicateMatch
from qleric.documents import Document, Page, Table


def _doc(text: str, **meta) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)], meta=dict(meta))


def _paged(*texts: str, **meta) -> Document:
    return Document(format="TXT",
                    pages=[Page(number=i + 1, text=t) for i, t in enumerate(texts)],
                    meta=dict(meta))


def _pred(**over) -> dict:
    base = {
        "predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
    }
    base.update(over)
    return base


OPERATIVE_TEXT = ("Section 8 Fee. The Company shall not restrict assignment upon "
                  "Change of Control above the threshold.")


def _unit(result, *, kind="page", page=1, doc_id=None):
    hits = [u for u in result.units
            if u.unit.kind == kind and u.unit.page_number == page
            and (doc_id is None or u.unit.doc_id == doc_id)]
    assert hits, f"no {kind} unit on page {page}: {[u.unit.unit_id for u in result.units]}"
    return hits[0]


class TestOperativeAndResidual(unittest.TestCase):
    def test_operative_positive(self):
        r = partition_corpus(_doc(OPERATIVE_TEXT), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, OPERATIVE_POSITIVE)
        self.assertEqual(u.reason, "")
        self.assertEqual(r.witnesses, [])
        self.assertEqual(r.absence_disposition, "PRESENT")

    def test_residual_boundary_and_exact_queue(self):
        r = partition_corpus(
            _doc("Section 3 Notes. Assignment paperwork restricts filing upon a "
                 "change of control form."), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, RESIDUAL_BOUNDARY)
        self.assertEqual([q.unit.unit_id for q in r.residual_queue], [u.unit.unit_id])
        self.assertEqual(r.absence_disposition, "ABSENT_PENDING_RESIDUAL_AUDIT")

    def test_present_with_holes(self):
        r = partition_corpus(
            _paged(OPERATIVE_TEXT, "irrelevant boilerplate", low_quality_scan_pages=[2]),
            _pred())
        self.assertEqual(r.counts[OPERATIVE_POSITIVE] >= 1, True)
        self.assertEqual(r.absence_disposition, "PRESENT_WITH_HOLES")

    def test_boilerplate_non_candidate_complete_partition(self):
        r = partition_corpus(_doc("This page intentionally left blank."), _pred())
        self.assertEqual(_unit(r).classification, NON_CANDIDATE)
        self.assertEqual(sum(r.counts.values()), len(r.units))
        self.assertEqual(set(r.counts), set(CLASSIFICATIONS))

    def test_result_json_serializable_and_deterministic(self):
        doc = _doc(OPERATIVE_TEXT)
        r1 = partition_corpus(doc, _pred())
        r2 = partition_corpus(doc, _pred())
        self.assertEqual(r1.to_dict(), r2.to_dict())
        json.dumps(r1.to_dict())  # must not raise


class TestRuledOutWitnesses(unittest.TestCase):
    def test_struck_through_clean_duplicate_survives(self):
        doc = _paged(
            "Section 2 Term. The Company restriction upon assignment and Change of "
            "Control is struck here.",
            "Section 2 Term. The Company restriction upon assignment and Change of "
            "Control is struck here.",
            struck_spans=[{"page_number": 1,
                           "text": "The Company restriction upon assignment and "
                                   "Change of Control is struck here."}])
        r = partition_corpus(doc, _pred())
        self.assertEqual(_unit(r, page=1).classification, RULED_OUT_WITNESS)
        self.assertEqual(_unit(r, page=1).reason, STRUCK_THROUGH)
        self.assertEqual(_unit(r, page=2).classification, OPERATIVE_POSITIVE)
        self.assertEqual(len(r.witnesses), 1)
        w = r.witnesses[0]
        self.assertEqual(w.reason, STRUCK_THROUGH)
        self.assertEqual(w.unit_id, "page:1")
        again = partition_corpus(doc, _pred())
        self.assertEqual([x.to_dict() for x in r.witnesses],
                         [x.to_dict() for x in again.witnesses])  # replayable

    def test_superseded_by_amendment_delete_patch(self):
        spec = {"predicate_id": "p2",
                "statement": "Tenant shall pay monthly rent of the amount stated as of the cutoff date",
                "polarity_mode": "unique",
                "target_entities": ["Tenant"],
                "deontic_scope": ["pay"],
                "as_of_date": "2026-06-30"}
        docs = [("lease", _doc("Section 4 Rent. Tenant shall pay monthly rent of $10,000."), "base"),
                ("amd2", _doc("Amendment No. 2. Section 4 is hereby deleted in its entirety."),
                 "amendment")]
        r = partition_corpus(docs, spec)
        u = _unit(r, doc_id="lease")
        self.assertEqual(u.classification, RULED_OUT_WITNESS)
        self.assertEqual(u.reason, SUPERSEDED_BY_AMENDMENT)
        w = [w for w in r.witnesses if w.doc_id == "lease"][0]
        self.assertEqual(w.evidence["via_doc_id"], "amd2")
        self.assertEqual(w.evidence["op"], "delete")

    def test_waiver_inactive_on_date(self):
        r = partition_corpus(
            _doc("Temporary Waiver. From January 1, 2025 through June 30, 2025, the Company "
                 "spending cap under Section 6 is waived and raised to $5,000,000. "
                 "This restriction applies upon assignment."), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, RULED_OUT_WITNESS)
        self.assertEqual(u.reason, WAIVER_INACTIVE_ON_DATE)
        self.assertLess(r.witnesses[0].evidence["valid_to"], "2026-06-30")

    def test_below_ast_threshold_and_above_control(self):
        spec = _pred(threshold_ast={"op": "gt",
                                     "args": [{"field": "amount"}, {"const": "$5M"}]})
        below = partition_corpus(
            _doc("Section 6 Cap. The Company restriction applies to a fee amount of "
                 "$4,000 upon assignment and Change of Control."), spec)
        self.assertEqual(_unit(below).reason, BELOW_AST_THRESHOLD)
        above = partition_corpus(
            _doc("Section 6 Cap. The Company restriction applies to a fee amount of "
                 "$50,000,000 upon assignment and Change of Control."), spec)
        self.assertEqual(_unit(above).classification, OPERATIVE_POSITIVE)

    def test_out_of_party_scope(self):
        r = partition_corpus(
            _doc('Section 5 Assignment. The licensee ("Vendor") shall not restrict '
                 'assignment upon a Change of Control.'), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, RULED_OUT_WITNESS)
        self.assertEqual(u.reason, OUT_OF_PARTY_SCOPE)
        self.assertIn("Vendor", r.witnesses[0].evidence["found_entities"])

    def test_non_matching_defined_term_def(self):
        doc = _paged(
            'Section 1 Definitions.\n"Affiliate Transaction" means a purchase from '
            'a subsidiary firm.\n',
            "Section 9 Reporting.\nAffiliate Transaction reporting restriction "
            "applies to subsidiary purchases and assignment filings.\n")
        r = partition_corpus(doc, _pred())
        u = _unit(r, page=2)
        self.assertEqual(u.classification, RULED_OUT_WITNESS)
        self.assertEqual(u.reason, NON_MATCHING_DEFINED_TERM_DEF)
        w = [w for w in r.witnesses if w.reason == NON_MATCHING_DEFINED_TERM_DEF][0]
        self.assertEqual(w.evidence["term"], "Affiliate Transaction")
        self.assertEqual(w.evidence["definition_page"], 1)


class TestHoles(unittest.TestCase):
    def test_low_quality_scan_hole_forces_conditional(self):
        r = partition_corpus(_doc(OPERATIVE_TEXT, low_quality_scan_pages=[1]), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, UNCERTIFIED_HOLE)
        self.assertEqual(u.reason, LOW_QUALITY_SCAN)
        self.assertEqual(r.absence_disposition, "ABSENT_CONDITIONAL")

    def test_uninspected_visual_region_hole_inspected_survives(self):
        doc = _doc(OPERATIVE_TEXT, visual_regions=[
            {"page_number": 1, "region_id": "fig1", "kind": "chart"},
            {"page_number": 1, "region_id": "fig2", "kind": "chart",
             "inspected": True, "text": "chart legend"},
        ])
        r = partition_corpus(doc, _pred())
        holes = {u.unit.unit_id: u for u in r.holes}
        self.assertEqual(holes["fig1"].reason, UNINSPECTED_VISUAL_REGION)
        self.assertNotIn("fig2", holes)
        self.assertEqual(r.absence_disposition, "PRESENT_WITH_HOLES")

    def test_unresolved_external_ref_hole(self):
        r = partition_corpus(
            _doc("Section 1 Pricing. See Exhibit C for detailed pricing. The Company "
                 "restriction upon assignment and Change of Control applies."), _pred())
        u = _unit(r)
        self.assertEqual(u.classification, UNCERTIFIED_HOLE)
        self.assertEqual(u.reason, UNRESOLVED_EXTERNAL_REF)
        self.assertEqual(u.evidence["ref"], "Exhibit C")


class TestPlugInReader(unittest.TestCase):
    def test_custom_unit_reader(self):
        class _EagerReader:
            def read(self, unit, spec):
                return PredicateMatch(salience=1.0, entity_hits=tuple(spec.target_entities))

        r = partition_corpus(_doc("irrelevant boilerplate"), _pred(), reader=_EagerReader())
        self.assertEqual(_unit(r).classification, OPERATIVE_POSITIVE)


class TestPlugInCorpusReaders(unittest.TestCase):
    def _alias_doc(self):
        return _paged(
            '1. Definitions.\n"Trigger Event" means a Change of Control.\n',
            "2. Restriction.\nUpon a Trigger Event, the Company shall not assign without consent.\n")

    def test_alias_reader_promotes_aliased_clause(self):
        from qleric.certify.readers import AliasGraphReader
        spec = _pred(target_entities=["Change of Control"])
        wired = partition_corpus([("d1", self._alias_doc())], spec, readers=[AliasGraphReader()])
        u = _unit(wired, page=2)
        self.assertEqual(u.classification, OPERATIVE_POSITIVE)
        self.assertTrue(u.evidence.get("reader_hits"))
        self.assertTrue(any(h["reason"].startswith("alias cite")
                            for h in u.evidence["reader_hits"]))
        # Safe by default: readers=None defaults to AliasGraphReader closure.
        defaulted = partition_corpus([("d1", self._alias_doc())], spec)
        self.assertEqual(_unit(defaulted, page=2).classification, OPERATIVE_POSITIVE)
        self.assertTrue(_unit(defaulted, page=2).evidence.get("reader_hits"))
        # Explicit readers=() disables alias closure entirely.
        unwired = partition_corpus([("d1", self._alias_doc())], spec, readers=())
        self.assertNotEqual(_unit(unwired, page=2).classification, OPERATIVE_POSITIVE)

    def test_reverse_alias_safe_by_default(self):
        doc = _paged('1. Definitions.\n"Merger" means a Trigger Event.\n',
                     "2. Restriction.\nUpon a Merger, the Company shall not assign without consent.\n")
        spec = _pred(target_entities=["Trigger Event"])
        hit = partition_corpus([("d1", doc)], spec)
        self.assertEqual(_unit(hit, page=2).classification, OPERATIVE_POSITIVE)
        miss = partition_corpus([("d1", doc)], spec, readers=())
        self.assertNotEqual(_unit(miss, page=2).classification, OPERATIVE_POSITIVE)

    def test_alias_only_without_deontic_or_content_not_operative(self):
        # Alias cite alone (no restriction/deontic stem, no statement
        # content stem) must not promote to OPERATIVE_POSITIVE.
        doc = _paged(
            '1. Definitions.\n"Trigger Event" means a Change of Control.\n',
            "2. Notes.\nUpon a Trigger Event, the parties met socially.\n")
        spec = _pred(target_entities=["Change of Control"])
        r = partition_corpus([("d1", doc)], spec)
        u = _unit(r, page=2)
        self.assertNotEqual(u.classification, OPERATIVE_POSITIVE)
        self.assertEqual(u.classification, RESIDUAL_BOUNDARY)

    def test_table_reader_hit_recorded_on_table_unit(self):
        from qleric.certify.readers import StructuralTableVisualReader
        doc = Document(format="TXT", pages=[Page(number=1, text="Schedule 1.")],
                       tables=[Table(page_number=1, headers=["Item"],
                                     rows=[["Company restriction fee"]])])
        r = partition_corpus([("d1", doc)], _pred(), readers=[StructuralTableVisualReader()])
        t = _unit(r, kind="table", page=1)
        self.assertTrue(t.evidence.get("reader_hits"))


class TestWaiverSnapBackAndStruckSection(unittest.TestCase):
    BASE = ("Section 6 Cap. The Company spending cap restriction upon assignment "
            "is $10,000,000.")
    WAIVER_DEL = ("Temporary Waiver. From January 1, 2025 through June 30, 2025, "
                  "Section 6 is hereby deleted in its entirety and the Company "
                  "spending cap restriction upon assignment is waived and raised "
                  "to $20,000,000.")
    WAIVER_RAISE = ("Temporary Waiver. From January 1, 2025 through June 30, 2025, "
                    "the Company spending cap restriction under Section 6 is waived "
                    "and raised to $20,000,000 upon assignment.")

    def _docs(self, waiver):
        return [("base", _doc(self.BASE), "base"), ("waiver", _doc(waiver), "amendment")]

    def test_lapsed_waiver_delete_snaps_back(self):
        r = partition_corpus(self._docs(self.WAIVER_DEL), _pred(as_of_date="2026-06-30"))
        self.assertEqual(_unit(r, doc_id="base").classification, OPERATIVE_POSITIVE)
        self.assertEqual(_unit(r, doc_id="waiver").reason, WAIVER_INACTIVE_ON_DATE)

    def test_active_waiver_delete_suppresses_base(self):
        r = partition_corpus(self._docs(self.WAIVER_DEL), _pred(as_of_date="2025-03-01"))
        self.assertEqual(_unit(r, doc_id="base").classification, RULED_OUT_WITNESS)
        self.assertEqual(_unit(r, doc_id="base").reason, SUPERSEDED_BY_AMENDMENT)

    def test_active_waiver_raised_to_suppresses_base(self):
        r = partition_corpus(self._docs(self.WAIVER_RAISE), _pred(as_of_date="2025-03-01"))
        self.assertEqual(_unit(r, doc_id="base").classification, RULED_OUT_WITNESS)
        self.assertEqual(_unit(r, doc_id="base").reason, WAIVED_ON_DATE)
        w = [w for w in r.witnesses if w.reason == WAIVED_ON_DATE][0]
        self.assertEqual(w.evidence["via_doc_id"], "waiver")
        self.assertEqual(w.evidence["valid_to"], "2025-06-30")

    def test_lapsed_waiver_raised_to_snaps_back(self):
        r = partition_corpus(self._docs(self.WAIVER_RAISE), _pred(as_of_date="2026-06-30"))
        self.assertEqual(_unit(r, doc_id="base").classification, OPERATIVE_POSITIVE)

    def test_struck_section_unit_does_not_escape(self):
        sent = ("The Company restriction upon assignment and Change of Control "
                "is struck here.")
        doc = _paged(f"Section 2 Term.\n{sent}\n", f"Section 2 Term.\n{sent}\n",
                     struck_spans=[{"page_number": 1, "text": sent}])
        r = partition_corpus(doc, _pred())
        sec1 = _unit(r, kind="section", page=1)
        self.assertEqual(sec1.classification, RULED_OUT_WITNESS)
        self.assertEqual(sec1.reason, STRUCK_THROUGH)
        self.assertEqual(_unit(r, kind="section", page=2).classification, OPERATIVE_POSITIVE)


class TestZeroSilentPruning(unittest.TestCase):
    def _struck_doc(self):
        sent = ("The Company restriction upon assignment and Change of Control "
                "is struck here.")
        return _paged(f"Section 2 Term.\n{sent}\n", f"Section 2 Term.\n{sent}\n",
                      struck_spans=[{"page_number": 1, "text": sent}])

    def test_digest_stable_and_spec_bound(self):
        doc = self._struck_doc()
        r1 = partition_corpus(doc, _pred())
        r2 = partition_corpus(doc, _pred())
        self.assertEqual(r1.partition_sha256, r2.partition_sha256)
        self.assertEqual(len(r1.partition_sha256), 64)
        r3 = partition_corpus(doc, _pred(predicate_id="other"))
        self.assertNotEqual(r1.partition_sha256, r3.partition_sha256)
        self.assertIn("partition_sha256", r1.to_dict())
        self.assertIn("shrinkage_ratio", r1.to_dict())

    def test_verify_ok_fresh_and_with_readers(self):
        from qleric.certify.eliminate import verify_partition
        from qleric.certify.readers import AliasGraphReader
        doc = self._struck_doc()
        r = partition_corpus(doc, _pred())
        self.assertGreater(len(r.witnesses), 0)
        v = verify_partition(r, doc, _pred())
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["checked_witnesses"], len(r.witnesses))
        adoc = _paged('1. Definitions.\n"Trigger Event" means a Change of Control.\n',
                      "2. Restriction.\nUpon a Trigger Event, the Company shall not "
                      "assign without consent.\n")
        spec = _pred(target_entities=["Change of Control"])
        ar = partition_corpus([("d1", adoc)], spec, readers=[AliasGraphReader()])
        self.assertTrue(verify_partition(ar, [("d1", adoc)], spec,
                                         readers=[AliasGraphReader()])["ok"])

    def test_verify_rejects_deleted_witness(self):
        from qleric.certify.eliminate import verify_partition
        doc = self._struck_doc()
        r = partition_corpus(doc, _pred())
        r.witnesses = r.witnesses[:-1]
        self.assertFalse(verify_partition(r, doc, _pred())["ok"])

    def test_verify_rejects_altered_witness_evidence(self):
        from qleric.certify.eliminate import verify_partition
        doc = self._struck_doc()
        r = partition_corpus(doc, _pred())
        r.witnesses[0].evidence["tampered"] = "x"
        self.assertFalse(verify_partition(r, doc, _pred())["ok"])

    def test_verify_rejects_flipped_classification_and_digest(self):
        import dataclasses
        from qleric.certify.eliminate import verify_partition
        doc = self._struck_doc()
        r = partition_corpus(doc, _pred())
        idx = next(i for i, u in enumerate(r.units)
                   if u.classification == OPERATIVE_POSITIVE)
        r.units[idx] = dataclasses.replace(r.units[idx], classification=NON_CANDIDATE)
        self.assertFalse(verify_partition(r, doc, _pred())["ok"])
        r2 = partition_corpus(doc, _pred())
        r2.partition_sha256 = "0" * 64
        self.assertFalse(verify_partition(r2, doc, _pred())["ok"])

    def test_verify_accepts_serialized_dict(self):
        from qleric.certify.eliminate import verify_partition
        doc = self._struck_doc()
        r = partition_corpus(doc, _pred())
        blob = json.loads(json.dumps(r.to_dict()))
        v = verify_partition(blob, doc, _pred())
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["checked_witnesses"], len(r.witnesses))

    def test_verify_rejects_tampered_dict(self):
        from qleric.certify.eliminate import verify_partition
        doc = self._struck_doc()
        blob = json.loads(json.dumps(partition_corpus(doc, _pred()).to_dict()))
        blob["witnesses"] = blob["witnesses"][:-1]
        self.assertFalse(verify_partition(blob, doc, _pred())["ok"])
        blob2 = json.loads(json.dumps(partition_corpus(doc, _pred()).to_dict()))
        blob2["units"][0]["classification"] = "OPERATIVE_POSITIVE"
        self.assertFalse(verify_partition(blob2, doc, _pred())["ok"])

    def test_shrinkage_pages_only_no_double_count(self):
        from qleric.certify.eliminate import (PartitionResult, PartitionedUnit,
                                              RESIDUAL_BOUNDARY, UNCERTIFIED_HOLE)
        from qleric.certify.readers import CorpusUnit

        def page_unit(i, text, cls):
            return PartitionedUnit(CorpusUnit("d", "page", f"page:{i}", i, text), cls)

        units = [page_unit(i, "x" * 1000, NON_CANDIDATE) for i in range(1, 10)]
        units.append(page_unit(10, "y" * 100, RESIDUAL_BOUNDARY))
        units.append(PartitionedUnit(  # child section overlapping page 10: excluded
            CorpusUnit("d", "section", "s10", 10, "y" * 100), RESIDUAL_BOUNDARY))
        units.append(page_unit(11, "z" * 500, UNCERTIFIED_HOLE))  # hole: not readable
        result = PartitionResult(units=units, witnesses=[], predicate_id="p",
                                 as_of_date="2026-06-30")
        self.assertAlmostEqual(result.shrinkage_ratio, 1 - 100 / 9100)

    def test_shrinkage_integration(self):
        pages = ["boilerplate " * 60] * 9
        residual = ("Section 3 Notes. Assignment paperwork restricts filing upon a "
                    "change of control form.")
        r = partition_corpus(_paged(*(pages + [residual])), _pred())
        self.assertGreaterEqual(r.shrinkage_ratio, 0.85)


if __name__ == "__main__":
    unittest.main()
