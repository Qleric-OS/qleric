"""Hermetic $0 tests for Leg 36 Slice 36.1: miss-correlation analyzer.

Covers hand-computed phi coefficients (identical/disjoint/independent/
zero-variance miss patterns), the blind-spot gap Δρ, Chao1 bias-corrected
values, the N<10 / absence-mode guards (never estimated), analyzer-side
Chao suppression, and the planted/natural detection drivers over real
readers and mutation needles.
"""
from __future__ import annotations

import json
import unittest

from qleric.certify.calibrate import (
    CalibrationError,
    analyze_miss_correlation,
    chao_lower_bound,
    natural_detections,
    phi_correlation,
    planted_detections,
)
from qleric.certify.readers import AliasGraphReader, ReaderCandidate
from qleric.documents import Document, Page


def _det(**kw):
    return {k: set(v) for k, v in kw.items()}


class TestPhi(unittest.TestCase):
    def test_identical_misses_perfect_correlation(self):
        u = {f"i{i}" for i in range(6)}
        self.assertAlmostEqual(phi_correlation({"i0", "i1"}, {"i0", "i1"}, u), 1.0)

    def test_disjoint_misses_negative_one(self):
        u = {"a", "b", "c", "d"}
        # a=0 (both miss), b=c=1, d=0 (neither found by both) -> -1
        u2 = {"a", "b"}
        self.assertAlmostEqual(phi_correlation({"a"}, {"b"}, u2), -1.0)

    def test_independent_zero(self):
        u = {"a", "b", "c", "d"}
        # A misses a,b ; B misses a,c -> a=1,b=1,c=1,d=1 -> 0
        self.assertAlmostEqual(phi_correlation({"a", "b"}, {"a", "c"}, u), 0.0)

    def test_zero_variance_and_empty_universe(self):
        u = {"a", "b"}
        self.assertEqual(phi_correlation(set(), {"a"}, u), 0.0)
        self.assertEqual(phi_correlation({"a"}, {"a"}, set()), 0.0)


class TestChao(unittest.TestCase):
    def _detections(self):
        # f1=4 (only A), f2=2 (A+B), f3=4 (A+B+C) -> unique=10
        return _det(
            A=["s1", "s2", "s3", "s4", "d1", "d2", "t1", "t2", "t3", "t4"],
            B=["d1", "d2", "t1", "t2", "t3", "t4"],
            C=["t1", "t2", "t3", "t4"],
        )

    def test_bias_corrected_value(self):
        # 10 + 4*3 / (2*(2+1)) = 12.0
        self.assertAlmostEqual(chao_lower_bound(self._detections()), 12.0)

    def test_guard_small_n(self):
        with self.assertRaises(CalibrationError) as cm:
            chao_lower_bound(_det(A=["x1", "x2", "x3"]))
        self.assertEqual(cm.exception.code, "CALIBRATION_N_TOO_SMALL")

    def test_guard_absence_mode(self):
        with self.assertRaises(CalibrationError) as cm:
            chao_lower_bound(self._detections(), mode="absence")
        self.assertEqual(cm.exception.code, "CALIBRATION_ABSENT_MODE")

    def test_guard_empty_never_nan(self):
        with self.assertRaises(CalibrationError):
            chao_lower_bound({})


class TestAnalyzer(unittest.TestCase):
    def test_blind_spot_gap(self):
        u = [f"n{i}" for i in range(6)]
        natural = _det(A=u[2:], B=u[2:])            # both miss n0,n1 -> rho 1
        planted_u = [f"p{i}" for i in range(4)]
        planted = _det(A=planted_u[2:], B=["p0", "p3"])  # misses {p0,p1} vs {p1,p2} -> 0
        rep = analyze_miss_correlation(natural, planted,
                                       natural_universe=set(u),
                                       planted_universe=set(planted_u))
        self.assertAlmostEqual(rep.natural_rho[("A", "B")], 1.0)
        self.assertAlmostEqual(rep.planted_rho[("A", "B")], 0.0)
        self.assertAlmostEqual(rep.blind_spot_gap[("A", "B")], 1.0)
        d = rep.to_dict()
        self.assertEqual(d["blind_spot_gap"], {"A|B": 1.0})
        json.dumps(d)  # must not raise

    def test_chao_suppressed_in_report_not_raised(self):
        small = _det(A=["x1"], B=["x2"])
        rep = analyze_miss_correlation(small, small)
        self.assertEqual(rep.natural_chao["status"], "SUPPRESSED")
        self.assertIsNone(rep.natural_chao["value"])
        rep_abs = analyze_miss_correlation(small, small, mode="absence")
        self.assertEqual(rep_abs.natural_chao["code"], "CALIBRATION_ABSENT_MODE")

    def test_explicit_universe_counts_never_detected(self):
        # z missed by both: with explicit universe a=1,b=c=0 -> rho defined.
        rep = analyze_miss_correlation(_det(A=["x"], B=["x"]), _det(A=["y"], B=["y"]),
                                       natural_universe={"x", "z"},
                                       planted_universe={"y", "w"})
        self.assertEqual(rep.natural_universe_size, 2)
        self.assertAlmostEqual(rep.natural_rho[("A", "B")], 1.0)


class _StubReader:
    def __init__(self, reader_id, hits):
        self.reader_id = reader_id
        self._hits = hits

    def read(self, docs, spec, slices=None):
        return [ReaderCandidate(span=s, doc_id=d, page_number=p,
                                reader_id=self.reader_id, raw_score=0.9, reason="stub")
                for d, p, s in self._hits]


SPEC = {
    "predicate_id": "p1",
    "statement": ("No operative clause restricts assignment upon Change of Control "
                  "above the threshold as of the cutoff date"),
    "polarity_mode": "absence",
    "target_entities": ["Change of Control"],
    "deontic_scope": ["restriction"],
    "as_of_date": "2026-06-30",
}


class TestDrivers(unittest.TestCase):
    def test_planted_detections_real_alias_reader(self):
        from qleric.certify.mutate import mutate_corpus
        docs = [("a", Document(format="TXT", pages=[
            Page(number=1, text="MASTER AGREEMENT\nThe Company shall pay rent.\n")]), "base"),
            ("b", Document(format="TXT", pages=[
                Page(number=1, text="Services dated as of January 1, 2024.\n")]), "base")]
        run = mutate_corpus(docs, SPEC, classes=["alias_drift"], seed=1)
        det = planted_detections(run, SPEC, [AliasGraphReader()])
        self.assertEqual(det["alias-graph"], {run.needles[0].needle_id})

    def test_natural_detections_stub(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="irrelevant")])
        stub = _StubReader("stub", [("d1", 2, "Upon a Trigger Event, no party may assign")])
        labeled = [("item1", "d1", 2, "Trigger Event, no party may assign"),
                   ("item2", "d1", 1, "absent span")]
        det = natural_detections(labeled, [("d1", doc)], SPEC, [stub])
        self.assertEqual(det["stub"], {"item1"})


if __name__ == "__main__":
    unittest.main()
