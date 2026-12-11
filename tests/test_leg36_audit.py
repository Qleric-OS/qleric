"""Hermetic $0 tests for Leg 36 Slice 36.2: stratified RESIDUAL_BOUNDARY
adjudicator & Clopper-Pearson / Horvitz-Thompson bound
(``qleric/certify/calibrate.py``).

Covers stratum assignment (S1 table/operative-grade, S2 cross-ref/mid-
salience, S3 background), budgeted allocation (S1 exhaustive when small,
priority floor, caps, determinism), exact one-sided Clopper-Pearson
values, Bonferroni-stratified bounds, HT estimates, epsilon_human
clamping/resolution, audit compression + cost ratios, and the empty-
residual / no-adjudicator fail-safe edges. (36.1 miss correlation lives
in tests/test_leg36.py.)
"""
from __future__ import annotations

import json
import unittest

from qleric.certify.calibrate import (
    S1,
    S2,
    S3,
    allocate_budget,
    assign_stratum,
    audit_residual_boundary,
    clopper_pearson_interval,
    clopper_pearson_upper,
    stratify_residual,
)
from qleric.certify.eliminate import (
    NON_CANDIDATE,
    RESIDUAL_BOUNDARY,
    PartitionResult,
    PartitionedUnit,
    partition_corpus,
)
from qleric.certify.predicate import compile_predicate
from qleric.certify.readers import CorpusUnit, PredicateMatch
from qleric.documents import Document, Page


def _res(i, kind="page", sal=0.25, text="background residual text"):
    return PartitionedUnit(
        CorpusUnit(doc_id="d", kind=kind, unit_id=f"u{i}", page_number=i + 1,
                   text=text),
        RESIDUAL_BOUNDARY, "", sal, {}, PredicateMatch(salience=sal))


def _nc(i):
    return PartitionedUnit(
        CorpusUnit(doc_id="d", kind="page", unit_id=f"n{i}", page_number=500 + i,
                   text="boilerplate"),
        NON_CANDIDATE, "", 0.0, {}, PredicateMatch(salience=0.0))


def _result(units):
    return PartitionResult(list(units), [], "p1", "2026-06-30")


def _spec(**over):
    base = {
        "predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of "
                      "Control above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "human_kappa_floor": 0.95,
    }
    base.update(over)
    return compile_predicate(base)


def _fixture():
    """S1: 5 operative-grade + 5 table; S2: 10 cross-ref; S3: 20 low; +60 filler."""
    residual = ([_res(i, sal=0.9) for i in range(5)]
                + [_res(10 + i, kind="table", sal=0.3) for i in range(5)]
                + [_res(20 + i, sal=0.4, text="See Section 6 for details")
                   for i in range(10)]
                + [_res(30 + i) for i in range(20)])
    return residual + [_nc(i) for i in range(60)]


class TestClopperPearson(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(clopper_pearson_upper(0, 10), 0.25887, places=4)
        self.assertAlmostEqual(clopper_pearson_upper(0, 60), 0.04870, places=4)
        self.assertAlmostEqual(clopper_pearson_upper(3, 10), 0.60662, places=4)
        lo, hi = clopper_pearson_interval(3, 10)
        self.assertAlmostEqual(lo, 0.06674, places=4)
        self.assertAlmostEqual(hi, 0.65245, places=4)

    def test_edges_never_nan(self):
        self.assertEqual(clopper_pearson_upper(0, 0), 1.0)
        self.assertEqual(clopper_pearson_upper(10, 10), 1.0)
        self.assertEqual(clopper_pearson_interval(0, 0), (0.0, 1.0))
        self.assertEqual(clopper_pearson_interval(0, 5)[0], 0.0)
        self.assertEqual(clopper_pearson_interval(5, 5)[1], 1.0)

    def test_monotonic_and_guards(self):
        self.assertLess(clopper_pearson_upper(1, 20), clopper_pearson_upper(2, 20))
        self.assertLess(clopper_pearson_upper(0, 20), clopper_pearson_upper(0, 10))
        # 10k-page scale: no overflow, analytic x=0 form.
        self.assertAlmostEqual(clopper_pearson_upper(0, 10000), 0.00029953, places=7)
        self.assertTrue(0.05 < clopper_pearson_upper(500, 10000) < 0.056)
        with self.assertRaises(ValueError):
            clopper_pearson_upper(5, 4)
        with self.assertRaises(ValueError):
            clopper_pearson_upper(0, 10, confidence=1.0)
        with self.assertRaises(ValueError):
            clopper_pearson_upper(0, 10, confidence=0.0)


class TestStrataAndAllocation(unittest.TestCase):
    def test_assign_stratum(self):
        self.assertEqual(assign_stratum(_res(1, sal=0.9)), S1)
        self.assertEqual(assign_stratum(_res(2, kind="table", sal=0.25)), S1)
        self.assertEqual(assign_stratum(_res(3, sal=0.4)), S2)
        self.assertEqual(assign_stratum(
            _res(4, sal=0.25, text="See Exhibit P for the text")), S2)
        self.assertEqual(assign_stratum(_res(5, sal=0.25)), S3)

    def test_stratify_counts(self):
        strata = stratify_residual(_result(_fixture()))
        self.assertEqual({k: len(v) for k, v in strata.items()},
                         {S1: 10, S2: 10, S3: 20})

    def test_allocation_exact_cases(self):
        counts = {S1: 5, S2: 50, S3: 100}
        self.assertEqual(allocate_budget(counts, None), counts)
        self.assertEqual(allocate_budget(counts, 0), {S1: 0, S2: 0, S3: 0})
        self.assertEqual(allocate_budget(counts, 1), {S1: 1, S2: 0, S3: 0})
        self.assertEqual(allocate_budget(counts, 3), {S1: 1, S2: 1, S3: 1})
        self.assertEqual(allocate_budget(counts, 999), counts)

    def test_allocation_s1_exhaustive_when_small_and_caps(self):
        alloc = allocate_budget({S1: 5, S2: 50, S3: 100}, 20)
        self.assertEqual(alloc[S1], 5)  # exhaustive: 5 <= 20 // 2
        self.assertEqual(sum(alloc.values()), 20)
        big = allocate_budget({S1: 100, S2: 50, S3: 100}, 20)
        self.assertEqual(sum(big.values()), 20)
        # Risk-ordered sampling fractions: S1 >= S2 >= S3.
        fracs = [big[S1] / 100, big[S2] / 50, big[S3] / 100]
        self.assertEqual(fracs, sorted(fracs, reverse=True))

    def test_allocation_guards(self):
        with self.assertRaises(ValueError):
            allocate_budget({S1: 1}, -1)
        with self.assertRaises(ValueError):
            allocate_budget({S1: 1}, True)


class TestAuditBound(unittest.TestCase):
    def test_exhaustive_clean_clamped_at_epsilon(self):
        rep = audit_residual_boundary(_result(_fixture()), _spec(),
                                      lambda u: False)
        self.assertEqual(rep.residual_total, 40)
        self.assertEqual(rep.audited_total, 40)
        self.assertEqual(rep.hits_total, 0)
        self.assertEqual(rep.upper_bound_95_raw, 0.0)
        # kappa floor 0.95 -> epsilon_human 0.05 floors the claimed bound.
        self.assertAlmostEqual(rep.upper_bound_95, 0.05)
        self.assertAlmostEqual(rep.unseen_miss_upper_count, 40 * 0.05)
        self.assertEqual(rep.ht_operative_estimate, 0.0)
        self.assertEqual(rep.audit_reduction_x, 100 / 40)
        json.dumps(rep.to_dict())  # must not raise

    def test_sampled_hits_ht_and_bonferroni(self):
        # Single stratum, every sampled unit operative: CP upper is 1.0,
        # HT projects the hit rate onto the unsampled remainder exactly.
        units = [_res(i) for i in range(20)] + [_nc(i) for i in range(80)]
        rep = audit_residual_boundary(_result(units), _spec(), lambda u: True,
                                      budget=10, epsilon_human=0.05)
        self.assertEqual(rep.audited_total, 10)
        self.assertEqual(rep.hits_total, 10)
        self.assertEqual(rep.ht_operative_estimate, 20.0)
        self.assertEqual(rep.ht_unseen_estimate, 10.0)
        self.assertEqual(rep.upper_bound_95, 1.0)

        multi = audit_residual_boundary(_result(_fixture()), _spec(),
                                        lambda u: False, budget=15,
                                        epsilon_human=0.0)
        for s in multi.strata:
            if s.population and not s.census and s.sampled:
                # Bonferroni alpha/3 widens each stratum CP vs the naive 95%.
                self.assertGreater(
                    s.cp_upper,
                    clopper_pearson_upper(s.hits, s.sampled, 0.95))
        self.assertGreaterEqual(multi.upper_bound_95, multi.upper_bound_95_raw)

    def test_epsilon_resolution_order(self):
        res = _result([_nc(1)])
        # Explicit arg wins over spec kappa.
        self.assertEqual(audit_residual_boundary(
            res, _spec(), lambda u: False, epsilon_human=0.03).epsilon_human, 0.03)
        # Raw dict epsilon_human honoured (compile would drop the key).
        raw = dict(_spec().to_dict(), epsilon_human=0.07)
        self.assertEqual(audit_residual_boundary(
            res, raw, lambda u: False).epsilon_human, 0.07)
        # Derived from the kappa floor: 1 - 0.80.
        self.assertAlmostEqual(audit_residual_boundary(
            res, _spec(human_kappa_floor=0.80), lambda u: False).epsilon_human, 0.20)
        for bad in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                audit_residual_boundary(res, _spec(), lambda u: False,
                                        epsilon_human=bad)

    def test_empty_residual_no_nan(self):
        rep = audit_residual_boundary(_result([_nc(1), _nc(2)]), _spec(),
                                      lambda u: False, epsilon_human=0.05)
        self.assertEqual(rep.residual_total, 0)
        self.assertEqual(rep.audited_total, 0)
        self.assertAlmostEqual(rep.upper_bound_95, 0.05)
        self.assertEqual(rep.unseen_miss_upper_count, 0.0)
        self.assertEqual(rep.audit_reduction_x, 2.0)  # total / max(1, 0)
        json.dumps(rep.to_dict())

    def test_no_adjudicator_is_plan_only_vacuous(self):
        rep = audit_residual_boundary(_result(_fixture()), _spec(), None,
                                      budget=6, epsilon_human=0.05)
        self.assertEqual(rep.audited_total, 0)
        self.assertGreater(len(rep.planned_units), 0)
        self.assertEqual(rep.upper_bound_95, 1.0)  # no evidence -> no bound

    def test_cost_ratio_exact(self):
        units = [_res(i) for i in range(20)] + [_nc(i) for i in range(80)]
        rep = audit_residual_boundary(
            _result(units), _spec(), lambda u: False, budget=10,
            epsilon_human=0.05, frontier_cost_per_unit=2.0,
            local_cost_per_unit=0.01)
        self.assertEqual(rep.total_units, 100)
        self.assertEqual(rep.total_cert_cost, 10 * 2.0 + 100 * 0.01)
        self.assertEqual(rep.brute_force_frontier_full_read_cost, 200.0)
        self.assertAlmostEqual(rep.cost_ratio, 21.0 / 200.0)
        # Defaults: frontier unit cost 1.0, local $0 -> ratio = audited/total.
        rep2 = audit_residual_boundary(_result(units), _spec(), lambda u: False,
                                       budget=10, epsilon_human=0.05)
        self.assertAlmostEqual(rep2.cost_ratio, 0.1)
        with self.assertRaises(ValueError):
            audit_residual_boundary(_result(units), _spec(), lambda u: False,
                                    frontier_cost_per_unit=-1.0)

    def test_deterministic_seed_and_dict_units(self):
        res = _result(_fixture())
        a = audit_residual_boundary(res, _spec(), lambda u: False, budget=15,
                                    seed=7, epsilon_human=0.05)
        b = audit_residual_boundary(res, _spec(), lambda u: False, budget=15,
                                    seed=7, epsilon_human=0.05)
        self.assertEqual([u["unit_id"] for u in a.sampled_units],
                         [u["unit_id"] for u in b.sampled_units])
        self.assertEqual(a.to_dict(), b.to_dict())
        # Duck-typed dict units + explicit total.
        dicts = [{"doc_id": "d", "kind": "page", "unit_id": f"x{i}",
                  "page_number": i + 1, "text": "t", "salience": 0.25,
                  "classification": RESIDUAL_BOUNDARY} for i in range(4)]
        rep = audit_residual_boundary(dicts, _spec(), lambda u: False,
                                      budget=4, epsilon_human=0.05,
                                      total_units=100)
        self.assertEqual(rep.audited_total, 4)
        self.assertEqual(rep.audit_reduction_x, 25.0)

    def test_integration_partition_corpus(self):
        doc = Document(format="TXT", pages=[
            Page(number=1, text="MASTER AGREEMENT\n"
                                "1. Term. The term is five years.\n"),
            Page(number=2, text="Section 3 Notes. Assignment paperwork "
                                "restricts filing upon a change of control form.\n"),
            Page(number=3, text="This page intentionally left blank.\n"),
        ])
        result = partition_corpus([("d", doc, "base")], _spec().to_dict())
        self.assertGreaterEqual(len(result.residual_queue), 1)
        rep = audit_residual_boundary(result, _spec(), lambda u: False,
                                      epsilon_human=0.05)
        self.assertEqual(rep.residual_total, len(result.residual_queue))
        self.assertEqual(rep.audited_total, rep.residual_total)
        self.assertAlmostEqual(rep.upper_bound_95, 0.05)
        self.assertGreater(rep.audit_reduction_x, 1.0)


if __name__ == "__main__":
    unittest.main()
