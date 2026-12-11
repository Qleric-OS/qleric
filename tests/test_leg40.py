"""Hermetic $0 tests for Leg 40.2: Firewall L4 quantitative / restatement / program lock.

Covers the five typed L4 rejections (superseded restatement, scale/unit
drift, table-prose drift, omitted carve-out, basket-cap breach) plus the
edge brief: E6 stated-precision ULP, E4 sign nouns vs explicit flips,
E1 drift-item fail-closed, E2 status-free superseded + unchanged lines,
E3 per-share scale guard, E5 accounting-basis guard, heal-crop binding,
and the 40.1 auth contract (per-line authority marker -> RESTATED;
role-only -> UNMOTIVATED_DRIFT, fail-closed as TABLE_PROSE_DRIFT).
"""
from __future__ import annotations

import unittest

from qleric import parse
from qleric.documents import Document, Page
from qleric.firewall import (
    REJECTED_BASKET_CAP_BREACHED,
    REJECTED_CARVE_OUT_OMITTED,
    REJECTED_NEGATION_FLIP,
    REJECTED_SCALE_OR_UNIT_DRIFT,
    REJECTED_SUPERSEDED_RESTATEMENT,
    REJECTED_TABLE_PROSE_DRIFT,
    REJECTED_UNGROUNDED,
    certify_external,
)


def _html_table(preamble: str, rows: list[list[str]], headers=("Line item", "2024")) -> Document:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = (f"<html><body><p>{preamble}</p><table><thead><tr>{th}</tr></thead>"
            f"<tbody>{trs}</tbody></table></body></html>")
    return parse(html.encode("utf-8"), "html")


def _filings(restated_marker: bool = True):
    """10-K then 10-K/A: Revenue restated 1,000 -> 1,250 (in thousands); Cash unchanged.

    40.1 auth contract: authority is per-line (restated qualifier / cue /
    prior pairing), never role alone. ``restated_marker=False`` models a
    role-only amendment that must reconcile as UNMOTIVATED_DRIFT.
    """
    base = _html_table("($ in thousands) Consolidated Statements of Operations",
                       [["Total Revenue", "1,000"], ["Cash and Equivalents", "200"]])
    headers = ("Line item", "2024 As Restated") if restated_marker else ("Line item", "2024")
    amd = _html_table("($ in thousands) Consolidated Statements of Operations",
                      [["Total Revenue", "1,250"], ["Cash and Equivalents", "200"]],
                      headers=headers)
    return [("k10", base, "base"), ("k10a", amd, "amendment")]


def _txt(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


def _result(res: dict, claim_id: str) -> dict:
    for r in res["results"]:
        if r["claim_id"] == claim_id:
            return r
    raise AssertionError(f"no result {claim_id}: {res['results']}")


PRED = {"predicate_id": "p1",
        "statement": ("No operative clause restricts indebtedness upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": None}

COVENANT_TEXT = (
    "Section 5.01 Indebtedness. The Company shall not incur Indebtedness. "
    "Exception E1 permits Indebtedness when the Leverage Condition holds. "
    "Leverage Metric was $10,000,000 for the period.")


def _covenant_program(conditions=True):
    prog = {"program_id": "debtprog", "predicate": dict(PRED), "base_rule": "DENY",
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"] if conditions else []}]}
    if conditions:
        prog["conditions"] = [{"condition_id": "C1",
                               "expr": {"op": "gt", "args": [{"field": "metric"},
                                                             {"const": "$0"}]}}]
    return prog


class TestRestatementAndScale(unittest.TestCase):
    def test_superseded_restatement_value_rejected(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,000,000",
            "verbatim": "Total Revenue 1,000"}])
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_SUPERSEDED_RESTATEMENT, res)
        self.assertEqual(res["layer"], "L4")
        self.assertEqual(res["evidence"]["latest_value"], 1_250_000.0)
        self.assertEqual(res["evidence"]["superseded_values"], [1_000_000.0])

    def test_role_only_amendment_drifts_fail_closed(self):
        # 40.1: role alone is not authority -> UNMOTIVATED_DRIFT item; a claim
        # citing either alternative fails closed (E1 priority: prose drift).
        r = certify_external(_filings(restated_marker=False), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,000,000",
            "verbatim": "Total Revenue 1,000"}])
        self.assertEqual(_result(r, "c1")["code"], REJECTED_TABLE_PROSE_DRIFT)

    def test_latest_scaled_value_verifies(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250,000",
            "verbatim": "Total Revenue 1,250"}])
        res = _result(r, "c1")
        self.assertIn(res["verdict"], ("VERIFIED", "CERTIFIED_WITH_REPAIR"), res)

    def test_unchanged_line_in_partial_restatement_passes(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "cash", "value": "$200,000",
            "verbatim": "Cash and Equivalents 200"}])
        res = _result(r, "c1")
        self.assertIn(res["verdict"], ("VERIFIED", "CERTIFIED_WITH_REPAIR"), res)

    def test_unscaled_raw_figure_is_scale_drift(self):
        # Typed SCALE catch must hold even though L1 fails numeric first.
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250",
            "verbatim": "Total Revenue 1,250"}])
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)
        self.assertEqual(res["evidence"]["table_scale"], 1000.0)

    def test_thousandfold_ratio_is_scale_drift(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250,000,000",
            "verbatim": "Total Revenue 1,250"}])
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)

    def test_explicit_prose_drift_rejected(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250,000",
            "verbatim": "Total Revenue 1,250", "prose_value": "$900,000"}])
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_TABLE_PROSE_DRIFT, res)

    def test_unrelated_wrong_figure_is_not_l4_scale(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$9,999,999",
            "verbatim": "Total Revenue 1,250"}])
        res = _result(r, "c1")
        self.assertEqual(res["verdict"], "REJECTED", res)
        self.assertNotEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)


class TestUlpRounding(unittest.TestCase):
    def _docs(self):
        d = _html_table("($ in thousands)", [["Total Revenue", "412,814"]])
        return [("k", d, "base")]

    def test_half_ulp_rounding_verifies_with_repair(self):
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "revenue", "value": "$412.8M",
            "verbatim": "Total Revenue 412,814"}])
        res = _result(r, "c1")
        self.assertEqual(res["verdict"], "CERTIFIED_WITH_REPAIR", res)
        self.assertEqual(res["layer"], "L4")
        self.assertEqual(res["evidence"]["ulp_tol"], 50_000.0)
        self.assertEqual(res["evidence"]["rounding"], "claim_precision_half_ulp")

    def test_finer_precision_rejects_false_rounding(self):
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "revenue", "value": "$412.85M",
            "verbatim": "Total Revenue 412,814"}])
        self.assertEqual(_result(r, "c1")["verdict"], "REJECTED", r["results"])

    def test_genuine_error_rejects_not_scale(self):
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "revenue", "value": "$415.0M",
            "verbatim": "Total Revenue 412,814"}])
        res = _result(r, "c1")
        self.assertEqual(res["verdict"], "REJECTED", res)
        self.assertNotEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)

    def test_tens_scale_swap_is_scale_drift(self):
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "revenue", "value": "$41.28M",
            "verbatim": "Total Revenue 412,814"}])
        self.assertEqual(_result(r, "c1")["code"], REJECTED_SCALE_OR_UNIT_DRIFT)

    def test_eps_rounding_verifies(self):
        d = _html_table("", [["Diluted EPS", "2.45"]])
        r = certify_external([("k", d, "base")], [{
            "claim_id": "c1", "field": "eps", "value": "2.5",
            "verbatim": "Diluted EPS 2.45"}])
        res = _result(r, "c1")
        self.assertIn(res["verdict"], ("VERIFIED", "CERTIFIED_WITH_REPAIR"), res)

class TestPerShareGuard(unittest.TestCase):
    def _scaled_rec(self):
        # Legacy/upstream-bug shape: per-share row scaled by the table banner.
        return {"items": [{
            "row_key": "diluted eps", "period_key": "2024", "status": "UNCHANGED",
            "decision": "VERIFIED", "grounded": True, "value": 2_450_000.0,
            "raw_value": "2.45", "scale_multiplier": 1_000_000.0,
            "unit_kind": "per_share", "doc_id": "k", "page_number": 1,
            "verbatim": "Diluted EPS 2.45", "row_label": "Diluted EPS",
            "superseded": [], "chain": [{
                "doc_id": "k", "page_number": 1, "raw_value": "2.45",
                "numeric_value": 2.45, "scaled_value": 2_450_000.0,
                "verbatim": "Diluted EPS 2.45"}]}]}

    def _docs(self):
        d = _html_table("($ in millions)", [["Diluted EPS", "2.45"]])
        return [("k", d, "base")]

    def test_eps_unit_kind_unscaled_verifies(self):
        # 40.1 landed shape: unit_kind=per_share, scale 1.0, value 2.45.
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "eps", "value": "2.45",
            "verbatim": "Diluted EPS 2.45"}])
        self.assertIn(_result(r, "c1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_scaled_eps_is_unit_suspect(self):
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "eps", "value": "2.45",
            "verbatim": "Diluted EPS 2.45"}],
            tables_reconciliation=self._scaled_rec())
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)
        self.assertEqual(res["evidence"]["unit_kind_suspected"],
                         "per_share_percent_ratio")

    def test_scaled_eps_fallthrough_ratio_rejected(self):
        # Claim matching neither raw nor scaled latest still hits the
        # scale-ratio check on per-share rows (no silent masking).
        r = certify_external(self._docs(), [{
            "claim_id": "c1", "field": "eps", "value": "$245",
            "verbatim": "Diluted EPS 2.45"}],
            tables_reconciliation=self._scaled_rec())
        self.assertEqual(_result(r, "c1")["code"], REJECTED_SCALE_OR_UNIT_DRIFT)


class TestSignHandling(unittest.TestCase):
    def _docs(self):
        d = _html_table("($ in thousands)", [["Operating Income", "(18,400)"]])
        return [("k", d, "base")]

    def _claim(self, cid, value):
        return {"claim_id": cid, "field": "operating_result", "value": value,
                "verbatim": "Operating Income (18,400)"}

    def test_parenthesized_negative_verifies(self):
        r = certify_external(self._docs(), [self._claim("c1", "($18.4M)")])
        self.assertIn(_result(r, "c1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_explicit_minus_verifies(self):
        r = certify_external(self._docs(), [self._claim("c1", "-$18.4M")])
        self.assertIn(_result(r, "c1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_loss_noun_unsigned_magnitude_verifies(self):
        r = certify_external(self._docs(),
                             [self._claim("c1", "Operating loss of $18.4M")])
        self.assertIn(_result(r, "c1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_income_flip_rejected_negation(self):
        r = certify_external(self._docs(),
                             [self._claim("c1", "Operating income of $18.4M")])
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_NEGATION_FLIP, res)
        self.assertEqual(res["layer"], "L4")


class TestDriftItemsAndBasis(unittest.TestCase):
    def test_unmotivated_drift_alternative_fails_closed(self):
        doc = _txt("Revenue 100 and Revenue 200 were both reported.")
        rec = {"items": [{
            "row_key": "revenue", "period_key": "2024", "status": "UNMOTIVATED_DRIFT",
            "decision": "NEEDS_REVIEW", "grounded": False, "value": None,
            "alternatives": [
                {"doc_id": "a", "page_number": 1, "raw_value": "100",
                 "numeric_value": 100.0, "scaled_value": 100.0,
                 "verbatim": "Revenue 100"},
                {"doc_id": "b", "page_number": 1, "raw_value": "200",
                 "numeric_value": 200.0, "scaled_value": 200.0,
                 "verbatim": "Revenue 200"}]}]}
        r = certify_external([("a", doc, "base")], [{
            "claim_id": "c1", "field": "revenue", "value": "$100",
            "verbatim": "Revenue 100"}], tables_reconciliation=rec)
        self.assertEqual(_result(r, "c1")["code"], REJECTED_TABLE_PROSE_DRIFT)

    def test_basis_fallback_does_not_cross(self):
        doc = _html_table("", [["Operating Income (GAAP)", "500"]])
        r = certify_external([("k", doc, "base")], [{
            "claim_id": "c1", "field": "adj_op_income",
            "value": "Adjusted Operating Income 500",
            "verbatim": "Operating Income (GAAP) 500"}])
        res = _result(r, "c1")
        self.assertNotEqual(res["code"], REJECTED_TABLE_PROSE_DRIFT, res)
        self.assertIn(res["verdict"], ("VERIFIED", "CERTIFIED_WITH_REPAIR"), res)

    def test_explicit_basis_conflict_rejected(self):
        doc = _html_table("", [["Operating Income (GAAP)", "500"]])
        rec = {"items": [{
            "row_key": "operating income gaap", "period_key": "2024",
            "status": "UNCHANGED", "decision": "VERIFIED", "grounded": True,
            "value": 500.0, "raw_value": "500", "scale_multiplier": 1.0,
            "basis": "gaap",
            "doc_id": "k", "page_number": 1,
            "verbatim": "Operating Income (GAAP) 500",
            "row_label": "Operating Income (GAAP)", "superseded": [], "chain": []}]}
        r = certify_external([("k", doc, "base")], [{
            "claim_id": "c1", "field": "op_income", "value": "$500",
            "row_key": "Operating Income (GAAP)", "basis": "non_gaap",
            "verbatim": "Operating Income (GAAP) 500"}],
            tables_reconciliation=rec)
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_TABLE_PROSE_DRIFT, res)
        self.assertEqual(res["evidence"]["claim_basis"], "non_gaap")


class TestProgramLock(unittest.TestCase):
    def _claims(self, outcome_value):
        value, verb = ("Indebtedness is prohibited", "shall not incur Indebtedness") \
            if outcome_value == "DENY" else \
            ("Indebtedness is permitted", "Exception E1 permits Indebtedness")
        return [
            {"claim_id": "m1", "field": "metric", "value": "$10M",
             "verbatim": "Leverage Metric was $10,000,000"},
            {"claim_id": "o1", "field": "debt_outcome", "value": value,
             "verbatim": verb}]

    def test_carve_out_omitted(self):
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")],
                             self._claims("DENY"),
                             rule_program=_covenant_program())
        res = _result(r, "o1")
        self.assertEqual(res["code"], REJECTED_CARVE_OUT_OMITTED, res)
        self.assertEqual(res["evidence"]["exception_id"], "E1")
        self.assertEqual(res["evidence"]["expected_effect"], "ALLOW")

    def test_outcome_matching_program_verifies(self):
        claims = self._claims("ALLOW")
        claims[1]["exception_id"] = "E1"
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")], claims,
                             rule_program=_covenant_program())
        self.assertIn(_result(r, "o1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_program_via_predicate(self):
        pred = dict(PRED)
        pred["rule_program"] = {"program_id": "debtprog", "base_rule": "DENY",
                                "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                                "conditions": ["C1"]}],
                                "conditions": [{"condition_id": "C1",
                                                "expr": {"op": "gt",
                                                         "args": [{"field": "metric"},
                                                                  {"const": "$0"}]}}]}
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")],
                             self._claims("DENY"), predicate=pred)
        self.assertEqual(_result(r, "o1")["code"], REJECTED_CARVE_OUT_OMITTED)

    def test_malformed_program_fails_closed(self):
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")],
                             self._claims("DENY"),
                             rule_program={"program_id": "x"})  # no base_rule
        self.assertFalse(r["ok"], r)
        self.assertEqual(r["code"], "RULE_UNDERSPECIFIED", r)


def _basket_program():
    return {"program_id": "debtprog", "predicate": dict(PRED), "base_rule": "DENY",
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"const": "$10M"}}]}


class TestBasketLock(unittest.TestCase):
    def test_basket_cap_breached(self):
        claims = [{"claim_id": "o1", "field": "debt_outcome",
                   "value": "Indebtedness is permitted",
                   "verbatim": "Exception E1 permits Indebtedness",
                   "basket_id": "B1", "amount": "$20M"}]
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")], claims,
                             rule_program=_basket_program())
        res = _result(r, "o1")
        self.assertEqual(res["code"], REJECTED_BASKET_CAP_BREACHED, res)
        self.assertEqual(res["evidence"]["cap_value"], 10_000_000.0)
        self.assertEqual(res["evidence"]["total"], 20_000_000.0)

    def test_within_basket_verifies(self):
        claims = [{"claim_id": "o1", "field": "debt_outcome",
                   "value": "Indebtedness is permitted",
                   "verbatim": "Exception E1 permits Indebtedness",
                   "basket_id": "B1", "amount": "$5M"}]
        r = certify_external([("d", _txt(COVENANT_TEXT), "base")], claims,
                             rule_program=_basket_program())
        self.assertIn(_result(r, "o1")["verdict"],
                      ("VERIFIED", "CERTIFIED_WITH_REPAIR"), r["results"])

    def test_explicit_basket_dict_without_program(self):
        doc = _txt("Facility amount was $20,000,000 in total borrowings.")
        r = certify_external([("d", doc, "base")], [{
            "claim_id": "c1", "field": "borrowing", "value": "$20M permitted",
            "verbatim": "Facility amount was $20,000,000",
            "basket": {"basket_id": "B1", "aggregate_cap": "$10M",
                       "items": [{"amount": "$20M"}]}}])
        self.assertEqual(_result(r, "c1")["code"], REJECTED_BASKET_CAP_BREACHED)


class TestHealCrops(unittest.TestCase):
    def test_scale_banner_crop_mismatch(self):
        crops = [{"field_or_cell": "scale_banner", "kind": "scale_banner",
                  "status": "repaired", "after_value": 1_000_000.0,
                  "after_literal": "($ in millions)", "crop_sha256": "a" * 64,
                  "crop_bbox": [0.0, 0.0, 10.0, 10.0], "page_number": 1,
                  "doc_id": "k10a"}]
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250,000",
            "verbatim": "Total Revenue 1,250"}], heal_crops=crops)
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_SCALE_OR_UNIT_DRIFT, res)
        self.assertEqual(res["evidence"]["banner_scale"], 1_000_000.0)
        self.assertEqual(res["evidence"]["table_scale"], 1000.0)

    def test_crop_sha_mismatch_rejected(self):
        doc = _txt("Revenue was $500 in the period reported.")
        crops = [{"field_or_cell": "revenue", "kind": "field", "status": "repaired",
                  "after_value": 500.0, "before_value": 500.0,
                  "crop_sha256": "a" * 64, "crop_bbox": [0.0, 0.0, 10.0, 10.0],
                  "page_number": 1, "doc_id": "d"}]
        r = certify_external([("d", doc, "base")], [{
            "claim_id": "c1", "field": "revenue", "value": "$500",
            "verbatim": "Revenue was $500", "crop_sha256": "b" * 64}],
            heal_crops=crops)
        res = _result(r, "c1")
        self.assertEqual(res["code"], REJECTED_UNGROUNDED, res)
        self.assertEqual(res["layer"], "L4")


class TestClaimMatrix(unittest.TestCase):
    """Exit-bar matrix: per-code catches + clean-rounded false rejects."""

    def test_clean_rounded_zero_false_rejects(self):
        false_rejects = 0
        total = 0
        for k in (412_814, 1_250, 98_412, 7_654, 250_800, 330):
            v = float(k * 1_000)
            doc = _html_table("($ in thousands)", [["Total Revenue", f"{k:,}"]])
            reps = [f"${v:,.0f}", f"${v / 1e6:.1f}M", f"${v / 1e6:.2f}M",
                    f"${round(v / 1e6)}M", f"${v / 1e9:.3f}B",
                    f"${v / 1e6:.3f}M", f"${v / 1e3:.0f}K"]
            for rep in reps:
                total += 1
                r = certify_external([("k", doc, "base")], [{
                    "claim_id": "c", "field": "revenue", "value": rep,
                    "verbatim": f"Total Revenue {k:,}"}])
                if _result(r, "c")["verdict"] == "REJECTED":
                    false_rejects += 1
        self.assertEqual(total, 42)
        self.assertEqual(false_rejects, 0)

    def test_adversarial_per_code_counts(self):
        counts: dict[str, int] = {}

        def bump(res):
            if res["verdict"] == "REJECTED":
                counts[res["code"]] = counts.get(res["code"], 0) + 1

        for val in ("$1,000,000", "$1.0M", "$1000000"):
            bump(_result(certify_external(_filings(), [{
                "claim_id": "c", "field": "revenue", "value": val,
                "verbatim": "Total Revenue 1,000"}]), "c"))
        for val in ("$1,250", "$1,250,000,000", "$1.25B"):
            bump(_result(certify_external(_filings(), [{
                "claim_id": "c", "field": "revenue", "value": val,
                "verbatim": "Total Revenue 1,250"}]), "c"))
        bump(_result(certify_external(_filings(), [{
            "claim_id": "c", "field": "revenue", "value": "$1,250,000",
            "verbatim": "Total Revenue 1,250", "prose_value": "$900,000"}]), "c"))
        bump(_result(certify_external(
            [("d", _txt(COVENANT_TEXT), "base")],
            [{"claim_id": "m1", "field": "metric", "value": "$10M",
              "verbatim": "Leverage Metric was $10,000,000"},
             {"claim_id": "o1", "field": "debt_outcome",
              "value": "Indebtedness is prohibited",
              "verbatim": "shall not incur Indebtedness"}],
            rule_program=_covenant_program()), "o1"))
        bump(_result(certify_external(
            [("d", _txt(COVENANT_TEXT), "base")],
            [{"claim_id": "o1", "field": "debt_outcome",
              "value": "Indebtedness is permitted",
              "verbatim": "Exception E1 permits Indebtedness",
              "basket_id": "B1", "amount": "$20M"}],
            rule_program=_basket_program()), "o1"))
        self.assertEqual(counts.get(REJECTED_SUPERSEDED_RESTATEMENT), 3, counts)
        self.assertEqual(counts.get(REJECTED_SCALE_OR_UNIT_DRIFT), 3, counts)
        self.assertEqual(counts.get(REJECTED_TABLE_PROSE_DRIFT), 1, counts)
        self.assertEqual(counts.get(REJECTED_CARVE_OUT_OMITTED), 1, counts)
        self.assertEqual(counts.get(REJECTED_BASKET_CAP_BREACHED), 1, counts)


def _html_multi(blocks) -> Document:
    parts = []
    for preamble, headers, rows in blocks:
        th = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        parts.append(f"<p>{preamble}</p><table><thead><tr>{th}</tr></thead>"
                     f"<tbody>{trs}</tbody></table>")
    return parse(("<html><body>" + "".join(parts) + "</body></html>").encode(), "html")


class TestRealFilingReconcileBugs(unittest.TestCase):
    """Leg 40.2 critical fixes from real EDGAR HTML filings (AXON/TSLA)."""

    def _rec(self, a, b):
        from qleric import reconcile_tables
        return reconcile_tables([("a", a, "base"), ("b", b, "amendment")],
                                align_renamed=True)

    def _item(self, rec, row_key, period="2024"):
        return next(i for i in rec["items"]
                    if i["row_key"] == row_key and i["period_key"] == period)

    def test_cover_amendment_no_grants_no_authority(self):
        base = _html_table("($ in thousands)", [["Total Revenue", "1,000"]])
        gov = _html_table(
            "AMENDMENT NO. 1 TO ANNUAL REPORT ON FORM 10-K/A (Mark One)",
            [["Total Revenue", "1,250"]])
        rec = self._rec(base, gov)
        self.assertEqual(self._item(rec, "total revenue")["status"],
                         "UNMOTIVATED_DRIFT")

    def test_genuine_restatement_cue_still_authorizes(self):
        base = _html_table("($ in thousands)", [["Total Revenue", "1,000"]])
        amd = _html_table(
            "($ in thousands) Restatement of Previously Issued Financial Statements",
            [["Total Revenue", "1,250"]])
        rec = self._rec(base, amd)
        item = self._item(rec, "total revenue")
        self.assertEqual(item["status"], "RESTATED")
        self.assertEqual(item["superseded"], [1_000_000.0])

    def test_toc_page_column_never_reconciled(self):
        toc_a = (("", ["Item", "Page"], [["Item 10", "93"], ["Item 1", "4"]]),
                 ("($ in thousands)", ["Line item", "2024"], [["Cash", "100"]]))
        toc_b = (("", ["Item", "Page"], [["Item 10", "1"], ["Item 1", "4"]]),
                 ("($ in thousands)", ["Line item", "2024"], [["Cash", "100"]]))
        rec = self._rec(_html_multi(toc_a), _html_multi(toc_b))
        self.assertFalse(any(i["period_key"] == "page" for i in rec["items"]),
                         rec["items"])
        self.assertEqual(rec["drift_count"], 0)

    def test_explicit_scale_reprint_wins_dedup(self):
        # MD&A summary (no banner) reprints the balance-sheet figure; the
        # explicitly-scaled audited statement must win within the filing.
        base = _html_multi([
            ("Summary", ["Line item", "2024"], [["Cash and equivalents", "454,844"]]),
            ("($ in thousands)", ["Line item", "2024"], [["Cash and equivalents", "454,844"]]),
        ])
        amd = _html_table("($ in thousands)", [["Cash and equivalents", "454,844"]],
                          headers=("Line item", "2024 As Restated"))
        rec = self._rec(base, amd)
        item = self._item(rec, "cash and equivalents")
        self.assertEqual(item["status"], "UNCHANGED")
        self.assertEqual(item["value"], 454_844_000.0)

    def test_pure_scale_representation_is_not_restatement(self):
        base = _html_table("", [["Cash and equivalents", "454,844"]])
        amd = _html_table("($ in thousands)", [["Cash and equivalents", "454,844"]],
                          headers=("Line item", "2024 As Restated"))
        rec = self._rec(base, amd)
        item = self._item(rec, "cash and equivalents")
        self.assertEqual(item["status"], "UNCHANGED")
        self.assertEqual(item["value"], 454_844_000.0)


class TestEnvelope(unittest.TestCase):
    def test_l4_summary_and_version(self):
        r = certify_external(_filings(), [{
            "claim_id": "c1", "field": "revenue", "value": "$1,250,000",
            "verbatim": "Total Revenue 1,250"}])
        self.assertEqual(r["firewall_version"], "1.1")
        self.assertTrue(r["l4"]["tables_reconciled"], r["l4"])
        self.assertGreaterEqual(r["l4"]["table_items"], 2)
        self.assertEqual(r["cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
