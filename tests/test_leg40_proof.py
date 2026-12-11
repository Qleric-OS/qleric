"""Hermetic $0 tests for Leg 40.3: replay-verified cert-bundle blocks
(``program_trace`` / ``table_reconciliation`` / ``firewall_verdicts`` under
unchanged ``qleric-proof/v1``) + upgraded offline audit viewer.

Covers: block build/validate/replay, >=15 rehashed tamper vectors that must
FAIL ``verify_cert_bundle`` (not merely schema validation), Leg 37 legacy
back-compat (bundles without the new blocks verify/render identically),
viewer AST/table-diff/firewall sections, XSS escaping, no-CDN, <50ms render.
"""
from __future__ import annotations

import copy
import html as html_mod
import time
import unittest

from qleric.certify.logic import program_trace_sha256
from qleric.firewall import (
    build_firewall_verdicts_block,
    certify_external,
    firewall_verdicts_sha256,
    replay_firewall_verdicts,
    validate_firewall_verdicts,
)
from qleric.tables.reconcile import (
    build_table_reconciliation_block,
    reconcile_tables,
    replay_table_reconciliation,
    table_reconciliation_sha256,
    validate_table_reconciliation,
)
from qleric.verify.cert_bundle import (
    CERT_PROOF_VERSION,
    build_cert_bundle,
    cert_bundle_sha256,
    validate_cert_bundle,
    verify_cert_bundle,
)
from qleric.verify.viewer import export_audit_html
from tests.test_leg22 import _html_with_table
from tests.test_leg39_eval import CAP_FACTS, CAP_ITEMS, CAP_PROG, PRED
from tests import test_leg37 as leg37


def _filing_pair():
    f1 = _html_with_table(
        "<p>Section 9 Fee. The Company shall not restrict assignment upon "
        "Change of Control.</p>"
        "<p>Monthly fee is $1,200.00 per month.</p>"
        "<p>Annual Statements ($ in millions)</p>",
        ["Line Item", "2024"],
        [["Total Revenue", "$900"], ["Net Loss", "($18)"]],
    )
    f2 = _html_with_table(
        "<p>Note 2 - Restatement of Previously Issued Financial Statements "
        "($ in millions)</p>"
        "<p>Monthly fee is $1,200.00 per month.</p>",
        ["Line Item", "2024 (As Restated)"],
        [["Total Revenue", "$840"], ["Net Loss", "($18)"]],
    )
    return [("f1.html", f1, "base"), ("f2.html", f2, "amend")]


CLAIMS = [
    {"claim_id": "c1", "field": "monthly_fee", "value": "$1,200.00",
     "verbatim": "Monthly fee is $1,200.00"},
    {"claim_id": "c2", "field": "bogus_fee", "value": "$9,999.00",
     "verbatim": "Monthly fee is $9,999.00"},
]

_cache: dict = {}


def _full_bundle():
    if "full" not in _cache:
        docs = _filing_pair()
        rec = reconcile_tables(docs)
        _cache["full"] = build_cert_bundle(
            docs, PRED, table_reconciliation=rec, firewall_claims=CLAIMS,
            rule_program=CAP_PROG, program_facts=CAP_FACTS, program_items=CAP_ITEMS)
        _cache["docs"] = docs
    return _cache["docs"], _cache["full"]


def _rehash(bundle):
    bundle["bundle_sha256"] = cert_bundle_sha256(bundle)
    return bundle


def _rehash_all(bundle):
    tr = bundle.get("program_trace")
    if isinstance(tr, dict):
        tr["trace_sha256"] = program_trace_sha256(tr)
    tb = bundle.get("table_reconciliation")
    if isinstance(tb, dict):
        tb["reconciliation_sha256"] = table_reconciliation_sha256(tb)
    fw = bundle.get("firewall_verdicts")
    if isinstance(fw, dict):
        fw["firewall_sha256"] = firewall_verdicts_sha256(fw)
    return _rehash(bundle)


def _strip_shas(bundle):
    out = copy.deepcopy(bundle)
    out.pop("bundle_sha256", None)
    for key, sha_key in (("program_trace", "trace_sha256"),
                         ("table_reconciliation", "reconciliation_sha256"),
                         ("firewall_verdicts", "firewall_sha256")):
        if isinstance(out.get(key), dict):
            out[key].pop(sha_key, None)
    return out


class TestBlockUnits(unittest.TestCase):
    def test_table_block_validate_replay(self):
        docs = _filing_pair()
        blk = build_table_reconciliation_block(
            reconcile_tables(docs), roles=["base", "amend"])
        self.assertEqual(validate_table_reconciliation(blk), [])
        self.assertTrue(replay_table_reconciliation(blk, docs)["ok"])

    def test_table_additive_fields_do_not_break_replay(self):
        # Pre-40.1 blocks (additive keys absent in stored) still replay;
        # flipping a PRESENT basis/unit_kind/filed_as_of + rehash must FAIL.
        docs = _filing_pair()
        blk = build_table_reconciliation_block(
            reconcile_tables(docs), roles=["base", "amend"])
        self.assertTrue(replay_table_reconciliation(blk, docs)["ok"])
        pre = copy.deepcopy(blk)
        for it in pre["items"]:
            for k in ("basis", "unit_kind", "filed_as_of"):
                it.pop(k, None)
            for sub in ("chain", "alternatives"):
                for cl in it.get(sub) or []:
                    for k in ("basis", "unit_kind", "filed_as_of"):
                        cl.pop(k, None)
        pre.pop("filed_as_of", None)
        pre["reconciliation_sha256"] = table_reconciliation_sha256(pre)
        self.assertEqual(validate_table_reconciliation(pre), [])
        self.assertTrue(replay_table_reconciliation(pre, docs)["ok"])
        forged = copy.deepcopy(blk)
        forged["items"][0]["basis"] = (
            "non_gaap" if forged["items"][0].get("basis") != "non_gaap" else "gaap")
        forged["reconciliation_sha256"] = table_reconciliation_sha256(forged)
        self.assertFalse(replay_table_reconciliation(forged, docs)["ok"])
        forged2 = copy.deepcopy(blk)
        forged2["items"][0]["superseded"] = [1.0]
        forged2["reconciliation_sha256"] = table_reconciliation_sha256(forged2)
        self.assertFalse(replay_table_reconciliation(forged2, docs)["ok"])

    def test_firewall_block_validate_replay(self):
        docs = _filing_pair()
        res = certify_external(docs, CLAIMS, predicate=PRED)
        blk = build_firewall_verdicts_block(res, CLAIMS, predicate=PRED)
        self.assertEqual(validate_firewall_verdicts(blk), [])
        self.assertTrue(replay_firewall_verdicts(blk, docs)["ok"])
        self.assertEqual(blk["summary"]["total"], 2)

    def test_table_filed_as_of_out_of_order_replay(self):
        docs = _filing_pair()
        rev = [docs[1], docs[0]]
        rec = reconcile_tables(rev, filed_as_of=["2025-03-01", "2025-02-01"])
        self.assertTrue(rec["order_corrected_by_filed_as_of"])
        blk = build_table_reconciliation_block(rec, roles=["amend", "base"])
        self.assertEqual(blk["filed_as_of"], ["2025-02-01", "2025-03-01"])
        self.assertEqual(validate_table_reconciliation(blk), [])
        self.assertTrue(replay_table_reconciliation(blk, rev)["ok"])
        bundle = build_cert_bundle(rev, PRED, table_reconciliation=rec)
        self.assertTrue(verify_cert_bundle(bundle, rev)["ok"])

    def test_firewall_block_l4_inputs_replay(self):
        docs = _filing_pair()
        rec = reconcile_tables(docs)
        claims = CLAIMS + [{"claim_id": "c3", "field": "total_revenue",
                            "value": "$840,000,000", "verbatim": "Total Revenue",
                            "row_key": "total revenue", "period_key": "2024"}]
        kw = dict(tables_reconciliation=rec, rule_program=CAP_PROG,
                  basket_items=[{"item_id": "i1", "amount": "$6M"}],
                  heal_crops=[{"crop_sha256": "a" * 64}],
                  valid_as_of="2025-06-30", filed_as_of="2025-03-01")
        res = certify_external(docs, claims, **kw)
        blk = build_firewall_verdicts_block(res, claims, **kw)
        self.assertEqual(validate_firewall_verdicts(blk), [])
        self.assertEqual(blk["valid_as_of"], "2025-06-30")
        self.assertEqual(blk["filed_as_of"], "2025-03-01")
        self.assertTrue(replay_firewall_verdicts(blk, docs)["ok"])
        forged = copy.deepcopy(blk)
        _row = next(i for i in forged["tables_reconciliation"]["items"]
                    if i.get("row_key") == "total revenue")
        _row["value"] = 1.0
        forged["firewall_sha256"] = firewall_verdicts_sha256(forged)
        self.assertFalse(replay_firewall_verdicts(forged, docs)["ok"])

    def test_build_rejects_wrong_table_tol_and_missing_claims(self):
        docs = _filing_pair()
        rec = reconcile_tables(docs)
        with self.assertRaises(ValueError):
            build_cert_bundle(docs, PRED, table_reconciliation=rec,
                              table_tol=5e8)
        with self.assertRaises(ValueError):
            build_cert_bundle(docs, PRED,
                              firewall_verdicts=certify_external(docs, CLAIMS))


class TestBundleWiring(unittest.TestCase):
    def test_full_bundle_verify_paths(self):
        docs, bundle = _full_bundle()
        self.assertEqual(bundle["proof_version"], "qleric-proof/v1")
        self.assertEqual(CERT_PROOF_VERSION, "qleric-proof/v1")
        for key in ("program_trace", "table_reconciliation", "firewall_verdicts"):
            self.assertIn(key, bundle)
        self.assertEqual(validate_cert_bundle(bundle), [])
        rep = verify_cert_bundle(bundle)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertIs(rep["checks"]["program_trace"], True)
        self.assertIs(rep["checks"]["table_reconciliation"], True)
        self.assertIs(rep["checks"]["firewall_verdicts"], True)
        rep_docs = verify_cert_bundle(bundle, docs)
        self.assertTrue(rep_docs["ok"], rep_docs["errors"])

    def test_legacy_bundle_unchanged(self):
        docs, bundle = _full_bundle()
        legacy = build_cert_bundle(docs, PRED)
        for key in ("program_trace", "table_reconciliation", "firewall_verdicts"):
            self.assertNotIn(key, legacy)
        self.assertEqual(validate_cert_bundle(legacy), [])
        rep = verify_cert_bundle(legacy, docs)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertIsNone(rep["checks"]["table_reconciliation"])
        self.assertIsNone(rep["checks"]["firewall_verdicts"])
        self.assertIsNone(rep["checks"]["program_trace"])


class TestTamperVectors(unittest.TestCase):
    """Rehashed (block-sha + bundle-sha) payloads must FAIL verify."""

    def _vectors(self):
        def via(path):
            def wrap(fn):
                def mut(b):
                    fn(b)
                    return _rehash_all(b)
                return mut
            return wrap

        def _flip_status(b):
            item = b["table_reconciliation"]["items"][0]
            item["status"] = "RESTATED" if item["status"] != "RESTATED" else "UNCHANGED"

        def _flip_verdict(b):
            row = b["firewall_verdicts"]["results"][0]
            row["verdict"] = "REJECTED" if row["verdict"] != "REJECTED" else "VERIFIED"

        def _flip_basis(b):
            item = b["table_reconciliation"]["items"][0]
            item["basis"] = "non_gaap" if item.get("basis") != "non_gaap" else "gaap"
            item["unit_kind"] = "per_share" if item.get("unit_kind") != "per_share" else "amount"

        return {
            "program_leaf_raw_value": via(None)(lambda b: b["program_trace"]["leaves"][0]
                .__setitem__("raw_value", "$999M")),
            "program_basket_cap": via(None)(lambda b: b["program_trace"]["baskets"][0]
                ["aggregate"]["cap"].__setitem__("value", 1.0)),
            "program_verdict_flip": via(None)(lambda b: b["program_trace"]
                .__setitem__("verdict", "BREACHED")),
            "program_input_field_value": via(None)(lambda b: b["program_trace"]["inputs"]
                ["fields"]["metric"].__setitem__("value", "$1")),
            "program_outcome_flip": via(None)(lambda b: b["program_trace"]
                .__setitem__("outcome", "DENY")),
            "recon_item_value": via(None)(lambda b: b["table_reconciliation"]["items"][0]
                .__setitem__("value", 1.0)),
            "recon_item_status_flip": via(None)(_flip_status),
            "recon_superseded": via(None)(lambda b: b["table_reconciliation"]["items"][0]
                .__setitem__("superseded", [1.0])),
            "recon_delta": via(None)(lambda b: b["table_reconciliation"]["items"][0]
                .__setitem__("delta", 999.0)),
            "recon_chain_value": via(None)(lambda b: b["table_reconciliation"]["items"][0]
                ["chain"][0].__setitem__("scaled_value", 1.0)),
            "recon_provenance_doc": via(None)(lambda b: b["table_reconciliation"]["items"][0]
                .__setitem__("doc_id", "forged.html")),
            "recon_decision_flip": via(None)(lambda b: b["table_reconciliation"]
                .__setitem__("decision", "NEEDS_REVIEW")),
            "recon_alias_forge": via(None)(lambda b: b["table_reconciliation"]["alias_map"]
                .__setitem__("fake row", "total revenue")),
            "recon_basis_unit_forge": via(None)(_flip_basis),
            "firewall_verdict_flip": via(None)(_flip_verdict),
            "firewall_code_flip": via(None)(lambda b: (
                b["firewall_verdicts"]["results"][0].__setitem__("verdict", "REJECTED"),
                b["firewall_verdicts"]["results"][0].__setitem__("code", "REJECTED_UNGROUNDED"))),
            "firewall_claim_value": via(None)(lambda b: b["firewall_verdicts"]["claims"][0]
                .__setitem__("value", "$5.00")),
            "firewall_evidence_snippet": via(None)(lambda b: b["firewall_verdicts"]["results"][0]
                ["evidence"].__setitem__("snippet", "fabricated span")),
            "firewall_summary_count": via(None)(lambda b: b["firewall_verdicts"]["summary"]
                .__setitem__("verified", 99)),
            "firewall_block_sha_swap": lambda b: _rehash(b),
            "recon_block_sha_swap": lambda b: _rehash(b),
            "corpus_sha_swap": via(None)(lambda b: b
                .__setitem__("corpus_sha256", "0" * 64)),
            "partition_sha_swap": via(None)(lambda b: b
                .__setitem__("partition_sha256", "1" * 64)),
            "predicate_target_swap": via(None)(lambda b: b["predicate_spec"]
                ["target_entities"].__setitem__(slice(None), ["Nonexistent Entity"])),
            "bundle_verdict_flip": via(None)(lambda b: b
                .__setitem__("verdict", "PRESENT")),
        }

    def test_tamper_vectors_fail_verify(self):
        docs, bundle = _full_bundle()
        vectors = self._vectors()
        self.assertGreaterEqual(len(vectors), 15)
        for name, mut in vectors.items():
            with self.subTest(vector=name):
                bad = mut(copy.deepcopy(bundle))
                if name == "firewall_block_sha_swap":
                    bad["firewall_verdicts"]["results"][0]["reason"] = "forged"
                    _rehash(bad)
                if name == "recon_block_sha_swap":
                    bad["table_reconciliation"]["items"][0]["delta"] = 123.0
                    _rehash(bad)
                self.assertNotEqual(_strip_shas(bad), _strip_shas(bundle),
                                    f"{name}: mutator no-op (payload unchanged)")
                rep = verify_cert_bundle(bad, docs)
                self.assertFalse(rep["ok"], f"{name} verified: {rep}")
                self.assertTrue(rep["errors"], f"{name}: ok=False with empty errors")


class TestLegacyLeg37BackCompat(unittest.TestCase):
    def test_leg37_bundles_verify_unchanged(self):
        cases = []
        for maker in (leg37._clean, leg37._threshold, leg37._hole,
                      leg37._extraction, leg37._corpus, leg37._derived,
                      leg37._crop, leg37._repair):
            made = maker()
            docs, bundle = made[0], made[1]
            cases.append((maker.__name__ if hasattr(maker, "__name__") else "case",
                          docs, bundle))
        self.assertEqual(len(cases), 8)
        for name, docs, bundle in cases:
            with self.subTest(case=name):
                self.assertEqual(bundle["proof_version"], "qleric-proof/v1")
                self.assertNotIn("table_reconciliation", bundle)
                self.assertNotIn("firewall_verdicts", bundle)
                self.assertEqual(validate_cert_bundle(bundle), [])
                rep = verify_cert_bundle(bundle, docs)
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertIsNone(rep["checks"]["table_reconciliation"])
                self.assertIsNone(rep["checks"]["firewall_verdicts"])
                page = export_audit_html(bundle)
                self.assertNotIn("Table reconciliation", page)
                self.assertNotIn("External-claim firewall audit", page)


class TestViewerUpgrade(unittest.TestCase):
    def test_sections_present_and_perf(self):
        _docs, bundle = _full_bundle()
        t0 = time.perf_counter()
        page = export_audit_html(bundle)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.050, f"render took {elapsed:.3f}s")
        self.assertIn("RuleProgram trace (collapsible formula AST)", page)
        self.assertIn("<details>", page)
        self.assertIn("Table reconciliation — restated vs original", page)
        self.assertIn("total revenue", page)
        self.assertIn("External-claim firewall audit", page)
        self.assertIn('badge green', page)
        self.assertIn('badge red', page)  # HAS_REJECTIONS + rejected claim c2
        self.assertNotIn("<script", page.lower())
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)
        self.assertNotIn('src="http', page)
        self.assertNotIn('href="http', page)

    def test_signed_amounts_and_conflict_row(self):
        docs = _filing_pair()
        bundle = build_cert_bundle(docs, PRED,
                                   table_reconciliation=reconcile_tables(docs))
        page = export_audit_html(bundle)
        self.assertIn("-18,000,000", page)  # signed, scaled, never magnitude-only

        drift1 = _html_with_table("<p>Annual Statements ($ in millions)</p>",
                                  ["Line Item", "2024"], [["Total Revenue", "$900"]])
        drift2 = _html_with_table("<p>Annual Statements ($ in millions)</p>",
                                  ["Line Item", "2024"], [["Total Revenue", "$840"]])
        drift_docs = [("f1.html", drift1, "base"), ("f2.html", drift2, "peer")]
        drift_bundle = build_cert_bundle(
            drift_docs, PRED,
            table_reconciliation=reconcile_tables(drift_docs))
        dpage = export_audit_html(drift_bundle)
        self.assertIn("CONFLICT — no winner", dpage)
        self.assertIn("900,000,000", dpage)
        self.assertIn("840,000,000", dpage)
        self.assertIn('class="red"', dpage)

    def test_xss_payloads_escaped(self):
        _docs, bundle = _full_bundle()
        bad = copy.deepcopy(bundle)
        payload = '<img src=x onerror=alert(1)>'
        bad["table_reconciliation"]["items"][0]["row_key"] = payload
        bad["firewall_verdicts"]["results"][0]["reason"] = payload
        bad["program_trace"]["leaves"][0]["verbatim"] = payload
        page = export_audit_html(bad)
        self.assertNotIn(payload, page)
        self.assertNotIn("<script", page.lower())
        self.assertIn(html_mod.escape(payload, quote=True), page)

    def test_firewall_rounding_columns(self):
        _docs, bundle = _full_bundle()
        bad = copy.deepcopy(bundle)
        ev = bad["firewall_verdicts"]["results"][0].setdefault("evidence", {})
        ev["ulp_tol"] = 500.0
        ev["latest_value"] = 412814000.0
        ev["claimed_precision"] = 100000.0
        page = export_audit_html(bad)
        self.assertIn("rounding ≤½ULP", page)
        self.assertIn("412,814,000", page)
        self.assertIn("ulp_tolerance", page)


if __name__ == "__main__":
    unittest.main()
