"""Hermetic $0 tests for Leg 37: qleric-proof/v1 cert bundles + HTML viewer.

Covers cert schema rejection, offline replay of v4 bundles and wrapped
legacy proofs (v1 extraction, v2 corpus, real Leg 27 derived_fields AST,
Leg 24 crop_sha256 vlm-crop, Leg 26 repair trace), rehash tamper vectors
that only document replay can catch, viewer Green/Amber/Red rendering
with XSS escaping, and `qleric audit` CLI exit codes (0/1/2, --html).
"""
from __future__ import annotations

import copy
import html as html_mod
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import fitz

from qleric import export_corpus_proof, export_proof, parse, query
from qleric.cli import _load_doc, main
from qleric.documents import Document, Page
from qleric.heal import heal_field_result, verify_repair_trace
from qleric.highlight import find_bboxes
from qleric.schema import query_schema
from qleric.verify import (
    build_cert_bundle,
    cert_bundle_sha256,
    export_audit_html,
    validate_cert_bundle,
    verify_cert_bundle,
    verify_proof,
    wrap_legacy_proof,
    write_audit_html,
)
from qleric.verify.invariants import check_invariants

SPEC = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}

_BOILER = ("Section {k} Notices.\nNotices must be delivered in writing to the "
           "addresses in the signature block upon confirmed receipt via courier.")
_OP = "The Company shall not restrict assignment upon Change of Control."
_OP_AMT = ("The Company restriction applies to a fee amount of $50,000,000 upon "
           "assignment and Change of Control.")


def _pages(texts, **meta):
    return Document(format="TXT",
                    pages=[Page(number=i + 1, text=t) for i, t in enumerate(texts)],
                    meta=dict(meta))


def _bundle(docs, **kw):
    return build_cert_bundle(docs, SPEC, **kw)


def _clean_docs(alt=False):
    texts = [_BOILER.format(k=20), f"Section 9 Fee.\n{_OP}\n",
             _BOILER.format(k=99 if alt else 21)]
    return [("d1", _pages(texts), "base")]


def _derived_case():
    """Real Leg 27 derived_fields AST proof via query_schema."""
    doc = _pages(["Senior Debt: $5,000,000.00\nUnrestricted Cash: $1,250,000.00\n"])
    schema = {"schema_version": "2.0", "domain_id": "leg37",
              "fields": [{"name": "debt", "type": "money", "anchors": ["Senior Debt"]},
                         {"name": "cash", "type": "money",
                          "anchors": ["Unrestricted Cash"]}],
              "derived_fields": [{"name": "net", "type": "money", "currency": "USD",
                                  "expr": {"op": "sub", "args": [{"field": "debt"},
                                                                   {"field": "cash"}]}}]}
    res = query_schema(doc, schema, None, deep=False)
    proof = json.loads(json.dumps(export_proof(res, doc)))
    rec = (proof.get("fields") or {}).get("net") or {}
    assert rec.get("grounded") and rec.get("value") == 3750000.0 \
        and isinstance(rec.get("derivation"), dict), rec
    return doc, proof


def _render_png(w, h, draw_fn):
    d = fitz.open()
    p = d.new_page(width=w, height=h)
    draw_fn(p, w, h)
    png = p.get_pixmap(dpi=100).tobytes("png")
    d.close()
    return png


def _visual_pdf():
    d = fitz.open()
    pg = d.new_page(width=612, height=792)
    pg.insert_text((50, 70), "Approval Section", fontsize=12)
    pg.insert_text((50, 92), "Figure 1: Executive Sign-Off Checkbox", fontsize=11)
    icon_png = _render_png(20, 20, lambda p, w, h: p.draw_circle(
        (10, 10), 6, color=(0, 0, 1), fill=(0, 0, 1)))
    pg.insert_image(fitz.Rect(50, 20, 68, 38), stream=icon_png)
    bar_png = _render_png(300, 16, lambda p, w, h: p.draw_rect(
        fitz.Rect(0, 4, w, 10), fill=(0, 0, 0)))
    pg.insert_image(fitz.Rect(50, 44, 550, 52), stream=bar_png)

    def _draw_cb(p, w, h):
        p.draw_rect(fitz.Rect(16, 16, 44, 44), color=(0, 0, 0), width=2)
        p.draw_line((20, 20), (40, 40), color=(0, 0, 0), width=2.5)
        p.draw_line((40, 20), (20, 40), color=(0, 0, 0), width=2.5)
        p.insert_text((56, 36), "APPROVED", fontsize=16, color=(0, 0, 0))

    pg.insert_image(fitz.Rect(50, 110, 290, 190), stream=_render_png(240, 80, _draw_cb))
    raw = d.tobytes()
    d.close()
    return raw


def _crop_case():
    """Real Leg 24 crop_sha256 proof: visual=True with a $0 stub VLM."""
    pdf = _visual_pdf()
    doc = parse(pdf, "pdf")
    field = {"name": "approval_status",
             "hint": "Whether the Executive Sign-Off checkbox is Approved or Rejected",
             "strategy": "llm"}
    res = query(doc, [field], pdf, deep=False, coverage="full", visual=True,
                visual_fn=lambda s, u, im, h: {"fields": {"approval_status": {
                    "value": "Approved", "confidence": "high"}}})
    proof = json.loads(json.dumps(export_proof(res, doc)))
    rec = (proof.get("fields") or {}).get("approval_status") or {}
    assert rec.get("source") == "vlm-crop" and len(rec.get("crop_sha256") or "") == 64, rec
    return pdf, doc, proof


def _repair_case():
    """Real Leg 26 repair trace: blind-oracle heal over a 3-number PDF."""
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 72), "Alpha 800")
    pg.insert_text((72, 100), "Beta 150")
    pg.insert_text((72, 128), "Total 950")
    pdf = d.tobytes()
    d.close()
    doc = Document(format="PDF", pages=[Page(
        number=1, text="Alpha 300 Beta 150 Total 950", ocr=True)])
    fields = {
        "a": {"value": "300", "verbatim": "Alpha 300", "page_number": 1,
              "grounded": True, "confidence": "high",
              "bbox": [find_bboxes(pdf, 1, "800")[0]]},
        "b": {"value": "150", "verbatim": "Beta 150", "page_number": 1,
              "grounded": True, "confidence": "high",
              "bbox": [find_bboxes(pdf, 1, "150")[0]]},
        "total": {"value": "950", "verbatim": "Total 950", "page_number": 1,
                  "grounded": True, "confidence": "high",
                  "bbox": [find_bboxes(pdf, 1, "950")[0]]},
    }
    invs = [("sum_eq", ["a", "b"], "total", 0.01)]
    viols = check_invariants(fields, invs)
    assert len(viols) == 1
    summary = heal_field_result(
        fields, viols, doc, pdf_data=pdf,
        heal_fn=lambda s, u, imgs, h: {"transcription": "800",
                                       "has_parentheses": False, "has_minus": False,
                                       "scale_text": None, "confidence": "high"})
    trace = summary.get("repair_trace") or []
    assert summary.get("repaired") and len(trace) == 1 \
        and trace[0].get("status") == "repaired", summary
    return pdf, doc, fields, trace


_CACHE: dict = {}


def _cached(key, maker):
    if key not in _CACHE:
        _CACHE[key] = maker()
    return _CACHE[key]


def _clean():
    return _cached("clean", lambda: (_clean_docs(), _bundle(_clean_docs())))


def _clean_alt():
    def make():
        docs = _clean_docs(alt=True)
        return docs, _bundle(docs)
    return _cached("clean_alt", make)


def _threshold():
    def make():
        docs = [("d1", _pages([
            "Section 6 Cap.\nThe Company restriction applies to a fee amount of $4,000 upon "
            "assignment and Change of Control.\n"]), "base")]
        return docs, _bundle(docs)
    return _cached("threshold", make)


def _hole():
    def make():
        docs = [("d1", _pages([_BOILER.format(k=70), _OP],
                               low_quality_scan_pages=[2]), "base")]
        return docs, _bundle(docs)
    return _cached("hole", make)


def _extraction():
    def make():
        doc = _pages(["Section 1.1 Pricing.\nAnnual Fee: $1,500\n",
                      _BOILER.format(k=120)])
        fields = [{"name": "annual_fee", "strategy": "local", "hint": "annual fee",
                   "anchors": ["Annual Fee"], "match_first": True,
                   "normalize": r"Annual Fee:\s*(\$[\d,]+)"}]
        res = query(doc, fields, deep=False, coverage="full")
        proof = json.loads(json.dumps(export_proof(res, doc)))
        docs = [("d1", doc, "base")]
        return docs, _bundle(docs, legacy_proofs=[proof])
    return _cached("extraction", make)


def _corpus():
    def make():
        d1 = _pages(["Section 1.1 Pricing.\nAnnual Fee: $2,000\n"])
        d2 = _pages([_BOILER.format(k=160)])
        items = [("d1", d1, "base"), ("d2", d2, "filing")]
        proof = json.loads(json.dumps(export_corpus_proof(items, {})))
        return items, _bundle(items, legacy_proofs=[proof])
    return _cached("corpus", make)


def _derived():
    def make():
        doc, proof = _derived_case()
        docs = [("d1", doc, "base")]
        return docs, _bundle(docs, legacy_proofs=[proof]), proof
    return _cached("derived", make)


def _crop():
    def make():
        pdf, doc, proof = _crop_case()
        docs = [("d1", doc, "base")]
        return docs, _bundle(docs, legacy_proofs=[proof]), pdf, proof
    return _cached("crop", make)


def _repair():
    def make():
        pdf, doc, fields, trace = _repair_case()
        proof = {"repair_trace": trace, "fields": copy.deepcopy(fields)}
        docs = [("d1", doc, "base")]
        return docs, _bundle(docs, legacy_proofs=[proof]), pdf, fields, trace
    return _cached("repair", make)


def _legacy_proof(bundle, kind=None):
    for lp in bundle.get("legacy_proofs") or []:
        if kind is None or lp.get("kind") == kind:
            return lp.get("proof") or {}
    return {}


class TestSchemaErrors(unittest.TestCase):
    def test_valid_bundle_schema_ok(self):
        _docs, bundle = _clean()
        self.assertEqual(validate_cert_bundle(bundle), [])

    def test_garbage_bundles_rejected(self):
        for garbage in (None, [], {}, {"proof_version": "nope"},
                        {"proof_version": "qleric-proof/v1"}):
            with self.subTest(garbage=garbage):
                self.assertTrue(validate_cert_bundle(garbage))

    def test_mutated_schema_fields_rejected(self):
        _docs, bundle = _clean()
        mutations = [
            lambda b: b.pop("bundle_sha256"),
            lambda b: b.update({"proof_version": "qleric-proof/v2"}),
            lambda b: b.update({"verdict": "MAYBE_CERTIFIED"}),
            lambda b: b.update({"corpus_sha256": "zz"}),
            lambda b: b.update({"coverage_summary": {}}),
            lambda b: b["coverage_summary"]["counts"].update({"BOGUS_CLASS": 1}),
            lambda b: b.update({"legacy_proofs": [{"kind": "bogus", "proof": {}}]}),
        ]
        for mut in mutations:
            with self.subTest(mut=mut):
                bad = copy.deepcopy(bundle)
                mut(bad)
                self.assertTrue(validate_cert_bundle(bad))
                self.assertFalse(verify_cert_bundle(bad, _docs)["ok"])

    def test_wrap_legacy_proof_kinds(self):
        self.assertEqual(
            wrap_legacy_proof({"doc_sha256": "0" * 64})["kind"], "extraction")
        self.assertEqual(
            wrap_legacy_proof({"manifest": {}, "corpus_sha256": "0" * 64})["kind"],
            "corpus")
        self.assertEqual(
            wrap_legacy_proof({"repair_trace": []})["kind"], "repair")
        wrapped = wrap_legacy_proof({"repair_trace": []})
        self.assertEqual(wrap_legacy_proof(wrapped), wrapped)
        with self.assertRaises(ValueError):
            wrap_legacy_proof({"unrecognized": 1})
        with self.assertRaises(ValueError):
            wrap_legacy_proof([])  # type: ignore[arg-type]


class TestCertReplay(unittest.TestCase):
    def test_clean_hole_threshold_replay_ok(self):
        for maker in (_clean, _hole, _threshold):
            with self.subTest(maker=maker.__name__):
                docs, bundle = maker()[:2]
                self.assertEqual(validate_cert_bundle(bundle), [])
                rep = verify_cert_bundle(bundle, docs)
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertTrue(rep["checks"]["legacy"])

    def test_legacy_extraction_and_corpus_replay_ok(self):
        for maker in (_extraction, _corpus):
            with self.subTest(maker=maker.__name__):
                docs, bundle = maker()[:2]
                rep = verify_cert_bundle(bundle, docs)
                self.assertTrue(rep["ok"], rep["errors"])

    def test_derived_ast_legacy_replay(self):
        docs, bundle, proof = _derived()
        rec = proof["fields"]["net"]
        deriv = rec["derivation"]
        self.assertTrue(rec["grounded"])
        self.assertEqual(rec["value"], 3750000.0)
        self.assertEqual(deriv.get("value"), 3750000.0)
        self.assertTrue(deriv.get("op") == "sub"
                        or (deriv.get("expr") or {}).get("op") == "sub")
        rep = verify_cert_bundle(bundle, docs)
        self.assertTrue(rep["ok"], rep["errors"])
        ver = verify_proof(_legacy_proof(bundle, "extraction"), docs[0][1])
        self.assertTrue(ver["ok"], ver["errors"])
        self.assertTrue(ver["checks"]["derivations"])

    def test_crop_legacy_replay_with_pdf_bytes(self):
        docs, bundle, pdf, proof = _crop()
        rec = proof["fields"]["approval_status"]
        self.assertEqual(rec["source"], "vlm-crop")
        self.assertEqual(len(rec["crop_sha256"]), 64)
        rep = verify_cert_bundle(bundle, docs)
        self.assertTrue(rep["ok"], rep["errors"])
        ver = verify_proof(proof, docs[0][1], pdf_data=pdf)
        self.assertTrue(ver["ok"], ver["errors"])
        self.assertTrue(ver["checks"]["visual_crops"])

    def test_repair_legacy_replay_with_real_trace(self):
        docs, bundle, pdf, fields, trace = _repair()
        self.assertEqual(len(trace), 1)
        entry = trace[0]
        self.assertEqual(entry["status"], "repaired")
        self.assertEqual(entry["field_or_cell"], "a")
        self.assertEqual(entry["before_value"], 300.0)
        self.assertEqual(entry["after_value"], 800.0)
        self.assertEqual(len(entry["crop_sha256"]), 64)
        self.assertEqual(_legacy_proof(bundle, "repair")["repair_trace"], trace)
        ok, errs = verify_repair_trace(trace, fields, docs[0][1], pdf_data=pdf)
        self.assertTrue(ok, errs)
        rep = verify_cert_bundle(bundle, docs)
        self.assertTrue(rep["ok"], rep["errors"])


class TestTamperVectors(unittest.TestCase):
    def _rejected(self, bundle, docs, mut, *, rehash=False):
        bad = copy.deepcopy(bundle)
        mut(bad)
        if rehash:
            bad["bundle_sha256"] = cert_bundle_sha256(bad)
        rep = verify_cert_bundle(bad, docs)
        self.assertFalse(rep["ok"], "tamper not caught")
        return rep

    def test_witness_and_hole_tamper(self):
        tdocs, tbundle = _threshold()
        self._rejected(tbundle, tdocs,
                       lambda b: b["exclusion_witnesses"][0]["evidence"].update(
                           {"via_page": 999}))
        self._rejected(tbundle, tdocs,
                       lambda b: b["exclusion_witnesses"].pop(), rehash=True)
        hdocs, hbun = _hole()
        self._rejected(hbun, hdocs, lambda b: b.update({"verdict": "ABSENT_CERTIFIED"}))
        self._rejected(hbun, hdocs, lambda b: b.update({"unverified_holes": []}))
        self._rejected(hbun, hdocs, lambda b: b.update({"unverified_holes": []}),
                       rehash=True)

    def test_hash_lock_and_corpus_tamper(self):
        docs, bundle = _clean()
        self._rejected(bundle, docs, lambda b: b.update({"corpus_sha256": "0" * 64}))
        self._rejected(bundle, docs, lambda b: b["operative_units"].pop())
        _adocs, alt = _clean_alt()
        other_sha = _clean()[1]["corpus_sha256"]
        self._rejected(alt, _adocs,
                       lambda b: b.update({"corpus_sha256": other_sha}), rehash=True)

    def test_legacy_tamper_vectors_rehashed(self):
        edocs, ebundle = _extraction()[:2]
        self._rejected(
            ebundle, edocs,
            lambda b: b["legacy_proofs"][0]["proof"]["fields"]["annual_fee"].update(
                {"value": "$9,999"}), rehash=True)
        ddocs, dbundle, _proof = _derived()
        self._rejected(
            dbundle, ddocs,
            lambda b: b["legacy_proofs"][0]["proof"]["fields"]["net"].update(
                {"value": 1.0}), rehash=True)
        rdocs, rbundle = _repair()[0], _repair()[1]
        self._rejected(
            rbundle, rdocs,
            lambda b: b["legacy_proofs"][0]["proof"]["repair_trace"][0].update(
                {"after_value": 999.0}), rehash=True)
        self._rejected(
            rbundle, rdocs,
            lambda b: b["legacy_proofs"][0]["proof"]["repair_trace"][0].update(
                {"crop_sha256": "0" * 64}), rehash=True)
        cdocs, cbundle = _crop()[0], _crop()[1]
        self._rejected(
            cbundle, cdocs,
            lambda b: b["legacy_proofs"][0]["proof"]["fields"]["approval_status"].update(
                {"verbatim_caption": "Fabricated Nonexistent Caption"}), rehash=True)


class TestViewerRendering(unittest.TestCase):
    def test_green_amber_red_sections(self):
        _docs, clean = _clean()
        clean_html = export_audit_html(clean)
        self.assertIn('class="card green"', clean_html)
        self.assertIn(_OP[:30], clean_html)
        _tdocs, thresh = _threshold()
        thresh_html = export_audit_html(thresh)
        self.assertIn('class="card amber"', thresh_html)
        self.assertIn("BELOW_AST_THRESHOLD", thresh_html)
        _hdocs, hole = _hole()
        hole_html = export_audit_html(hole)
        self.assertIn('class="card red"', hole_html)
        self.assertIn("LOW_QUALITY_SCAN", hole_html)

    def test_derived_ast_card_green(self):
        _docs, bundle, _proof = _derived()
        page_html = export_audit_html(bundle)
        self.assertIn("algebra derivation AST", page_html)
        self.assertIn('class="card green"', page_html)
        self.assertIn("3750000", page_html)

    def test_crop_card_green(self):
        _docs, bundle, _pdf, proof = _crop()
        sha = proof["fields"]["approval_status"]["crop_sha256"]
        page_html = export_audit_html(bundle)
        self.assertIn("<figure>", page_html)
        self.assertIn(f"crop_sha256: {sha}", page_html)
        self.assertIn('class="card green"', page_html)

    def test_repair_diff_card_amber(self):
        _docs, bundle = _repair()[:2]
        page_html = export_audit_html(bundle)
        self.assertIn("heal repair diff - a", page_html)
        self.assertIn('class="card amber"', page_html)
        self.assertIn("300.0", page_html)
        self.assertIn("800.0", page_html)

    def test_xss_payloads_escaped(self):
        payloads = [
            "<script>alert(1)</script>",
            "<img src=x onerror=alert(1)>",
            '"><svg onload=alert(1)>',
            "<iframe src='http://evil.example/x'></iframe>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                spec = {**SPEC, "predicate_id": "p_xss",
                        "statement": (f"No operative clause restricts assignment "
                                      f"({payload}) above the threshold as of the cutoff date")}
                docs = [("d1", _pages([_BOILER.format(k=20),
                                        f"{payload}\nSection 9 Fee.\n{_OP_AMT}\n"]), "base")]
                bundle = build_cert_bundle(docs, spec)
                page_html = export_audit_html(bundle)
                self.assertNotIn(payload, page_html)
                self.assertNotIn("<script", page_html.lower())
                self.assertNotIn('src="http', page_html)
                self.assertNotIn('href="http', page_html)
                self.assertIn(html_mod.escape(payload, quote=True), page_html)

    def test_offline_no_external_refs(self):
        _docs, bundle = _clean()
        page_html = export_audit_html(bundle)
        self.assertNotIn("<script", page_html.lower())
        self.assertNotIn("<link", page_html)
        self.assertNotIn('src="http', page_html)
        self.assertNotIn('href="http', page_html)

    def test_write_audit_html_roundtrip(self):
        _docs, bundle = _clean()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "audit.html"
            returned = write_audit_html(bundle, out)
            self.assertEqual(returned, out)
            self.assertEqual(out.read_text(encoding="utf-8"),
                             export_audit_html(bundle))


class TestAuditCli(unittest.TestCase):
    def _setup(self, base: Path):
        text = _BOILER.format(k=20) + f"\nSection 9 Fee.\n{_OP}\n"
        doc_path = base / "d1.txt"
        doc_path.write_text(text, encoding="utf-8")
        _data, _ext, doc = _load_doc(str(doc_path), None, detect_strikethroughs=True)
        bundle = build_cert_bundle([("d1", doc, "base")], SPEC)
        cert_path = base / "cert.json"
        cert_path.write_text(json.dumps(bundle), encoding="utf-8")
        return cert_path, doc_path, bundle

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["audit", *[str(a) for a in argv]])
        try:
            report = json.loads(out.getvalue())
        except json.JSONDecodeError:
            report = {}
        return rc, report, err.getvalue()

    def test_valid_exit0(self):
        with tempfile.TemporaryDirectory() as td:
            cert, doc_path, _b = self._setup(Path(td))
            rc, rep, _err = self._run(cert, doc_path, "--doc-ids", "d1")
            self.assertEqual(rc, 0)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["exit_code"], 0)

    def test_tampered_exit1(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cert, doc_path, bundle = self._setup(base)
            bad = copy.deepcopy(bundle)
            bad["operative_units"] = []
            bad_path = base / "cert_bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            rc, rep, _err = self._run(bad_path, doc_path, "--doc-ids", "d1")
            self.assertEqual(rc, 1)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["exit_code"], 1)

    def test_html_emitted_on_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cert, doc_path, bundle = self._setup(base)
            html_path = base / "audit.html"
            rc, rep, _err = self._run(cert, doc_path, "--doc-ids", "d1",
                                      "--html", html_path)
            self.assertEqual(rc, 0)
            self.assertTrue(rep["ok"])
            self.assertTrue(html_path.exists())
            page_html = html_path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", page_html)
            self.assertIn("qleric-proof/v1 audit", page_html)
            self.assertNotIn("<script", page_html.lower())
            bad = copy.deepcopy(bundle)
            bad["operative_units"] = []
            bad_path = base / "cert_bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            bad_html = base / "audit_bad.html"
            rc, rep, _err = self._run(bad_path, doc_path, "--doc-ids", "d1",
                                      "--html", bad_html)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["ok"])
            self.assertTrue(bad_html.exists())

    def test_html_write_failure_exit2(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cert, doc_path, _b = self._setup(base)
            rc, rep, err = self._run(cert, doc_path, "--doc-ids", "d1",
                                     "--html", base / "missing_dir" / "audit.html")
            self.assertEqual(rc, 2)
            self.assertEqual(rep["exit_code"], 2)
            self.assertIn("html_error", rep)
            self.assertIn("cannot write html", err)

    def test_schema_and_io_exit2(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cert, doc_path, _b = self._setup(base)
            garbage = base / "garbage.json"
            garbage.write_text("{not json", encoding="utf-8")
            cases = [
                ("garbage cert", (garbage, doc_path, "--doc-ids", "d1")),
                ("missing doc", (cert, base / "missing.txt", "--doc-ids", "d1")),
                ("missing cert", (base / "missing.json", doc_path, "--doc-ids", "d1")),
                ("doc-ids mismatch", (cert, doc_path, "--doc-ids", "d1", "d2")),
            ]
            for label, argv in cases:
                with self.subTest(label=label):
                    rc, _rep, _err = self._run(*argv)
                    self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
