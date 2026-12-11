"""Leg 37 CERT_PROTOCOL_AND_VIEWER_SUITE ($0, hermetic).

Hard exit bar (.agents/v4-draft.md Leg 37, n >= 30 bundles + fuzz inputs):
  * 100% schema validation + backward-compatible replay: v4 completeness
    bundles (clean operative, absence, holes, ruled-out witnesses,
    residual-audited, threat pass/fail) plus wrapped legacy v1 extraction
    proofs (export_proof, incl. real Leg 27 derived_fields AST, Leg 24
    crop_sha256 vlm-crop and Leg 26 repair traces), v2 corpus proofs
    (export_corpus_proof) all verify ok offline at $0 with documents.
  * 100% tamper rejection across >= 15 attack vectors, including
    rehashed edits (bundle_sha256 recomputed) that only document replay
    can catch: witness deletion, hidden hole, residual sample edit,
    threat-gate flip, corpus digest swap.
  * Viewer: < 50ms/doc export, 0 network dependencies, 0 XSS vectors
    over hostile payloads in document text, witness evidence, and
    predicate statements (raw payload must not survive escaping).
  * CLI: `qleric audit <cert.json> <docs...> [--html <out.html>]` exit 0
    verified / 1 replay failure / 2 schema-or-IO error, structured JSON
    report; --html emits the offline viewer whenever a report is produced.

Run: python3 -u evals/eval_leg37.py
"""
from __future__ import annotations

import copy
import html as html_mod
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import parse, query  # noqa: E402
from qleric.certify.calibrate import audit_residual_boundary  # noqa: E402
from qleric.certify.eliminate import partition_corpus  # noqa: E402
from qleric.certify.mutate import mutate_corpus, run_threat_model  # noqa: E402
from qleric.certify.readers import AliasGraphReader, ReaderCandidate  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.heal import heal_field_result, verify_repair_trace  # noqa: E402
from qleric.highlight import find_bboxes  # noqa: E402
from qleric.schema import query_schema  # noqa: E402
from qleric.verify import (  # noqa: E402
    build_cert_bundle,
    cert_bundle_sha256,
    export_audit_html,
    export_corpus_proof,
    export_proof,
    validate_cert_bundle,
    verify_cert_bundle,
    verify_proof,
)
from qleric.verify.invariants import check_invariants  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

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


def _pages(texts: list[str], **meta) -> Document:
    return Document(format="TXT",
                    pages=[Page(number=i + 1, text=t) for i, t in enumerate(texts)],
                    meta=dict(meta))


def _boiler(n: int, start: int = 20) -> list[str]:
    return [_BOILER.format(k=start + i) for i in range(n)]


class _SemanticStubReader:
    """Hermetic SemanticLLMReader stand-in (mirrors eval_leg35)."""
    reader_id = "semantic-stub"

    def read(self, docs, spec, slices=None):
        from qleric.certify.readers import _reader_docs, _sentences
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


FULL_READERS = (AliasGraphReader(), _SemanticStubReader())


def _v4_bundles() -> tuple[list, dict]:
    """( [(label, docs, bundle)], {name: (docs, bundle)} anchors )."""
    out: list = []
    anchors: dict = {}

    def add(label, docs, **kw):
        bundle = build_cert_bundle(docs, kw.pop("spec", SPEC), **kw)
        out.append((label, docs, bundle))
        anchors[label] = (docs, bundle)
        return bundle

    for i in range(3):
        docs = [("d1", _pages(_boiler(2, 20 + i) + [f"Section 9 Fee.\n{_OP}\n"]
                              + _boiler(1, 40 + i)), "base")]
        add(f"clean{i}", docs)
    for i in range(2):
        docs = [("d1", _pages(_boiler(4, 50 + 10 * i)), "base")]
        add(f"absence{i}", docs)
    docs = [("d1", _pages(_boiler(1, 70) + [_OP], low_quality_scan_pages=[2]), "base")]
    add("hole", docs)
    docs = [("d1", _pages([
        "Section 6 Cap.\nThe Company restriction applies to a fee amount of $4,000 upon "
        "assignment and Change of Control.\n"]), "base")]
    add("threshold", docs)
    base = _pages(_boiler(1, 80) + ["Section 4 Rent.\nTenant shall pay monthly rent of $10,000.\n"])
    amd1 = _pages(["Amendment No. 1.\nSection 4 is hereby deleted in its entirety.\n"])
    rent_spec = {"predicate_id": "p_rent",
                 "statement": "Tenant shall pay monthly rent of the amount stated as of the cutoff date",
                 "polarity_mode": "unique", "target_entities": ["Tenant"],
                 "deontic_scope": ["pay"], "as_of_date": "2026-06-30"}
    add("superseded", [("base", base, "base"), ("a1", amd1, "amendment")], spec=rent_spec)
    # Residual-audited bundle.
    docs = [("d1", _pages(_boiler(3, 90) + [
        "Assignment paperwork restricts filing upon a change of control form.\n",
        "The filing restriction mentions assignment in passing during a merger discussion.\n",
    ]), "base")]
    part = partition_corpus(docs, SPEC)
    truth = {("d1", 4)}
    rep = audit_residual_boundary(
        part, SPEC,
        lambda u: (str(getattr(getattr(u, "unit", u), "doc_id", "") or ""),
                   int(getattr(getattr(u, "unit", u), "page_number", 0) or 0)) in truth,
        budget=2, seed=0, frontier_cost_per_unit=1.0, local_cost_per_unit=0.01)
    add("residual", docs, partition=part, residual_audit=rep)
    # Threat-model bundles (pass with full stack, fail lexical-only).
    live = [("a", _pages(_boiler(2, 100) + [f"Section 9 Fee.\n{_OP_AMT}\n"]), "base"),
            ("b", _pages(_boiler(2, 110)), "base")]
    run = mutate_corpus(live, SPEC, seed=0)
    rep_pass = run_threat_model(run, SPEC, live_docs=live, readers=FULL_READERS)
    add("threat_pass", live, threat_report=rep_pass, mutation_run=run)
    rep_fail = run_threat_model(run, SPEC, live_docs=live, readers=(AliasGraphReader(),))
    add("threat_fail", live, threat_report=rep_fail, mutation_run=run)
    return out, anchors


def _derived_case():
    """Real Leg 27 derived_fields AST proof (query_schema -> export_proof)."""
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
        and isinstance(rec.get("derivation"), dict), f"derived case failed: {rec}"
    ver = verify_proof(proof, doc)
    assert ver["ok"] and ver["checks"].get("derivations"), \
        f"derived proof replay failed: {ver['errors'][:3]}"
    return doc, proof


def _render_png(w: int, h: int, draw_fn) -> bytes:
    import fitz
    d = fitz.open()
    p = d.new_page(width=w, height=h)
    draw_fn(p, w, h)
    png = p.get_pixmap(dpi=100).tobytes("png")
    d.close()
    return png


def _visual_pdf() -> bytes:
    import fitz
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
    """Real Leg 24 crop_sha256 proof (visual=True + $0 stub VLM, PDF replay)."""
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
    assert rec.get("source") == "vlm-crop" and len(rec.get("crop_sha256") or "") == 64, \
        f"crop case not vlm-crop: {rec}"
    ver = verify_proof(proof, doc, pdf_data=pdf)
    assert ver["ok"], f"crop proof pdf replay failed: {ver['errors'][:3]}"
    return doc, proof


def _repair_case():
    """Real Leg 26 repair trace (blind-oracle heal over a 3-number PDF)."""
    import fitz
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
        and trace[0].get("status") == "repaired", f"repair case failed: {summary}"
    ok, errs = verify_repair_trace(trace, fields, doc, pdf_data=pdf)
    assert ok, f"repair pdf replay failed: {errs[:3]}"
    return doc, {"repair_trace": trace, "fields": copy.deepcopy(fields)}


def _legacy_bundles() -> tuple[list, dict]:
    out: list = []
    anchors: dict = {}
    fields = [{"name": "annual_fee", "strategy": "local", "hint": "annual fee",
               "anchors": ["Annual Fee"], "match_first": True,
               "normalize": r"Annual Fee:\s*(\$[\d,]+)"}]
    for i in range(4):
        amt = 1500 + 250 * i
        doc = _pages([f"Section 1.1 Pricing.\nAnnual Fee: ${amt:,}\n"] + _boiler(2, 120 + 10 * i))
        res = query(doc, fields, deep=False, coverage="full")
        proof = json.loads(json.dumps(export_proof(res, doc)))
        docs = [("d1", doc, "base")]
        bundle = build_cert_bundle(docs, SPEC, legacy_proofs=[proof])
        out.append((f"legacy_extraction{i}", docs, bundle))
        anchors[f"legacy_extraction{i}"] = (docs, bundle)
    for i in range(4):
        amt = 2000 + 500 * i
        d1 = _pages([f"Section 1.1 Pricing.\nAnnual Fee: ${amt:,}\n"])
        d2 = _pages(_boiler(2, 160 + 10 * i))
        items = [("d1", d1, "base"), ("d2", d2, "filing")]
        proof = json.loads(json.dumps(export_corpus_proof(items, {})))
        bundle = build_cert_bundle(items, SPEC, legacy_proofs=[proof])
        out.append((f"legacy_corpus{i}", items, bundle))
        anchors[f"legacy_corpus{i}"] = (items, bundle)
    ddoc, dproof = _derived_case()
    docs = [("d1", ddoc, "base")]
    bundle = build_cert_bundle(docs, SPEC, legacy_proofs=[dproof])
    out.append(("legacy_derived", docs, bundle))
    anchors["legacy_derived"] = (docs, bundle)
    cdoc, cproof = _crop_case()
    docs = [("d1", cdoc, "base")]
    bundle = build_cert_bundle(docs, SPEC, legacy_proofs=[cproof])
    out.append(("legacy_crop", docs, bundle))
    anchors["legacy_crop"] = (docs, bundle)
    rdoc, rproof = _repair_case()
    docs = [("d1", rdoc, "base")]
    bundle = build_cert_bundle(docs, SPEC, legacy_proofs=[rproof])
    out.append(("legacy_repair", docs, bundle))
    anchors["legacy_repair"] = (docs, bundle)
    return out, anchors


_PAYLOADS = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    '"><svg onload=alert(1)>',
    "<a href='javascript:alert(1)'>x</a>",
    "&lt;already&gt;",
    "'; DROP TABLE--",
    "<iframe src='http://evil.example/x'></iframe>",
    '"><script src=https://evil.example/x.js></script>',
    "<<script>script>alert(1)<</script>/script>",
    "<math><mtext><script>alert(1)</script>",
    "plain & simple <b>text</b>",
    "<details open ontoggle=alert(1)>",
]


def _fuzz_bundles() -> list:
    out: list = []
    for i, payload in enumerate(_PAYLOADS):
        spec = {**SPEC, "predicate_id": f"p_fuzz{i}",
                "statement": (f"No operative clause restricts assignment ({payload}) "
                              "above the threshold as of the cutoff date")}
        docs = [("d1", _pages(_boiler(1, 200 + i)
                             + [f"{payload}\nSection 9 Fee.\n{_OP_AMT}\n"]), "base")]
        bundle = build_cert_bundle(docs, spec)
        out.append((f"fuzz{i}", docs, bundle))
    return out


def _tamper_vectors(anchors: dict) -> list[tuple[str, dict, list]]:
    """(label, mutated_bundle, docs) — every vector must be rejected."""
    vectors: list[tuple[str, dict, list]] = []

    def mutate(label, anchor, fn, rehash=False):
        docs, bundle = anchors[anchor]
        bad = copy.deepcopy(bundle)
        fn(bad)
        if rehash:
            bad["bundle_sha256"] = cert_bundle_sha256(bad)
        vectors.append((label, bad, docs))

    def _threat_flip(b):
        for c in b["threat_model_report"]["classes"]:
            if c["status"] == "FAIL":
                c["status"] = "PASS"
        b["threat_model_report"]["status"] = "MUTATION_GATE_PASSED"

    mutate("witness-evidence", "threshold",
           lambda b: b["exclusion_witnesses"][0]["evidence"].update({"via_page": 999}))
    mutate("verdict-flip", "hole", lambda b: b.update({"verdict": "ABSENT_CERTIFIED"}))
    mutate("threat-flip", "threat_fail", _threat_flip)
    mutate("residual-sample", "residual",
           lambda b: b["residual_audit"]["strata"][0].update(
               {"sampled": int(b["residual_audit"]["strata"][0]["sampled"]) + 1}))
    mutate("hide-hole", "hole", lambda b: b.update({"unverified_holes": []}))
    mutate("corpus-sha", "clean0", lambda b: b.update({"corpus_sha256": "0" * 64}))
    mutate("predicate-threshold", "threshold",
           lambda b: b["predicate_spec"]["threshold_ast"]["args"][1].update({"const": "$1"}))
    mutate("coverage-count", "clean0",
           lambda b: b["coverage_summary"]["counts"].update(
               {"OPERATIVE_POSITIVE": int(b["coverage_summary"]["counts"].get("OPERATIVE_POSITIVE") or 0) + 5}))
    mutate("cost-ratio", "residual", lambda b: b["residual_audit"].update({"cost_ratio": 0.0}))
    mutate("upper-bound", "residual", lambda b: b["residual_audit"].update({"upper_bound_95": 0.01}))
    mutate("operative-pop", "clean0", lambda b: b["operative_units"].pop())
    mutate("legacy-value", "legacy_extraction0",
           lambda b: b["legacy_proofs"][0]["proof"]["fields"]["annual_fee"].update({"value": "$9,999"}))
    mutate("witness-delete-rehash", "threshold",
           lambda b: b["exclusion_witnesses"].pop(), rehash=True)
    mutate("hide-hole-rehash", "hole", lambda b: b.update({"unverified_holes": []}), rehash=True)
    mutate("residual-sample-rehash", "residual",
           lambda b: b["residual_audit"]["strata"][0].update(
               {"sampled": int(b["residual_audit"]["strata"][0]["sampled"]) + 1}), rehash=True)
    mutate("threat-flip-rehash", "threat_fail", _threat_flip, rehash=True)
    mutate("corpus-sha-swap-rehash", "clean1",
           lambda b: b.update({"corpus_sha256": anchors["clean0"][1]["corpus_sha256"]}), rehash=True)
    mutate("verdict-flip-rehash-present", "clean0",
           lambda b: b.update({"verdict": "ABSENT_CERTIFIED"}), rehash=True)
    mutate("legacy-derived-value-rehash", "legacy_derived",
           lambda b: b["legacy_proofs"][0]["proof"]["fields"]["net"].update(
               {"value": 1.0}), rehash=True)
    mutate("legacy-repair-after-rehash", "legacy_repair",
           lambda b: b["legacy_proofs"][0]["proof"]["repair_trace"][0].update(
               {"after_value": 999.0}), rehash=True)
    mutate("legacy-repair-crop-rehash", "legacy_repair",
           lambda b: b["legacy_proofs"][0]["proof"]["repair_trace"][0].update(
               {"crop_sha256": "0" * 64}), rehash=True)
    mutate("legacy-crop-caption-rehash", "legacy_crop",
           lambda b: b["legacy_proofs"][0]["proof"]["fields"]["approval_status"].update(
               {"verbatim_caption": "Fabricated Nonexistent Caption"}), rehash=True)
    return vectors


_TAG_INJECT_RE = re.compile(
    r"<\s*(script|iframe|img|link|svg|math|details|a|object|embed|form)\b[^>]*\s"
    r"(src|href|on\w+)\s*=", re.I)


def _viewer_xss_free(page_html: str, payload: str, *, require_escaped: bool = False) -> bool:
    if "<script" in page_html.lower():
        return False
    if 'src="http' in page_html or 'href="http' in page_html or "<link" in page_html:
        return False
    if _TAG_INJECT_RE.search(page_html):
        return False
    if payload and payload in page_html:  # raw payload survived escaping
        return False
    if require_escaped and payload \
            and html_mod.escape(payload, quote=True) not in page_html:
        return False  # payload never rendered (vacuous) or double-escaped away
    return True


def _cli_tests(clean_docs_texts: list[tuple[str, str]]) -> tuple[int, int, list[str]]:
    """Returns (passed, total, failures) for qleric audit subprocess cases."""
    fails: list[str] = []
    passed = total = 0
    with tempfile.TemporaryDirectory(prefix="leg37-") as td:
        base = Path(td)
        paths = []
        for name, text in clean_docs_texts:
            p = base / f"{name}.txt"
            p.write_text(text, encoding="utf-8")
            paths.append(p)
        # Build the bundle from CLI-loaded docs so digests match the parser.
        from qleric.cli import _load_doc
        loaded = []
        for (name, _t), p in zip(clean_docs_texts, paths):
            _data, _ext, doc = _load_doc(str(p), None, detect_strikethroughs=True)
            loaded.append((name, doc, "base" if name == clean_docs_texts[0][0] else "filing"))
        bundle = build_cert_bundle(loaded, SPEC)
        cert_path = base / "cert.json"
        cert_path.write_text(json.dumps(bundle), encoding="utf-8")

        def run_cli(cert: Path, doc_paths: list[Path], *extra: str) -> tuple[int, dict]:
            argv = [sys.executable, "-m", "qleric.cli", "audit", str(cert),
                    *[str(p) for p in doc_paths],
                    "--doc-ids", *[n for n, _t in clean_docs_texts], *extra]
            p = subprocess.run(argv, cwd=str(REPO), capture_output=True, text=True, timeout=120)
            try:
                report = json.loads(p.stdout)
            except json.JSONDecodeError:
                report = {}
            return p.returncode, report

        total += 1
        rc, rep = run_cli(cert_path, paths)
        if rc == 0 and rep.get("ok") is True:
            passed += 1
        else:
            fails.append(f"cli-valid rc={rc} rep_ok={rep.get('ok')}")
        total += 1
        bad = copy.deepcopy(bundle)
        bad["operative_units"] = []
        bad_path = base / "cert_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        rc, rep = run_cli(bad_path, paths)
        if rc == 1 and rep.get("ok") is False:
            passed += 1
        else:
            fails.append(f"cli-tampered rc={rc} rep_ok={rep.get('ok')}")
        total += 1
        garbage = base / "garbage.json"
        garbage.write_text("{not json", encoding="utf-8")
        rc, _rep = run_cli(garbage, paths)
        if rc == 2:
            passed += 1
        else:
            fails.append(f"cli-garbage rc={rc}")
        total += 1
        rc, _rep = run_cli(cert_path, [base / "missing.txt"])
        if rc == 2:
            passed += 1
        else:
            fails.append(f"cli-missing-doc rc={rc}")
        total += 1
        html_path = base / "audit.html"
        rc, rep = run_cli(cert_path, paths, "--html", str(html_path))
        html_text = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
        if rc == 0 and rep.get("ok") is True and html_path.exists() \
                and "<!DOCTYPE html>" in html_text \
                and "qleric-proof/v1 audit" in html_text \
                and "<script" not in html_text.lower():
            passed += 1
        else:
            fails.append(f"cli-html rc={rc} exists={html_path.exists()}")
        total += 1
        bad_html = base / "audit_bad.html"
        rc, rep = run_cli(bad_path, paths, "--html", str(bad_html))
        if rc == 1 and rep.get("ok") is False and bad_html.exists():
            passed += 1
        else:
            fails.append(f"cli-html-tampered rc={rc} exists={bad_html.exists()}")
    return passed, total, fails


def main() -> int:
    t0 = time.perf_counter()
    fails: list[str] = []
    v4, anchors = _v4_bundles()
    leg, leg_anchors = _legacy_bundles()
    anchors.update(leg_anchors)
    fuzz = _fuzz_bundles()
    all_bundles = v4 + leg + fuzz

    schema_ok = verify_ok = 0
    for label, docs, bundle in all_bundles:
        if not validate_cert_bundle(bundle):
            schema_ok += 1
        else:
            fails.append(f"{label}: schema errors {validate_cert_bundle(bundle)[:3]}")
        rep = verify_cert_bundle(bundle, docs)
        if rep["ok"]:
            verify_ok += 1
        else:
            fails.append(f"{label}: verify failed {rep['errors'][:3]}")

    vectors = _tamper_vectors(anchors)
    tamper_caught = 0
    for label, bad, docs in vectors:
        rep = verify_cert_bundle(bad, docs)
        tamper_caught += int(not rep["ok"])
        if rep["ok"]:
            fails.append(f"tamper NOT caught: {label}")

    schema_reject_ok = 0
    for garbage in (None, [], {}, {"proof_version": "nope"}, {"proof_version": "qleric-proof/v1"}):
        if validate_cert_bundle(garbage):
            schema_reject_ok += 1

    # Viewer: perf + offline + XSS + section presence.
    viewer_ms: list[float] = []
    xss_free = 0
    xss_total = 0
    for label, _docs, bundle in all_bundles:
        payload = ""
        if label.startswith("fuzz"):
            payload = _PAYLOADS[int(label[4:])]
        t1 = time.perf_counter()
        page_html = export_audit_html(bundle)
        viewer_ms.append((time.perf_counter() - t1) * 1000.0)
        xss_total += 1
        if _viewer_xss_free(page_html, payload, require_escaped=bool(payload)):
            xss_free += 1
        else:
            fails.append(f"{label}: viewer XSS/offline check failed")
    # Evidence-placement variants: payload inside witness evidence (rendered).
    for i, payload in enumerate(_PAYLOADS):
        variant = copy.deepcopy(anchors["threshold"][1])
        variant["exclusion_witnesses"][0]["evidence"]["payload"] = payload
        xss_total += 1
        if _viewer_xss_free(export_audit_html(variant), payload):
            xss_free += 1
        else:
            fails.append(f"fuzz-evidence{i}: viewer XSS/offline check failed")
    # Crop data-URI gate: SVG payload rejected, raster base64 accepted.
    crop_base = copy.deepcopy(anchors["clean0"][1])
    crop_base["legacy_proofs"] = [{"kind": "extraction", "proof": {"fields": {"fee": {
        "decision": "VERIFIED", "value": "$5", "crop_sha256": "0" * 64,
        "crop_data_uri": "data:image/svg+xml,<svg onload=alert(1)>"}}}}]
    svg_html = export_audit_html(crop_base)
    crop_base["legacy_proofs"][0]["proof"]["fields"]["fee"]["crop_data_uri"] = \
        "data:image/png;base64,iVBORw0KGgo="
    png_html = export_audit_html(crop_base)
    svg_ok = "data:image/svg" not in svg_html and "onload" not in svg_html.lower()
    png_ok = "<img" in png_html and "data:image/png;base64,iVBORw0KGgo=" in png_html
    crop_ok = svg_ok and png_ok
    xss_total += 2
    xss_free += int(svg_ok) + int(png_ok)
    if not crop_ok:
        fails.append("crop data-uri gate failed (svg rejected / png accepted)")
    viewer_per_doc = (sum(viewer_ms) / len(viewer_ms)) if viewer_ms else 999.0
    clean_html = export_audit_html(anchors["clean0"][1])
    thresh_html = export_audit_html(anchors["threshold"][1])
    hole_html = export_audit_html(anchors["hole"][1])
    derived_html = export_audit_html(anchors["legacy_derived"][1])
    crop_html = export_audit_html(anchors["legacy_crop"][1])
    repair_html = export_audit_html(anchors["legacy_repair"][1])
    _deriv_rec = (((anchors["legacy_derived"][1].get("legacy_proofs") or [{}])[0]
                   .get("proof") or {}).get("fields") or {}).get("net") or {}
    _deriv = _deriv_rec.get("derivation") or {}
    _crop_rec = (((anchors["legacy_crop"][1].get("legacy_proofs") or [{}])[0]
                  .get("proof") or {}).get("fields") or {}).get("approval_status") or {}
    _repair_proof = (anchors["legacy_repair"][1].get("legacy_proofs") or [{}])[0] \
        .get("proof") or {}
    _trace = _repair_proof.get("repair_trace") or []
    legacy_real_ok = (
        _deriv_rec.get("grounded") and _deriv.get("value") == 3750000.0
        and (_deriv.get("op") == "sub"
             or ((_deriv.get("expr") or {}).get("op") == "sub"))
        and "algebra derivation AST" in derived_html
        and _crop_rec.get("source") == "vlm-crop"
        and len(_crop_rec.get("crop_sha256") or "") == 64
        and f"crop_sha256: {_crop_rec.get('crop_sha256')}" in crop_html
        and len(_trace) == 1 and _trace[0].get("status") == "repaired"
        and _trace[0].get("before_value") == 300.0
        and _trace[0].get("after_value") == 800.0
        and "heal repair diff - a" in repair_html)
    sections_ok = (_OP[:30] in clean_html and "BELOW_AST_THRESHOLD" in thresh_html
                   and "LOW_QUALITY_SCAN" in hole_html
                   and "No operative clause restricts assignment" in clean_html)

    cli_passed, cli_total, cli_fails = _cli_tests(
        [("d1", _boiler(1, 20)[0] + f"\nSection 9 Fee.\n{_OP}\n")])

    wall = time.perf_counter() - t0
    gates = [
        ("substrate n>=30", len(all_bundles) >= 30,
         f"bundles={len(all_bundles)} v4={len(v4)} legacy={len(leg)} fuzz={len(fuzz)}"),
        ("schema=100%", schema_ok == len(all_bundles) and schema_reject_ok == 5,
         f"valid={schema_ok}/{len(all_bundles)} garbage_rejected={schema_reject_ok}/5"),
        ("replay=100%", verify_ok == len(all_bundles), f"verified={verify_ok}/{len(all_bundles)}"),
        ("tamper>=15/15", tamper_caught == len(vectors) and len(vectors) >= 15,
         f"caught={tamper_caught}/{len(vectors)}"),
        ("viewer<50ms/doc", viewer_per_doc < 50.0, f"avg={viewer_per_doc:.2f}ms/doc max={max(viewer_ms):.2f}ms"),
        ("viewer xss=0 net=0", xss_free == xss_total and sections_ok,
         f"xss_free={xss_free}/{xss_total} sections_ok={sections_ok}"),
        ("legacy real proofs", legacy_real_ok,
         f"derived={bool(_deriv)} crop={_crop_rec.get('source')} trace={len(_trace)}"),
        ("cli audit codes", cli_passed == cli_total, f"passed={cli_passed}/{cli_total} {cli_fails}"),
    ]
    all_ok = all(ok for _n, ok, _d in gates)
    print(f"CERT_PROTOCOL_AND_VIEWER_SUITE bundles={len(all_bundles)} wall={wall:.1f}s")
    for name, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {name:<22} {detail}")
    for f in fails[:15]:
        print("  FAIL:", f)
    verdict = "PASS" if (all_ok and not fails) else "FAIL"
    print(f"EXIT-CRITERION {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
