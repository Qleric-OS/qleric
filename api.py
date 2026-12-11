"""Stateless extraction API v2. Keyless core; LLM fields need API_KEY env on the server.

Lock down with API_TOKEN env: when set, /analyze, /verify, /resolve,
/verify-corpus, /ir, and /tables require Authorization: Bearer <token>.
"""
from __future__ import annotations

import base64
import json
import logging
import os

try:
    from dotenv import load_dotenv
    load_dotenv()  # explicit: server process loads local .env, library never does
except ImportError:
    pass

from flask import Flask, jsonify, request

from qleric import (
    SchemaError,
    annotate,
    build_corpus_graph,
    compile_schema,
    export_corpus_proof,
    export_proof,
    parse,
    query,
    query_schema,
    tables_to_json,
    to_ir,
    to_markdown,
    verify_corpus_proof,
    verify_proof,
)
from qleric.ingest.types import Document, Page
from qleric.packs import (
    CONTRACT_FIELDS,
    FINANCIAL_FIELDS,
    INVOICE_FIELDS,
    PII_FIELDS,
    RESUME_FIELDS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
ALLOWED = {
    "pdf", "docx", "html", "htm", "xhtml", "txt",
    "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp",
}
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 413 on overflow

PACKS = {
    "invoice": INVOICE_FIELDS,
    "resume": RESUME_FIELDS,
    "pii": PII_FIELDS,
    "contract": CONTRACT_FIELDS,
    "financial": FINANCIAL_FIELDS,
}


@app.get("/health")
def health():
    return jsonify({
        "status": "healthy",
        "version": "2.0.0",
        "packs": sorted(PACKS),
        "formats": sorted(ALLOWED),
    })


def _authorized() -> bool:
    want = os.getenv("API_TOKEN", "")
    if not want:
        return True
    return request.headers.get("Authorization", "") == f"Bearer {want}"


def _parse_upload():
    if "file" not in request.files:
        return None, None, (jsonify({"error": "No file provided."}), 400)
    file = request.files["file"]
    ext_override = (request.form.get("ext") or request.form.get("extension") or "").strip().lower()
    if not file.filename and not ext_override:
        return None, None, (jsonify({"error": "No file selected."}), 400)
    if ext_override:
        ext = ext_override
    elif "." in (file.filename or ""):
        ext = file.filename.rsplit(".", 1)[1].lower()
    else:
        return None, None, (jsonify({"error": "No file selected."}), 400)
    if ext not in ALLOWED:
        return None, None, (jsonify({"error": f"Invalid file type: {ext}."}), 400)
    try:
        data = file.read()
        if ext == "txt":
            doc = Document(
                format="TXT",
                pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))],
            )
        else:
            doc = parse(data, ext, os.environ.get("OCR_LANG", "eng"))
        return data, doc, None
    except ValueError as e:
        return None, None, (jsonify({"error": str(e)}), 422)
    except Exception as e:
        logger.exception("parse failed")
        return None, None, (jsonify({"error": str(e)}), 500)


@app.post("/analyze")
def analyze():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    data, doc, err = _parse_upload()
    if err is not None:
        return err

    cov_raw = request.form.get("coverage")
    if cov_raw is not None and cov_raw not in {"fast", "full"}:
        return jsonify({"error": f"Invalid coverage: {cov_raw}; expected 'fast' or 'full'"}), 400
    mc_raw = request.form.get("min_confidence")
    if mc_raw is not None and mc_raw not in {"low", "high"}:
        return jsonify({"error": f"Invalid min_confidence: {mc_raw}; expected 'low' or 'high'"}), 400
    deep = request.form.get("deep", "false").lower() == "true"
    rec_raw = request.form.get("reconcile")
    reconcile_opt = (rec_raw.lower() == "true") if rec_raw is not None else None
    want_proof = request.form.get("proof", "false").lower() == "true"
    visual = request.form.get("visual", "false").lower() == "true"
    visual_model = request.form.get("visual_model") or None
    max_crops_raw = request.form.get("max_visual_crops", "8")
    try:
        max_crops_n = int(max_crops_raw)
    except ValueError:
        return jsonify({"error": f"Invalid max_visual_crops: {max_crops_raw}"}), 400

    max_cost = None
    max_cost_raw = request.form.get("max_cost_usd")
    if max_cost_raw not in (None, ""):
        try:
            max_cost = float(max_cost_raw)
        except ValueError:
            return jsonify({"error": f"Invalid max_cost_usd: {max_cost_raw}"}), 400

    schema_raw = request.form.get("schema")
    pdf_data = data if doc.format == "PDF" else None
    invs: tuple = ()

    try:
        if schema_raw is not None:
            try:
                spec = json.loads(schema_raw)
                compiled = compile_schema(spec)
            except (json.JSONDecodeError, SchemaError, TypeError) as e:
                return jsonify({"error": f"Invalid schema: {e}"}), 400
            invs = compiled.invariants
            overrides: dict = {"deep": deep}
            if cov_raw is not None:
                overrides["coverage"] = cov_raw
            if reconcile_opt is not None:
                overrides["reconcile"] = reconcile_opt
            if mc_raw is not None:
                overrides["min_confidence"] = mc_raw
            if max_cost is not None:
                overrides["max_cost_usd"] = max_cost
            if visual:
                overrides["visual"] = True
                if visual_model is not None:
                    overrides["visual_model"] = visual_model
                overrides["max_visual_crops"] = max_crops_n
            result = query_schema(doc, compiled, pdf_data, **overrides)
        else:
            pack = request.form.get("pack", "invoice")
            if pack not in PACKS:
                return jsonify({"error": f"Unknown pack: {pack}. Available: {sorted(PACKS)}"}), 400
            result = query(
                doc, PACKS[pack], pdf_data,
                deep=deep,
                min_confidence=mc_raw or "low",
                coverage=cov_raw or "fast",
                max_cost_usd=max_cost,
                reconcile=bool(reconcile_opt),
                visual=visual,
                visual_model=visual_model,
                max_visual_crops=max_crops_n,
            )
    except Exception:
        logger.exception("query failed")
        return jsonify({"error": "Extraction failed."}), 500

    if want_proof:
        result["proof"] = export_proof(result, doc, invariants=invs)

    if request.form.get("annotate") == "true" and doc.format == "PDF":
        hits = []
        for r in result["fields"].values():
            if not (r.get("grounded") and r.get("page_number")):
                continue
            if isinstance(r.get("value"), list):  # table items: cite every row
                for it in r["value"]:
                    hits.append({
                        "page_number": it.get("page_number", r["page_number"]),
                        "quote": it["verbatim"],
                    })
            elif r.get("verbatim"):
                hits.append({"page_number": r["page_number"], "quote": r["verbatim"]})
        result["annotated_pdf_base64"] = base64.b64encode(annotate(data, hits)).decode()
    return jsonify(result)


@app.post("/verify")
def verify_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    _, doc, err = _parse_upload()
    if err is not None:
        return err

    bundle = None
    if "proof" in request.files:
        try:
            bundle = json.loads(request.files["proof"].read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return jsonify({"error": f"Invalid proof JSON file: {e}"}), 400
    elif "proof" in request.form:
        try:
            bundle = json.loads(request.form["proof"])
        except json.JSONDecodeError as e:
            return jsonify({"error": f"Invalid proof JSON: {e}"}), 400
    else:
        return jsonify({"error": "No proof bundle provided."}), 400

    if not isinstance(bundle, dict):
        return jsonify({"error": "Proof bundle must be a JSON object."}), 400
    try:
        report = verify_proof(bundle, doc)
    except Exception as e:
        logger.exception("verify failed")
        return jsonify({"error": f"Verification error: {e}"}), 500
    return jsonify(report)


def _parse_str_list(raw: str | None) -> list | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("["):
        try:
            v = json.loads(s)
        except json.JSONDecodeError:
            return None
        return [str(x) if x is not None else None for x in v] if isinstance(v, list) else None
    return [x.strip() or None for x in s.split(",")]


def _parse_corpus_uploads(*, detect_strikethroughs: bool = False):
    storages = list(request.files.getlist("files")) + list(request.files.getlist("file"))
    if not storages:
        return None, None, None, (jsonify({"error": "No files provided (use files[])."}), 400)
    raw_docs: list[tuple[str, object]] = []
    for fs in storages:
        name = fs.filename or "doc"
        ext = name.rsplit(".", 1)[1].lower() if "." in name else ""
        if ext not in ALLOWED:
            return None, None, None, (jsonify({"error": f"Invalid file type: {ext}."}), 400)
        try:
            data = fs.read()
            if ext == "txt":
                doc = Document(format="TXT", pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))])
            else:
                doc = parse(data, ext, os.environ.get("OCR_LANG", "eng"),
                            detect_strikethroughs=detect_strikethroughs)
        except ValueError as e:
            return None, None, None, (jsonify({"error": str(e)}), 422)
        except Exception as e:
            logger.exception("parse failed")
            return None, None, None, (jsonify({"error": str(e)}), 500)
        raw_docs.append((name, doc))
    return raw_docs, None, None, None


@app.post("/resolve")
def resolve_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    raw_docs, _, _, err = _parse_corpus_uploads()
    if err is not None:
        return err
    cov_raw = request.form.get("coverage") or "fast"
    if cov_raw not in {"fast", "full"}:
        return jsonify({"error": f"Invalid coverage: {cov_raw}; expected 'fast' or 'full'"}), 400
    reconcile = request.form.get("reconcile", "false").lower() == "true"
    want_proof = request.form.get("corpus_proof", request.form.get("proof", "false")).lower() == "true"
    doc_ids = _parse_str_list(request.form.get("doc_ids")) or [n for n, _ in raw_docs]
    roles = _parse_str_list(request.form.get("roles"))
    if len(doc_ids) != len(raw_docs):
        return jsonify({"error": f"doc_ids length {len(doc_ids)} != files {len(raw_docs)}"}), 400
    if roles is not None and len(roles) != len(raw_docs):
        return jsonify({"error": f"roles length {len(roles)} != files {len(raw_docs)}"}), 400
    schema_raw = request.form.get("schema")
    invs: tuple = ()
    try:
        if schema_raw is not None:
            try:
                compiled = compile_schema(json.loads(schema_raw))
            except (json.JSONDecodeError, SchemaError, TypeError) as e:
                return jsonify({"error": f"Invalid schema: {e}"}), 400
            fields = [dict(f) for f in compiled.fields]
            invs = compiled.invariants
        else:
            pack = request.form.get("pack", "invoice")
            if pack not in PACKS:
                return jsonify({"error": f"Unknown pack: {pack}. Available: {sorted(PACKS)}"}), 400
            fields = PACKS[pack]
    except Exception:
        logger.exception("resolve setup failed")
        return jsonify({"error": "Resolve failed."}), 500
    try:
        from qleric.resolve import resolve
        docs = [d for _, d in raw_docs]
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        cg = build_corpus_graph(items)
        res_map = {f["name"]: resolve(docs, f, roles=roles, doc_ids=doc_ids, coverage=cov_raw, reconcile=reconcile, corpus_graph=cg) for f in fields}
    except Exception:
        logger.exception("resolve failed")
        return jsonify({"error": "Resolve failed."}), 500
    out: dict = {"doc_ids": doc_ids, "fields": res_map}
    if want_proof:
        out["corpus_proof"] = export_corpus_proof(items, res_map, corpus_graph=cg, invariants=invs)
    return jsonify(out)


@app.post("/verify-corpus")
def verify_corpus_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    raw_docs, _, _, err = _parse_corpus_uploads()
    if err is not None:
        return err
    bundle = None
    if "proof" in request.files:
        try:
            bundle = json.loads(request.files["proof"].read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return jsonify({"error": f"Invalid proof JSON file: {e}"}), 400
    elif "proof" in request.form or "corpus_proof" in request.form:
        try:
            bundle = json.loads(request.form.get("proof") or request.form.get("corpus_proof"))
        except json.JSONDecodeError as e:
            return jsonify({"error": f"Invalid proof JSON: {e}"}), 400
    else:
        return jsonify({"error": "No proof bundle provided."}), 400
    if not isinstance(bundle, dict):
        return jsonify({"error": "Proof bundle must be a JSON object."}), 400
    manifest = bundle.get("manifest")
    if not isinstance(manifest, list) or len(manifest) != len(raw_docs):
        return jsonify({"error": f"files {len(raw_docs)} != manifest {len(manifest) if isinstance(manifest, list) else '?'}."}), 400
    roles = _parse_str_list(request.form.get("roles"))
    if roles is not None and len(roles) != len(raw_docs):
        return jsonify({"error": f"roles length {len(roles)} != files {len(raw_docs)}"}), 400
    docs = []
    for i, ((_, doc), m) in enumerate(zip(raw_docs, manifest)):
        docs.append((str(m.get("doc_id")), doc, (roles[i] if roles else None) or m.get("role")))
    try:
        report = verify_corpus_proof(bundle, docs)
    except Exception as e:
        logger.exception("verify-corpus failed")
        return jsonify({"error": f"Verification error: {e}"}), 500
    return jsonify(report)


@app.post("/ir")
def ir_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    _, doc, err = _parse_upload()
    if err is not None:
        return err
    fmt = (request.form.get("format") or "json").lower()
    cites = request.form.get("citations", "true").lower() != "false"
    if fmt == "markdown":
        return jsonify({"format": doc.format, "markdown": to_markdown(doc, citations=cites)})
    if fmt == "json":
        return jsonify(to_ir(doc))
    return jsonify({"error": f"Unknown format: {fmt}"}), 400


@app.post("/tables")
def tables_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    _, doc, err = _parse_upload()
    if err is not None:
        return err
    tables = tables_to_json(doc)
    return jsonify({"format": doc.format, "count": len(tables), "tables": tables})


@app.post("/certify")
def certify_endpoint():
    if not _authorized():
        return jsonify({"error": "Unauthorized."}), 401
    raw_docs, _, _, err = _parse_corpus_uploads(detect_strikethroughs=True)
    if err is not None:
        return err
    claims_raw = request.form.get("claims")
    if claims_raw is None:
        return jsonify({"error": "Missing claims JSON (form field 'claims')."}), 400
    try:
        claims_bundle = json.loads(claims_raw)
    except json.JSONDecodeError as e:
        return jsonify({"error": f"Invalid claims JSON: {e}"}), 400
    if isinstance(claims_bundle, dict) and "claims" in claims_bundle:
        claims = claims_bundle.get("claims")
        try:
            predicate = json.loads(request.form["predicate"]) if "predicate" in request.form else claims_bundle.get("predicate")
            schema = json.loads(request.form["schema"]) if "schema" in request.form else claims_bundle.get("schema")
            evidence = json.loads(request.form["absence_evidence"]) if "absence_evidence" in request.form else claims_bundle.get("absence_evidence")
        except json.JSONDecodeError as e:
            return jsonify({"error": f"Invalid JSON: {e}"}), 400
    else:
        claims = claims_bundle
        try:
            predicate = json.loads(request.form["predicate"]) if "predicate" in request.form else None
            schema = json.loads(request.form["schema"]) if "schema" in request.form else None
            evidence = json.loads(request.form["absence_evidence"]) if "absence_evidence" in request.form else None
        except json.JSONDecodeError as e:
            return jsonify({"error": f"Invalid JSON: {e}"}), 400
    doc_ids = _parse_str_list(request.form.get("doc_ids")) or [n for n, _ in raw_docs]
    roles = _parse_str_list(request.form.get("roles"))
    if len(doc_ids) != len(raw_docs):
        return jsonify({"error": f"doc_ids length {len(doc_ids)} != files {len(raw_docs)}"}), 400
    if roles is not None and len(roles) != len(raw_docs):
        return jsonify({"error": f"roles length {len(roles)} != files {len(raw_docs)}"}), 400
    try:
        from qleric.firewall import certify_external
        docs = [d for _, d in raw_docs]
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        report = certify_external(items, claims, predicate=predicate, schema=schema,
                                  absence_evidence=evidence)
    except Exception:
        logger.exception("certify failed")
        return jsonify({"error": "Certify failed."}), 500
    return jsonify(report)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
