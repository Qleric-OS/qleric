"""qleric CLI v2: grounded extraction, verification, IR, tables, and MCP from the terminal.

Legacy invocation (preserved):
    qleric invoice.pdf --pack invoice
    qleric resume.pdf --pack resume --deep --annotate -o out.json
    qleric --smoke

v2 subcommands:
    qleric extract doc.pdf --schema schema.json --coverage full --reconcile --proof proof.json
    qleric verify doc.pdf proof.json
    qleric ir doc.pdf --markdown -o doc.md
    qleric tables report.pdf -o tables.json
    qleric mcp
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from qleric import annotate, parse, query
from qleric.packs import (
    CONTRACT_FIELDS,
    FINANCIAL_FIELDS,
    INVOICE_FIELDS,
    PII_FIELDS,
    RESUME_FIELDS,
)

PACKS = {
    "invoice": INVOICE_FIELDS,
    "resume": RESUME_FIELDS,
    "pii": PII_FIELDS,
    "contract": CONTRACT_FIELDS,
    "financial": FINANCIAL_FIELDS,
}
SUBCMDS = frozenset({"extract", "verify", "resolve", "verify-corpus", "ir", "tables", "mcp", "certify", "audit"})

@contextmanager
def _override_model(model: str | None):
    if not model:
        yield
        return
    prev = os.environ.get("MODEL")
    os.environ["MODEL"] = model
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MODEL", None)
        else:
            os.environ["MODEL"] = prev

def _load_doc(path: str, ext: str | None = None, *, detect_strikethroughs: bool = False):
    with open(path, "rb") as f:
        data = f.read()
    raw_ext = (ext or (path.rsplit(".", 1)[-1] if "." in path else "")).lower()
    if raw_ext == "txt":
        from qleric.ingest.types import Document, Page
        doc = Document(
            format="TXT",
            pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))],
        )
        return data, raw_ext, doc
    doc = parse(data, raw_ext, os.environ.get("OCR_LANG", "eng"),
                detect_strikethroughs=detect_strikethroughs)
    return data, raw_ext, doc

def _write_out(text: str, out_path: str | None) -> None:
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)

def _write_annotated(data: bytes, result: dict, src_path: str, out_path: str | None) -> None:
    hits = []
    for r in result["fields"].values():
        if not (r.get("grounded") and r.get("page_number")):
            continue
        if isinstance(r.get("value"), list):
            for it in r["value"]:
                hits.append({
                    "page_number": it.get("page_number", r["page_number"]),
                    "quote": it["verbatim"],
                })
        elif r.get("verbatim"):
            hits.append({"page_number": r["page_number"], "quote": r["verbatim"]})
    out_pdf = (
        out_path.rsplit(".", 1)[0] + ".annotated.pdf"
        if out_path else src_path.rsplit(".", 1)[0] + ".annotated.pdf"
    )
    with open(out_pdf, "wb") as f:
        f.write(annotate(data, hits))
    print(f"annotated: {out_pdf}", file=sys.stderr)

def _cmd_extract(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric extract", description="grounded extraction")
    ap.add_argument("file", help="PDF, DOCX, HTML, TXT, or image path")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("--pack", default="invoice", choices=sorted(PACKS), help="domain pack (default: invoice; ignored when --schema is set)")
    ap.add_argument("--schema", help="path to JSON schema file or inline JSON")
    ap.add_argument("--deep", action="store_true", help="enable LLM escalation (needs key)")
    ap.add_argument("--keyless", action="store_true", help="force $0 deterministic extraction")
    ap.add_argument("--coverage", default=None, choices=["fast", "full"], help="coverage mode (default: schema policy or 'fast')")
    ap.add_argument("--reconcile", action="store_true", default=None, help="run cross-claim override & contradiction reconciliation")
    ap.add_argument("--min-confidence", default=None, choices=["low", "high"], help="minimum grounded confidence level (default: schema policy or 'low')")
    ap.add_argument("--max-cost", type=float, default=None, help="max USD budget for LLM extraction")
    ap.add_argument("--visual", action="store_true", help="opt-in surgical crop-to-VLM grounding (default off, $0 unless crops resolve)")
    ap.add_argument("--visual-model", default=None, help="VLM model override for --visual crops")
    ap.add_argument("--max-visual-crops", type=int, default=8, help="max VLM crops per doc (default: 8)")
    ap.add_argument("--proof", help="write offline ProofBundle JSON to this path")
    ap.add_argument("--ir", help="write DocumentIR JSON to this path")
    ap.add_argument("--tables", help="write hierarchical tables JSON to this path")
    ap.add_argument("--annotate", action="store_true", help="write highlighted PDF beside output")
    ap.add_argument("--model", help="override MODEL env for this run")
    ap.add_argument("-o", "--output", help="write JSON here (default: stdout)")
    args = ap.parse_args(argv)

    try:
        data, _, doc = _load_doc(args.file, args.ext)
    except OSError as e:
        print(f"qleric: cannot read {args.file}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2

    deep = bool(args.deep and not args.keyless)
    pdf_data = data if doc.format == "PDF" else None
    invs: tuple = ()

    with _override_model(args.model):
        try:
            if args.schema:
                from qleric.schema import SchemaError, load_schema, query_schema
                try:
                    compiled = load_schema(args.schema)
                except (OSError, ValueError, SchemaError) as e:
                    print(f"qleric: invalid schema: {e}", file=sys.stderr)
                    return 2
                invs = compiled.invariants
                overrides: dict = {"deep": deep}
                if args.coverage is not None:
                    overrides["coverage"] = args.coverage
                if args.reconcile is not None:
                    overrides["reconcile"] = True
                if args.min_confidence is not None:
                    overrides["min_confidence"] = args.min_confidence
                if args.max_cost is not None:
                    overrides["max_cost_usd"] = args.max_cost
                if args.visual:
                    overrides["visual"] = True
                    if args.visual_model is not None:
                        overrides["visual_model"] = args.visual_model
                    overrides["max_visual_crops"] = args.max_visual_crops
                result = query_schema(doc, compiled, pdf_data, **overrides)
            else:
                result = query(
                    doc, PACKS[args.pack], pdf_data,
                    deep=deep,
                    min_confidence=args.min_confidence or "low",
                    coverage=args.coverage or "fast",
                    max_cost_usd=args.max_cost,
                    reconcile=bool(args.reconcile),
                    visual=bool(args.visual),
                    visual_model=args.visual_model,
                    max_visual_crops=args.max_visual_crops,
                )
        except Exception as e:
            print(f"qleric: extraction failed: {e}", file=sys.stderr)
            return 1

    if args.proof:
        from qleric.verify import export_proof
        bundle = export_proof(result, doc, invariants=invs)
        _write_out(json.dumps(bundle, indent=2), args.proof)
    if args.ir:
        from qleric.ir import to_ir
        _write_out(json.dumps(to_ir(doc), indent=2), args.ir)
    if args.tables:
        from qleric.tables.hierarchy import tables_to_json
        _write_out(json.dumps(tables_to_json(doc), indent=2), args.tables)
    if args.annotate and doc.format == "PDF":
        _write_annotated(data, result, args.file, args.output)

    _write_out(json.dumps(result, indent=2), args.output)
    return 0

def _cmd_verify(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric verify", description="verify offline ProofBundle against document")
    ap.add_argument("first", help="source document path (or ProofBundle JSON path)")
    ap.add_argument("second", help="ProofBundle JSON path (or source document path)")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("-o", "--output", help="write verification report JSON here (default: stdout)")
    args = ap.parse_args(argv)

    if args.first.lower().endswith(".json") and not args.second.lower().endswith(".json"):
        proof_path, doc_path = args.first, args.second
    else:
        doc_path, proof_path = args.first, args.second

    try:
        _, _, doc = _load_doc(doc_path, args.ext)
    except OSError as e:
        print(f"qleric: cannot read {doc_path}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2

    try:
        with open(proof_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"qleric: cannot load proof {proof_path}: {e}", file=sys.stderr)
        return 2

    try:
        from qleric.verify import verify_proof
        report = verify_proof(bundle, doc)
    except Exception as e:
        print(f"qleric: verification error: {e}", file=sys.stderr)
        return 2

    _write_out(json.dumps(report, indent=2), args.output)
    return 0 if report.get("ok") else 1

def _cmd_ir(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric ir", description="emit DocumentIR JSON or grounded Markdown")
    ap.add_argument("file", help="document path")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("--markdown", action="store_true", help="emit deterministic Markdown instead of JSON")
    ap.add_argument("--no-citations", action="store_true", help="omit [p.N @ bbox] markers in Markdown")
    ap.add_argument("-o", "--output", help="write output here (default: stdout)")
    args = ap.parse_args(argv)

    try:
        _, _, doc = _load_doc(args.file, args.ext)
    except OSError as e:
        print(f"qleric: cannot read {args.file}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2

    from qleric.ir import to_ir, to_markdown
    if args.markdown:
        _write_out(to_markdown(doc, citations=not args.no_citations), args.output)
    else:
        _write_out(json.dumps(to_ir(doc), indent=2), args.output)
    return 0

def _cmd_tables(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric tables", description="extract stitched hierarchical tables JSON")
    ap.add_argument("file", help="document path")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("-o", "--output", help="write JSON here (default: stdout)")
    args = ap.parse_args(argv)

    try:
        _, _, doc = _load_doc(args.file, args.ext)
    except OSError as e:
        print(f"qleric: cannot read {args.file}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2

    from qleric.tables.hierarchy import tables_to_json
    _write_out(json.dumps(tables_to_json(doc), indent=2), args.output)
    return 0

def _load_fields(args) -> tuple[list[dict], tuple]:
    if args.schema:
        from qleric.schema import SchemaError, load_schema
        try:
            compiled = load_schema(args.schema)
        except (OSError, ValueError, SchemaError) as e:
            raise ValueError(f"invalid schema: {e}")
        return [dict(f) for f in compiled.fields], compiled.invariants
    return PACKS[args.pack], ()

def _cmd_resolve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric resolve", description="resolve operative values across a document corpus")
    ap.add_argument("files", nargs="+", help="two or more document paths in corpus order")
    ap.add_argument("--pack", default="invoice", choices=sorted(PACKS), help="domain pack (default: invoice; ignored when --schema is set)")
    ap.add_argument("--schema", help="path to JSON schema file or inline JSON")
    ap.add_argument("--roles", nargs="*", default=None, help="per-file role hints in order (default: base + amend)")
    ap.add_argument("--coverage", default="fast", choices=["fast", "full"], help="coverage mode (default: fast)")
    ap.add_argument("--reconcile", action="store_true", help="run cross-doc contradiction reconciliation")
    ap.add_argument("--proof", help="write corpus ProofBundle JSON to this path")
    ap.add_argument("-o", "--output", help="write resolve result JSON here (default: stdout)")
    args = ap.parse_args(argv)
    if args.roles is not None and len(args.roles) not in (0, len(args.files)):
        print(f"qleric: --roles length {len(args.roles)} != files {len(args.files)}", file=sys.stderr)
        return 2
    try:
        fields, invs = _load_fields(args)
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2
    docs: list = []
    doc_ids: list[str] = []
    for fp in args.files:
        try:
            _, _, doc = _load_doc(fp)
        except OSError as e:
            print(f"qleric: cannot read {fp}: {e}", file=sys.stderr)
            return 2
        except ValueError as e:
            print(f"qleric: {e}", file=sys.stderr)
            return 2
        docs.append(doc)
        doc_ids.append(os.path.basename(fp))
    roles = list(args.roles) if args.roles else None
    try:
        from qleric import build_corpus_graph
        from qleric.resolve import resolve
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        cg = build_corpus_graph(items)
        res_map = {f["name"]: resolve(docs, f, roles=roles, doc_ids=doc_ids, coverage=args.coverage, reconcile=bool(args.reconcile), corpus_graph=cg) for f in fields}
    except Exception as e:
        print(f"qleric: resolve failed: {e}", file=sys.stderr)
        return 1
    if args.proof:
        from qleric.verify import export_corpus_proof
        bundle = export_corpus_proof(items, res_map, corpus_graph=cg, invariants=invs)
        _write_out(json.dumps(bundle, indent=2), args.proof)
    _write_out(json.dumps({"doc_ids": doc_ids, "fields": res_map}, indent=2), args.output)
    return 0

def _cmd_verify_corpus(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric verify-corpus", description="verify corpus ProofBundle against ordered documents")
    ap.add_argument("bundle", help="corpus ProofBundle JSON path")
    ap.add_argument("files", nargs="+", help="document paths in manifest order")
    ap.add_argument("--roles", nargs="*", default=None, help="per-file role hints in order (default: manifest roles)")
    ap.add_argument("-o", "--output", help="write verification report JSON here (default: stdout)")
    args = ap.parse_args(argv)
    try:
        with open(args.bundle, "r", encoding="utf-8") as f:
            cbundle = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"qleric: cannot load proof {args.bundle}: {e}", file=sys.stderr)
        return 2
    manifest = cbundle.get("manifest") if isinstance(cbundle, dict) else None
    if not isinstance(manifest, list) or len(manifest) != len(args.files):
        print(f"qleric: files {len(args.files)} != manifest {len(manifest) if isinstance(manifest, list) else '?'}", file=sys.stderr)
        return 2
    if args.roles is not None and len(args.roles) not in (0, len(args.files)):
        print(f"qleric: --roles length {len(args.roles)} != files {len(args.files)}", file=sys.stderr)
        return 2
    docs: list = []
    for idx, (fp, m) in enumerate(zip(args.files, manifest)):
        try:
            _, _, doc = _load_doc(fp)
        except OSError as e:
            print(f"qleric: cannot read {fp}: {e}", file=sys.stderr)
            return 2
        except ValueError as e:
            print(f"qleric: {e}", file=sys.stderr)
            return 2
        did = str(m.get("doc_id"))
        role = (args.roles[idx] if args.roles else None) or m.get("role")
        docs.append((did, doc, role))
    try:
        from qleric.verify import verify_corpus_proof
        report = verify_corpus_proof(cbundle, docs)
    except Exception as e:
        print(f"qleric: verification error: {e}", file=sys.stderr)
        return 2
    _write_out(json.dumps(report, indent=2), args.output)
    return 0 if report.get("ok") else 1

def _cmd_certify(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric certify", description="verify external-agent claims at $0 (L1-L3 firewall)")
    ap.add_argument("claims", help="claims/predicate JSON path (or inline JSON): list or {claims, predicate, schema, absence_evidence}")
    ap.add_argument("files", nargs="+", help="document paths in corpus order")
    ap.add_argument("--predicate", help="predicate JSON path or inline JSON (overrides bundle predicate)")
    ap.add_argument("--schema", help="schema JSON path or inline JSON (overrides bundle schema)")
    ap.add_argument("--evidence", help="absence-evidence JSON path or inline JSON (overrides bundle evidence)")
    ap.add_argument("--roles", nargs="*", default=None, help="per-file role hints in order (default: base + amend)")
    ap.add_argument("--doc-ids", nargs="*", default=None, help="per-file doc ids in order (default: basenames)")
    ap.add_argument("-o", "--output", help="write firewall report JSON here (default: stdout)")
    args = ap.parse_args(argv)
    if args.roles is not None and len(args.roles) not in (0, len(args.files)):
        print(f"qleric: --roles length {len(args.roles)} != files {len(args.files)}", file=sys.stderr)
        return 2
    if args.doc_ids is not None and len(args.doc_ids) not in (0, len(args.files)):
        print(f"qleric: --doc-ids length {len(args.doc_ids)} != files {len(args.files)}", file=sys.stderr)
        return 2

    def _load_json(raw: str | None, label: str):
        if raw is None:
            return None
        try:
            with open(raw, encoding="utf-8") as f:
                return json.load(f)
        except OSError:
            pass
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"qleric: invalid {label} JSON: {e}", file=sys.stderr)
            raise SystemExit(2)

    try:
        bundle = _load_json(args.claims, "claims")
    except SystemExit as e:
        return int(e.code or 2)
    if isinstance(bundle, dict) and "claims" in bundle:
        claims, predicate, schema, evidence = (bundle.get("claims"), bundle.get("predicate"),
                                              bundle.get("schema"), bundle.get("absence_evidence"))
    else:
        claims, predicate, schema, evidence = bundle, None, None, None
    try:
        if args.predicate is not None:
            predicate = _load_json(args.predicate, "predicate")
        if args.schema is not None:
            schema = _load_json(args.schema, "schema")
        if args.evidence is not None:
            evidence = _load_json(args.evidence, "evidence")
    except SystemExit as e:
        return int(e.code or 2)
    docs: list = []
    doc_ids = list(args.doc_ids) if args.doc_ids else [os.path.basename(fp) for fp in args.files]
    for fp in args.files:
        try:
            _, _, doc = _load_doc(fp, detect_strikethroughs=True)
        except OSError as e:
            print(f"qleric: cannot read {fp}: {e}", file=sys.stderr)
            return 2
        except ValueError as e:
            print(f"qleric: {e}", file=sys.stderr)
            return 2
        docs.append(doc)
    roles = list(args.roles) if args.roles else None
    try:
        from qleric.firewall import certify_external
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        report = certify_external(items, claims, predicate=predicate, schema=schema,
                                  absence_evidence=evidence)
    except Exception as e:
        print(f"qleric: certify failed: {e}", file=sys.stderr)
        return 1
    _write_out(json.dumps(report, indent=2), args.output)
    return 0 if report.get("ok") else 1


def _cmd_audit(argv: list[str]) -> int:
    """qleric audit: verify a qleric-proof/v1 bundle against docs offline at $0.

    Exit codes: 0 = verified, 1 = replay/integrity failure, 2 = schema or I/O error.
    ``--html`` also writes the offline HTML viewer for the bundle there
    (emitted whenever a verification report was produced, pass or fail;
    a viewer write failure downgrades the exit code to 2).
    """
    ap = argparse.ArgumentParser(prog="qleric audit", description="verify qleric-proof/v1 certificate bundle against documents")
    ap.add_argument("cert", help="certificate bundle JSON path (qleric-proof/v1)")
    ap.add_argument("files", nargs="+", help="document paths in corpus order")
    ap.add_argument("--doc-ids", nargs="*", default=None, help="per-file doc ids in order (default: basenames)")
    ap.add_argument("--roles", nargs="*", default=None, help="per-file role hints in order (default: base + filing)")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("--html", metavar="OUT.html", help="also write the offline HTML audit viewer for the bundle here")
    ap.add_argument("-o", "--output", help="write verification report JSON here (default: stdout)")
    args = ap.parse_args(argv)
    if args.doc_ids is not None and len(args.doc_ids) not in (0, len(args.files)):
        print(f"qleric: --doc-ids length {len(args.doc_ids)} != files {len(args.files)}", file=sys.stderr)
        return 2
    if args.roles is not None and len(args.roles) not in (0, len(args.files)):
        print(f"qleric: --roles length {len(args.roles)} != files {len(args.files)}", file=sys.stderr)
        return 2
    try:
        with open(args.cert, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except OSError as e:
        print(f"qleric: cannot read cert {args.cert}: {e}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"qleric: cert {args.cert} is not valid JSON: {e}", file=sys.stderr)
        return 2
    docs: list = []
    doc_ids = list(args.doc_ids) if args.doc_ids else [os.path.basename(fp) for fp in args.files]
    for i, fp in enumerate(args.files):
        try:
            _, _, doc = _load_doc(fp, args.ext, detect_strikethroughs=True)
        except OSError as e:
            print(f"qleric: cannot read {fp}: {e}", file=sys.stderr)
            return 2
        except ValueError as e:
            print(f"qleric: {e}", file=sys.stderr)
            return 2
        role = args.roles[i] if args.roles else ("base" if i == 0 else "filing")
        docs.append((doc_ids[i], doc, role))
    try:
        from qleric.verify import verify_cert_bundle
        report = verify_cert_bundle(bundle, docs)
    except Exception as e:
        print(f"qleric: audit failed: {e}", file=sys.stderr)
        return 2
    exit_code = 0 if report.get("ok") else (2 if not report.get("schema_ok") else 1)
    if args.html:
        try:
            from qleric.verify import write_audit_html
            write_audit_html(bundle, args.html)
        except Exception as e:
            print(f"qleric: cannot write html {args.html}: {e}", file=sys.stderr)
            exit_code = 2
            report["html_error"] = str(e)
    report["exit_code"] = exit_code
    _write_out(json.dumps(report, indent=2), args.output)
    return exit_code
def _cmd_mcp(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric mcp", description="start MCP v2 stdio JSON-RPC server")
    ap.parse_args(argv)
    from qleric.mcp import serve
    serve()
    return 0

def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in SUBCMDS:
        cmd, rest = raw[0], raw[1:]
        handlers = {"extract": _cmd_extract, "verify": _cmd_verify, "resolve": _cmd_resolve,
                    "verify-corpus": _cmd_verify_corpus, "ir": _cmd_ir, "tables": _cmd_tables, "mcp": _cmd_mcp,
                    "certify": _cmd_certify, "audit": _cmd_audit}
        return handlers[cmd](rest)

    ap = argparse.ArgumentParser(prog="qleric", description="grounded document extraction (v2 subcommands: extract, verify, resolve, verify-corpus, ir, tables, mcp)")
    ap.add_argument("file", nargs="?", help="PDF, DOCX, HTML, TXT, or image to extract from")
    ap.add_argument("--pack", default="invoice", choices=sorted(PACKS), help="domain pack (default: invoice)")
    ap.add_argument("--deep", action="store_true", help="force LLM over all unmatched fields (needs key)")
    ap.add_argument("--annotate", action="store_true", help="write highlighted PDF beside the output")
    ap.add_argument("-o", "--output", help="write JSON here (default: stdout)")
    ap.add_argument("--model", help="override MODEL env for this run")
    ap.add_argument("--smoke", action="store_true", help="import every module + one keyless query per pack; exit 0/1")
    args = ap.parse_args(raw)

    if args.smoke:
        return smoke()
    if not args.file:
        ap.error("file is required unless --smoke is given")
    try:
        data, _, doc = _load_doc(args.file)
    except OSError as e:
        print(f"qleric: cannot read {args.file}: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return 2

    with _override_model(args.model):
        try:
            result = query(doc, PACKS[args.pack], data if doc.format == "PDF" else None,
                           deep=bool(args.deep))
        except Exception as e:
            print(f"qleric: extraction failed: {e}", file=sys.stderr)
            return 1

    if args.annotate and doc.format == "PDF":
        _write_annotated(data, result, args.file, args.output)
    _write_out(json.dumps(result, indent=2), args.output)
    return 0

def smoke() -> int:
    """Import every module + one keyless query per pack. Exit 0/1."""
    import io
    import fitz  # PyMuPDF
    from qleric import costs, grounding, highlight, lm, local  # noqa: F401 (import = test)
    from qleric import mcp  # noqa: F401
    from qleric.documents import Document, Page
    failures = []
    # lm surface: predicates + payload builders must exist and run keyless-safe
    try:
        assert lm.is_reasoning_model("o1-mini") is True
        assert lm.is_reasoning_model("gpt-6-luna") is False
        assert lm._config("gpt-6-luna")[0].endswith("v1")
    except Exception as e:
        failures.append(f"lm: {e}")
    for pack_name, fields in PACKS.items():
        try:
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 100), "Smoke Test\nRef: SMOKE-1\nTotal Due $10.00\nContact a@b.co")
            buf = io.BytesIO()
            doc.save(buf)
            pdf = buf.getvalue()
            res = query(parse(pdf, "pdf"), fields, pdf, deep=False)  # smoke is keyless by design
            assert "fields" in res and "meta" in res
            assert "cost" in res["meta"] and res["meta"]["cost"].get("cost_usd", 0) == 0
            assert all(f["name"] in res["fields"] for f in fields)
        except Exception as e:
            failures.append(f"{pack_name}: {type(e).__name__}: {e}")
    # highlight round-trip on one pack
    try:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Hello World")
        buf = io.BytesIO()
        doc.save(buf)
        out = highlight.annotate(buf.getvalue(), [{"page_number": 1, "quote": "Hello"}])
        assert len(out) > 1000
    except Exception as e:
        failures.append(f"highlight: {type(e).__name__}: {e}")
    _ = (Document, Page, grounding, costs)  # silence linters; imports are the test
    if failures:
        print("SMOKE FAIL:\n  " + "\n  ".join(failures))
        return 1
    print(f"smoke ok: {len(PACKS)} packs + lm + highlight")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
