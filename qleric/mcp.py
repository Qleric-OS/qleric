"""MCP v2 server: point your own assistant at local documents. No key required by default.

Tools (8):
  read_pages(path, pages?)                  - page text for grounding context
  find_quote(path, verbatim)                - locate a quote -> page + bboxes
  annotate(path, hits)                      - burn highlights into a copy, return path
  parse_ir(path, format?, pages?)           - structured DocumentIR JSON or grounded Markdown
  extract_tables(path, pages?)              - stitched hierarchical table JSON
  extract_verified(path, pack|schema, ...)  - grounded extraction + CoverageLedger + Decision Gate
  verify_proof_bundle(path, bundle)         - $0 offline verification of a ProofBundle against doc
  build_dependency_graph(path)              - DocumentGraph DAG (overrides, defs, external gaps)
  certify_claims(paths, claims, ...)        - $0 L1-L3 firewall verification of external-agent claims
"""
from __future__ import annotations

import json
import sys

from . import highlight
from .documents import parse
from .grounding import locate

def _tool(name: str, desc: str, props: dict, req: list[str] | None = None) -> dict:
    sc: dict = {"type": "object", "properties": props}
    if req is not None:
        sc["required"] = req
    return {"name": name, "description": desc, "inputSchema": sc}

TOOLS = [
    _tool("read_pages", "Read page text from a PDF/DOCX/HTML/TXT/image. Returns pages with numbers.",
          {"path": {"type": "string"}, "pages": {"type": "array", "items": {"type": "integer"}},
           "extension": {"type": "string", "description": "file extension, guessed from path"}}, ["path"]),
    _tool("find_quote", "Locate an exact quote: returns page_number + bboxes, or not found.",
          {"path": {"type": "string"}, "verbatim": {"type": "string"},
           "extension": {"type": "string"}}, ["path", "verbatim"]),
    _tool("annotate", "Highlight quotes in a PDF copy. Hits: [{page_number, quote}]. Returns output path.",
          {"path": {"type": "string"}, "hits": {"type": "array", "items": {"type": "object"}}},
          ["path", "hits"]),
    _tool("parse_ir", "Parse a document into deterministic DocumentIR JSON or grounded Markdown.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "pages": {"type": "array", "items": {"type": "integer"}},
           "format": {"type": "string", "enum": ["json", "markdown"]}, "citations": {"type": "boolean"},
           "max_chars": {"type": "integer"}}, ["path"]),
    _tool("extract_tables", "Extract stitched multi-page hierarchical tables with footnotes and bboxes.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "pages": {"type": "array", "items": {"type": "integer"}}}, ["path"]),
    _tool("extract_verified", "Run grounded extraction with pack or declarative schema, coverage ledger, and decision gates.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "pack": {"type": "string", "enum": ["invoice", "resume", "pii", "contract", "financial"]},
           "schema": {"description": "Inline schema object or path to JSON schema file"},
           "deep": {"type": "boolean"}, "coverage": {"type": "string", "enum": ["fast", "full"]},
           "reconcile": {"type": "boolean"}, "min_confidence": {"type": "string", "enum": ["low", "high"]},
           "max_cost_usd": {"type": "number"},
           "visual": {"type": "boolean", "description": "opt-in surgical crop-to-VLM grounding (default false)"},
           "visual_model": {"type": "string"}, "max_visual_crops": {"type": "integer"},
           "include_proof": {"type": "boolean"}, "export_proof_path": {"type": "string"}}, ["path"]),
    _tool("verify_proof_bundle", "Deterministically verify an offline ProofBundle JSON against the source document at $0.",
          {"path": {"type": "string"}, "doc_path": {"type": "string"},
           "bundle": {"description": "ProofBundle dict or path to ProofBundle JSON file"},
           "bundle_path": {"type": "string"}, "extension": {"type": "string"}}),
    _tool("build_dependency_graph", "Build structural DocumentGraph DAG: section tree, overrides, defined terms, external gaps.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "include_outgoing": {"type": "boolean"}}, ["path"]),
    _tool("resolve_corpus", "Resolve operative field values across an ordered multi-document corpus with corpus graph.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "roles": {"type": "array", "items": {"type": "string"}},
           "pack": {"type": "string", "enum": ["invoice", "resume", "pii", "contract", "financial"]},
           "schema": {"description": "Inline schema object or path to JSON schema file"},
           "coverage": {"type": "string", "enum": ["fast", "full"]}, "reconcile": {"type": "boolean"},
           "include_proof": {"type": "boolean"}, "export_proof_path": {"type": "string"}}, ["paths"]),
    _tool("reconcile_corpus_tables", "Reconcile restated financial tables across ordered filings at $0.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "roles": {"type": "array", "items": {"type": "string"}}}, ["paths"]),
    _tool("verify_corpus_proof_bundle", "Verify a multi-document corpus ProofBundle against ordered source documents at $0.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "bundle": {"description": "Corpus ProofBundle dict or path to JSON file"},
           "bundle_path": {"type": "string"}, "roles": {"type": "array", "items": {"type": "string"}}},
          ["paths"]),
    _tool("certify_claims", "Verify external-agent claims at $0 across L1 grounding, L2 composition/redline, L3 completeness/arithmetic. Requires paths plus claims or claims_path.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "claims": {"description": "External claim dicts (or path to claims JSON file)"},
           "claims_path": {"type": "string"},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "roles": {"type": "array", "items": {"type": "string"}},
           "predicate": {"description": "PredicateSpec dict or path to JSON file"},
           "schema": {"description": "SchemaSpec dict or path to JSON file"},
           "absence_evidence": {"description": "Coverage/boundary evidence for absence claims"}},
          ["paths"]),
]

def _packs() -> dict:
    from .packs import CONTRACT_FIELDS, FINANCIAL_FIELDS, INVOICE_FIELDS, PII_FIELDS, RESUME_FIELDS
    return {"invoice": INVOICE_FIELDS, "resume": RESUME_FIELDS, "pii": PII_FIELDS,
            "contract": CONTRACT_FIELDS, "financial": FINANCIAL_FIELDS}

def _load(path: str, extension: str | None, *, detect_strikethroughs: bool = False):
    ext = (extension or (path.rsplit(".", 1)[-1] if "." in path else "")).lower()
    with open(path, "rb") as f:
        data = f.read()
    if ext == "txt":
        from .ingest.types import Document, Page
        return data, Document(format="TXT", pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))])
    return data, parse(data, ext, detect_strikethroughs=detect_strikethroughs)

def _edge_dict(edge) -> dict:
    return {"source_id": edge.source_id, "target_id": edge.target_id, "kind": edge.kind,
            "page_number": edge.page_number, "verbatim": edge.verbatim, "term": edge.term}

def _ir_nodes_to_markdown(nodes: list[dict], *, citations: bool) -> str:
    from .ir import _fmt_cite, _md_cell
    parts: list[str] = []
    for node in nodes:
        kind = node["kind"]
        cite = f" {_fmt_cite(node['page_number'], node.get('bbox') or [])}" if citations else ""
        if kind == "heading":
            lvl = max(1, min(int(node.get("level") or 1), 6))
            parts.append(f"{'#' * lvl} {node['text']}{cite}")
        elif kind == "paragraph":
            parts.append(f"{node['text']}{cite}")
        elif kind == "table":
            headers = [_md_cell(h) for h in (node.get("headers") or [])]
            rows = node.get("rows") or []
            if not headers and rows:
                headers = [f"Col {i + 1}" for i in range(len(rows[0]))]
            if not headers:
                continue
            lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
            for r in rows:
                padded = list(r) + [""] * max(0, len(headers) - len(r))
                lines.append("| " + " | ".join(_md_cell(c) for c in padded[:len(headers)]) + " |")
            if citations:
                lines.append(_fmt_cite(node["page_number"], node.get("bbox") or []))
            parts.append("\n".join(lines))
    return "\n\n".join(parts)

def call(name: str, args: dict) -> dict:
    if name == "read_pages":
        data, doc = _load(args["path"], args.get("extension"))
        wanted = set(args.get("pages") or [])
        return {"format": doc.format, "pages": [{"number": p.number, "text": p.text}
                                               for p in doc.pages if not wanted or p.number in wanted]}
    if name == "find_quote":
        data, doc = _load(args["path"], args.get("extension"))
        hit = locate(args["verbatim"], doc.pages)
        if not hit:
            return {"found": False}
        out = {"found": True, **hit}
        if doc.format == "PDF":
            out["bbox"] = highlight.find_bboxes(data, hit["page_number"], args["verbatim"])
        return out
    if name == "annotate":
        with open(args["path"], "rb") as f:
            data = f.read()
        out = highlight.annotate(data, args["hits"])
        dest = args["path"].rsplit(".", 1)[0] + ".annotated.pdf"
        with open(dest, "wb") as f:
            f.write(out)
        return {"output": dest, "hits": len(args["hits"])}
    if name == "parse_ir":
        from .ir import to_ir, to_markdown
        _, doc = _load(args["path"], args.get("extension"))
        fmt = (args.get("format") or "json").lower()
        wanted = set(args.get("pages") or [])
        cites = bool(args.get("citations", True))
        if fmt == "markdown":
            if not wanted:
                md = to_markdown(doc, citations=cites)
            else:
                ir = to_ir(doc)
                md = _ir_nodes_to_markdown(
                    [n for n in ir["nodes"] if n.get("page_number") in wanted],
                    citations=cites,
                )
            max_chars = args.get("max_chars")
            if max_chars is not None:
                md = md[:max(0, int(max_chars))]
            return {"format": doc.format, "markdown": md}
        ir = to_ir(doc)
        if wanted:
            ir = {
                **ir,
                "nodes": [n for n in ir["nodes"] if n.get("page_number") in wanted],
                "tables": [t for t in ir["tables"] if t.get("page_number") in wanted],
            }
        return ir
    if name == "extract_tables":
        from .tables.hierarchy import tables_to_json
        _, doc = _load(args["path"], args.get("extension"))
        wanted = set(args.get("pages") or [])
        tables = tables_to_json(doc)
        if wanted:
            tables = [t for t in tables if set(t.get("pages") or []) & wanted]
        return {"format": doc.format, "count": len(tables), "tables": tables}
    if name == "extract_verified":
        from . import export_proof, query
        from .schema import load_schema, query_schema
        data, doc = _load(args["path"], args.get("extension"))
        pdf_data = data if doc.format == "PDF" else None
        deep = bool(args.get("deep", False))
        cov_arg = args.get("coverage")
        if cov_arg is not None and cov_arg not in ("fast", "full"):
            raise ValueError(f"invalid coverage {cov_arg!r}; expected 'fast' or 'full'")
        mc_arg = args.get("min_confidence")
        if mc_arg is not None and mc_arg not in ("low", "high"):
            raise ValueError(f"invalid min_confidence {mc_arg!r}; expected 'low' or 'high'")
        max_cost = args.get("max_cost_usd")
        visual = bool(args.get("visual", False))
        visual_model = args.get("visual_model")
        max_crops = args.get("max_visual_crops", 8)
        include_proof = bool(args.get("include_proof", False))
        export_path = args.get("export_proof_path")
        schema_arg = args.get("schema")
        invs: tuple = ()
        if schema_arg is not None:
            compiled = load_schema(schema_arg)
            invs = compiled.invariants
            overrides: dict = {"deep": deep}
            if cov_arg is not None:
                overrides["coverage"] = cov_arg
            if args.get("reconcile") is not None:
                overrides["reconcile"] = bool(args["reconcile"])
            if mc_arg is not None:
                overrides["min_confidence"] = mc_arg
            if max_cost is not None:
                overrides["max_cost_usd"] = max_cost
            if visual:
                overrides["visual"] = True
                if visual_model is not None:
                    overrides["visual_model"] = visual_model
                overrides["max_visual_crops"] = int(max_crops)
            result = query_schema(doc, compiled, pdf_data, **overrides)
        else:
            pack_name = args.get("pack") or "invoice"
            packs = _packs()
            if pack_name not in packs:
                return {"error": f"unknown pack: {pack_name}. Available: {sorted(packs)}"}
            result = query(
                doc, packs[pack_name], pdf_data,
                deep=deep,
                min_confidence=mc_arg or "low",
                coverage=cov_arg or "fast",
                max_cost_usd=max_cost,
                reconcile=bool(args.get("reconcile", False)),
                visual=visual,
                visual_model=visual_model,
                max_visual_crops=int(max_crops),
            )
        if include_proof or export_path:
            bundle = export_proof(result, doc, invariants=invs)
            result = {**result}
            if include_proof:
                result["proof"] = bundle
            if export_path:
                with open(export_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(bundle, indent=2))
                result["proof_path"] = export_path
        return result
    if name == "verify_proof_bundle":
        from .verify import verify_proof
        doc_path = args.get("path") or args.get("doc_path")
        raw_bundle = args["bundle"] if args.get("bundle") is not None else args.get("bundle_path")
        if not doc_path or raw_bundle is None:
            raise ValueError("verify_proof_bundle requires path/doc_path and bundle/bundle_path")
        _, doc = _load(doc_path, args.get("extension"))
        if isinstance(raw_bundle, str):
            with open(raw_bundle, "r", encoding="utf-8") as f:
                bundle = json.load(f)
        else:
            bundle = raw_bundle
        return verify_proof(bundle, doc)
    if name == "build_dependency_graph":
        from .layout.graph import build_graph
        _, doc = _load(args["path"], args.get("extension"))
        g = build_graph(doc)
        out: dict = {
            "format": doc.format,
            "page_count": len(doc.pages),
            "total_sections": g.total_sections,
            "edges_count": sum(len(v) for v in g.outgoing.values()),
            "incoming_overrides": {
                k: [_edge_dict(e) for e in v]
                for k, v in g.incoming_overrides.items()
            },
            "global_overrides": [
                {"source_id": sid, "page_number": pg, "verbatim": vb}
                for sid, pg, vb in g.global_overrides
            ],
            "definitions": {
                k: {
                    "term": d.term,
                    "term_norm": d.term_norm,
                    "node_id": d.node_id,
                    "page_number": d.page_number,
                    "verbatim": d.verbatim,
                    "doc_freq": d.doc_freq,
                }
                for k, d in g.definitions.items()
            },
            "external_gaps": [gap.to_dict() for gap in g.external_gaps],
        }
        if args.get("include_outgoing"):
            out["outgoing"] = {
                k: [_edge_dict(e) for e in v]
                for k, v in g.outgoing.items()
            }
        return out
    if name == "resolve_corpus":
        import os as _os
        from . import build_corpus_graph, export_corpus_proof
        from .resolve import resolve
        from .schema import load_schema
        paths = list(args.get("paths") or [])
        if not paths:
            raise ValueError("resolve_corpus requires paths")
        doc_ids = list(args.get("doc_ids") or [_os.path.basename(p) for p in paths])
        roles = list(args.get("roles")) if args.get("roles") is not None else None
        if len(doc_ids) != len(paths):
            raise ValueError(f"doc_ids length {len(doc_ids)} != paths {len(paths)}")
        if roles is not None and len(roles) != len(paths):
            raise ValueError(f"roles length {len(roles)} != paths {len(paths)}")
        cov = args.get("coverage") or "fast"
        if cov not in ("fast", "full"):
            raise ValueError(f"invalid coverage {cov!r}; expected 'fast' or 'full'")
        schema_arg = args.get("schema")
        invs: tuple = ()
        if schema_arg is not None:
            compiled = load_schema(schema_arg)
            fields = [dict(f) for f in compiled.fields]
            invs = compiled.invariants
        else:
            pack_name = args.get("pack") or "invoice"
            packs = _packs()
            if pack_name not in packs:
                return {"error": f"unknown pack: {pack_name}. Available: {sorted(packs)}"}
            fields = packs[pack_name]
        docs = [_load(p, None)[1] for p in paths]
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        cg = build_corpus_graph(items)
        res_map = {f["name"]: resolve(docs, f, roles=roles, doc_ids=doc_ids, coverage=cov, reconcile=bool(args.get("reconcile", False)), corpus_graph=cg) for f in fields}
        out = {"doc_ids": doc_ids, "fields": res_map}
        if bool(args.get("include_proof", False)) or args.get("export_proof_path"):
            bundle = export_corpus_proof(items, res_map, corpus_graph=cg, invariants=invs)
            if bool(args.get("include_proof", False)):
                out["proof"] = bundle
            if args.get("export_proof_path"):
                with open(args["export_proof_path"], "w", encoding="utf-8") as f:
                    f.write(json.dumps(bundle, indent=2))
                out["proof_path"] = args["export_proof_path"]
        return out
    if name == "reconcile_corpus_tables":
        import os as _os
        from .tables.reconcile import reconcile_tables
        paths = list(args.get("paths") or [])
        if not paths:
            raise ValueError("reconcile_corpus_tables requires paths")
        doc_ids = list(args.get("doc_ids") or [_os.path.basename(p) for p in paths])
        roles = list(args.get("roles")) if args.get("roles") is not None else None
        if len(doc_ids) != len(paths):
            raise ValueError(f"doc_ids length {len(doc_ids)} != paths {len(paths)}")
        if roles is not None and len(roles) != len(paths):
            raise ValueError(f"roles length {len(roles)} != paths {len(paths)}")
        docs = [_load(p, None)[1] for p in paths]
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        return reconcile_tables(items)
    if name == "verify_corpus_proof_bundle":
        from .verify import verify_corpus_proof
        paths = list(args.get("paths") or [])
        raw_bundle = args.get("bundle") if args.get("bundle") is not None else args.get("bundle_path")
        if not paths or raw_bundle is None:
            raise ValueError("verify_corpus_proof_bundle requires paths and bundle/bundle_path")
        if isinstance(raw_bundle, str):
            with open(raw_bundle, encoding="utf-8") as f:
                bundle = json.load(f)
        else:
            bundle = raw_bundle
        manifest = bundle.get("manifest") if isinstance(bundle, dict) else None
        if not isinstance(manifest, list) or len(manifest) != len(paths):
            raise ValueError(f"paths {len(paths)} != manifest {len(manifest) if isinstance(manifest, list) else '?'}")
        roles = list(args.get("roles")) if args.get("roles") is not None else None
        if roles is not None and len(roles) != len(paths):
            raise ValueError(f"roles length {len(roles)} != paths {len(paths)}")
        docs = []
        for i, (p, m) in enumerate(zip(paths, manifest)):
            _, doc = _load(p, None)
            docs.append((str(m.get("doc_id")), doc, (roles[i] if roles else None) or m.get("role")))
        return verify_corpus_proof(bundle, docs)
    if name == "certify_claims":
        import os as _os
        from .firewall import certify_external
        paths = list(args.get("paths") or [])
        raw_claims = args.get("claims") if args.get("claims") is not None else args.get("claims_path")
        if not paths or raw_claims is None:
            raise ValueError("certify_claims requires paths and claims/claims_path")
        if isinstance(raw_claims, str):
            with open(raw_claims, encoding="utf-8") as f:
                claims = json.load(f)
        else:
            claims = raw_claims
        if isinstance(claims, dict) and "claims" in claims:
            bundle_claims = claims
            claims = bundle_claims.get("claims")
            predicate = args.get("predicate", bundle_claims.get("predicate"))
            schema = args.get("schema", bundle_claims.get("schema"))
            evidence = args.get("absence_evidence", bundle_claims.get("absence_evidence"))
        else:
            predicate, schema, evidence = args.get("predicate"), args.get("schema"), args.get("absence_evidence")
        for key, val in (("predicate", predicate), ("schema", schema)):
            if isinstance(val, str):
                with open(val, encoding="utf-8") as f:
                    loaded = json.load(f)
                if key == "predicate":
                    predicate = loaded
                else:
                    schema = loaded
        doc_ids = list(args.get("doc_ids") or [_os.path.basename(p) for p in paths])
        roles = list(args.get("roles")) if args.get("roles") is not None else None
        if len(doc_ids) != len(paths):
            raise ValueError(f"doc_ids length {len(doc_ids)} != paths {len(paths)}")
        if roles is not None and len(roles) != len(paths):
            raise ValueError(f"roles length {len(roles)} != paths {len(paths)}")
        docs = [_load(p, None, detect_strikethroughs=True)[1] for p in paths]
        items = [(did, d, (roles[i] if roles else None)) for i, (did, d) in enumerate(zip(doc_ids, docs))]
        return certify_external(items, claims, predicate=predicate, schema=schema,
                                absence_evidence=evidence)
    return {"error": f"unknown tool: {name}"}

def serve() -> None:
    """Minimal stdio JSON-RPC loop (MCP v2 initialize/tools/list/tools/call)."""
    from contextlib import redirect_stdout

    proto_out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params", {})
        if method == "initialize":
            _reply(mid, {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "qleric", "version": "2.0.0"},
                "capabilities": {"tools": {}},
            }, out=proto_out)
        elif method == "tools/list":
            _reply(mid, {"tools": TOOLS}, out=proto_out)
        elif method == "tools/call":
            try:
                # Keep stdout clean for JSON-RPC even if backends (e.g. fitz) print notices
                with redirect_stdout(sys.stderr):
                    res = call(params.get("name", ""), params.get("arguments", {}))
                _reply(mid, {"content": [{"type": "text", "text": json.dumps(res)}]}, out=proto_out)
            except Exception as e:
                _reply(mid, None, str(e), out=proto_out)
        elif method in ("notifications/initialized",):
            continue
        else:
            _reply(mid, None, f"unknown method: {method}", out=proto_out)

def _reply(mid, result, error: str | None = None, out=None) -> None:
    stream = out if out is not None else sys.stdout
    msg: dict = {"jsonrpc": "2.0", "id": mid}
    msg["error" if error else "result"] = {"message": error} if error else result
    stream.write(json.dumps(msg) + "\n")
    stream.flush()

if __name__ == "__main__":
    serve()
