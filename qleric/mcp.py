"""MCP server: connect any AI assistant to local filings and compiled financial state.

Core workflow (identical JSON to the CLI):
  compile(paths, ...)                       - filings -> persistent IssuerState at $0
  diff(state, paths, ...)                   - IssuerState + new filings -> next state + deltas
  stress(state, ...)                        - counterfactuals at $0, zero re-parsing

Utilities / legacy aliases:
  pack_context(paths|state, query?, ...)    - $0 <=6,000-char skeleton or transitive closure packet
  read_pages(path, pages?)                  - page text for grounding context
  find_quote(path, verbatim)                - locate a quote -> page + bboxes
  parse_ir(path, format?, pages?)           - structured DocumentIR JSON or grounded Markdown
  extract_tables(path, pages?)              - stitched hierarchical table JSON
  build_dependency_graph(path)              - DocumentGraph DAG (overrides, defs, external gaps)
  reconcile_corpus_tables(paths, ...)       - restated-table reconciliation across filings
"""
from __future__ import annotations

import io
import json
import sys

from .documents import parse
from .grounding import locate


def _tool(name: str, desc: str, props: dict, req: list[str] | None = None) -> dict:
    sc: dict = {"type": "object", "properties": props}
    if req is not None:
        sc["required"] = req
    return {"name": name, "description": desc, "inputSchema": sc}


TOOLS = [
    _tool("pack_context",
          "Build a $0 <=6,000-char surgical filing packet (mode='closure') or <=2,500-char structural map (mode='skeleton') with zero TOC noise. Prefer this over read_pages for covenants, definitions, amendments, and financial statements.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "state": {"type": ["object", "string"], "description": "Optional IssuerState object or path (reuses doc_index & statements)"},
           "query": {"type": "string", "description": "Question or clause focus (required for mode='closure')"},
           "section_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit section numbers to prioritize (e.g. ['7.10', '9.02'])"},
           "terms": {"type": "array", "items": {"type": "string"}, "description": "Optional defined terms to expand (e.g. ['Consolidated EBITDA', 'Required Lenders'])"},
           "mode": {"type": "string", "enum": ["closure", "skeleton"], "description": "skeleton (<=2,500 chars structural map) or closure (<=6,000 chars operative packet; default)"},
           "max_chars": {"type": "integer", "description": "Character cap (hard-clamped <=6000 for closure, <=2500 for skeleton)"}}, []),
    _tool("read_pages", "Read page text from a PDF/DOCX/HTML/TXT/image. Returns pages with numbers.",
          {"path": {"type": "string"}, "pages": {"type": "array", "items": {"type": "integer"}},
           "extension": {"type": "string", "description": "file extension, guessed from path"}}, ["path"]),
    _tool("find_quote", "Locate an exact quote: returns page_number + bboxes, or not found.",
          {"path": {"type": "string"}, "verbatim": {"type": "string"},
           "extension": {"type": "string"}}, ["path", "verbatim"]),
    _tool("parse_ir", "Parse a document into deterministic DocumentIR JSON or grounded Markdown.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "pages": {"type": "array", "items": {"type": "integer"}},
           "format": {"type": "string", "enum": ["json", "markdown"]}, "citations": {"type": "boolean"},
           "max_chars": {"type": "integer"}}, ["path"]),
    _tool("extract_tables", "Extract stitched multi-page hierarchical tables with footnotes and bboxes.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "pages": {"type": "array", "items": {"type": "integer"}}}, ["path"]),
    _tool("build_dependency_graph", "Build structural DocumentGraph DAG: section tree, overrides, defined terms, external gaps.",
          {"path": {"type": "string"}, "extension": {"type": "string"},
           "include_outgoing": {"type": "boolean"}}, ["path"]),
    _tool("reconcile_corpus_tables", "Reconcile restated financial tables across ordered filings at $0.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "roles": {"type": "array", "items": {"type": "string"}}}, ["paths"]),
    _tool("compile", "Compile filings into a persistent SHA-pinned IssuerState (typed statements, bridges, doc_index, programs, facts) at $0 keyless. Pass lazy=true with query to compile only the <=6,000-char closure on demand and cache it on state. Same core as `qleric compile`.",
          {"paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "state": {"type": ["object", "string"], "description": "Optional existing IssuerState to reuse/update when lazy=true"},
           "query": {"type": "string"},
           "section_ids": {"type": "array", "items": {"type": "string"}},
           "terms": {"type": "array", "items": {"type": "string"}},
           "lazy": {"type": "boolean", "description": "Compile only the <=6,000-char query closure and cache on state.programs"},
           "max_chars": {"type": "integer"},
           "issuer_id": {"type": "string"},
           "program": {"type": "object"},
           "no_llm": {"type": "boolean"},
           "dossier_only": {"type": "boolean"},
           "as_of": {"type": "string"}}, ["paths"]),
    _tool("diff", "Diff new filings against an IssuerState object/path: same-statement-type, strict-duration findings + next state (set propagate=true for live causal covenant propagation). Same core as `qleric diff`.",
          {"state": {"type": ["object", "string"]},
           "paths": {"type": "array", "items": {"type": "string"}},
           "prior_paths": {"type": "array", "items": {"type": "string"}},
           "doc_ids": {"type": "array", "items": {"type": "string"}},
           "items": {"type": "array"},
           "fact_updates": {"type": "object"},
           "target_field": {"type": "string"},
           "objective_scope": {"type": "string"},
           "objective_tier": {"type": ["integer", "string"]},
           "propagate": {"type": "boolean"},
           "query": {"type": "string"},
           "no_llm": {"type": "boolean"},
           "as_of": {"type": "string"}}, ["state", "paths"]),
    _tool(
        "stress",
        "Stress a loaded IssuerState at $0 with zero re-parsing. Same core as `qleric stress`.\n"
        "Per-op args:\n"
        "- stack: program_ids?, target_amount?, include_spread?, assumptions?, items?, facts?, valid_as_of?\n"
        "- consent: proposed_changes (REQUIRED: [{program_id, kind, target_id?, tags}]), assumptions?, program_ids?\n"
        "- amend: target_amount (REQUIRED, full USD), min_headroom?, protected_invariants?, assumptions?, program_ids?, valid_as_of?\n"
        "- simulate|capacity|path|spread|cliffs: program_id?, facts?, items?, overrides?, deltas?, valid_as_of?\n"
        "- tipping|sweep: target (REQUIRED field name), lo?, hi?, grid?, program_id?, facts?",
        {
            "state": {"type": ["object", "string"], "description": "IssuerState JSON object or path to state.json"},
            "op": {"type": "string", "enum": ["simulate", "tipping", "capacity", "cliffs", "sweep", "path", "spread", "stack", "consent", "amend"],
                   "description": "Counterfactual solver operation (default: simulate)"},
            "program_id": {"type": "string", "description": "Single program ID from state.programs"},
            "program_ids": {"type": "array", "items": {"type": "string"},
                            "description": "Subset of program IDs from state.programs (defaults to all for stack/consent/amend)"},
            "proposed_changes": {
                "type": "array",
                "description": "Required for op=consent: list of {program_id, kind, target_id?, tags:[...]} using exact scope words (payment_terms, maturity_extension, tier_subordination, lien_release, cap_edit)",
                "items": {"type": "object"},
            },
            "changes": {"type": "array", "description": "Alias for proposed_changes (op=consent)", "items": {"type": "object"}},
            "target_amount": {"type": "number", "description": "Proposed transaction amount in FULL dollars (e.g. 500000000 for $500M; required for op=amend, optional for op=stack)"},
            "min_headroom": {"type": "number", "description": "Additional cushion in FULL dollars on top of target_amount for op=amend (keep separate from target_amount)"},
            "protected_invariants": {"type": "array", "description": "Optional algebra predicate expressions that amended programs must still satisfy (op=amend)"},
            "include_spread": {"type": "boolean", "description": "Compute joint assumption hypercube min/max spread across instruments (op=stack)"},
            "assumptions": {"type": "object", "description": "Map of {assumption_id: bool} toggles for explicit clause carve-outs or interpretations"},
            "facts": {"type": "object", "description": "Optional explicit fact overrides {field_name: scalar_or_money_str}"},
            "items": {"type": "array", "description": "Optional transaction/breach items [{item_id, basket_id, amount}] in FULL dollars"},
            "target": {"type": "string", "description": "Field name to solve tipping point or sweep over (op=tipping|sweep)"},
            "lo": {"type": "number", "description": "Lower bound for tipping/sweep search"},
            "hi": {"type": "number", "description": "Upper bound for tipping/sweep search"},
            "overrides": {"type": "object", "description": "Absolute fact overrides {field: value}"},
            "deltas": {"type": "object", "description": "Relative fact deltas {field: delta}"},
            "grid": {"type": "object", "description": "Sweep grid specification (op=sweep)"},
            "objective_scope": {"type": "string", "description": "Optional basket scope filter"},
            "objective_tier": {"type": ["integer", "string"], "description": "Optional basket priority tier filter"},
            "valid_as_of": {"type": "string", "description": "ISO date YYYY-MM-DD for temporal window evaluation"},
            "filed_as_of": {"type": "string", "description": "ISO date YYYY-MM-DD for filing vintage filtering"},
        },
        ["state"],
    ),
]


def _find_bboxes(pdf_data: bytes, page_number: int, text: str) -> list[list[float]]:
    """Search the rendered PDF page for rects matching the quote."""
    import fitz

    if not text or not page_number or page_number < 1:
        return []
    clean = " ".join(text.split())
    doc = fitz.open(stream=io.BytesIO(pdf_data), filetype="pdf")
    try:
        if page_number > doc.page_count:
            return []
        page = doc[page_number - 1]
        rects = page.search_for(clean)
        if not rects and len(clean) > 30:  # fall back to a 30-char window
            rects = page.search_for(clean[:30])
            if not rects:
                mid = len(clean) // 2
                rects = page.search_for(clean[mid:mid + 30])
        return [[r.x0, r.y0, r.x1, r.y1] for r in rects]
    finally:
        doc.close()


_LOAD_CACHE: dict[tuple[str, int, int, str, bool], tuple[bytes, object]] = {}


def _load(path: str, extension: str | None, *, detect_strikethroughs: bool = False):
    import os as _os

    ext = (extension or (path.rsplit(".", 1)[-1] if "." in path else "")).lower()
    ap = _os.path.abspath(path)
    try:
        st = _os.stat(ap)
        ckey = (ap, int(st.st_mtime_ns), int(st.st_size), ext, bool(detect_strikethroughs))
    except OSError:
        ckey = None
    if ckey is not None and ckey in _LOAD_CACHE:
        return _LOAD_CACHE[ckey]
    with open(path, "rb") as f:
        data = f.read()
    if ext == "txt":
        from .ingest.types import Document, Page

        res = (data, Document(format="TXT", pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))]))
    else:
        res = (data, parse(data, ext, detect_strikethroughs=detect_strikethroughs))
    if ckey is not None:
        if len(_LOAD_CACHE) >= 32:
            _LOAD_CACHE.pop(next(iter(_LOAD_CACHE)))
        _LOAD_CACHE[ckey] = res
    return res


def _call_pack_context(args: dict) -> dict:
    import os as _os

    from .synth.context import (
        DEFAULT_CONTEXT_MAX_CHARS,
        DEFAULT_SKELETON_MAX_CHARS,
        build_doc_index,
        pack_query_context,
        render_skeleton,
    )

    mode = str(args.get("mode") or "closure").strip().lower()
    st_raw = args.get("state")
    st_obj = (st_raw if isinstance(st_raw, dict) else _state_arg(st_raw)) if st_raw is not None else None
    paths = list(args.get("paths") or [])
    doc_ids = list(args.get("doc_ids") or [_os.path.basename(p) for p in paths])
    if paths and len(doc_ids) != len(paths):
        raise ValueError(f"doc_ids length {len(doc_ids)} != paths {len(paths)}")

    if mode == "skeleton":
        cap = max(200, min(DEFAULT_SKELETON_MAX_CHARS, int(args.get("max_chars") or DEFAULT_SKELETON_MAX_CHARS)))
        idx = None
        if st_obj is not None:
            idx = st_obj.get("doc_index") if isinstance(st_obj, dict) else getattr(st_obj, "doc_index", None)
        if not idx:
            if not paths:
                raise ValueError("pack_context(mode='skeleton') requires paths or state with doc_index")
            docs = {did: _load(p, None)[1] for did, p in zip(doc_ids, paths)}
            stmts = (st_obj.get("statements") if isinstance(st_obj, dict)
                     else getattr(st_obj, "statements", None)) if st_obj is not None else None
            idx = build_doc_index(docs, statements=stmts)
        txt = render_skeleton(idx, max_chars=cap)
        return {
            "ok": True, "mode": "skeleton", "text": txt, "char_len": len(txt),
            "doc_count": len(idx.get("docs") or {}),
            "section_count": len(idx.get("sections") or []),
            "definition_count": len(idx.get("definitions") or []),
            "override_count": len(idx.get("overrides") or []),
        }

    if not paths:
        raise ValueError("pack_context(mode='closure') requires paths")
    cap = max(800, min(DEFAULT_CONTEXT_MAX_CHARS, int(args.get("max_chars") or DEFAULT_CONTEXT_MAX_CHARS)))
    docs = {did: _load(p, None)[1] for did, p in zip(doc_ids, paths)}
    pkt = pack_query_context(
        docs, str(args.get("query") or ""),
        state=st_obj,
        section_ids=args.get("section_ids"),
        terms=args.get("terms"),
        max_chars=cap,
    )
    return {"ok": True, "mode": "closure", **pkt}


def _state_arg(v) -> object:
    """IssuerState dict, state.json path, or literal state JSON string."""
    import os as _os

    from .state import IssuerState, load_state, loads_state

    if isinstance(v, IssuerState):
        return v
    if isinstance(v, dict):
        return IssuerState.from_dict(v)
    if isinstance(v, str) and v:
        return load_state(v) if _os.path.exists(v) else loads_state(v)
    raise ValueError("state must be an IssuerState object or a state.json path")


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
    if name == "pack_context":
        return _call_pack_context(args)
    if name == "read_pages":
        _data, doc = _load(args["path"], args.get("extension"))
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
            out["bbox"] = _find_bboxes(data, hit["page_number"], args["verbatim"])
        return out
    if name == "parse_ir":
        from .ir import to_ir, to_markdown

        _data, doc = _load(args["path"], args.get("extension"))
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

        _data, doc = _load(args["path"], args.get("extension"))
        wanted = set(args.get("pages") or [])
        tables = tables_to_json(doc)
        if wanted:
            tables = [t for t in tables if set(t.get("pages") or []) & wanted]
        return {"format": doc.format, "count": len(tables), "tables": tables}
    if name == "build_dependency_graph":
        from .layout.graph import build_graph

        _data, doc = _load(args["path"], args.get("extension"))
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
    if name == "reconcile_corpus_tables":
        import os as _os

        from .tables.drift import reconcile_tables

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
    if name in ("compile", "diff", "stress"):
        import os as _os

        from .surface import compile_docs, diff_state, stress_state

        if name == "stress":
            st_raw = args.get("state")
            st_in = st_raw if isinstance(st_raw, dict) else _state_arg(st_raw)
            return stress_state(
                st_in, op=args.get("op") or "simulate",
                program_id=args.get("program_id"), facts=args.get("facts"),
                items=args.get("items"), overrides=args.get("overrides"),
                deltas=args.get("deltas"), target=args.get("target"),
                lo=args.get("lo"), hi=args.get("hi"), grid=args.get("grid"),
                objective_scope=args.get("objective_scope"),
                objective_tier=args.get("objective_tier"),
                valid_as_of=args.get("valid_as_of"),
                filed_as_of=args.get("filed_as_of"),
                program_ids=args.get("program_ids"),
                target_amount=args.get("target_amount"),
                include_spread=bool(args.get("include_spread")),
                proposed_changes=(args.get("proposed_changes") if args.get("proposed_changes") is not None
                                  else args.get("changes")),
                min_headroom=float(args.get("min_headroom") or 0.0),
                protected_invariants=args.get("protected_invariants"),
                assumptions=args.get("assumptions"))
        paths = list(args.get("paths") or [])
        if not paths:
            raise ValueError(f"{name} requires paths")
        doc_ids = list(args.get("doc_ids") or [_os.path.basename(p) for p in paths])
        if len(doc_ids) != len(paths):
            raise ValueError(f"doc_ids length {len(doc_ids)} != paths {len(paths)}")
        docs = {did: (*_load(p, None), p) for did, p in zip(doc_ids, paths)}
        if name == "compile":
            if args.get("lazy"):
                from .surface import compile_query_closure
                from .synth.context import DEFAULT_CONTEXT_MAX_CHARS

                st_raw = args.get("state")
                st_in = (st_raw if isinstance(st_raw, dict) else _state_arg(st_raw)) if st_raw is not None else None
                cap = max(800, min(DEFAULT_CONTEXT_MAX_CHARS, int(args.get("max_chars") or DEFAULT_CONTEXT_MAX_CHARS)))
                return compile_query_closure(
                    st_in, docs, str(args.get("query") or ""),
                    section_ids=args.get("section_ids"),
                    terms=args.get("terms"),
                    max_chars=cap,
                    as_of=args.get("as_of"),
                )
            return compile_docs(
                docs, str(args.get("query") or ""),
                issuer_id=str(args.get("issuer_id") or ""),
                program=args.get("program"), no_llm=bool(args.get("no_llm")),
                dossier_only=bool(args.get("dossier_only")),
                as_of=args.get("as_of"))
        if args.get("propagate"):
            from .diff import propagate_filing

            prior_paths = list(args.get("prior_paths") or [])
            prior_docs = (
                {_os.path.basename(p): (*_load(p, None), p) for p in prior_paths}
                if prior_paths else None
            )
            return propagate_filing(
                _state_arg(args.get("state")), docs, prior_docs=prior_docs,
                items=args.get("items"), fact_updates=args.get("fact_updates"),
                target_field=args.get("target_field"),
                objective_scope=args.get("objective_scope"),
                objective_tier=args.get("objective_tier"),
                query=str(args.get("query") or ""), no_llm=bool(args.get("no_llm")),
                as_of=args.get("as_of"))
        return diff_state(
            _state_arg(args.get("state")), docs,
            query=str(args.get("query") or ""), no_llm=bool(args.get("no_llm")),
            as_of=args.get("as_of"))
    return {"error": f"unknown tool: {name}"}


def serve() -> None:
    """Minimal stdio JSON-RPC loop (MCP initialize/tools/list/tools/call)."""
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
