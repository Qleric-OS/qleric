"""MCP server: 1-verb ``solve`` front door over local filings & credit agreements.

Every internal stage (parsing, Note 10 capital-structure reconciliation,
<=6,000-char clause closure packing, before/after propagation, lazy
compilation, and multi-instrument symbolic solving) runs behind a single
zero-ceremony tool: ``solve``.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from .documents import parse


def _tool(name: str, desc: str, props: dict[str, Any], req: list[str] | None = None) -> dict[str, Any]:
    sc: dict[str, Any] = {"type": "object", "properties": props}
    if req is not None:
        sc["required"] = req
    return {"name": name, "description": desc, "inputSchema": sc}


TOOLS = [
    _tool(
        "solve",
        "Solve financial and legal questions over local SEC filings, credit agreements, and indentures.\n"
        "One unified entry point — automatically parses/caches documents, extracts reconciled Note 10 "
        "capital structure, packs a <=6,000-char citation-pinned clause closure, diffs/propagates "
        "`compare_paths` when supplied, lazily compiles covenants when needed, and executes exact "
        "symbolic solving (capacity, simulate, tipping, cliffs, sweep, path, spread, stack, consent, amend).\n"
        "Set `no_llm=true` for the $0 <50ms fast path (grounded closure + Note 10 schedule + deltas only).\n"
        "Responses are evidence-first and omit raw IssuerState by default (pass `include_state=true` to include it).",
        {
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "Local filing/agreement paths (HTML/PDF/DOCX/TXT)"},
            "doc_ids": {"type": "array", "items": {"type": "string"},
                        "description": "Optional doc IDs parallel to paths"},
            "question": {"type": "string",
                         "description": "Deal question or scenario (e.g. debt capacity, headroom, consent gate, amendment delta)"},
            "compare_paths": {"type": "array", "items": {"type": "string"},
                              "description": "Optional newer filings/amendments to diff and propagate against paths/state"},
            "compare_doc_ids": {"type": "array", "items": {"type": "string"},
                                "description": "Optional doc IDs parallel to compare_paths"},
            "state": {"type": ["object", "string"],
                      "description": "Optional existing IssuerState JSON object or path to state.json"},
            "issuer_id": {"type": "string", "description": "Optional issuer ticker or identifier"},
            "facts": {"type": "object", "description": "Optional scenario numbers or fact overrides {field: value}"},
            "lens": {"type": "string", "enum": ["finance", "legal"],
                     "description": "Optional department view: 'finance' (capital structure, numbers, headroom) or 'legal' (clauses, definitions, overrides, consent gates)"},
            "no_llm": {"type": "boolean", "description": "If true, run $0 deterministic fast path only (no LLM compilation)"},
            "include_state": {"type": "boolean", "description": "If true, include the full IssuerState dict in the response (default false; wire responses omit raw state)"},
            "op": {"type": "string",
                   "enum": ["simulate", "tipping", "capacity", "cliffs", "sweep",
                            "path", "spread", "stack", "consent", "amend", "lme"],
                   "description": "Optional explicit solver operation (auto-inferred when omitted)"},
            "stacking_order": {"type": "string",
                               "enum": ["simultaneous", "ratio_first", "fixed_first"],
                               "description": "Basket stacking order for op=path/stack/amend"},
            "program": {"type": "object", "description": "Optional pre-authored RuleProgram JSON to compile at $0"},
            "program_id": {"type": "string", "description": "Single program ID from state.programs"},
            "program_ids": {"type": "array", "items": {"type": "string"},
                            "description": "Subset of program IDs for multi-instrument ops (stack/consent/amend)"},
            "items": {"type": "array", "items": {"type": "object"},
                      "description": "Optional transaction/breach items [{item_id, basket_id, amount}] in FULL dollars"},
            "proposed_changes": {"type": "array", "items": {"type": "object"},
                                 "description": "Proposed edits for op=consent: [{program_id, kind, target_id?, tags:[...]}]"},
            "changes": {"type": "array", "items": {"type": "object"},
                        "description": "Alias for proposed_changes (op=consent)"},
            "target_amount": {"type": "number",
                              "description": "Proposed transaction amount in FULL dollars (required for op=amend, optional for op=stack)"},
            "min_headroom": {"type": "number",
                             "description": "Extra cushion in FULL dollars on top of target_amount (op=amend)"},
            "protected_invariants": {"type": "array",
                                     "description": "Optional algebra predicates that amended programs must keep (op=amend)"},
            "target": {"type": "string", "description": "Field name to solve tipping point or sweep over"},
            "lo": {"type": "number", "description": "Lower bound for tipping/sweep search"},
            "hi": {"type": "number", "description": "Upper bound for tipping/sweep search"},
            "grid": {"type": "object", "description": "Sweep grid specification (op=sweep)"},
            "overrides": {"type": "object", "description": "Absolute fact overrides {field: value}"},
            "deltas": {"type": "object", "description": "Relative fact deltas {field: delta}"},
            "assumptions": {"type": "object", "description": "Map of {assumption_id: bool} clause interpretation toggles"},
            "include_spread": {"type": "boolean", "description": "Include joint assumption hypercube spread (op=stack)"},
            "objective_scope": {"type": "string", "description": "Optional basket scope filter"},
            "objective_tier": {"type": ["integer", "string"], "description": "Optional basket priority tier filter"},
            "section_ids": {"type": "array", "items": {"type": "string"},
                            "description": "Optional explicit section numbers to prioritize (e.g. ['X.YY'])"},
            "terms": {"type": "array", "items": {"type": "string"},
                      "description": "Optional defined terms to expand"},
            "valid_as_of": {"type": "string", "description": "ISO date YYYY-MM-DD for temporal window evaluation"},
            "as_of": {"type": "string", "description": "ISO date YYYY-MM-DD for point-in-time evaluation"},
            "filed_as_of": {"type": "string", "description": "ISO date YYYY-MM-DD for filing vintage filtering"},
            "max_chars": {"type": "integer", "description": "Evidence character cap (hard-clamped <=6000)"},
        },
        [],
    ),
]


_LOAD_CACHE: dict[tuple[str, int, int, str, bool], tuple[bytes, object]] = {}


def _load(path: str, extension: str | None = None, *, detect_strikethroughs: bool = False):
    ext = (extension or (path.rsplit(".", 1)[-1] if "." in path else "")).lower()
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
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


def _load_doc_map(paths: list[str] | None, doc_ids: list[str] | None) -> dict[str, Any] | None:
    if not paths:
        return None
    ids = list(doc_ids) if doc_ids else [os.path.basename(p) for p in paths]
    if len(ids) != len(paths):
        raise ValueError(f"doc_ids length {len(ids)} != paths {len(paths)}")
    return {did: (*_load(p, None), p) for did, p in zip(ids, paths)}


def _state_arg(v: Any) -> Any:
    """IssuerState dict, state.json path, or literal state JSON string."""
    from .state import IssuerState, load_state, loads_state

    if v is None:
        return None
    if isinstance(v, (IssuerState, dict)):
        return v
    if isinstance(v, str) and v:
        return load_state(v) if os.path.exists(v) else loads_state(v)
    raise ValueError("state must be an IssuerState object or a state.json path")


def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name != "solve":
        return {"ok": False, "error": f"unknown tool: {name}; only 'solve' is exposed in v2.0"}
    from .surface import _lean_solve_payload, solve_docs

    docs = _load_doc_map(list(args.get("paths") or []), args.get("doc_ids"))
    cmp_docs = _load_doc_map(list(args.get("compare_paths") or []), args.get("compare_doc_ids"))
    st_in = _state_arg(args.get("state"))
    changes = (args.get("proposed_changes") if args.get("proposed_changes") is not None
               else args.get("changes"))
    result = solve_docs(
        docs,
        str(args.get("question") or ""),
        state=st_in,
        compare_docs=cmp_docs,
        issuer_id=str(args.get("issuer_id") or ""),
        facts=args.get("facts"),
        op=args.get("op"),
        items=args.get("items"),
        overrides=args.get("overrides"),
        deltas=args.get("deltas"),
        lo=args.get("lo"),
        hi=args.get("hi"),
        grid=args.get("grid"),
        proposed_changes=changes,
        target_amount=args.get("target_amount"),
        min_headroom=float(args.get("min_headroom") or 0.0),
        protected_invariants=args.get("protected_invariants"),
        target=args.get("target"),
        section_ids=args.get("section_ids"),
        terms=args.get("terms"),
        assumptions=args.get("assumptions"),
        include_spread=bool(args.get("include_spread")),
        stacking_order=args.get("stacking_order"),
        objective_scope=args.get("objective_scope"),
        objective_tier=args.get("objective_tier"),
        valid_as_of=args.get("valid_as_of"),
        as_of=args.get("as_of"),
        filed_as_of=args.get("filed_as_of"),
        program=args.get("program"),
        program_id=args.get("program_id"),
        program_ids=args.get("program_ids"),
        lens=args.get("lens"),
        no_llm=bool(args.get("no_llm")),
        max_chars=int(args.get("max_chars") or 6000),
    )
    return result if args.get("include_state") else _lean_solve_payload(result)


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
                with redirect_stdout(sys.stderr):
                    res = call(params.get("name", ""), params.get("arguments", {}))
                _reply(mid, {"content": [{"type": "text", "text": json.dumps(res)}]}, out=proto_out)
            except Exception as e:
                _reply(mid, None, str(e), out=proto_out)
        elif method in ("notifications/initialized",):
            continue
        else:
            _reply(mid, None, f"unknown method: {method}", out=proto_out)


def _reply(mid: Any, result: Any, error: str | None = None, out: Any = None) -> None:
    stream = out if out is not None else sys.stdout
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": mid}
    msg["error" if error else "result"] = {"message": error} if error else result
    stream.write(json.dumps(msg) + "\n")
    stream.flush()


if __name__ == "__main__":
    serve()
