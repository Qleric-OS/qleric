"""MCP server: 1-verb ``solve`` front door over local filings & credit agreements.

v2.1 production MCP architecture (strictly 1 tool ``solve`` + read-only Resources):
  - Protocol negotiation across ``2025-06-18``, ``2025-03-26``, ``2024-11-05``
  - Strict JSON-RPC 2.0 errors, ``ping``, ``notifications/cancelled``, ``roots/list``
  - Tool ``annotations`` + ``outputSchema`` + ``structuredContent`` (>= ``2025-06-18``)
  - 2-tier content-addressed ``SessionStore`` (RAM LRU + atomic disk cache + tombstones)
  - Fail-closed ``PathPolicy`` checked before every ``open()``
  - Read-only MCP Resources (``qleric://session/{id}/{capital-structure|programs|sections|state}``)
  - ``notifications/progress`` stage streaming when ``progressToken`` is supplied
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import redirect_stdout
from typing import Any, Mapping, TextIO

from .session import DEFAULT_CACHE_DIR, ProgressFn, SessionStore
from .trust import PathAccessError, PathPolicy

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "qleric"
SERVER_VERSION = "2.1.0"

_VALID_OPS = frozenset({
    "simulate", "tipping", "capacity", "cliffs", "sweep",
    "path", "spread", "stack", "consent", "amend", "lme",
})
_VALID_LENSES = frozenset({"finance", "legal"})
_RESOURCE_VIEWS = (
    ("capital-structure", "Reconciled Note 10 debt schedule & maturity buckets (JSON)"),
    ("programs", "Compiled CEGIS-verified covenant RulePrograms (JSON)"),
    ("sections", "Indexed filing section headings & compiled scopes (JSON)"),
    ("state", "Full schema-7.1 IssuerState snapshot (JSON)"),
)

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "op": {"type": "string"},
        "mode": {"type": "string", "enum": ["inspect", "compare", "solve"]},
        "solver_op": {"type": ["string", "null"]},
        "session_id": {"type": "string"},
        "cache": {
            "type": "object",
            "properties": {
                "state_hit": {"type": "boolean"},
                "disk_hit": {"type": "boolean"},
                "program_hit": {"type": "boolean"},
                "tombstone_hit": {"type": "boolean"},
            },
        },
        "capital_structure_summary": {"type": "object"},
        "evidence": {"type": "object"},
        "diff": {"type": ["object", "null"]},
        "solution": {"type": ["object", "null"]},
        "provenance": {"type": "object"},
        "cost_usd": {"type": "number"},
    },
    "required": ["ok"],
}


def negotiate_protocol(client_version: str | None) -> str:
    """Select the highest mutually supported MCP protocol version."""
    if not isinstance(client_version, str) or not client_version.strip():
        return SUPPORTED_PROTOCOLS[0]
    ver = client_version.strip()
    if ver in SUPPORTED_PROTOCOLS:
        return ver
    for sup in SUPPORTED_PROTOCOLS:
        if ver >= sup:
            return sup
    return SUPPORTED_PROTOCOLS[-1]


def _tool_annotations() -> dict[str, Any]:
    has_key = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
    return {
        "title": "Solve Finance & Legal Filings",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": has_key,
    }


def _tool(name: str, desc: str, props: dict[str, Any], req: list[str] | None = None) -> dict[str, Any]:
    sc: dict[str, Any] = {"type": "object", "properties": props}
    if req is not None:
        sc["required"] = req
    return {
        "name": name,
        "description": desc,
        "inputSchema": sc,
        "annotations": _tool_annotations(),
        "outputSchema": OUTPUT_SCHEMA,
    }


TOOLS = [
    _tool(
        "solve",
        "Solve financial and legal questions over local SEC filings, credit agreements, and indentures.\n"
        "One unified entry point — automatically parses/caches documents, extracts reconciled Note 10 "
        "capital structure, packs a <=6,000-char citation-pinned clause closure, diffs/propagates "
        "`compare_paths` when supplied, lazily compiles covenants when needed, and executes exact "
        "symbolic solving (capacity, simulate, tipping, cliffs, sweep, path, spread, stack, consent, amend).\n"
        "Reuse the returned `session_id` (or repeat `paths`) on follow-up turns for <50ms $0 cached probes.\n"
        "Set `no_llm=true` for the $0 fast path (grounded closure + Note 10 schedule + deltas only).\n"
        "Responses are evidence-first and omit raw IssuerState by default (pass `include_state=true` or read "
        "MCP resource `qleric://session/{session_id}/state`).",
        {
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "Local filing/agreement paths (HTML/PDF/DOCX/TXT)"},
            "session_id": {"type": "string",
                           "description": "Optional opaque session handle (qs_...) returned by an earlier solve call"},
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

_DEFAULT_STORE = SessionStore(cache_dir=None)


def _load(path: str, extension: str | None = None, *, detect_strikethroughs: bool = False):
    """Backwards-compatible cached document loader returning ``(bytes, Document)``."""
    data, doc, _sha = _DEFAULT_STORE.load_doc(path, extension, detect_strikethroughs=detect_strikethroughs)
    return data, doc


def _validate_args(args: Any) -> dict[str, Any] | None:
    """Return an actionable structured error dict on invalid tool args, else None."""
    if not isinstance(args, Mapping):
        return {
            "ok": False, "error_code": "INVALID_ARGUMENTS",
            "error": "arguments must be a JSON object",
            "hint": "Pass a JSON object with paths=[...], session_id='qs_...', or state={...}.",
        }
    if not any(args.get(k) for k in ("paths", "session_id", "state", "compare_paths")):
        return {
            "ok": False, "error_code": "MISSING_INPUT",
            "error": "solve requires at least one of paths, session_id, state, or compare_paths",
            "hint": "Pass paths=['/abs/path/to/filing.htm'] (or reuse session_id from a prior call).",
        }
    paths = args.get("paths")
    if paths is not None and (not isinstance(paths, list) or not all(isinstance(p, str) for p in paths)):
        return {
            "ok": False, "error_code": "INVALID_ARGUMENTS",
            "error": "paths must be a list of file path strings",
            "hint": "Pass paths=['/path/to/10k.htm'] as an array of strings.",
        }
    op = args.get("op")
    if op is not None and str(op).strip().lower() not in _VALID_OPS:
        return {
            "ok": False, "error_code": "INVALID_OP",
            "error": f"invalid op '{op}'",
            "hint": f"Choose op from: {', '.join(sorted(_VALID_OPS))}, or omit op to auto-infer.",
        }
    lens = args.get("lens")
    if lens is not None and str(lens).strip().lower() not in _VALID_LENSES:
        return {
            "ok": False, "error_code": "INVALID_LENS",
            "error": f"invalid lens '{lens}'",
            "hint": "Use lens='finance' or lens='legal', or omit lens.",
        }
    return None


def call(
    name: str,
    args: dict[str, Any],
    *,
    policy: PathPolicy | None = None,
    store: SessionStore | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict[str, Any]:
    """Execute the single ``solve`` tool with caching and optional path trust."""
    if name != "solve":
        return {
            "ok": False,
            "error_code": "UNKNOWN_TOOL",
            "error": f"unknown tool: {name}; only 'solve' is exposed in v2.1",
            "hint": "Call tool 'solve' with paths=[...] or session_id='qs_...'.",
        }
    bad = _validate_args(args)
    if bad is not None:
        return bad
    eff_store = store if store is not None else _DEFAULT_STORE
    emit_meta = (store is not None) or bool(args.get("session_id"))
    if policy is None:
        policy = PathPolicy.from_env() if os.environ.get("QLERIC_ALLOWED_ROOTS") else PathPolicy.permissive()
    try:
        return eff_store.run_solve(
            args, policy=policy, progress_cb=progress_cb, include_session_meta=emit_meta,
        )
    except PathAccessError as e:
        return e.to_dict()
    except (ValueError, KeyError, OSError) as e:
        return {
            "ok": False,
            "error_code": "SOLVE_ERROR",
            "error": str(e),
            "hint": "Check paths, doc_ids length, JSON field types, or pass no_llm=true for $0 inspection.",
        }


def _tools_for_protocol(protocol: str) -> list[dict[str, Any]]:
    ann = _tool_annotations()
    out: list[dict[str, Any]] = []
    for t in TOOLS:
        item: dict[str, Any] = {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["inputSchema"],
        }
        if protocol >= "2025-03-26":
            item["annotations"] = ann
        if protocol >= "2025-06-18":
            item["outputSchema"] = OUTPUT_SCHEMA
        out.append(item)
    return out


class MCPServer:
    """Stateful stdio JSON-RPC 2.0 MCP server (protocol 2024-11-05 .. 2025-06-18)."""

    def __init__(
        self,
        *,
        policy: PathPolicy | None = None,
        store: SessionStore | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.policy = policy if policy is not None else PathPolicy.from_env()
        self.store = store if store is not None else SessionStore(cache_dir=DEFAULT_CACHE_DIR)
        self.out = out if out is not None else sys.stdout
        self.protocol = SUPPORTED_PROTOCOLS[0]
        self._client_supports_roots = False
        self._pending_root_ids: set[str] = set()
        self._cancelled_ids: set[Any] = set()
        self._req_seq = 0

    def _emit(self, payload: Mapping[str, Any]) -> None:
        self.out.write(json.dumps(payload, default=str) + "\n")
        self.out.flush()

    def _reply_ok(self, mid: Any, result: Any) -> None:
        self._emit({"jsonrpc": "2.0", "id": mid, "result": result})

    def _reply_err(self, mid: Any, code: int, message: str, data: Any = None) -> None:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        self._emit({"jsonrpc": "2.0", "id": mid, "error": err})

    def _request_roots(self) -> None:
        if not self._client_supports_roots:
            return
        self._req_seq += 1
        rid = f"qleric-roots-{self._req_seq}"
        self._pending_root_ids.add(rid)
        self._emit({"jsonrpc": "2.0", "id": rid, "method": "roots/list", "params": {}})

    def _handle_client_response(self, msg: Mapping[str, Any]) -> None:
        rid = msg.get("id")
        if not isinstance(rid, str) or rid not in self._pending_root_ids:
            return
        self._pending_root_ids.discard(rid)
        res = msg.get("result")
        if not isinstance(res, Mapping):
            return
        roots = res.get("roots") or []
        uris = [str(r.get("uri")) for r in roots if isinstance(r, Mapping) and r.get("uri")]
        if uris:
            self.policy = self.policy.with_mcp_roots(uris)

    def _make_progress_cb(self, params: Mapping[str, Any]) -> ProgressFn | None:
        meta = params.get("_meta")
        tok = meta.get("progressToken") if isinstance(meta, Mapping) else None
        if tok is None:
            return None

        def _cb(_stage: str, step: int, total: int, message: str) -> None:
            self._emit({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": tok,
                    "progress": step,
                    "total": total,
                    "message": message,
                },
            })

        return _cb

    def _handle_tools_call(self, mid: Any, params: Mapping[str, Any]) -> None:
        name = str(params.get("name") or "")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            err_res = {
                "ok": False, "error_code": "INVALID_ARGUMENTS",
                "error": "tools/call arguments must be an object",
                "hint": "Provide arguments as a JSON object.",
            }
            self._reply_tool_result(mid, err_res, is_error=True)
            return
        prog_cb = self._make_progress_cb(params)
        with redirect_stdout(sys.stderr):
            res = call(name, args, policy=self.policy, store=self.store, progress_cb=prog_cb)
        is_err = bool(res.get("ok") is False and res.get("error_code"))
        self._reply_tool_result(mid, res, is_error=is_err)

    def _reply_tool_result(self, mid: Any, res: dict[str, Any], *, is_error: bool) -> None:
        payload: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(res, default=str)}],
        }
        if is_error:
            payload["isError"] = True
        if self.protocol >= "2025-06-18":
            payload["structuredContent"] = res
        self._reply_ok(mid, payload)

    def _handle_resources_list(self, mid: Any) -> None:
        items: list[dict[str, Any]] = []
        for entry in self.store.list_sessions():
            for view, desc in _RESOURCE_VIEWS:
                items.append({
                    "uri": f"qleric://session/{entry.session_id}/{view}",
                    "name": f"{entry.session_id}/{view}",
                    "description": desc,
                    "mimeType": "application/json",
                })
        self._reply_ok(mid, {"resources": items})

    def _handle_resource_templates_list(self, mid: Any) -> None:
        templates = [
            {
                "uriTemplate": f"qleric://session/{{session_id}}/{view}",
                "name": f"session-{view}",
                "description": desc,
                "mimeType": "application/json",
            }
            for view, desc in _RESOURCE_VIEWS
        ]
        self._reply_ok(mid, {"resourceTemplates": templates})

    def _handle_resources_read(self, mid: Any, params: Mapping[str, Any]) -> None:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            self._reply_err(mid, -32602, "resources/read requires a string 'uri'")
            return
        try:
            mime, text = self.store.read_resource(uri)
        except KeyError as e:
            self._reply_err(mid, -32002, str(e))
            return
        except ValueError as e:
            self._reply_err(mid, -32602, str(e))
            return
        self._reply_ok(mid, {"contents": [{"uri": uri, "mimeType": mime, "text": text}]})

    def handle_line(self, line: str) -> None:
        """Process a single newline-delimited JSON-RPC 2.0 message."""
        raw = line.strip()
        if not raw:
            return
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as e:
            self._reply_err(None, -32700, f"Parse error: {e.msg}")
            return
        if not isinstance(msg, dict):
            self._reply_err(None, -32600, "Invalid Request: expected JSON object")
            return
        # Client response to a server-initiated request (e.g. roots/list)
        if "method" not in msg:
            self._handle_client_response(msg)
            return

        mid = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        is_notif = "id" not in msg

        if method == "initialize":
            self.protocol = negotiate_protocol(params.get("protocolVersion"))
            caps = params.get("capabilities") if isinstance(params.get("capabilities"), Mapping) else {}
            self._client_supports_roots = "roots" in caps
            self._reply_ok(mid, {
                "protocolVersion": self.protocol,
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "capabilities": {
                    "tools": {},
                    "resources": {"subscribe": False, "listChanged": False},
                },
            })
        elif method == "notifications/initialized":
            self._request_roots()
        elif method == "notifications/roots/list_changed":
            self._request_roots()
        elif method == "notifications/cancelled":
            req_id = params.get("requestId")
            if req_id is not None:
                self._cancelled_ids.add(req_id)
        elif method == "ping":
            self._reply_ok(mid, {})
        elif method == "tools/list":
            self._reply_ok(mid, {"tools": _tools_for_protocol(self.protocol)})
        elif method == "tools/call":
            if mid in self._cancelled_ids:
                self._cancelled_ids.discard(mid)
                return
            try:
                self._handle_tools_call(mid, params)
            except Exception as e:
                self._reply_err(mid, -32603, f"Internal error: {e}")
        elif method == "resources/list":
            self._handle_resources_list(mid)
        elif method == "resources/templates/list":
            self._handle_resource_templates_list(mid)
        elif method == "resources/read":
            self._handle_resources_read(mid, params)
        else:
            if not is_notif:
                self._reply_err(mid, -32601, f"Method not found: {method}")


def serve(
    *,
    policy: PathPolicy | None = None,
    store: SessionStore | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run the stdio JSON-RPC 2.0 MCP server loop."""
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    server = MCPServer(policy=policy, store=store, out=out)
    for line in inp:
        server.handle_line(line)


if __name__ == "__main__":
    serve()
