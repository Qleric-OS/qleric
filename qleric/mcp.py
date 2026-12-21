"""MCP server: 1-verb ``solve`` front door over local filings & credit agreements.

Minimal, production MCP surface (strictly 1 tool ``solve``):
  - Protocol negotiation across ``2025-06-18``, ``2025-03-26``, ``2024-11-05``
  - Strict JSON-RPC 2.0 errors, ``ping``, ``notifications/cancelled``, ``roots/list``
  - Tool ``annotations`` + ``outputSchema`` + ``structuredContent`` (>= ``2025-06-18``)
  - Automatic Tier-1 in-process ``SessionStore`` (RAM LRU, superset reuse, tombstones)
  - Fail-closed ``PathPolicy`` checked before every ``open()``
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import redirect_stdout
from typing import Any, Mapping, TextIO

from .session import SessionStore
from .trust import PathAccessError, PathPolicy

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "qleric"
SERVER_VERSION = "2.1.0"

_VALID_OPS = frozenset({
    "simulate", "tipping", "capacity", "cliffs", "sweep",
    "path", "spread", "stack", "consent", "amend", "lme",
})
_VALID_LENSES = frozenset({"finance", "legal"})

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "op": {"type": "string"},
        "mode": {"type": "string", "enum": ["inspect", "compare", "solve"]},
        "solver_op": {"type": "string"},
        "capital_structure_summary": {"type": "object"},
        "evidence": {"type": "object"},
        "diff": {"type": "object"},
        "solution": {"type": "object"},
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


# Lean advertised schema (15 core fields). Internal aliases & state/program kwargs
# remain accepted by call() for backwards compatibility with Python tests & callers.
TOOLS = [
    _tool(
        "solve",
        "Solve financial and legal questions over local SEC filings, credit agreements, and indentures.\n"
        "Reconciles Note 10 debt schedules ($0), packs <=6,000-char citation-pinned clauses, diffs "
        "`compare_paths` when supplied, and runs exact symbolic covenant math (capacity, simulate, "
        "tipping, cliffs, sweep, path, spread, stack, consent, amend). Parsed filings and verified "
        "programs are auto-cached by file SHA across follow-up calls. Read-only lookups default to $0.",
        {
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "Local filing/agreement paths (HTML/PDF/DOCX/TXT)"},
            "question": {"type": "string",
                         "description": "Deal question or scenario"},
            "compare_paths": {"type": "array", "items": {"type": "string"},
                              "description": "Optional newer filings/amendments to diff and propagate"},
            "lens": {"type": "string", "enum": ["finance", "legal"],
                     "description": "Optional view: 'finance' (capital structure/headroom) or 'legal' (clauses/consent)"},
            "no_llm": {"type": "boolean",
                       "description": "Force $0 deterministic fast path (default true for read-only lookups)"},
            "op": {"type": "string",
                   "enum": sorted(_VALID_OPS),
                   "description": "Optional explicit solver operation"},
            "facts": {"type": "object",
                      "description": "Optional scenario numbers or overrides {field: value}"},
            "items": {"type": "array", "items": {"type": "object"},
                      "description": "Optional transaction items [{item_id, basket_id, amount}] in FULL dollars"},
            "proposed_changes": {"type": "array", "items": {"type": "object"},
                                 "description": "Proposed edits for op=consent"},
            "target_amount": {"type": "number",
                              "description": "Proposed transaction amount in FULL dollars (op=amend/stack)"},
            "target": {"type": "string",
                       "description": "Field name for tipping/sweep"},
            "lo": {"type": "number", "description": "Lower bound for tipping/sweep"},
            "hi": {"type": "number", "description": "Upper bound for tipping/sweep"},
            "section_ids": {"type": "array", "items": {"type": "string"},
                            "description": "Optional explicit section numbers to prioritize"},
            "terms": {"type": "array", "items": {"type": "string"},
                      "description": "Optional defined terms to expand"},
        },
        ["paths"],
    ),
]

_DEFAULT_STORE = SessionStore()


def _load(path: str, extension: str | None = None, *, detect_strikethroughs: bool = False):
    """Backwards-compatible cached document loader returning ``(bytes, Document)``."""
    data, doc, _sha = _DEFAULT_STORE.load_doc(path, extension, detect_strikethroughs=detect_strikethroughs)
    return data, doc


def _validate_args(args: Any) -> dict[str, Any] | None:
    if not isinstance(args, Mapping):
        return {
            "ok": False, "error_code": "INVALID_ARGUMENTS",
            "error": "arguments must be a JSON object",
            "hint": "Pass a JSON object with paths=['/abs/path/to/filing.htm'].",
        }
    if not any(args.get(k) for k in ("paths", "state", "compare_paths")):
        return {
            "ok": False, "error_code": "MISSING_INPUT",
            "error": "solve requires paths (or compare_paths/state)",
            "hint": "Pass paths=['/abs/path/to/filing.htm'].",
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
) -> dict[str, Any]:
    """Execute the single ``solve`` tool with caching and optional path trust."""
    if name != "solve":
        return {
            "ok": False,
            "error_code": "UNKNOWN_TOOL",
            "error": f"unknown tool: {name}; only 'solve' is exposed in v2.1",
            "hint": "Call tool 'solve' with paths=[...].",
        }
    bad = _validate_args(args)
    if bad is not None:
        return bad
    eff_store = store if store is not None else _DEFAULT_STORE
    if policy is None:
        policy = PathPolicy.from_env() if os.environ.get("QLERIC_ALLOWED_ROOTS") else PathPolicy.permissive()
    try:
        return eff_store.run_solve(args, policy=policy, include_cache_meta=(store is not None))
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
    """Minimal stdio JSON-RPC 2.0 MCP server (protocol 2024-11-05 .. 2025-06-18)."""

    def __init__(
        self,
        *,
        policy: PathPolicy | None = None,
        store: SessionStore | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.policy = policy if policy is not None else PathPolicy.from_env()
        self.store = store if store is not None else SessionStore()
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
        uris = [str(r.get("uri")) for r in (res.get("roots") or []) if isinstance(r, Mapping) and r.get("uri")]
        if uris:
            self.policy = self.policy.with_mcp_roots(uris)

    def _handle_tools_call(self, mid: Any, params: Mapping[str, Any]) -> None:
        name = str(params.get("name") or "")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            self._reply_tool_result(mid, {
                "ok": False, "error_code": "INVALID_ARGUMENTS",
                "error": "tools/call arguments must be an object",
                "hint": "Provide arguments as a JSON object.",
            }, is_error=True)
            return
        with redirect_stdout(sys.stderr):
            res = call(name, args, policy=self.policy, store=self.store)
        self._reply_tool_result(mid, res, is_error=bool(res.get("ok") is False and res.get("error_code")))

    def _reply_tool_result(self, mid: Any, res: dict[str, Any], *, is_error: bool) -> None:
        payload: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(res, default=str)}],
        }
        if is_error:
            payload["isError"] = True
        if self.protocol >= "2025-06-18":
            payload["structuredContent"] = res
        self._reply_ok(mid, payload)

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
                "capabilities": {"tools": {}},
            })
        elif method in ("notifications/initialized", "notifications/roots/list_changed"):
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
        elif not is_notif:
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
