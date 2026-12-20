"""qleric CLI: 1-verb ``solve`` front door + MCP server.

Canonical v2.0 workflow (identical JSON from CLI and MCP):
    qleric solve a.html b.html [-q "..."] [--compare c.html] [--lens finance|legal] [--no-llm] [-o out.json]
    qleric solve --state state.json --op capacity [--facts '{"ebitda": 5e8}']
    qleric mcp
    qleric --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from qleric import parse

SUBCMDS = frozenset({"solve", "mcp"})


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
    doc = parse(data, raw_ext, detect_strikethroughs=detect_strikethroughs)
    return data, raw_ext, doc


def _write_out(text: str, out_path: str | None) -> None:
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


def _load_or_report(path: str, ext: str | None = None):
    try:
        return _load_doc(path, ext), None
    except OSError as e:
        print(f"qleric: cannot read {path}: {e}", file=sys.stderr)
        return None, 2
    except ValueError as e:
        print(f"qleric: {e}", file=sys.stderr)
        return None, 2


def _load_json_arg(value: str | None, default=None):
    """JSON from a file path (existing) or a literal JSON string."""
    if value is None:
        return default
    if os.path.exists(value):
        with open(value, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def _load_docs_with_bytes(paths: list[str]):
    docs = {}
    for path in paths:
        loaded, err = _load_or_report(path)
        if err is not None:
            return None, err
        data, _ext, doc = loaded
        docs[os.path.basename(path)] = (data, doc, path)
    return docs, None


def _cmd_solve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="qleric solve",
        description="solve financial & legal questions over local filings, agreements, or persisted IssuerState",
    )
    ap.add_argument("files", nargs="*", help="filing/agreement paths (HTML/PDF/DOCX/TXT)")
    ap.add_argument("-q", "--question", default="", help="question or deal scenario")
    ap.add_argument("--state", help="existing IssuerState JSON path")
    ap.add_argument("--compare", nargs="+", help="newer filing/amendment paths to diff and propagate")
    ap.add_argument("--issuer-id", default="", help="issuer identifier")
    ap.add_argument("--op", choices=[
        "simulate", "tipping", "capacity", "cliffs", "sweep",
        "path", "spread", "stack", "consent", "amend", "lme",
    ], help="explicit solver operation (auto-inferred when omitted)")
    ap.add_argument("--stacking-order", choices=["simultaneous", "ratio_first", "fixed_first"],
                    help="basket stacking order (op=path/stack/amend)")
    ap.add_argument("--program", help="pre-authored RuleProgram JSON (file path or literal)")
    ap.add_argument("--program-id", help="program inside state (default: first)")
    ap.add_argument("--program-ids", help="comma-separated program IDs for multi-instrument ops")
    ap.add_argument("--facts", help="facts JSON (file path or literal)")
    ap.add_argument("--items", help="items JSON array (file path or literal)")
    ap.add_argument("--changes", help="proposed changes JSON array for --op consent")
    ap.add_argument("--target-amount", type=float, default=None, help="transaction amount in full USD")
    ap.add_argument("--min-headroom", type=float, default=0.0, help="extra cushion in full USD (op=amend)")
    ap.add_argument("--protected-invariants", help="protected invariants JSON array (op=amend)")
    ap.add_argument("--target", help="target field for tipping/sweep")
    ap.add_argument("--lo", type=float, default=None, help="tipping/sweep lower bound")
    ap.add_argument("--hi", type=float, default=None, help="tipping/sweep upper bound")
    ap.add_argument("--overrides", help="fact overrides JSON")
    ap.add_argument("--deltas", help="fact deltas JSON")
    ap.add_argument("--grid", help="sweep grid JSON")
    ap.add_argument("--assumptions", help="clause assumption toggles JSON")
    ap.add_argument("--include-spread", action="store_true", help="include assumption spread (op=stack)")
    ap.add_argument("--section-ids", help="comma-separated section numbers to prioritize")
    ap.add_argument("--terms", help="comma-separated defined terms to expand")
    ap.add_argument("--valid-as-of", help="ISO validity date YYYY-MM-DD")
    ap.add_argument("--as-of", help="ISO point-in-time date YYYY-MM-DD")
    ap.add_argument("--lens", choices=["finance", "legal"], help="optional department view (finance|legal)")
    ap.add_argument("--no-llm", action="store_true", help="$0 deterministic fast path (no LLM compilation)")
    ap.add_argument("--save-state", help="optional path to persist the updated IssuerState JSON")
    ap.add_argument("-o", "--output", help="write result JSON here (default: stdout)")
    args = ap.parse_args(argv)

    docs = None
    if args.files:
        docs, err = _load_docs_with_bytes(args.files)
        if err is not None:
            return err
    cmp_docs = None
    if args.compare:
        cmp_docs, err = _load_docs_with_bytes(args.compare)
        if err is not None:
            return err
    state = None
    if args.state:
        from qleric.state import StateError, load_state

        try:
            state = load_state(args.state)
        except (OSError, StateError, ValueError) as e:
            print(f"qleric solve: cannot load state {args.state}: {e}", file=sys.stderr)
            return 2
    try:
        program = _load_json_arg(args.program)
        facts = _load_json_arg(args.facts)
        items = _load_json_arg(args.items)
        changes = _load_json_arg(args.changes)
        overrides = _load_json_arg(args.overrides)
        deltas = _load_json_arg(args.deltas)
        grid = _load_json_arg(args.grid)
        assumptions = _load_json_arg(args.assumptions)
        protected = _load_json_arg(args.protected_invariants)
    except (OSError, ValueError) as e:
        print(f"qleric solve: cannot load JSON argument: {e}", file=sys.stderr)
        return 2

    from qleric.surface import _lean_solve_payload, solve_docs

    try:
        result = solve_docs(
            docs, args.question,
            state=state, compare_docs=cmp_docs, issuer_id=args.issuer_id,
            facts=facts, op=args.op, items=items, overrides=overrides,
            deltas=deltas, lo=args.lo, hi=args.hi, grid=grid,
            proposed_changes=changes, target_amount=args.target_amount,
            min_headroom=float(args.min_headroom or 0.0),
            protected_invariants=protected, target=args.target,
            section_ids=([s.strip() for s in args.section_ids.split(",") if s.strip()]
                         if args.section_ids else None),
            terms=([t.strip() for t in args.terms.split(",") if t.strip()]
                   if args.terms else None),
            assumptions=assumptions, include_spread=bool(args.include_spread),
            stacking_order=args.stacking_order,
            valid_as_of=args.valid_as_of, as_of=args.as_of,
            program=program, program_id=args.program_id,
            program_ids=([p.strip() for p in args.program_ids.split(",") if p.strip()]
                         if args.program_ids else None),
            lens=args.lens, no_llm=bool(args.no_llm),
        )
    except ValueError as e:
        print(f"qleric solve: {e}", file=sys.stderr)
        return 2

    if args.save_state and isinstance(result.get("state"), dict):
        from qleric.state import dumps_state

        _write_out(dumps_state(result["state"]), args.save_state)
    # Stdout/-o payload omits raw state (evidence first, no state bloat);
    # --save-state above still persists the full IssuerState from result.
    _write_out(json.dumps(_lean_solve_payload(result), indent=2), args.output)
    return 0 if result.get("ok", True) else 1


def _cmd_mcp(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric mcp", description="start MCP stdio JSON-RPC server")
    ap.add_argument("--root", action="append", default=[],
                    help="allowed root directory for filing access (repeatable; defaults to cwd or MCP roots/list)")
    ap.add_argument("--cache-dir", default=None,
                    help="Tier-2 disk cache directory (default: ~/.cache/qleric/v2)")
    ap.add_argument("--no-cache", action="store_true",
                    help="disable Tier-2 persistent disk cache (in-process LRU stays active)")
    ap.add_argument("--max-file-mb", type=float, default=50.0,
                    help="maximum allowed file size in MB (default: 50)")
    ap.add_argument("--unsafe-allow-any-path", action="store_true",
                    help="disable allowed-root confinement (local trusted use only)")
    args = ap.parse_args(argv)

    from qleric.mcp import serve
    from qleric.session import DEFAULT_CACHE_DIR, SessionStore
    from qleric.trust import PathPolicy

    policy = PathPolicy.from_env(
        roots=args.root,
        allow_any_path=bool(args.unsafe_allow_any_path),
        max_file_mb=float(args.max_file_mb),
    )
    cache_dir = None if args.no_cache else (args.cache_dir or DEFAULT_CACHE_DIR)
    store = SessionStore(cache_dir=cache_dir)
    serve(policy=policy, store=store)
    return 0


def smoke() -> int:
    """Import spine modules and parse one PDF in-memory; return 0/1."""
    try:
        import fitz

        from qleric import parse as _parse
        from qleric.ir import to_ir, to_markdown
        from qleric.surface import solve_docs  # noqa: F401
        from qleric.tables.hierarchy import tables_to_json  # noqa: F401

        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "qleric smoke check")
        raw = pdf.tobytes()
        pdf.close()
        doc = _parse(raw, "pdf")
        ir = to_ir(doc)
        md = to_markdown(doc)
        if not ir.get("nodes") or "smoke check" not in md:
            return 1
        print("qleric smoke: OK")
        return 0
    except Exception as e:
        print(f"qleric smoke: FAIL ({e})", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in SUBCMDS:
        cmd, rest = raw[0], raw[1:]
        return (_cmd_solve if cmd == "solve" else _cmd_mcp)(rest)

    ap = argparse.ArgumentParser(
        prog="qleric",
        description="qleric v2.1 — 1-verb financial & legal document solver (subcommands: solve, mcp)",
    )
    ap.add_argument("--smoke", action="store_true", help="import spine modules + parse one PDF; exit 0/1")
    args = ap.parse_args(raw)

    if args.smoke:
        return smoke()
    ap.error("a subcommand is required (solve, mcp), or pass --smoke")
