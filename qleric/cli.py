"""qleric CLI: DocumentIR, stitched tables, and the MCP server.

Canonical v7 workflow (identical JSON from MCP):
    qleric compile a.html b.html [--query ...] [--no-llm] [-o state.json]
    qleric diff state.json new.html [--no-llm] [-o next_state.json]
    qleric stress state.json --op capacity -o cap.json

Utilities:
    qleric ir doc.pdf --markdown -o doc.md
    qleric tables report.pdf -o tables.json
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

SUBCMDS = frozenset({"compile", "diff", "stress", "ir", "tables", "mcp"})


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
    doc = parse(
        data,
        raw_ext,
        detect_strikethroughs=detect_strikethroughs,
    )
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


def _cmd_ir(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric ir", description="emit DocumentIR JSON or grounded Markdown")
    ap.add_argument("file", help="document path")
    ap.add_argument("--ext", help="override file extension")
    ap.add_argument("--markdown", action="store_true", help="emit deterministic Markdown instead of JSON")
    ap.add_argument("--no-citations", action="store_true", help="omit [p.N @ bbox] markers in Markdown")
    ap.add_argument("-o", "--output", help="write output here (default: stdout)")
    args = ap.parse_args(argv)

    loaded, err = _load_or_report(args.file, args.ext)
    if err is not None:
        return err
    _, _, doc = loaded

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

    loaded, err = _load_or_report(args.file, args.ext)
    if err is not None:
        return err
    _, _, doc = loaded

    from qleric.tables.hierarchy import tables_to_json

    _write_out(json.dumps(tables_to_json(doc), indent=2), args.output)
    return 0


def _load_json_arg(value: str | None, default=None):
    """JSON from a file path (existing) or a literal JSON string."""
    if value is None:
        return default
    if os.path.exists(value):
        with open(value, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def _emit_result(result: dict, out_path: str | None) -> int:
    _write_out(json.dumps(result, indent=2), out_path)
    return 0 if result.get("ok", True) else 1


def _load_docs_with_bytes(paths: list[str]):
    docs = {}
    for path in paths:
        loaded, err = _load_or_report(path)
        if err is not None:
            return None, err
        data, _ext, doc = loaded
        docs[os.path.basename(path)] = (data, doc, path)
    return docs, None


def _cmd_compile(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="qleric compile",
        description="compile filings into a persistent IssuerState (SHA-pinned, typed statements)")
    ap.add_argument("files", nargs="+", help="document paths in corpus order")
    ap.add_argument("--query", default="", help="synthesis query / covenant question")
    ap.add_argument("--issuer-id", default="", help="issuer id (default: first file basename)")
    ap.add_argument("--program", help="raw rule-program JSON (file path or literal); compiled at $0")
    ap.add_argument("--no-llm", action="store_true", help="keyless $0 mode: deterministic identity, dossier instead of proposer")
    ap.add_argument("--dossier-only", action="store_true", help="emit the deterministic dossier only (with --query)")
    ap.add_argument("--as-of", help="point-in-time date for dossier/proposer")
    ap.add_argument("-o", "--output", help="write the IssuerState JSON here (default: stdout result JSON)")
    args = ap.parse_args(argv)

    docs, err = _load_docs_with_bytes(args.files)
    if err is not None:
        return err
    try:
        program = _load_json_arg(args.program)
    except (OSError, ValueError) as e:
        print(f"qleric compile: cannot load --program: {e}", file=sys.stderr)
        return 2
    from qleric.surface import compile_docs

    try:
        result = compile_docs(docs, args.query, issuer_id=args.issuer_id,
                              program=program, no_llm=args.no_llm,
                              dossier_only=args.dossier_only, as_of=args.as_of)
    except ValueError as e:
        print(f"qleric compile: {e}", file=sys.stderr)
        return 2
    if args.output:
        from qleric.state import dumps_state

        _write_out(dumps_state(result["state"]), args.output)
        print(json.dumps({"ok": result["ok"], "op": "compile",
                          "state_path": args.output, "doc_ids": result["doc_ids"],
                          "statement_counts": result["statement_counts"],
                          "program_id": result["program_id"],
                          "cost_usd": result["cost_usd"]}, indent=2))
        return 0 if result.get("ok", True) else 1
    return _emit_result(result, None)


def _cmd_diff(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="qleric diff",
        description="diff new filings against a persistent IssuerState (same-statement lines only)")
    ap.add_argument("state", help="IssuerState JSON path")
    ap.add_argument("files", nargs="+", help="new document paths in corpus order")
    ap.add_argument("--query", default="", help="recompile query against the new filings")
    ap.add_argument("--no-llm", action="store_true", help="keyless $0 mode")
    ap.add_argument("--as-of", help="point-in-time date for proposer")
    ap.add_argument("-o", "--output", help="write the next IssuerState JSON here (default: stdout result JSON)")
    args = ap.parse_args(argv)

    from qleric.state import StateError, load_state

    try:
        state = load_state(args.state)
    except (OSError, StateError, ValueError) as e:
        print(f"qleric diff: cannot load state {args.state}: {e}", file=sys.stderr)
        return 2
    docs, err = _load_docs_with_bytes(args.files)
    if err is not None:
        return err
    from qleric.surface import diff_state

    try:
        result = diff_state(state, docs, query=args.query, no_llm=args.no_llm,
                            as_of=args.as_of)
    except ValueError as e:
        print(f"qleric diff: {e}", file=sys.stderr)
        return 2
    if args.output:
        from qleric.state import dumps_state

        _write_out(dumps_state(result["state"]), args.output)
        print(json.dumps({"ok": result["ok"], "op": "diff",
                          "state_path": args.output, "doc_ids": result["doc_ids"],
                          "findings": result["findings"], "counts": result["counts"]},
                         indent=2))
        return 0 if result.get("ok", True) else 1
    return _emit_result(result, None)


def _cmd_stress(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="qleric stress",
        description="stress a loaded IssuerState at $0 (simulate|tipping|capacity|cliffs|sweep|path|spread|stack|consent|amend)")
    ap.add_argument("state", help="IssuerState JSON path")
    ap.add_argument("--op", default="simulate",
                    choices=["simulate", "tipping", "capacity", "cliffs", "sweep", "path", "spread", "stack", "consent", "amend"],
                    help="stress operation (default: simulate)")
    ap.add_argument("--program-id", help="program inside the state (default: first)")
    ap.add_argument("--program-ids", help="comma-separated program ids for --op stack (default: all)")
    ap.add_argument("--target-amount", type=float, default=None, help="stack target amount for --op stack")
    ap.add_argument("--include-spread", action="store_true", help="joint spread for --op stack")
    ap.add_argument("--changes", help="proposed changes JSON array (file or literal) for --op consent")
    ap.add_argument("--assumptions", help="assumption assignment JSON (file or literal) for --op consent")
    ap.add_argument("--min-headroom", type=float, default=0.0, help="extra headroom for --op amend")
    ap.add_argument("--protected-invariants", help="protected invariants JSON array (file or literal) for --op amend")
    ap.add_argument("--facts", help="facts JSON (file path or literal; default: state facts)")
    ap.add_argument("--items", help="items JSON array (file path or literal)")
    ap.add_argument("--target", help="target field for --op tipping")
    ap.add_argument("--lo", type=float, default=None, help="tipping search lower bound")
    ap.add_argument("--hi", type=float, default=None, help="tipping search upper bound")
    ap.add_argument("--overrides", help="simulate/cliffs overrides JSON (file or literal)")
    ap.add_argument("--deltas", help="simulate/cliffs deltas JSON (file or literal)")
    ap.add_argument("--grid", help="sweep grid JSON (file or literal)")
    ap.add_argument("--valid-as-of", help="validity date (YYYY-MM-DD)")
    ap.add_argument("-o", "--output", help="write JSON here (default: stdout)")
    args = ap.parse_args(argv)

    from qleric.state import StateError, load_state

    try:
        state = load_state(args.state)
        facts = _load_json_arg(args.facts, default={})
        items = _load_json_arg(args.items)
        overrides = _load_json_arg(args.overrides)
        deltas = _load_json_arg(args.deltas)
        grid = _load_json_arg(args.grid)
        changes = _load_json_arg(getattr(args, "changes", None))
        assumptions = _load_json_arg(getattr(args, "assumptions", None))
        protected = _load_json_arg(getattr(args, "protected_invariants", None))
    except (OSError, StateError, ValueError) as e:
        print(f"qleric stress: cannot load input: {e}", file=sys.stderr)
        return 2
    from qleric.surface import stress_state

    result = stress_state(state, op=args.op, program_id=args.program_id,
                          facts=facts, items=items, overrides=overrides,
                          deltas=deltas, target=args.target, lo=args.lo,
                          hi=args.hi, grid=grid, valid_as_of=args.valid_as_of,
                          program_ids=([p.strip() for p in args.program_ids.split(",") if p.strip()]
                                       if getattr(args, "program_ids", None) else None),
                          target_amount=getattr(args, "target_amount", None),
                          include_spread=bool(getattr(args, "include_spread", False)),
                          proposed_changes=changes, assumptions=assumptions,
                          min_headroom=float(getattr(args, "min_headroom", 0.0) or 0.0),
                          protected_invariants=protected)
    return _emit_result(result, args.output)


def _cmd_mcp(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="qleric mcp", description="start MCP stdio JSON-RPC server")
    ap.parse_args(argv)
    from qleric.mcp import serve

    serve()
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in SUBCMDS:
        cmd, rest = raw[0], raw[1:]
        handlers = {"compile": _cmd_compile, "diff": _cmd_diff, "stress": _cmd_stress,
                    "ir": _cmd_ir, "tables": _cmd_tables, "mcp": _cmd_mcp}
        return handlers[cmd](rest)

    ap = argparse.ArgumentParser(
        prog="qleric",
        description="Compile -> Diff -> Stress-Test (subcommands: compile, diff, stress, ir, tables, mcp)",
    )
    ap.add_argument("--smoke", action="store_true", help="import spine modules + parse one PDF; exit 0/1")
    args = ap.parse_args(raw)

    if args.smoke:
        return smoke()
    ap.error("a subcommand is required (compile, diff, stress, ir, tables, mcp), or pass --smoke")
    return 2


def smoke() -> int:
    """Import spine modules + one $0 parse/IR pass. Exit 0/1."""
    import io

    import fitz  # PyMuPDF
    from qleric import costs, grounding, lm  # noqa: F401 (import = test)
    from qleric import corpus, ir, mcp, temporal  # noqa: F401
    from qleric import program, solve, surface, synth, tables  # noqa: F401
    from qleric.ir import to_ir, to_markdown

    failures = []
    # lm surface: predicates + payload builders must exist and run keyless-safe
    try:
        assert lm.is_reasoning_model("o1-mini") is True
        assert lm.is_reasoning_model("gpt-6-luna") is False
        assert lm._config("gpt-6-luna")[0].endswith("v1")
    except Exception as e:
        failures.append(f"lm: {e}")
    try:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Smoke Test\nRef: SMOKE-1\nTotal Due $10.00")
        buf = io.BytesIO()
        doc.save(buf)
        parsed = parse(buf.getvalue(), "pdf")
        ir_doc = to_ir(parsed)
        assert ir_doc["nodes"]
        assert "Smoke Test" in to_markdown(parsed)
        assert grounding.locate("Smoke Test", parsed.pages, exact=True)
        _comp = surface.compile_docs({"smoke": (b"smoke", parsed)}, "", no_llm=True)
        assert _comp["ok"] is True and _comp["state"]["schema_version"] == "7.1"
        assert surface.stress_state(_comp["state"], op="capacity")["ok"] is False
        assert surface.solve_program({"program_id": "smoke"}, {}, op="bogus")["ok"] is False
    except Exception as e:
        failures.append(f"parse: {type(e).__name__}: {e}")
    if failures:
        print("SMOKE FAIL:\n  " + "\n  ".join(failures))
        return 1
    print("smoke ok: spine imports + parse/ir + lm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
