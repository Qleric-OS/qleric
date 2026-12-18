"""Shared CLI/MCP surface core: compile / diff / stress (+ internal helpers).

One dict-in/dict-out implementation behind both front-ends so external
agents get identical semantics (and identical JSON) from the CLI and MCP.
Pure orchestration over existing spine primitives — no parsing, ranking,
compilation, or solver logic lives here:

    compile   -> identity.classify_tables + tables.claims + state.IssuerState
               (+ optional synth proposer loop via ``synth_docs``)
    diff      -> Seam-1-guarded claim pairing against a loaded state
    stress    -> solve.simulate_program / solve_tipping_point /
                 solve_max_capacity / find_temporal_cliffs /
                 sensitivity_sweep / find_stacking_paths (via solve_program)

``synth_docs`` / ``solve_program`` remain internal library helpers (the
proposer/dossier and solver entry points compile/stress delegate to);
they are not public CLI/MCP commands. Every result is JSON-clean and
carries ``ok``/``op`` markers.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Sequence

from .identity import classify_tables, duration_of, pair_blocked_by_identity, period_year
from .state import (
    IssuerState, filing_record, flatten_claims, new_state, record_history,
    statements_from_claims, upsert_filing,
)

__all__ = ["synth_docs", "solve_program", "json_clean",
           "compile_docs", "compile_query_closure", "diff_state", "stress_state"]


_JSON_SCALARS = (str, int, float, bool, type(None))


def json_clean(value: Any) -> Any:
    """Recursively coerce to JSON-safe values (tuples -> lists)."""
    t = type(value)
    if t in _JSON_SCALARS:
        return value
    if t is dict:
        return {str(k): json_clean(v) for k, v in value.items()}
    if t is list or t is tuple:
        return [json_clean(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [json_clean(v) for v in sorted(value, key=str)]
    if hasattr(value, "to_dict"):
        return json_clean(value.to_dict())
    return str(value)


def _clean_result(out: dict[str, Any]) -> dict[str, Any]:
    """``json_clean`` for compile/diff results.

    The ``state.statements`` subtree skips the recursive walk: statement
    claims are already plain JSON primitives/lists (see
    ``tables.claims.TableCellClaim.to_dict``), and ``state`` here is
    serialized with ``to_dict(copy=False)`` from an exclusively owned
    state. Every other field is cleaned exactly as before.
    """
    cleaned: dict[str, Any] = {}
    for k, v in out.items():
        if k == "state" and isinstance(v, Mapping):
            cleaned[k] = {sk: (sv if sk == "statements" else json_clean(sv))
                          for sk, sv in v.items()}
        else:
            cleaned[k] = json_clean(v)
    return cleaned


def synth_docs(docs: Any = None, query: str = "", *, program: Any = None,
               dossier_only: bool = False, as_of: str | None = None,
               proposer_fn: Any = None, max_rounds: int | None = None,
               max_cost_usd: float | None = None) -> dict[str, Any]:
    """Synthesize a rule program at $0 (or fail closed, never fabricate).

    Modes, in priority order:
      * ``program`` given -> deterministic ``compile_rule_program``
        validation; the emitted ``program`` dict is accepted verbatim
        by :func:`solve_program`.
      * ``dossier_only`` -> deterministic ``build_dossier`` JSON.
      * otherwise -> ``compile_from_docs`` proposer loop (``proposer_fn``
        or the lazy LM tier, which fails closed without credentials).
    """
    if program is not None:
        from .program import LogicError, compile_rule_program

        try:
            compiled = compile_rule_program(program)
        except (LogicError, ValueError, TypeError) as e:
            return {"ok": False, "mode": "program", "errors": [str(e)]}
        return {"ok": True, "mode": "program", "program_id": compiled.program_id,
                "program": json_clean(compiled.to_dict())}
    if dossier_only:
        from .synth import build_dossier

        dossier = build_dossier(docs, query, as_of=as_of)
        return {"ok": True, "mode": "dossier", "dossier": json_clean(dict(dossier))}
    from .synth import compile_from_docs

    kw: dict[str, Any] = {"as_of": as_of, "proposer_fn": proposer_fn}
    if max_rounds is not None:
        kw["max_rounds"] = max_rounds
    if max_cost_usd is not None:
        kw["max_cost_usd"] = max_cost_usd
    result = compile_from_docs(docs, query, **kw)
    out = json_clean(result.to_dict())
    out.update({"ok": bool(result.ok), "mode": "compile_from_docs",
                "status": result.status})
    return out


def solve_program(program: Any, facts: Any = None, *, op: str = "simulate",
                  overrides: Mapping[str, Any] | None = None,
                  deltas: Mapping[str, Any] | None = None,
                  item_overrides: Mapping[str, Any] | None = None,
                  item_deltas: Mapping[str, Any] | None = None,
                  items: Sequence[Any] | None = None,
                  target: str | None = None, lo: Any = None, hi: Any = None,
                  grid: Mapping[str, Any] | None = None,
                  valid_as_of: str | None = None,
                  as_of: str | None = None,
                  filed_as_of: str | None = None) -> dict[str, Any]:
    """Solve a compiled program at $0: simulate / tipping / capacity /
    cliffs / sweep. ``program`` may be a raw dict (e.g. ``synth`` output)
    or a ``RuleProgram``. Fail-closed misuse returns ``ok=False`` with
    ``errors`` instead of raising, so CLI/MCP callers stay uniform.
    """
    op = str(op or "simulate").strip().lower()
    if op not in _VALID_STRESS_OPS:
        return _stress_err(op, [f"unknown stress op {op!r}"],
                           hint=f"valid ops: {', '.join(_VALID_STRESS_OPS)}")
    try:
        if op == "simulate":
            from .solve import simulate_program

            result = simulate_program(
                program, facts, overrides=overrides, deltas=deltas,
                item_overrides=item_overrides, item_deltas=item_deltas,
                items=items, valid_as_of=valid_as_of, as_of=as_of,
                filed_as_of=filed_as_of)
        elif op == "tipping":
            from .solve import solve_tipping_point

            if not target:
                return {"ok": False, "op": op,
                        "errors": ["tipping requires a target field"]}
            result = solve_tipping_point(
                program, facts, target, lo=lo, hi=hi, items=items,
                valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of)
        elif op == "capacity":
            from .solve import solve_max_capacity

            result = solve_max_capacity(
                program, facts, valid_as_of=valid_as_of, as_of=as_of,
                filed_as_of=filed_as_of, items=items)
        elif op == "cliffs":
            from .solve import find_temporal_cliffs

            result = find_temporal_cliffs(
                program, facts, overrides=overrides, deltas=deltas,
                items=items, valid_as_of=valid_as_of,
                filed_as_of=filed_as_of)
        elif op == "sweep":
            from .solve import sensitivity_sweep

            result = sensitivity_sweep(
                program, facts, grid=grid, items=items,
                valid_as_of=valid_as_of, filed_as_of=filed_as_of)
        else:
            return {"ok": False, "op": op,
                    "errors": [f"unknown op {op!r} "
                               "(simulate|tipping|capacity|cliffs|sweep)"]}
    except Exception as e:  # SolveError/LogicError/ValueError: fail closed
        return {"ok": False, "op": op, "errors": [f"{type(e).__name__}: {e}"]}
    out = json_clean(result)
    if "ok" not in out:
        out["ok"] = not out.get("perturbation_errors")
    out["op"] = op
    return out


# ---------------------------------------------------------------------------
# Leg 48.3: canonical compile / diff / stress over persistent IssuerState.
# Legacy discover/synth/solve above stay as aliases; these three are the
# v7 workflow (identical JSON from CLI and MCP, $0 keyless by default).
# ---------------------------------------------------------------------------

def _doc_entries(docs: Any) -> list[tuple[str, bytes | None, Any, str]]:
    """Normalize docs to ``[(doc_id, bytes|None, Document, path)]``.

    Values may be a Document, a ``(bytes, Document)`` pair, or a dict
    with ``bytes``/``doc``/``path`` keys (what CLI/MCP pass).
    """
    def _one(did: Any, val: Any, idx: int) -> tuple[str, bytes | None, Any, str]:
        doc_id = str(did) if did is not None else str(idx)
        if isinstance(val, Mapping):
            data = val.get("bytes", val.get("data"))
            doc = val.get("doc", val.get("document"))
            return doc_id, (bytes(data) if isinstance(data, (bytes, bytearray)) else None), \
                doc, str(val.get("path") or "")
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            a, b = val[0], val[1]
            if isinstance(a, (bytes, bytearray)):
                return doc_id, bytes(a), b, str(val[2]) if len(val) > 2 else ""
            return doc_id, None, b, str(a)
        return doc_id, None, val, ""

    if isinstance(docs, Mapping):
        return [_one(k, v, i) for i, (k, v) in enumerate(docs.items())]
    out = []
    for i, item in enumerate(list(docs or [])):
        if isinstance(item, (list, tuple)) and len(item) >= 3 \
                and not isinstance(item[0], (bytes, bytearray)):
            out.append((str(item[0]), None, item[1], str(item[2])))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append(_one(item[0], item[1], i))
        else:
            out.append(_one(i, item, i))
    return [(d, data, doc, p) for d, data, doc, p in out if doc is not None]


_MONTH_NUM = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
              "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
              "november": 11, "december": 12}
_NAME_DATE_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
_ENDED_DATE_RE = re.compile(
    r"(?i)\b(?:fiscal year ended|year ended|period ended|ended)\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\.?\s+(\d{1,2}),?\s+(20\d{2}|19\d{2})")


def _filed_of(doc: Any, hint: str = "") -> str:
    """Filed date, else a period-end proxy inferred from name/text.

    Real filings rarely carry ``meta['filed_as_of']``; without any date
    the future-period guards never fire. The proxy (filename date such
    as ``hood-20251231.htm``, else the cover "fiscal year ended ..."
    date) is conservative for those guards: future buckets exceed it.
    """
    meta = getattr(doc, "meta", None)
    if isinstance(meta, Mapping):
        for k in ("filed_as_of", "filed_date", "filing_date"):
            if meta.get(k):
                return str(meta[k]).strip()
    name = str(hint or "").replace("\\", "/").rsplit("/", 1)[-1]
    for m in _NAME_DATE_RE.finditer(name):
        y, mo, d = (int(g) for g in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    try:
        text = "\n".join(str(getattr(p, "text", "") or "")
                         for p in list(getattr(doc, "pages", []) or [])[:3])[:30000]
    except Exception:
        text = ""
    m = _ENDED_DATE_RE.search(text)
    if m:
        return f"{int(m.group(3)):04d}-{_MONTH_NUM[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    return ""


def _chat_fn(no_llm: bool, chat_fn: Any) -> Any:
    if chat_fn is not None:
        return chat_fn
    if no_llm:
        return None
    try:
        from . import lm

        return lm.chat if lm.has_key() else None
    except Exception:
        return None


def _cost_now() -> float:
    try:
        from .costs import total

        return float(total().get("cost_usd") or 0.0)
    except Exception:
        return 0.0


def _claims_for(doc_id: str, doc: Any, tbls: list, types: list[str],
                filed: str = "") -> list[dict[str, Any]]:
    from .tables.claims import extract_table_claims

    claims = extract_table_claims(doc, doc_id, tbls=tbls, tbl_statement_types=types,
                                  filed_as_of=filed or _filed_of(doc, doc_id))
    out: list[dict[str, Any]] = []
    for c in claims:
        d = c.to_dict()
        d["duration"] = duration_of(str(d.get("col_header") or ""))
        out.append(d)
    _apply_duration_votes(out)
    return out


def _apply_duration_votes(claims: list[dict[str, Any]]) -> None:
    """Fill missing durations from unanimous scope-year, then doc-year votes
    (mirrors drift's duration indexes): flattened headers like ``2024 (2)``
    carry no duration words, but sibling tables in the filing do."""
    scope_votes: dict[tuple[str, int], set[str]] = {}
    doc_votes: dict[int, set[str]] = {}
    for c in claims:
        y, d = period_year(str(c.get("period_key") or "")), c.get("duration")
        if y and d:
            scope_votes.setdefault((str(c.get("scope_id") or ""), y), set()).add(str(d))
            doc_votes.setdefault(y, set()).add(str(d))
    for c in claims:
        if c.get("duration"):
            continue
        y = period_year(str(c.get("period_key") or ""))
        if not y:
            continue
        sv = scope_votes.get((str(c.get("scope_id") or ""), y), set())
        if len(sv) == 1:
            c["duration"] = next(iter(sv))
            continue
        dv = doc_votes.get(y, set())
        if len(dv) == 1:
            c["duration"] = next(iter(dv))


def _bridges_for(doc_map: dict[str, Any],
                 tbls_by_doc: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    if not doc_map:
        return []
    try:
        from .tables.formulas import diff_reconciliation_formulas

        tbls_by_id = None
        if tbls_by_doc:
            tbls_by_id = {id(doc): tbls_by_doc[did]
                          for did, doc in doc_map.items() if did in tbls_by_doc}
        res = diff_reconciliation_formulas(doc_map, tbls_by_id=tbls_by_id)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for did, bridges in (res.get("formulas_by_doc") or {}).items():
        for b in bridges or []:
            row = dict(b)
            row.setdefault("doc_id", did)
            out.append(row)
    return out


def _ingest_doc(state: IssuerState, doc_id: str, data: bytes | None,
                doc: Any, path: str, chat_fn: Any,
                tbls_by_doc: dict[str, Any] | None = None) -> dict[str, int]:
    """Parse-free ingest of one already-parsed doc into ``state``."""
    from .tables.hierarchy import tables_to_json

    tbls = tables_to_json(doc)
    if tbls_by_doc is not None:
        tbls_by_doc[doc_id] = tbls
    types = classify_tables(tbls, doc, chat_fn=chat_fn)
    filed = _filed_of(doc, path or doc_id)
    claims = _claims_for(doc_id, doc, tbls, types, filed=filed)
    state.statements[doc_id] = statements_from_claims(doc_id, claims)
    upsert_filing(state, filing_record(
        doc_id, data, path=path or None,
        fmt=str(getattr(doc, "format", "") or ""), filed_as_of=filed))
    counts: dict[str, int] = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    return counts


def _fact_has_value(rec: Any) -> bool:
    if rec is None:
        return False
    if isinstance(rec, Mapping):
        return rec.get("value") is not None or rec.get("numeric_value") is not None or rec.get("scaled_value") is not None
    return True


def _bind_program_statement_facts(state: IssuerState) -> int:
    """Auto-bind missing/placeholder program fields from state.statements ($0)."""
    if not state.programs or not state.statements:
        return 0
    from .program import bind_state_facts, compile_rule_program

    bound_n = 0
    derived_union: set[str] = set()
    for prog in state.programs.values():
        try:
            derived_union.update(d.name for d in compile_rule_program(prog).derived_fields)
        except Exception:
            continue
    for prog in state.programs.values():
        needed = _program_referenced_fields(prog)
        missing = {k for k in needed if k not in derived_union and not _fact_has_value(state.facts.get(k))}
        if not missing:
            continue
        try:
            bound = bind_state_facts(prog, state, only_fields=missing)
        except Exception:
            continue
        for key in missing:
            if key in bound and _fact_has_value(bound[key]):
                state.facts[key] = bound[key]
                bound_n += 1
    return bound_n


def _apply_synth(state: IssuerState, res: Mapping[str, Any]) -> str | None:
    """Store a synth result's program/facts/assumptions into state."""
    program = res.get("program")
    if not isinstance(program, Mapping):
        return None
    pid = str(program.get("program_id") or res.get("program_id") or "prog1")
    state.programs[pid] = copy.deepcopy(dict(program))
    facts = res.get("facts")
    if isinstance(facts, Mapping) and facts:
        state.facts.update(copy.deepcopy(dict(facts)))
    meta = res.get("meta")
    if isinstance(meta, Mapping) and isinstance(meta.get("assumptions"), Mapping):
        state.assumptions.update(copy.deepcopy(dict(meta["assumptions"])))
    return pid


def compile_docs(docs: Any, query: str = "", *, issuer_id: str = "",
                 program: Any = None, no_llm: bool = False,
                 dossier_only: bool = False, as_of: str | None = None,
                 max_rounds: int | None = None, max_cost_usd: float | None = None,
                 chat_fn: Any = None) -> dict[str, Any]:
    """Compile filings into a persistent ``IssuerState`` (Leg 48.3).

    Keyless by default ($0): tables are classified deterministically
    (Seam 1), claims/bridges extracted, SHA pins recorded. With a key
    (and not ``no_llm``) table identity uses one batched LLM call per
    filing; a ``query`` additionally runs the Seam-2 proposer loop
    (fails closed without credentials). ``no_llm`` + ``query`` emits
    the deterministic dossier instead of a program.
    """
    entries = _doc_entries(docs)
    if not entries:
        raise ValueError("compile requires at least one document")
    chat = _chat_fn(no_llm, chat_fn)
    cost_before = _cost_now()
    state = new_state(issuer_id or entries[0][0])
    doc_map: dict[str, Any] = {}
    counts_by_doc: dict[str, Any] = {}
    tbls_by_doc: dict[str, Any] = {}
    for doc_id, data, doc, path in entries:
        doc_map[doc_id] = doc
        counts_by_doc[doc_id] = _ingest_doc(state, doc_id, data, doc, path, chat,
                                            tbls_by_doc=tbls_by_doc)
    state.reconciliation_bridges = _bridges_for(doc_map, tbls_by_doc)
    from .synth.context import build_doc_index
    state.doc_index = build_doc_index(doc_map, statements=state.statements)
    doc_ids = [e[0] for e in entries]
    ok = True
    program_id: str | None = None
    errors: list[str] = []
    dossier: Any = None
    mode = "keyless" if chat is None else "llm_identity"
    if program is not None:
        res = synth_docs(program=program)
        if res.get("ok"):
            program_id = _apply_synth(state, res)
            mode = "program"
        else:
            ok, errors = False, [str(e) for e in res.get("errors") or ["program compile failed"]]
    elif query:
        if no_llm or dossier_only:
            dossier = synth_docs(doc_map, query, dossier_only=True, as_of=as_of).get("dossier")
            mode = "no_llm_dossier"
        else:
            res = synth_docs(doc_map, query, as_of=as_of, max_rounds=max_rounds,
                             max_cost_usd=max_cost_usd)
            program_id = _apply_synth(state, res) if res.get("ok") else None
            if program_id is None:
                ok = False
                errors = [str(e) for e in (res.get("errors") or
                          res.get("diagnostics_history") or [res.get("status") or "synthesis failed"])]
            else:
                mode = "llm_synth"
    if state.programs and state.statements:
        _bind_program_statement_facts(state)
    record_history(state, "compile", doc_ids=doc_ids, program_id=program_id)
    out: dict[str, Any] = {
        "ok": ok, "op": "compile", "mode": mode,
        "issuer_id": state.issuer_id, "doc_ids": doc_ids,
        "statement_counts": counts_by_doc, "program_id": program_id,
        "cost_usd": round(max(0.0, _cost_now() - cost_before), 6),
        "state": state.to_dict(copy=False),
    }
    if dossier is not None:
        out["dossier"] = json_clean(dossier)
    if errors:
        out["errors"] = errors
    return _clean_result(out)


def _interval_gap(lo1: float, hi1: float, lo2: float, hi2: float) -> float:
    if hi1 < lo2:
        return lo2 - hi1
    if hi2 < lo1:
        return lo1 - hi2
    return 0.0


def _latest_by_key(claims_by_doc: Mapping[str, Any],
                   doc_order: Sequence[str]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Latest claim per (type, row, period[, scope]) — ``other`` tables are
    keyed by scope_id too, so unrelated unclassified tables in one filing
    never pool into a single bucket."""
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for did in doc_order:
        for c in claims_by_doc.get(did) or []:
            stype = str(c.get("statement_type") or "other")
            scope = str(c.get("scope_id") or "") if stype == "other" else ""
            key = (stype, str(c.get("row_key") or ""),
                   str(c.get("period_key") or ""), scope)
            out[key] = c
    return out


def diff_state(state: Any, docs: Any, *, query: str = "", no_llm: bool = False,
               program: Any = None, as_of: str | None = None,
               max_rounds: int | None = None, max_cost_usd: float | None = None,
               chat_fn: Any = None) -> dict[str, Any]:
    """Diff new filings against a persistent state (Leg 48.3).

    Only same-``statement_type``, strict-duration, non-future-period
    claims pair (Seam-1 guards); disjoint half-ULP intervals emit
    ``SILENT_DRIFT`` findings. Programs/facts carry over unless a new
    ``query``/``program`` recompiles them from the new filings only.
    """
    # Exactly one defensive copy of the caller's state: a dict input is
    # already detached by from_dict; an IssuerState input is cloned.
    st = state.clone() if isinstance(state, IssuerState) else IssuerState.from_dict(state)
    entries = _doc_entries(docs)
    if not entries:
        raise ValueError("diff requires at least one new document")
    chat = _chat_fn(no_llm, chat_fn)
    old_order = [str(f.get("doc_id") or "") for f in st.filings]
    old_latest = _latest_by_key(flatten_claims(st), old_order)
    old_bridges: dict[str, dict[str, Any]] = {}
    for b in st.reconciliation_bridges:
        if isinstance(b, Mapping) and b.get("headline_key"):
            old_bridges[str(b["headline_key"])] = dict(b)
    doc_map: dict[str, Any] = {}
    tbls_by_doc: dict[str, Any] = {}
    for doc_id, data, doc, path in entries:
        doc_map[doc_id] = doc
        _ingest_doc(st, doc_id, data, doc, path, chat, tbls_by_doc=tbls_by_doc)
    # _ingest_doc writes only its own doc_id's statements, so flattening
    # only the ingested doc_ids picks exactly the new per-doc claims.
    _flat_new = flatten_claims(st, doc_ids=[e[0] for e in entries])
    new_claims: dict[str, list[dict[str, Any]]] = {
        e[0]: _flat_new.get(e[0]) or [] for e in entries}
    new_ids = [e[0] for e in entries]
    new_latest = _latest_by_key(new_claims, new_ids)
    findings: list[dict[str, Any]] = []
    for key in sorted(set(old_latest) & set(new_latest)):
        oc, nc = old_latest[key], new_latest[key]
        stype, rkey, pkey, _scope = key
        if pair_blocked_by_identity(oc, nc, pkey):
            continue
        try:
            ov, nv = float(oc.get("normalized_value", oc.get("scaled_value") or 0.0)), \
                float(nc.get("normalized_value", nc.get("scaled_value") or 0.0))
            oh = float(oc.get("half_ulp") or 0.0)
            nh = float(nc.get("half_ulp") or 0.0)
        except (TypeError, ValueError):
            continue
        gap = _interval_gap(ov - oh, ov + oh, nv - nh, nv + nh)
        if gap <= 0.0:
            continue
        if ov and nv and max(abs(ov), abs(nv)) >= 100.0 * min(abs(ov), abs(nv)):
            continue  # scale-collapse suspect (missed "(in millions)"), not drift
        findings.append({
            "kind": "SILENT_DRIFT", "statement_type": stype,
            "row_key": rkey, "period_key": pkey,
            "duration": nc.get("duration") or duration_of(str(nc.get("col_header") or "")),
            "old_value": float(oc.get("scaled_value") or 0.0),
            "new_value": float(nc.get("scaled_value") or 0.0),
            "normalized_old_value": ov, "normalized_new_value": nv,
            "delta": nv - ov, "interval_gap": gap,
            "old": {"doc_id": oc.get("doc_id"), "raw_value": oc.get("raw_value"),
                    "statement_type": oc.get("statement_type"),
                    "scope_id": oc.get("scope_id"), "duration": oc.get("duration"),
                    "filed_as_of": oc.get("filed_as_of")},
            "new": {"doc_id": nc.get("doc_id"), "raw_value": nc.get("raw_value"),
                    "statement_type": nc.get("statement_type"),
                    "scope_id": nc.get("scope_id"), "duration": nc.get("duration"),
                    "filed_as_of": nc.get("filed_as_of")},
        })
    new_bridges = _bridges_for(doc_map, tbls_by_doc)
    bridge_deltas: list[dict[str, Any]] = []
    for b in new_bridges:
        hk = str(b.get("headline_key") or "")
        old_b = old_bridges.get(hk)
        if old_b is None:
            continue
        try:
            ov2, nv2 = float(old_b.get("headline_value") or 0.0), float(b.get("headline_value") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(nv2 - ov2) > 0.01:
            bridge_deltas.append({"headline_key": hk, "old_value": ov2,
                                  "new_value": nv2, "delta": nv2 - ov2,
                                  "period_key_old": old_b.get("period_key"),
                                  "period_key_new": b.get("period_key")})
    kept = [b for b in st.reconciliation_bridges
            if str(b.get("doc_id") or "") not in set(new_ids)]
    st.reconciliation_bridges = kept + new_bridges
    from .synth.context import build_doc_index, merge_doc_index
    st.doc_index = merge_doc_index(st.doc_index, build_doc_index(doc_map, statements=st.statements))
    program_id: str | None = None
    errors: list[str] = []
    if program is not None:
        res = synth_docs(program=program)
        program_id = _apply_synth(st, res) if res.get("ok") else None
        if program_id is None:
            errors = [str(e) for e in res.get("errors") or ["program compile failed"]]
    elif query and not no_llm:
        res = synth_docs(doc_map, query, as_of=as_of, max_rounds=max_rounds,
                         max_cost_usd=max_cost_usd)
        program_id = _apply_synth(st, res) if res.get("ok") else None
        if program_id is None:
            errors = [str(e) for e in (res.get("errors") or
                     res.get("diagnostics_history") or [res.get("status") or "synthesis failed"])]
    record_history(st, "diff", doc_ids=new_ids, finding_count=len(findings),
                   bridge_delta_count=len(bridge_deltas), program_id=program_id)
    out: dict[str, Any] = {
        "ok": not errors, "op": "diff", "doc_ids": new_ids,
        "findings": findings, "bridge_deltas": bridge_deltas,
        "counts": {"findings": len(findings), "bridge_deltas": len(bridge_deltas)},
        "program_id": program_id, "state": st.to_dict(copy=False),
    }
    if errors:
        out["errors"] = errors
    return _clean_result(out)


_TIMING_KEYS = frozenset({"wall_ms", "elapsed_ms", "ms_per_point"})


def _strip_timing(value: Any) -> Any:
    """Drop measured-timing fields so CLI/MCP stress JSON is byte-stable
    (timing is a measurement, not a result; ``perf.evaluations`` stays)."""
    if isinstance(value, Mapping):
        return {k: _strip_timing(v) for k, v in value.items() if k not in _TIMING_KEYS}
    if isinstance(value, list):
        return [_strip_timing(v) for v in value]
    return value


def _program_referenced_fields(program: Any) -> set[str]:
    from .program_ir import _referenced_field_names

    return _referenced_field_names(program)


_VALID_STRESS_OPS = ("simulate", "tipping", "capacity", "cliffs", "sweep",
                     "path", "spread", "stack", "consent", "amend")


def _stress_err(op: str, errors: list[str], *, hint: str = "", **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "op": op, "errors": list(errors)}
    if hint:
        out["hint"] = hint
    out.update(extra)
    return out


def _stress_consent(programs_map: Mapping[str, Any], state_ref: Any, *,
                    program_id: str | None, program_ids: Any,
                    proposed_changes: Any, assumptions: Any) -> dict[str, Any]:
    from .solve import solve_consent_requirements

    if not programs_map:
        return _stress_err("consent", [
            "no compiled program in state; run compile with --query or --program first"],
            hint="compile at least one document with a query or program (or compile(..., lazy=True, query=..., section_ids=...)) before calling stress")
    if proposed_changes is None:
        return _stress_err("consent", ["proposed_changes is required for op=consent"],
                           hint="pass proposed_changes=[{'program_id': '<pid>', 'kind': 'payment_terms|cap_edit|tier_subordination|maturity_extension|lien_release', 'tags': [...]}]")
    if program_id is not None and str(program_id) not in programs_map:
        return _stress_err("consent", [f"unknown program_id {program_id!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    if program_ids:
        selected = [str(p) for p in program_ids]
    elif program_id is not None:
        selected = [str(program_id)]
    else:
        selected = [str(pid) for pid in programs_map]
    unknown = [pid for pid in selected if pid not in programs_map]
    if unknown:
        return _stress_err("consent", [f"unknown program_ids {unknown!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    try:
        res = solve_consent_requirements(
            {pid: programs_map[pid] for pid in selected}, proposed_changes,
            state=state_ref, assumptions=assumptions)
    except Exception as e:
        return _stress_err("consent", [f"{type(e).__name__}: {e}"], program_ids=selected,
                           hint=f"check proposed_changes program_id in {sorted(programs_map)} and valid governance_rules / tags")
    out = json_clean(res)
    out.update({"op": "consent", "program_ids": selected})
    return _strip_timing(out)


def _stress_stack(programs_map: Mapping[str, Any], state_facts: Mapping[str, Any],
                  state_ref: Any, *, program_id: str | None, program_ids: Any,
                  facts: Any, items: Any, objective_scope: str | None,
                  objective_tier: int | str | None, target_amount: float | None,
                  include_spread: bool, valid_as_of: str | None, as_of: str | None,
                  filed_as_of: str | None, assumptions: Any = None) -> dict[str, Any]:
    from .program import bind_state_facts, compile_rule_program
    from .solve import solve_multi_instrument_stack

    if not programs_map:
        return _stress_err("stack", [
            "no compiled program in state; run compile with --query or --program first"],
            hint="compile at least one document with a query or program (or compile(..., lazy=True, query=..., section_ids=...)) before calling stress")
    if program_id is not None and str(program_id) not in programs_map:
        return _stress_err("stack", [f"unknown program_id {program_id!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    if program_ids:
        selected = [str(p) for p in program_ids]
    elif program_id is not None:
        selected = [str(program_id)]
    else:
        selected = [str(pid) for pid in programs_map]
    unknown = [pid for pid in selected if pid not in programs_map]
    if unknown:
        return _stress_err("stack", [f"unknown program_ids {unknown!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    bound_facts: dict[str, Any] = dict(state_facts)
    if isinstance(facts, Mapping):
        bound_facts.update(dict(facts))
    # Only explicit caller facts may override a program's derived
    # definitions; state/statement values under a derived name are
    # dropped so binding cannot silently defeat the definition.
    explicit_keys = set(facts) if isinstance(facts, Mapping) else set()
    derived_union: set[str] = set()
    for pid in selected:
        derived_union.update(d.name for d in
                             compile_rule_program(programs_map[pid]).derived_fields)
    for name in derived_union - explicit_keys:
        bound_facts.pop(name, None)
    for pid in selected:
        prog = programs_map[pid]
        needed = _program_referenced_fields(prog)
        missing = [k for k in needed
                   if not _fact_has_value(bound_facts.get(k))
                   and not (k in derived_union and k not in explicit_keys)]
        if not missing:
            continue
        bound = bind_state_facts(prog, state_ref, only_fields=set(missing))
        for key in missing:
            if key in bound:
                bound_facts[key] = bound[key]
    _assumps = (state_ref.get("assumptions") if (type(state_ref) is dict or isinstance(state_ref, Mapping))
                else getattr(state_ref, "assumptions", None))
    try:
        res = solve_multi_instrument_stack(
            {pid: programs_map[pid] for pid in selected}, bound_facts,
            state=({"assumptions": _assumps} if _assumps else None),
            items=items, objective_scope=objective_scope,
            objective_tier=objective_tier, target_amount=target_amount,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions, include_spread=include_spread)
    except Exception as e:
        return _stress_err("stack", [f"{type(e).__name__}: {e}"], program_ids=selected,
                           hint=f"check program_ids in {sorted(programs_map)}, full-USD amounts, and required facts/items")
    out = json_clean(res)
    out.update({"op": "stack", "program_ids": selected})
    return _strip_timing(out)


def _stress_amend(programs_map: Mapping[str, Any], state_facts: Mapping[str, Any],
                  state_ref: Any, *, program_id: str | None, program_ids: Any,
                  facts: Any, objective_scope: str | None,
                  objective_tier: int | str | None, target_amount: float | None,
                  min_headroom: float, protected_invariants: Any,
                  valid_as_of: str | None, as_of: str | None,
                  filed_as_of: str | None = None,
                  assumptions: Any = None) -> dict[str, Any]:
    from .program import bind_state_facts, compile_rule_program
    from .solve import solve_minimal_amendment

    if not programs_map:
        return _stress_err("amend", [
            "no compiled program in state; run compile with --query or --program first"],
            hint="compile at least one document with a query or program (or compile(..., lazy=True, query=..., section_ids=...)) before calling stress")
    if target_amount is None:
        return _stress_err("amend", ["target_amount is required for op=amend"],
                           hint="pass target_amount=<full USD number> (and optional min_headroom=<extra USD> kept separate)")
    if program_id is not None and str(program_id) not in programs_map:
        return _stress_err("amend", [f"unknown program_id {program_id!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    if program_ids:
        selected = [str(p) for p in program_ids]
    elif program_id is not None:
        selected = [str(program_id)]
    else:
        selected = [str(pid) for pid in programs_map]
    unknown = [pid for pid in selected if pid not in programs_map]
    if unknown:
        return _stress_err("amend", [f"unknown program_ids {unknown!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    bound_facts: dict[str, Any] = dict(state_facts)
    if isinstance(facts, Mapping):
        bound_facts.update(dict(facts))
    explicit_keys = set(facts) if isinstance(facts, Mapping) else set()
    derived_union: set[str] = set()
    for pid in selected:
        derived_union.update(d.name for d in
                             compile_rule_program(programs_map[pid]).derived_fields)
    for name in derived_union - explicit_keys:
        bound_facts.pop(name, None)
    for pid in selected:
        prog = programs_map[pid]
        needed = _program_referenced_fields(prog)
        missing = [k for k in needed
                   if not _fact_has_value(bound_facts.get(k))
                   and not (k in derived_union and k not in explicit_keys)]
        if not missing:
            continue
        bound = bind_state_facts(prog, state_ref, only_fields=set(missing))
        for key in missing:
            if key in bound:
                bound_facts[key] = bound[key]
    _assumps = (state_ref.get("assumptions") if (type(state_ref) is dict or isinstance(state_ref, Mapping))
                else getattr(state_ref, "assumptions", None))
    try:
        res = solve_minimal_amendment(
            {pid: programs_map[pid] for pid in selected}, bound_facts,
            target_amount=target_amount, objective_scope=objective_scope,
            objective_tier=objective_tier, min_headroom=min_headroom,
            protected_invariants=protected_invariants,
            valid_as_of=valid_as_of or as_of, filed_as_of=filed_as_of,
            assumptions=assumptions,
            state=({"assumptions": _assumps} if _assumps else None))
    except Exception as e:
        return _stress_err("amend", [f"{type(e).__name__}: {e}"], program_ids=selected,
                           hint=f"pass target_amount>=0 (full USD), min_headroom>=0, and program_ids in {sorted(programs_map)}")
    out = json_clean(res)
    out.update({"op": "amend", "program_ids": selected})
    return _strip_timing(out)


def stress_state(state: Any, *, op: str = "simulate", program_id: str | None = None,
                 facts: Any = None, items: Any = None, overrides: Any = None,
                 deltas: Any = None, item_overrides: Any = None,
                 item_deltas: Any = None, target: str | None = None,
                 lo: Any = None, hi: Any = None, grid: Any = None,
                 objective_scope: str | None = None,
                 objective_tier: int | str | None = None,
                 valid_as_of: str | None = None, as_of: str | None = None,
                 filed_as_of: str | None = None,
                 program_ids: Any = None, target_amount: float | None = None,
                 include_spread: bool = False, proposed_changes: Any = None,
                 min_headroom: float = 0.0, protected_invariants: Any = None,
                 assumptions: Any = None) -> dict[str, Any]:
    """Stress a loaded state's program at $0 (Leg 48.3): zero re-parsing.

    ``op`` is one of simulate|tipping|capacity|cliffs|sweep|path|spread|stack|consent|amend.
    ``path`` delegates to :func:`solve_optimal_path` (multi-step legal
    paths + impossibility certificates); ``spread`` delegates to
    :func:`solve_interpretation_spread` (assumption hypercube spread);
    ``stack`` delegates to :func:`solve_multi_instrument_stack` over all
    (or ``program_ids``-selected) programs in the state; ``amend``
    delegates to :func:`solve_minimal_amendment` (minimal verified edits
    clearing ``target_amount`` + ``min_headroom``).
    """
    op = str(op or "simulate").strip().lower()
    if op not in _VALID_STRESS_OPS:
        return _stress_err(op, [f"unknown stress op {op!r}"],
                           hint=f"valid ops: {', '.join(_VALID_STRESS_OPS)}")
    if isinstance(state, IssuerState):
        programs_map = state.programs or {}
        state_facts = state.facts or {}
        state_ref: Any = state
    elif isinstance(state, Mapping):
        programs_map = state.get("programs") or {}
        state_facts = state.get("facts") or {}
        state_ref = state
    else:
        st = IssuerState.from_dict(state)
        programs_map = st.programs or {}
        state_facts = st.facts or {}
        state_ref = st
    if op == "consent":
        return _stress_consent(
            programs_map, state_ref, program_id=program_id,
            program_ids=program_ids, proposed_changes=proposed_changes,
            assumptions=assumptions)
    if op == "stack":
        return _stress_stack(
            programs_map, state_facts, state_ref, program_id=program_id,
            program_ids=program_ids, facts=facts, items=items,
            objective_scope=objective_scope, objective_tier=objective_tier,
            target_amount=target_amount, include_spread=include_spread,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions)
    if op == "amend":
        return _stress_amend(
            programs_map, state_facts, state_ref, program_id=program_id,
            program_ids=program_ids, facts=facts,
            objective_scope=objective_scope, objective_tier=objective_tier,
            target_amount=target_amount, min_headroom=min_headroom,
            protected_invariants=protected_invariants,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions)
    if program_id is not None and str(program_id) not in programs_map:
        return _stress_err(op, [f"unknown program_id {program_id!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    pid = str(program_id) if program_id is not None else next(iter(programs_map), None)
    if pid is None:
        return _stress_err(op, ["no compiled program in state; run compile with --query or --program first"],
                           hint="compile at least one document with a query or program (or compile(..., lazy=True, query=..., section_ids=...)) before calling stress")
    program = programs_map[pid]
    needed = _program_referenced_fields(program)
    if target:
        needed.add(str(target))
    for extra in (overrides, deltas, facts):
        if isinstance(extra, Mapping):
            needed.update(str(k) for k in extra)
    merged_facts: dict[str, Any] = {
        k: v for k, v in state_facts.items() if (not needed or k in needed)
    }
    if isinstance(facts, Mapping):
        merged_facts.update(dict(facts))
    bound: dict[str, Any] = {}
    if needed and any(k not in merged_facts for k in needed):
        from .program import bind_state_facts
        bound = bind_state_facts(program, state_ref, only_fields=needed)
        for k in needed:
            if k not in merged_facts and k in bound:
                merged_facts[k] = bound[k]
    # path/spread solvers re-bind from state when given one, rescanning
    # claims even though every needed field is bound above. Hand them
    # the bound facts directly (all state facts + bound claim values +
    # explicit overrides); spread keeps the state only when it carries
    # assumption overrides, which it reads from the state itself.
    bound_facts: dict[str, Any] = {}
    if op in ("path", "spread"):
        bound_facts = dict(state_facts)
        for k in needed:
            if k not in bound_facts and k in bound:
                bound_facts[k] = bound[k]
        if isinstance(facts, Mapping):
            bound_facts.update(dict(facts))
    if op == "spread":
        try:
            from .solve import solve_interpretation_spread

            _assumps = (state_ref.get("assumptions") if (type(state_ref) is dict or isinstance(state_ref, Mapping))
                        else getattr(state_ref, "assumptions", None))
            res = solve_interpretation_spread(
                program, bound_facts,
                state=({"assumptions": _assumps} if _assumps else None),
                objective_scope=objective_scope, objective_tier=objective_tier,
                valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of)
        except Exception as e:
            return {"ok": False, "op": op, "program_id": pid,
                    "errors": [f"{type(e).__name__}: {e}"]}
        out = json_clean(res)
        out.update({"op": "spread", "program_id": pid})
        return _strip_timing(out)
    if op == "path":
        try:
            from .solve import solve_optimal_path

            res = solve_optimal_path(
                program, bound_facts, state=None,
                objective_scope=objective_scope, objective_tier=objective_tier,
                valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of)
        except Exception as e:
            return {"ok": False, "op": op, "program_id": pid,
                    "errors": [f"{type(e).__name__}: {e}"]}
        out = json_clean(res)
        out.update({
            "op": "path", "program_id": pid,
            "paths": [out["steps"]] if out.get("steps") else [],
        })
        return _strip_timing(out)
    out = solve_program(program, merged_facts, op=op, overrides=overrides,
                        deltas=deltas, item_overrides=item_overrides,
                        item_deltas=item_deltas, items=items, target=target,
                        lo=lo, hi=hi, grid=grid, valid_as_of=valid_as_of,
                        as_of=as_of, filed_as_of=filed_as_of)
    out["program_id"] = pid
    return _strip_timing(out)


def _closure_scope_key(pkt: Mapping[str, Any], section_ids: Sequence[str] | None,
                       terms: Sequence[str] | None) -> str:
    secs = sorted({f"{s.get('doc_id', '')}:{s.get('section_id', '')}"
                   for s in (pkt.get("selected_sections") or ())})
    defs = sorted({str(t).lower() for t in (pkt.get("resolved_definitions") or ())})
    ws = sorted({str(s).strip().lower() for s in (section_ids or ()) if str(s).strip()})
    wt = sorted({str(t).strip().lower() for t in (terms or ()) if str(t).strip()})
    return "|".join([",".join(secs), ",".join(defs), ",".join(ws), ",".join(wt)])


def compile_query_closure(
    state: IssuerState | Mapping[str, Any] | None,
    docs: Any,
    query: str,
    *,
    section_ids: Sequence[str] | None = None,
    terms: Sequence[str] | None = None,
    max_chars: int = 6000,
    model: str | None = None,
    max_rounds: int = 3,
    max_cost_usd: float = 0.03,
    proposer_fn: Any = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Lazy on-demand compilation over a <= 6,000-char transitive closure (v10 Slice 3)."""
    from .synth.compile import compile_from_docs
    from .synth.context import DEFAULT_CONTEXT_MAX_CHARS, build_doc_index, pack_query_context
    from .synth.dossier import SynthesisDossier

    entries = _doc_entries(docs)
    if not entries:
        raise ValueError("compile_query_closure requires at least one document")
    doc_map = {did: doc for did, _data, doc, _p in entries}

    if state is None:
        st_res = compile_docs(docs, no_llm=True)
        st = IssuerState.from_dict(st_res["state"])
    elif isinstance(state, IssuerState):
        st = state
    else:
        st = IssuerState.from_dict(state)

    if not st.doc_index:
        st.doc_index = build_doc_index(doc_map, statements=st.statements)

    cap = max(800, int(max_chars or DEFAULT_CONTEXT_MAX_CHARS))
    pkt = pack_query_context(
        doc_map, str(query or ""), state=st,
        section_ids=section_ids, terms=terms, max_chars=cap,
    )
    scope_key = _closure_scope_key(pkt, section_ids, terms)
    scopes = st.doc_index.setdefault("compiled_scopes", {})
    cached_pid = scopes.get(scope_key) if isinstance(scopes, Mapping) else None
    if cached_pid and cached_pid in st.programs:
        return _clean_result({
            "ok": True, "op": "compile_closure", "cache_hit": True, "compiled": True,
            "program_id": cached_pid, "scope_key": scope_key, "cost_usd": 0.0,
            "context_packet": pkt, "state": st.to_dict(copy=False),
        })

    # Cache miss: compile ONLY the surgical <= max_chars closure (zero full-doc bloat)
    doss = SynthesisDossier(
        text=str(pkt.get("text") or "")[:cap],
        sections=[str(s.get("section_id") or "") for s in (pkt.get("selected_sections") or ())],
        overrides=list(pkt.get("overrides") or ()),
        table_catalog=[],
        query=str(query or ""),
        as_of=as_of,
    )
    res = compile_from_docs(
        doc_map, str(query or ""), dossier=doss, as_of=as_of,
        proposer_fn=proposer_fn, max_rounds=max(1, int(max_rounds or 3)),
        max_cost_usd=max_cost_usd, model=model,
    )
    cost = round(float(getattr(res, "cost_usd", 0.0) or 0.0), 6)
    if res.ok and res.program is not None:
        raw_prog = res.program.to_dict() if hasattr(res.program, "to_dict") else dict(res.program)
        base_pid = str(raw_prog.get("program_id") or "closure_1")
        pid = base_pid
        if pid in st.programs:
            n = len(st.programs) + 1
            pid = f"{base_pid}_c{n}"
            raw_prog["program_id"] = pid
        st.programs[pid] = copy.deepcopy(raw_prog)
        if isinstance(res.facts, Mapping) and res.facts:
            st.facts.update(copy.deepcopy(dict(res.facts)))
        if st.statements:
            _bind_program_statement_facts(st)
        st.doc_index.setdefault("compiled_scopes", {})[scope_key] = pid
        record_history(st, "compile_closure", doc_ids=list(doc_map.keys()), program_id=pid)
        return _clean_result({
            "ok": True, "op": "compile_closure", "cache_hit": False, "compiled": True,
            "program_id": pid, "scope_key": scope_key, "cost_usd": cost,
            "rounds": int(res.rounds or 0), "context_packet": pkt,
            "state": st.to_dict(copy=False),
        })

    last_diags = (res.diagnostics_history[-1] if res.diagnostics_history else [])
    return _clean_result({
        "ok": True, "op": "compile_closure", "cache_hit": False, "compiled": False,
        "status": str(getattr(res, "status", "COMPILE_FAILED")),
        "scope_key": scope_key, "cost_usd": cost, "rounds": int(res.rounds or 0),
        "diagnostics": json_clean(last_diags), "context_packet": pkt,
        "state": st.to_dict(copy=False),
    })
