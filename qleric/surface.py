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
import time
from typing import Any, Mapping, Sequence

from .identity import classify_tables, duration_of, pair_blocked_by_identity, period_year
from .state import (
    IssuerState, compact_capital_schedule, filing_record, flatten_claims,
    new_state, record_history, statements_from_claims, upsert_filing,
)

__all__ = ["synth_docs", "solve_program", "json_clean",
           "compile_docs", "compile_query_closure", "diff_state", "stress_state",
           "solve_docs"]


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


def _ingest_capital_structure(state: IssuerState, doc_id: str, tbls: list,
                              claims: list, types: list) -> None:
    """Extract + reconcile + compact a doc's debt schedule into state ($0).

    Failure policy: the extractor contract returns ``no_table_detected``
    rather than raising on non-debt docs, so a raise is surfaced when a
    ``debt_schedule`` table was actually classified (tests must see it);
    on docs without that classification a raise leaves compile
    unaffected.  A missing recon sibling degrades to no reconciliations.
    """
    has_debt_type = "debt_schedule" in (types or [])
    try:
        from .debt_schedule import extract_capital_structure

        result = extract_capital_structure(tbls, claims, types=types)
        if not isinstance(result, Mapping) or result.get("source") != "debt_schedule":
            state.capital_structure.pop(doc_id, None)
            return
        rows = [r for r in (result.get("rows") or result.get("tranches") or [])
                if isinstance(r, Mapping)]
        printed = [r for r in (result.get("printed_totals") or [])
                   if isinstance(r, Mapping)]
        periods = [str(p) for p in (result.get("periods") or [])]
        if not periods:
            periods = sorted({str(r.get("period") or "") for r in rows + printed})
        recs: list[dict[str, Any]] = []
        try:
            from .debt_recon import reconcile_capital_structure
        except Exception:
            reconcile_capital_structure = None  # type: ignore[assignment]
        if reconcile_capital_structure is not None:
            for period in periods:
                rp = [r for r in rows if str(r.get("period") or "") == period]
                pp = [r for r in printed if str(r.get("period") or "") == period]
                rec = reconcile_capital_structure(rp, pp)
                if isinstance(rec, Mapping):
                    recs.append({**dict(rec), "period": period})
        schedule = {
            "source": "debt_schedule",
            "rows": [dict(r) for r in rows],
            "printed_totals": [dict(r) for r in printed],
            "periods": periods,
            "reconciliations": recs,
        }
    except Exception:
        if has_debt_type:
            raise
        return
    state.capital_structure[doc_id] = compact_capital_schedule(schedule)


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
    _ingest_capital_structure(state, doc_id, tbls, claims, types)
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
    """Auto-bind missing/placeholder program fields from state.statements ($0).

    Safe boundary (v2 Slice 2): statement auto-binding is restricted to
    unambiguous accounting primitives; bespoke program-defined metrics
    (``CSND``/``CNTA``/``EBITDA``-family) are never taken from statement
    rows. ``capital_structure`` may supply a safe ``total_debt``.
    """
    if not state.programs or not (state.statements or state.capital_structure):
        return 0
    from .program import bind_state_facts, compile_rule_program
    from .solve.bind import capital_structure_safe_facts, is_safe_auto_bind_field

    bound_n = 0
    derived_union: set[str] = set()
    for prog in state.programs.values():
        try:
            derived_union.update(d.name for d in compile_rule_program(prog).derived_fields)
        except Exception:
            continue
    cs_facts = capital_structure_safe_facts(state)
    for prog in state.programs.values():
        needed = _program_referenced_fields(prog)
        missing = {k for k in needed
                   if k not in derived_union and is_safe_auto_bind_field(k)
                   and not _fact_has_value(state.facts.get(k))}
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
            elif key in cs_facts and _fact_has_value(cs_facts[key]):
                state.facts[key] = cs_facts[key]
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


def _diff_lens_view(st: IssuerState, new_ids: Sequence[str],
                    findings: Sequence[Mapping[str, Any]],
                    bridge_deltas: Sequence[Mapping[str, Any]],
                    norm_lens: str) -> dict[str, Any]:
    id_set = set(new_ids)
    if norm_lens == "finance":
        cs_new = {k: v for k, v in (st.capital_structure or {}).items() if k in id_set}
        return {
            "lens": "finance",
            "numeric_findings": list(findings),
            "bridge_deltas": list(bridge_deltas),
            "capital_structure": cs_new,
            "capital_structure_docs": sorted((st.capital_structure or {}).keys()),
        }
    idx = st.doc_index or {}
    new_ovs = [o for o in (idx.get("overrides") or []) if o.get("source_doc") in id_set]
    targets = sorted({
        f"{o.get('target_doc', '')} §{o.get('target_section', '')}".strip()
        for o in new_ovs if o.get("target_section")
    })
    new_secs = [s for s in (idx.get("sections") or []) if s.get("doc_id") in id_set]
    new_defs = [d for d in (idx.get("definitions") or []) if d.get("doc_id") in id_set]
    return {
        "lens": "legal",
        "overrides": new_ovs,
        "amendment_targets": targets,
        "sections_indexed": len(new_secs),
        "definitions_indexed": len(new_defs),
    }


def diff_state(state: Any, docs: Any, *, query: str = "", no_llm: bool = False,
               program: Any = None, as_of: str | None = None,
               max_rounds: int | None = None, max_cost_usd: float | None = None,
               chat_fn: Any = None, lens: str | None = None) -> dict[str, Any]:
    """Diff new filings against a persistent state (Leg 48.3).

    Only same-``statement_type``, strict-duration, non-future-period
    claims pair (Seam-1 guards); disjoint half-ULP intervals emit
    ``SILENT_DRIFT`` findings. Programs/facts carry over unless a new
    ``query``/``program`` recompiles them from the new filings only.
    """
    from .synth.context import normalize_lens

    norm_lens = normalize_lens(lens)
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
    if norm_lens is not None:
        out["lens"] = norm_lens
        out["lens_view"] = _diff_lens_view(st, new_ids, findings, bridge_deltas, norm_lens)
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
                     "path", "spread", "stack", "consent", "amend", "lme")


def _stress_err(op: str, errors: list[str], *, hint: str = "", **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "op": op, "errors": list(errors)}
    if hint:
        out["hint"] = hint
    out.update(extra)
    return out


def _safe_statement_bind(programs_map: Mapping[str, Any], selected: list[str],
                         state_ref: Any, bound_facts: dict[str, Any],
                         derived_union: set[str], explicit_keys: set[str]) -> dict[str, Any]:
    """Fill missing SAFE fields from statements/capital_structure only.

    Bespoke fields are left missing here; the solver's safe-bind wrapper
    then fails closed with ``SOLVE_UNDERSPECIFIED`` instead of silently
    substituting a statement row for a program definition.
    """
    from .program import bind_state_facts
    from .solve.bind import capital_structure_safe_facts, is_safe_auto_bind_field

    cs_facts = capital_structure_safe_facts(state_ref)
    for pid in selected:
        prog = programs_map[pid]
        needed = _program_referenced_fields(prog)
        missing = [k for k in needed
                   if is_safe_auto_bind_field(k)
                   and not _fact_has_value(bound_facts.get(k))
                   and not (k in derived_union and k not in explicit_keys)]
        if not missing:
            continue
        bound = bind_state_facts(prog, state_ref, only_fields=set(missing))
        for key in missing:
            if key in bound and _fact_has_value(bound[key]):
                bound_facts[key] = bound[key]
            elif key in cs_facts and _fact_has_value(cs_facts[key]):
                bound_facts[key] = cs_facts[key]
    return bound_facts


def _stress_consent(programs_map: Mapping[str, Any], state_ref: Any, *,
                    program_id: str | None, program_ids: Any,
                    proposed_changes: Any, assumptions: Any,
                    lme: bool = False) -> dict[str, Any]:
    from .solve import solve_consent_requirements, solve_lme_path

    op_name = "lme" if lme else "consent"
    if not programs_map:
        return _stress_err(op_name, [
            "no compiled program in state; run compile with --query or --program first"],
            hint="compile at least one document with a query or program (or compile(..., lazy=True, query=..., section_ids=...)) before calling stress")
    if proposed_changes is None:
        return _stress_err(op_name, [f"proposed_changes is required for op={op_name}"],
                           hint="pass proposed_changes=[{'program_id': '<pid>', 'kind': 'payment_terms|cap_edit|tier_subordination|maturity_extension|lien_release', 'tags': [...]}]")
    if program_id is not None and str(program_id) not in programs_map:
        return _stress_err(op_name, [f"unknown program_id {program_id!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    if program_ids:
        selected = [str(p) for p in program_ids]
    elif program_id is not None:
        selected = [str(program_id)]
    else:
        selected = [str(pid) for pid in programs_map]
    unknown = [pid for pid in selected if pid not in programs_map]
    if unknown:
        return _stress_err(op_name, [f"unknown program_ids {unknown!r}"],
                           hint=f"available program_ids: {sorted(programs_map)}")
    try:
        solver = solve_lme_path if lme else solve_consent_requirements
        res = solver(
            {pid: programs_map[pid] for pid in selected}, proposed_changes,
            state=state_ref, assumptions=assumptions)
    except Exception as e:
        return _stress_err(op_name, [f"{type(e).__name__}: {e}"], program_ids=selected,
                           hint=f"check proposed_changes program_id in {sorted(programs_map)} and valid governance_rules / tags")
    out = json_clean(res)
    out.update({"op": op_name, "program_ids": selected})
    return _strip_timing(out)


def _stress_stack(programs_map: Mapping[str, Any], state_facts: Mapping[str, Any],
                  state_ref: Any, *, program_id: str | None, program_ids: Any,
                  facts: Any, items: Any, objective_scope: str | None,
                  objective_tier: int | str | None, target_amount: float | None,
                  include_spread: bool, valid_as_of: str | None, as_of: str | None,
                  filed_as_of: str | None, assumptions: Any = None,
                  stacking_order: Any = None) -> dict[str, Any]:
    from .program import compile_rule_program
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
    bound_facts = _safe_statement_bind(
        programs_map, selected, state_ref, bound_facts, derived_union, explicit_keys)
    try:
        # Full state (not assumptions-only) so capital_structure and
        # safe statement primitives reach the stack solver.
        res = solve_multi_instrument_stack(
            {pid: programs_map[pid] for pid in selected}, bound_facts,
            state=state_ref,
            items=items, objective_scope=objective_scope,
            objective_tier=objective_tier, target_amount=target_amount,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions, include_spread=include_spread,
            stacking_order=stacking_order)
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
                  assumptions: Any = None, stacking_order: Any = None) -> dict[str, Any]:
    from .program import compile_rule_program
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
    bound_facts = _safe_statement_bind(
        programs_map, selected, state_ref, bound_facts, derived_union, explicit_keys)
    try:
        res = solve_minimal_amendment(
            {pid: programs_map[pid] for pid in selected}, bound_facts,
            target_amount=target_amount, objective_scope=objective_scope,
            objective_tier=objective_tier, min_headroom=min_headroom,
            protected_invariants=protected_invariants,
            valid_as_of=valid_as_of or as_of, filed_as_of=filed_as_of,
            assumptions=assumptions, stacking_order=stacking_order,
            state=state_ref)
    except Exception as e:
        return _stress_err("amend", [f"{type(e).__name__}: {e}"], program_ids=selected,
                           hint=f"pass target_amount>=0 (full USD), min_headroom>=0, and program_ids in {sorted(programs_map)}")
    out = json_clean(res)
    out.update({"op": "amend", "program_ids": selected})
    return _strip_timing(out)


_FINANCE_STRESS_KEYS = (
    "feasible", "verdict", "effective_capacity", "total_capacity", "capacity",
    "max_capacity", "min_capacity", "stack_max_capacity", "headroom", "shortfall",
    "target_amount", "binding_instrument", "binding_program_id", "binding_constraint",
    "tipping_point", "threshold", "spread", "cliffs", "points", "per_instrument",
    "stacking_sensitivity", "capital_structure",
)
_LEGAL_STRESS_KEYS = (
    "verdict", "max_threshold_pct", "elevated_gates", "per_instrument_thresholds",
    "thresholds", "edits", "amendments", "assumptions", "sensitivity",
    "impossibility", "certificate", "blocking_rules", "violations", "citations",
    "steps", "paths", "minimum_path", "lme_path",
)


def _attach_stress_lens(out: dict[str, Any], state_ref: Any, norm_lens: str | None) -> dict[str, Any]:
    if norm_lens is None or not out.get("ok"):
        return out
    keys = _FINANCE_STRESS_KEYS if norm_lens == "finance" else _LEGAL_STRESS_KEYS
    view: dict[str, Any] = {"lens": norm_lens, "op": out.get("op")}
    for k in keys:
        if k in out and out[k] is not None:
            view[k] = out[k]
    if norm_lens == "finance":
        cs = (state_ref.get("capital_structure") if isinstance(state_ref, Mapping)
              else getattr(state_ref, "capital_structure", None))
        if isinstance(cs, Mapping) and cs:
            view["capital_structure_docs"] = sorted(cs.keys())
    out["lens"] = norm_lens
    out["lens_view"] = view
    return out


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
                 assumptions: Any = None, lens: str | None = None,
                 stacking_order: Any = None) -> dict[str, Any]:
    """Stress a loaded state's program at $0 (Leg 48.3): zero re-parsing.

    ``op`` is one of simulate|tipping|capacity|cliffs|sweep|path|spread|stack|consent|amend|lme.
    ``lme`` delegates to :func:`solve_lme_path` (minimum voting-threshold
    path across instruments); ``stacking_order`` (``simultaneous`` /
    ``ratio_first`` / ``fixed_first``) applies to ``path``/``stack``/``amend``.
    ``path`` delegates to :func:`solve_optimal_path` (multi-step legal
    paths + impossibility certificates); ``spread`` delegates to
    :func:`solve_interpretation_spread` (assumption hypercube spread);
    ``stack`` delegates to :func:`solve_multi_instrument_stack` over all
    (or ``program_ids``-selected) programs in the state; ``amend``
    delegates to :func:`solve_minimal_amendment` (minimal verified edits
    clearing ``target_amount`` + ``min_headroom``).
    """
    from .synth.context import normalize_lens

    op = str(op or "simulate").strip().lower()
    if op not in _VALID_STRESS_OPS:
        return _stress_err(op, [f"unknown stress op {op!r}"],
                           hint=f"valid ops: {', '.join(_VALID_STRESS_OPS)}")
    try:
        norm_lens = normalize_lens(lens)
    except ValueError as e:
        return _stress_err(op, [str(e)], hint="valid lenses: finance, legal")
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
    if op == "consent" or op == "lme":
        return _attach_stress_lens(_stress_consent(
            programs_map, state_ref, program_id=program_id,
            program_ids=program_ids, proposed_changes=proposed_changes,
            assumptions=assumptions, lme=(op == "lme")), state_ref, norm_lens)
    if op == "stack":
        return _attach_stress_lens(_stress_stack(
            programs_map, state_facts, state_ref, program_id=program_id,
            program_ids=program_ids, facts=facts, items=items,
            objective_scope=objective_scope, objective_tier=objective_tier,
            target_amount=target_amount, include_spread=include_spread,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions, stacking_order=stacking_order), state_ref, norm_lens)
    if op == "amend":
        return _attach_stress_lens(_stress_amend(
            programs_map, state_facts, state_ref, program_id=program_id,
            program_ids=program_ids, facts=facts,
            objective_scope=objective_scope, objective_tier=objective_tier,
            target_amount=target_amount, min_headroom=min_headroom,
            protected_invariants=protected_invariants,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            assumptions=assumptions, stacking_order=stacking_order), state_ref, norm_lens)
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
    if needed:
        from .program import compile_rule_program
        from .solve.bind import is_bespoke_field
        from .solve.common import SOLVE_UNDERSPECIFIED

        explicit_keys = set(facts) if isinstance(facts, Mapping) else set()
        try:
            derived = {d.name for d in compile_rule_program(program).derived_fields}
        except Exception:
            derived = set()
        if any(not _fact_has_value(merged_facts.get(k)) for k in needed):
            _safe_statement_bind(
                {pid: program}, [pid], state_ref, merged_facts, derived, explicit_keys)
        for f in sorted(needed):
            if f in derived:
                continue
            if is_bespoke_field(f) and not _fact_has_value(merged_facts.get(f)):
                return _stress_err(
                    op, [f"{SOLVE_UNDERSPECIFIED}: bespoke field {f!r} is not auto-bound from "
                         f"statements/capital_structure; supply it explicitly or define it via derived_fields"],
                    program_id=pid,
                    hint=f"pass facts={{{f!r}: <value>}} or define {f!r} in program.derived_fields")
    bound_facts: dict[str, Any] = {}
    if op in ("path", "spread"):
        bound_facts = dict(state_facts)
        bound_facts.update(merged_facts)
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
        return _attach_stress_lens(_strip_timing(out), state_ref, norm_lens)
    if op == "path":
        try:
            from .solve import solve_optimal_path

            res = solve_optimal_path(
                program, bound_facts, state=None,
                objective_scope=objective_scope, objective_tier=objective_tier,
                valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
                stacking_order=stacking_order)
        except Exception as e:
            return {"ok": False, "op": op, "program_id": pid,
                    "errors": [f"{type(e).__name__}: {e}"]}
        out = json_clean(res)
        out.update({
            "op": "path", "program_id": pid,
            "paths": [out["steps"]] if out.get("steps") else [],
        })
        return _attach_stress_lens(_strip_timing(out), state_ref, norm_lens)
    out = solve_program(program, merged_facts, op=op, overrides=overrides,
                        deltas=deltas, item_overrides=item_overrides,
                        item_deltas=item_deltas, items=items, target=target,
                        lo=lo, hi=hi, grid=grid, valid_as_of=valid_as_of,
                        as_of=as_of, filed_as_of=filed_as_of)
    out["program_id"] = pid
    return _attach_stress_lens(_strip_timing(out), state_ref, norm_lens)


def _legal_instrument_doc_ids(st: IssuerState, doc_map: Mapping[str, Any]) -> list[str]:
    """Legal instrument docs ($0 doc_index): sections present, no tabular
    financial statements. Falls back to section-bearing docs."""
    idx = st.doc_index or {}
    section_docs = {str(s.get("doc_id") or "") for s in (idx.get("sections") or [])
                    if isinstance(s, Mapping)}
    stmt_docs = set((st.statements or {}).keys()) | {
        str(t.get("doc_id") or "") for t in (idx.get("debt_tables") or [])
        if isinstance(t, Mapping)}
    legal = [d for d in doc_map if d in section_docs and d not in stmt_docs]
    if len(legal) >= 2:
        return legal
    return [d for d in doc_map if d in section_docs]


def _doc_instrument_label(doc: Any, doc_id: str) -> str:
    """Cover/title tranche label for instrument_meta (linker input)."""
    pages = getattr(doc, "pages", ()) or ()
    text = "\n".join(str(getattr(p, "text", "") or "") for p in pages[:8])[:60000]
    m = re.search(r"([\d.]+\s*%\s+[^\n]{0,80}?(?:Notes|notes)[^\n]{0,50})", text)
    if m:
        return " ".join(m.group(1).split()).strip(" .,:;")[:120]
    if re.search(r"(?i)credit\s+agreement", text):
        tl = re.search(r"(?i)(Term Loan[^\n]{0,40})", text)
        return ("Credit Agreement " + " ".join(tl.group(1).split()))[:120] if tl \
            else "Credit Agreement"
    if re.search(r"(?i)indenture", text):
        return "Indenture"
    for line in text.splitlines():
        s = " ".join(str(line).split()).strip()
        if len(s) >= 10:
            return s[:120]
    return str(doc_id)[:120]


def _cold_compile_step(st: IssuerState, doc_map: Mapping[str, Any], question: str, *,
                       section_ids: Any, terms: Any, cap: int, model: Any,
                       max_rounds: int, max_cost_usd: float, proposer_fn: Any,
                       as_of: Any, lens: Any):
    """Lazy closure compile step: per-legal-doc cold dispatch for
    multi-instrument stacks, else one whole-map closure. Returns
    ``(state, cost_add, compiled_any, errors)``."""
    legal_ids = _legal_instrument_doc_ids(st, doc_map) if len(doc_map) >= 2 else []
    multi = len(legal_ids) >= 2
    targets = [{did: doc_map[did]} for did in legal_ids] if multi else [dict(doc_map)]
    cost_add = 0.0
    compiled_any = False
    errors: list[str] = []
    for target in targets:
        doc_terms = terms
        doc_lens = lens
        if multi:
            did0 = next(iter(target))
            # Legal lens drops the tabular/CS slot (its generated figures
            # cannot ground in this doc's passages); defined-term names
            # from the $0 doc_index pull formula definitions into the pack.
            doc_lens = lens or "legal"
            idx_defs = [str(d.get("term") or "")
                        for d in ((st.doc_index or {}).get("definitions") or [])
                        if isinstance(d, Mapping) and str(d.get("doc_id") or "") == did0
                        and d.get("has_formula")]
            if idx_defs:
                doc_terms = list(dict.fromkeys(
                    [str(t) for t in (terms or ())] + idx_defs[:8]))
        cl = compile_query_closure(
            st, target, question, section_ids=section_ids, terms=doc_terms,
            max_chars=cap, model=model, max_rounds=max_rounds,
            max_cost_usd=max_cost_usd, proposer_fn=proposer_fn, as_of=as_of,
            lens=doc_lens,
        )
        st = IssuerState.from_dict(cl["state"])
        cost_add += float(cl.get("cost_usd") or 0.0)
        if multi and cl.get("compiled") and not cl.get("cache_hit"):
            _pid = str(cl.get("program_id") or "")
            _prog = (st.programs or {}).get(_pid) or {}
            if _pid and not (_prog.get("baskets") or []):
                # Hollow governance-only compile: try once more with a
                # covenant-focused packet; restore the original valid program
                # if the retry fails so we never downgrade compiled -> failed.
                _saved_prog = copy.deepcopy(_prog)
                _scopes = (st.doc_index or {}).get("compiled_scopes") or {}
                _saved_keys = [k for k, v in _scopes.items() if v == _pid]
                st.programs.pop(_pid, None)
                for _k in _saved_keys:
                    _scopes.pop(_k, None)
                _aug = ("Limitation on Indebtedness Liens Restricted Payments "
                        "Financial Covenant Sale and Leaseback "
                        "Consolidated Net Tangible Assets Consolidated EBITDA")
                cl_retry = compile_query_closure(
                    st, target, _aug, section_ids=section_ids, terms=doc_terms,
                    max_chars=cap, model=model, max_rounds=max_rounds,
                    max_cost_usd=max_cost_usd, proposer_fn=proposer_fn, as_of=as_of,
                    lens=lens,
                )
                cost_add += float(cl_retry.get("cost_usd") or 0.0)
                if cl_retry.get("compiled"):
                    cl = cl_retry
                    st = IssuerState.from_dict(cl["state"])
                else:
                    st.programs[_pid] = _saved_prog
                    for _k in _saved_keys:
                        st.doc_index.setdefault("compiled_scopes", {})[_k] = _pid
        if cl.get("compiled"):
            compiled_any = True
            if legal_ids:
                did = next(iter(target)) if len(target) == 1 else legal_ids[0]
                if did in doc_map:
                    _stamp_instrument_meta(st, str(cl.get("program_id") or ""), did, doc_map[did])
        elif cl.get("diagnostics"):
            errors.append(str(cl.get("status") or "COMPILE_FAILED"))
    return st, cost_add, compiled_any, errors


def _stamp_instrument_meta(st: IssuerState, pid: str, doc_id: str, doc: Any) -> None:
    prog = (st.programs or {}).get(pid)
    if not isinstance(prog, dict):
        return
    meta = dict(prog.get("instrument_meta") or {})
    meta.setdefault("doc_id", str(doc_id))
    derived_label = _doc_instrument_label(doc, str(doc_id))
    current = str(meta.get("label") or "")
    if not current:
        meta["label"] = derived_label
    else:
        try:
            from .solve.stack import _fuzzy_key

            cur_key = _fuzzy_key(current)
            der_key = _fuzzy_key(derived_label)
            if (cur_key[0] is None or cur_key[1] is None) \
                    and der_key[0] is not None and der_key[1] is not None:
                meta["label"] = derived_label
        except Exception:
            pass
    prog["instrument_meta"] = meta


def _closure_scope_key(pkt: Mapping[str, Any], section_ids: Sequence[str] | None,
                       terms: Sequence[str] | None, *, lens: str | None = None) -> str:
    secs = sorted({f"{s.get('doc_id', '')}:{s.get('section_id', '')}"
                   for s in (pkt.get("selected_sections") or ())})
    defs = sorted({str(t).lower() for t in (pkt.get("resolved_definitions") or ())})
    ws = sorted({str(s).strip().lower() for s in (section_ids or ()) if str(s).strip()})
    wt = sorted({str(t).strip().lower() for t in (terms or ()) if str(t).strip()})
    base = "|".join([",".join(secs), ",".join(defs), ",".join(ws), ",".join(wt)])
    return f"{base}|lens={lens}" if lens else base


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
    lens: str | None = None,
) -> dict[str, Any]:
    """Lazy on-demand compilation over a <= 6,000-char transitive closure (v10 Slice 3)."""
    from .synth.compile import compile_from_docs
    from .synth.context import (
        DEFAULT_CONTEXT_MAX_CHARS, build_doc_index, normalize_lens, pack_query_context,
    )
    from .synth.dossier import SynthesisDossier

    norm_lens = normalize_lens(lens)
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
        section_ids=section_ids, terms=terms, max_chars=cap, lens=norm_lens,
    )
    scope_key = _closure_scope_key(pkt, section_ids, terms, lens=norm_lens)
    _pins = {str(f.get("doc_id") or ""): str(f.get("sha256") or "")
             for f in (st.filings or ()) if isinstance(f, Mapping) and f.get("doc_id")}
    _sha = ",".join(sorted(_pins.get(str(d), "") for d in doc_map))
    if _sha.strip(","):
        scope_key = f"{scope_key}|sha={_sha}"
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


# Solver intent is computation, not vocabulary. Bare finance/legal nouns
# (threshold, consent, sacred, minimum, maximum, basket, coverage ratio,
# incur, amend, ...) in a question are verbatim-retrieval requests answered
# at $0 from the packed evidence; cold-start LLM compilation must only
# fire on compute phrasing: quantified capacity/headroom, hypothetical
# breach/compliance, modal + transaction verb + amount, or an explicit
# calculate/simulate/tipping-point ask.
_SOLVER_STRONG_PAT = (
    r"\bhow\s+much\b[^?]{0,80}?\b(?:headroom|capacity|can|could|would|borrow\w*|incur\w*|draw\w*)\b"
    r"|\b(?:maximum|max|total|available|remaining|incremental)\s+(?:\w+\s+){0,3}?(?:capacity|headroom)\b"
    r"|\b(?:calculate|compute|solve|simulate|stress[-\s]?test)\b"
    r"|\btipping\s+point\b|\bbreak[-\s]?even\b"
    r"|\bwould\b[^?]{0,80}?\b(?:breach|violat\w*|exceed|default)\b"
    r"|\bhow\s+far\b[^?]{0,60}?\b(?:breach|headroom|capacity|cushion)\b"
    r"|\b(?:can|could|would|may)\s+(?:the\s+)?(?:borrower|issuer|company|guarantor|parent|they|it)\s+"
    r"(?:borrow|incur|draw|add|assume|pay|redeem|raise|issue)\b[^?]{0,60}?\$"
)
_SOLVER_MEDIUM_PAT = (
    r"\b(?:capacity|headroom)\b[^?]{0,60}?\b(?:across|given|under|if|after)\b"
    r"|\bheadroom\b"
    r"|\bpro\s+forma\b"
    r"|\bstack(?:ed|ing)?\b"
    r"|\b(?:incur\w*|borrow\w*|draw\w*)\b[^?]{0,50}?\$[\d,.]"
    r"|\bwhat\s+if\b[^?]{0,80}?\b(?:borrow|incur|draw|ebitda|leverage|breach|capacity|headroom|compli\w*)\b"
    r"|\b(?:breach|compliant|noncompliant|non[- ]compliant)\b[^?]{0,50}?\bif\b"
)
_SOLVER_INTENT_STRONG_RE = re.compile(rf"(?i)(?:{_SOLVER_STRONG_PAT})")
_SOLVER_INTENT_RE = re.compile(rf"(?i)(?:{_SOLVER_STRONG_PAT}|{_SOLVER_MEDIUM_PAT})")
_EXPLICIT_SECTION_CITE_RE = re.compile(r"(?i)\b(?:section|sec\.?|§)\s*\d+\.\d+")
_VERBATIM_RETRIEVAL_RE = re.compile(
    r"(?i)\b(?:in\s+section|under\s+section|text\s+of\s+section|quote|verbatim|"
    r"what\s+does\s+(?:section|§)[^?]{0,40}?\b(?:say|provide|state|require))\b"
)


def _has_solver_intent(question: Any) -> bool:
    """True only for compute phrasing; bare-noun retrieval stays at $0."""
    q = str(question or "")
    if not q.strip():
        return False
    if _SOLVER_INTENT_STRONG_RE.search(q):
        return True
    # Explicit-section verbatim retrieval (a threshold question citing
    # a specific section) never cold-compiles on medium signals alone.
    if _EXPLICIT_SECTION_CITE_RE.search(q) and _VERBATIM_RETRIEVAL_RE.search(q):
        return False
    return bool(_SOLVER_INTENT_RE.search(q))


def _lean_solve_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    """MCP/CLI-facing payload: compact wire form of ``solve_docs``.

    - Omits raw ``state`` (kept in Python API and ``--save-state``).
    - Places compact ``capital_structure_summary`` ahead of ``evidence`` so
      reconciled totals & tranches never clip under wire budgets.
    - Strips duplicated ``capital_structure`` / ``statement_rows`` arrays
      from wire ``evidence`` (already rendered in ``evidence.text`` and
      structured in ``capital_structure_summary``).
    """
    out: dict[str, Any] = {}
    lead_keys = ("ok", "op", "mode", "solver_op", "capital_structure_summary", "evidence")
    for k in lead_keys:
        if k not in result:
            continue
        v = result[k]
        if k == "evidence" and isinstance(v, Mapping):
            v = {ek: ev for ek, ev in v.items() if ek not in ("capital_structure", "statement_rows")}
        out[k] = v
    for k, v in result.items():
        if k == "state" or k in out:
            continue
        out[k] = v
    return out


def _state_provenance(st: IssuerState, *, used_proposer: bool) -> dict[str, Any]:
    import hashlib
    import json as _json

    pins = {
        str(f.get("doc_id") or ""): str(f.get("sha256") or "")
        for f in (st.filings or ()) if isinstance(f, Mapping) and f.get("doc_id")
    }
    payload = _json.dumps(
        {"filings": sorted(pins.items()), "programs": sorted((st.programs or {}).keys())},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return {
        "tier": "PROPOSER_COMPILED" if used_proposer else "VERIFIED_DETERMINISTIC",
        "state_sha256": hashlib.sha256(payload).hexdigest(),
        "filing_pins": pins,
    }


def _capital_structure_deltas(
    before_cs: Mapping[str, Any], after_cs: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Summarize added/removed/changed Note 10 tranche rows between two states."""
    if not before_cs and not after_cs:
        return []

    def _index(cs_map: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for did in sorted(cs_map, key=str):
            sched = cs_map[did]
            if not isinstance(sched, Mapping):
                continue
            for r in (sched.get("rows") or sched.get("tranches") or ()):
                if not isinstance(r, Mapping):
                    continue
                lbl = str(r.get("label") or "").strip()
                if not lbl:
                    continue
                key = f"{str(r.get('entity_group') or '').strip().lower()}|{lbl.lower()}"
                out[key] = {**dict(r), "doc_id": str(did)}
        return out

    b_idx, a_idx = _index(before_cs), _index(after_cs)
    deltas: list[dict[str, Any]] = []
    for k in sorted(set(b_idx) | set(a_idx)):
        br, ar = b_idx.get(k), a_idx.get(k)
        if br is None and ar is not None:
            deltas.append({"kind": "ADDED", "label": ar.get("label"),
                           "amount_after": ar.get("amount"), "currency": ar.get("currency")})
        elif ar is None and br is not None:
            deltas.append({"kind": "REMOVED", "label": br.get("label"),
                           "amount_before": br.get("amount"), "currency": br.get("currency")})
        elif br is not None and ar is not None:
            ba, aa = br.get("amount"), ar.get("amount")
            if isinstance(ba, (int, float)) and isinstance(aa, (int, float)) and abs(aa - ba) > 0.01:
                deltas.append({
                    "kind": "CHANGED", "label": ar.get("label"),
                    "amount_before": ba, "amount_after": aa,
                    "delta": round(float(aa) - float(ba), 4),
                    "currency": ar.get("currency") or br.get("currency"),
                })
    return deltas


def _capital_structure_summary(cs: Any) -> dict[str, Any]:
    """Compact per-doc tranche/total view for wire payloads.

    Slim allowlisted fields only (label/kind/amount/currency/period),
    rows capped per doc — the full schedule stays in ``state`` (Python
    API / ``--save-state``) and in the packed evidence packet.
    """
    if not isinstance(cs, Mapping) or not cs:
        return {}

    def _slim(row: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in keys:
            v = row.get(k)
            if v is None:
                continue
            if k == "label":
                v = str(v)[:80]
            elif isinstance(v, float) and v.is_integer():
                v = int(v)
            out[k] = v
        return out

    from .solve.bind import capital_structure_summary as _cs_agg

    out: dict[str, Any] = {}
    for did in sorted(cs, key=str):
        sched = cs[did]
        if not isinstance(sched, Mapping):
            continue
        rows = [r for r in (sched.get("rows") or sched.get("tranches") or ())
                if isinstance(r, Mapping)]
        entry: dict[str, Any] = {}
        periods = [str(p) for p in (sched.get("periods") or ()) if str(p)]
        if periods:
            entry["periods"] = periods
        agg = _cs_agg({"capital_structure": {str(did): sched}})
        if isinstance(agg, Mapping) and agg:
            entry["summary"] = {
                k: v for k, v in agg.items()
                if k in (
                    "period", "tranche_count", "currency", "mixed_currency",
                    "unconverted_currencies", "total_gross_usd", "printed_total_usd",
                    "secured_usd", "unsecured_usd", "unspecified_count",
                    "maturity_wall_year", "maturity_wall_usd",
                ) and v is not None
            }
        if rows:
            # Place latest-period rows first so multi-period schedules never
            # drop current-period tranches under the 24-row cap.
            latest_p = str((agg or {}).get("period") or (max(periods) if periods else ""))
            ordered_rows = (
                [r for r in rows if str(r.get("period") or "") == latest_p]
                + [r for r in rows if str(r.get("period") or "") != latest_p]
                if latest_p else rows
            )
            entry["tranches"] = [
                _slim(r, ("label", "kind", "amount", "currency", "period", "due_year", "secured_hint"))
                for r in ordered_rows[:24]
            ]
        totals = [r for r in (sched.get("printed_totals") or ()) if isinstance(r, Mapping)]
        if totals:
            entry["printed_totals"] = [
                _slim(r, ("label", "amount", "currency", "period")) for r in totals[:6]
            ]
        recs = [r for r in (sched.get("reconciliations") or ()) if isinstance(r, Mapping)]
        if recs:
            entry["reconciliations"] = [
                {k: r.get(k) for k in ("period", "status") if r.get(k) is not None}
                for r in recs
            ]
        if entry:
            out[str(did)] = entry
    return out


def _build_solve_evidence(
    doc_map: Mapping[str, Any], st: IssuerState, question: str, *,
    section_ids: Sequence[str] | None, terms: Sequence[str] | None,
    cap: int, norm_lens: str | None,
) -> dict[str, Any]:
    from .synth.context import DEFAULT_SKELETON_MAX_CHARS, pack_query_context, render_skeleton

    if doc_map and str(question or "").strip():
        return pack_query_context(
            doc_map, str(question), state=st,
            section_ids=section_ids, terms=terms, max_chars=cap, lens=norm_lens,
        )
    if st.doc_index:
        skel = render_skeleton(
            st.doc_index, max_chars=min(DEFAULT_SKELETON_MAX_CHARS, cap),
            lens=norm_lens, capital_structure=st.capital_structure,
        )
        return {
            "mode": "skeleton", "text": skel, "char_len": len(skel),
            "capital_structure": st.capital_structure,
        }
    if st.capital_structure:
        return {"capital_structure": st.capital_structure}
    return {}


def _infer_solver_op(
    st: IssuerState, question: str, *, op: str | None, items: Any,
    proposed_changes: Any, target_amount: float | None, min_headroom: float,
    protected_invariants: Any, target: str | None, program_ids: Any,
) -> str:
    if op:
        return str(op).strip().lower()
    ql = (question or "").lower()
    if proposed_changes is not None:
        if any(w in ql for w in ("lme", "uptier", "exit consent", "bypass", "coercive")):
            return "lme"
        return "consent"
    if target_amount is not None and (
        min_headroom > 0.0 or protected_invariants is not None
        or any(w in ql for w in ("amend", "modify", "edit", "waiv"))
    ):
        return "amend"
    if target is not None:
        return "tipping"
    if program_ids or len(st.programs) > 1 or target_amount is not None:
        return "stack"
    if any(w in ql for w in ("cliff", "step-down", "stepdown")):
        return "cliffs"
    if any(w in ql for w in ("spread", "ambigu", "interpret")):
        return "spread"
    if any(w in ql for w in ("path", "stacking", "order")):
        return "path"
    if items is not None:
        return "simulate"
    return "capacity"


def _solve_state_fast(
    state: Any, op: str, norm_lens: str | None, **stress_kw: Any,
) -> dict[str, Any]:
    """Zero-copy read-only fast path for explicit symbolic solve over loaded state."""
    import hashlib
    import json as _json

    chosen_op = str(op).strip().lower()
    solution = stress_state(state, op=chosen_op, lens=norm_lens, **stress_kw)
    ok_fast = bool(solution.get("ok", True))
    filings_f = (state.get("filings") if isinstance(state, Mapping) else getattr(state, "filings", ())) or ()
    progs_f = (state.get("programs") if isinstance(state, Mapping) else getattr(state, "programs", {})) or {}
    pins_f = {
        str(f.get("doc_id") or ""): str(f.get("sha256") or "")
        for f in filings_f if isinstance(f, Mapping) and f.get("doc_id")
    }
    st_sha = hashlib.sha256(_json.dumps(
        {"filings": sorted(pins_f.items()), "programs": sorted(progs_f.keys())},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    _cs_fast = (state.get("capital_structure") if isinstance(state, Mapping)
                else getattr(state, "capital_structure", None))
    out: dict[str, Any] = {
        "ok": ok_fast, "op": "solve", "mode": "solve", "solver_op": chosen_op,
        "evidence": {}, "capital_structure_summary": _capital_structure_summary(_cs_fast),
        "diff": None, "solution": solution,
        "provenance": {"tier": "VERIFIED_DETERMINISTIC", "state_sha256": st_sha, "filing_pins": pins_f},
        "cost_usd": 0.0,
        "state": (state if type(state) is dict else state.to_dict(copy=False)),
    }
    if norm_lens is not None:
        out["lens"] = norm_lens
        if isinstance(solution, Mapping) and solution.get("lens_view"):
            out["lens_view"] = solution["lens_view"]
    if not ok_fast:
        out["errors"] = list(solution.get("errors") or ["solve failed"])
        if solution.get("hint"):
            out["hint"] = solution["hint"]
    return out


def solve_docs(
    docs: Any = None,
    question: str = "",
    *,
    state: Any = None,
    compare_docs: Any = None,
    issuer_id: str = "",
    facts: Any = None,
    op: str | None = None,
    items: Any = None,
    overrides: Any = None,
    deltas: Any = None,
    item_overrides: Any = None,
    item_deltas: Any = None,
    lo: Any = None,
    hi: Any = None,
    grid: Any = None,
    proposed_changes: Any = None,
    target_amount: float | None = None,
    min_headroom: float = 0.0,
    protected_invariants: Any = None,
    target: str | None = None,
    section_ids: Sequence[str] | None = None,
    terms: Sequence[str] | None = None,
    assumptions: Any = None,
    include_spread: bool = False,
    stacking_order: Any = None,
    objective_scope: str | None = None,
    objective_tier: int | str | None = None,
    valid_as_of: str | None = None,
    as_of: str | None = None,
    filed_as_of: str | None = None,
    program: Any = None,
    program_id: str | None = None,
    program_ids: Sequence[str] | None = None,
    lens: str | None = None,
    no_llm: bool = False,
    max_chars: int = 6000,
    max_rounds: int = 3,
    max_cost_usd: float = 0.03,
    model: str | None = None,
    proposer_fn: Any = None,
) -> dict[str, Any]:
    """Unified 1-verb front door (v2.0): ingest, compare, pack, compile, and solve.

    Accepts raw filings, an existing ``IssuerState``, or both.
    - Pure ``$0`` fast path when ``no_llm=True`` or no symbolic solve applies:
      returns grounded ``<= 6,000``-char evidence + reconciled ``capital_structure``
      + optional ``compare_docs`` deltas.
    - When ``compare_docs`` is supplied, runs Seam-1 financial diff + Note 10
      tranche deltas + causal before/after program propagation.
    - When constraints/math/amendments apply (explicit ``op`` / scenario
      arguments, a supplied ``program``, or a quantitative question — see
      ``_has_solver_intent``), lazily compiles the ``<= 6k`` closure if
      needed and runs exact symbolic solving, stamping 2-tier provenance
      + ``state_sha256``. Loaded ``state.programs`` alone do not trigger
      solving: read-only questions stay on the $0 evidence path.
    Output is evidence-first (``evidence`` + compact
    ``capital_structure_summary`` before ``solution``); MCP/CLI
    responses additionally omit the raw ``state`` dict (see
    ``_lean_solve_payload``) so verbatim clauses survive tool-output caps.
    Question-only solver routing is computation phrasing, not bare nouns:
    see ``_has_solver_intent``.
    """
    from .synth.context import DEFAULT_CONTEXT_MAX_CHARS, build_doc_index, normalize_lens

    norm_lens = normalize_lens(lens)
    if docs is None and state is None and compare_docs is None:
        raise ValueError("solve requires docs, state, or compare_docs")

    # Fast path: pure read-only symbolic solve over an already-loaded state (no new docs/compare/program)
    if (docs is None and compare_docs is None and program is None
            and state is not None and op is not None and not str(question or "").strip()):
        return _solve_state_fast(
            state, op, norm_lens,
            program_id=program_id, program_ids=program_ids, facts=facts,
            items=items, overrides=overrides, deltas=deltas,
            item_overrides=item_overrides, item_deltas=item_deltas,
            target=target, lo=lo, hi=hi, grid=grid,
            objective_scope=objective_scope, objective_tier=objective_tier,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            target_amount=target_amount, include_spread=include_spread,
            proposed_changes=proposed_changes, min_headroom=min_headroom,
            protected_invariants=protected_invariants, assumptions=assumptions,
            stacking_order=stacking_order,
        )

    entries = _doc_entries(docs) if docs is not None else []
    doc_map = {did: doc for did, _data, doc, _p in entries}
    cost_usd = 0.0
    used_proposer = False
    compile_errors: list[str] = []

    # 1. Resolve or initialize persistent IssuerState at $0
    if state is None:
        seed_docs = docs if docs is not None else compare_docs
        comp = compile_docs(
            seed_docs, "", issuer_id=issuer_id, program=program,
            no_llm=True, as_of=as_of,
        )
        st = IssuerState.from_dict(comp["state"])
        if not comp.get("ok"):
            compile_errors.extend(str(e) for e in (comp.get("errors") or ()))
        if docs is None:
            compare_docs = None
            entries = _doc_entries(seed_docs)
            doc_map = {did: doc for did, _data, doc, _p in entries}
    else:
        st = state.clone() if isinstance(state, IssuerState) else IssuerState.from_dict(state)
        if program is not None:
            s_res = synth_docs(program=program)
            if s_res.get("ok"):
                _apply_synth(st, s_res)
            else:
                compile_errors.extend(str(e) for e in (s_res.get("errors") or ()))
        if doc_map and not st.doc_index:
            st.doc_index = build_doc_index(doc_map, statements=st.statements)

    # 2. Optional before/after comparison & causal propagation
    diff_block: dict[str, Any] | None = None
    if compare_docs is not None:
        from .diff import propagate_filing

        before_cs = copy.deepcopy(st.capital_structure or {})
        prop = propagate_filing(
            st, compare_docs, prior_docs=docs,
            items=items, fact_updates=facts,
            target_field=target, objective_scope=objective_scope,
            objective_tier=objective_tier, query="",
            no_llm=no_llm, as_of=as_of or valid_as_of, filed_as_of=filed_as_of,
        )
        st = IssuerState.from_dict(prop["state"])
        cost_usd += float(prop.get("cost_usd") or 0.0)
        cs_deltas = _capital_structure_deltas(before_cs, st.capital_structure or {})
        diff_block = {
            "doc_ids": prop.get("doc_ids") or [],
            "financial_deltas": prop.get("financial_deltas") or [],
            "formula_deltas": prop.get("formula_deltas") or [],
            "capital_structure_deltas": cs_deltas,
            "updated_facts": prop.get("updated_facts") or {},
            "term_deltas": prop.get("term_deltas") or [],
            "covenant_delta": prop.get("covenant_delta"),
            "program_transitions": prop.get("program_transitions") or [],
            "any_breach_flip": bool(prop.get("any_breach_flip")),
            "propagation_ms": prop.get("propagation_ms"),
        }
        cmp_entries = _doc_entries(compare_docs)
        for did, _d, doc, _p in cmp_entries:
            doc_map[did] = doc

    # 3. Always build $0 grounded evidence packet (<= 6k closure or <= 2.5k skeleton)
    cap = max(800, min(DEFAULT_CONTEXT_MAX_CHARS, int(max_chars or DEFAULT_CONTEXT_MAX_CHARS)))
    evidence = _build_solve_evidence(
        doc_map, st, str(question or ""),
        section_ids=section_ids, terms=terms, cap=cap, norm_lens=norm_lens,
    )

    # 4. Lazy <=6k closure compile ONLY when symbolic solve is needed & not no_llm
    wants_solve = bool(
        op is not None or proposed_changes is not None
        or target_amount is not None or target is not None or items is not None
        or facts is not None or overrides is not None or deltas is not None
        or item_overrides is not None or item_deltas is not None
        or _has_solver_intent(question)
    )
    if wants_solve and not st.programs and not no_llm and doc_map and str(question or "").strip():
        # Zero-ceremony multi-instrument cold dispatch when >=2 legal
        # instrument docs are present (see _cold_compile_step).
        st, _add, _compiled_any, _errs = _cold_compile_step(
            st, doc_map, str(question), section_ids=section_ids, terms=terms,
            cap=cap, model=model, max_rounds=max_rounds, max_cost_usd=max_cost_usd,
            proposer_fn=proposer_fn, as_of=as_of, lens=norm_lens)
        cost_usd += _add
        used_proposer = used_proposer or _compiled_any
        compile_errors.extend(_errs)

    # 5. Execute exact symbolic solver when programs exist and caller asked to solve
    solution: dict[str, Any] | None = None
    chosen_op: str | None = None
    solve_ms: float | None = None
    run_solver = bool(st.programs and (
        op is not None or proposed_changes is not None or target_amount is not None
        or target is not None or items is not None or facts is not None
        or overrides is not None or deltas is not None or (compare_docs is None and wants_solve)
    ))
    if run_solver:
        chosen_op = _infer_solver_op(
            st, str(question or ""), op=op, items=items,
            proposed_changes=proposed_changes, target_amount=target_amount,
            min_headroom=min_headroom, protected_invariants=protected_invariants,
            target=target, program_ids=program_ids,
        )
        _solve_t0 = time.perf_counter()
        solution = stress_state(
            st, op=chosen_op, program_id=program_id, program_ids=program_ids,
            facts=facts, items=items, overrides=overrides, deltas=deltas,
            item_overrides=item_overrides, item_deltas=item_deltas,
            target=target, lo=lo, hi=hi, grid=grid,
            objective_scope=objective_scope, objective_tier=objective_tier,
            valid_as_of=valid_as_of, as_of=as_of, filed_as_of=filed_as_of,
            target_amount=target_amount, include_spread=include_spread,
            proposed_changes=proposed_changes, min_headroom=min_headroom,
            protected_invariants=protected_invariants, assumptions=assumptions,
            stacking_order=stacking_order, lens=norm_lens,
        )
        solve_ms = round((time.perf_counter() - _solve_t0) * 1000.0, 3)
    elif op is not None and not st.programs:
        solution = _stress_err(
            str(op).strip().lower(),
            ["no compiled program available; provide question (without no_llm=True) or program"],
            hint="omit no_llm=True with a question to lazy-compile, or pass program={...}",
        )

    mode = "compare" if diff_block is not None else ("solve" if solution is not None else "inspect")
    ok = (not compile_errors) and (solution is None or bool(solution.get("ok", True)))
    out: dict[str, Any] = {
        "ok": ok,
        "op": "solve",
        "mode": mode,
        "solver_op": chosen_op,
        "evidence": evidence,
        "capital_structure_summary": _capital_structure_summary(st.capital_structure),
        "diff": diff_block,
        "solution": solution,
        "provenance": _state_provenance(st, used_proposer=used_proposer),
        "cost_usd": round(cost_usd, 6),
        "state": st.to_dict(copy=False),
    }
    if solve_ms is not None and used_proposer:
        out["median_solve_ms"] = solve_ms
    if norm_lens is not None:
        out["lens"] = norm_lens
        if isinstance(solution, Mapping) and solution.get("lens_view"):
            out["lens_view"] = solution["lens_view"]
        elif diff_block is not None:
            out["lens_view"] = _diff_lens_view(
                st, diff_block.get("doc_ids") or [],
                diff_block.get("financial_deltas") or [],
                diff_block.get("formula_deltas") or [],
                norm_lens,
            )
    if compile_errors:
        out["errors"] = compile_errors
    elif isinstance(solution, Mapping) and not solution.get("ok", True):
        out["errors"] = list(solution.get("errors") or ["solve failed"])
        if solution.get("hint"):
            out["hint"] = solution["hint"]
    return _clean_result(out)
