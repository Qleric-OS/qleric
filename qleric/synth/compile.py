"""Compiler-guided synthesis loop: proposer JSON coercion + $0 repair loop."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..layout.graph import _norm_ws
from ..tables.claims import _canon_row_key, _parse_col_period_and_qual
from .dossier import _doss_normalize_docs, build_dossier, snippet_for


# Slice 41.2: proposer emits one bare candidate per round:
# {"rule_program": <raw dict>, "bindings": {leaf: binding}, "items": [...]}.
# binding = {"value", "verbatim": str|[str], "doc_id"?, "page_number"?,
# "row_key"?, "period_key"?, "basis"?, "scale_multiplier"?, "derivation"?,
# "depends_on"?, "expr"?}; clause bindings add exception_id/basket_id/
# condition_id/window_id (or live under bindings["clauses"]); top-level
# alias "facts" for "bindings" is normalized away; envelope
# {"candidate": ..., "cost_usd": float} is unwrapped (cost added once).
# Each round: envelope parse, compile_rule_program, exact+struck grounding
# (located doc/page overwrite proposer provenance), catalog table binding
# (missing value resolves to catalog latest only after row/period/basis
# bind passes; rows never silently swapped), evaluate_program (cycle/trace
# failures become diagnostics), completeness/anti-cheat checks. Success =
# schema+grounding+binding+completeness pass; breached/review traces compile.

SYNTH_VERSION = "1.0"
DEFAULT_MAX_ROUNDS = 4
DEFAULT_MAX_COST_USD = 1.0
SHARDED_MAX_ROUNDS_PER_SHARD = 3
SHARDED_MAX_COST_USD = 0.05
MAX_DIAG_PROMPT_CHARS = 1500

_DIAG_KINDS = {
    "SCHEMA_ERROR": "RULE_UNDERSPECIFIED", "PROGRAM_CYCLE": "PROGRAM_CYCLE",
    "UNGROUNDED_VERBATIM": "REJECTED_UNGROUNDED", "STRUCK_VERBATIM": "REJECTED_STRUCK_TEXT",
    "UNGROUNDED_LEAF": "REJECTED_UNGROUNDED",
    "UNGROUNDED_TABLE_REF": "REJECTED_UNGROUNDED",
    "SUPERSEDED_RESTATEMENT": "REJECTED_SUPERSEDED_RESTATEMENT",
    "SCALE_OR_UNIT_DRIFT": "REJECTED_SCALE_OR_UNIT_DRIFT",
    "CURRENCY_MISMATCH": "REJECTED_CURRENCY_MISMATCH",
    "BASIS_MISMATCH": "REJECTED_TABLE_PROSE_DRIFT",
    "TABLE_BINDING_MISMATCH": "REJECTED_TABLE_PROSE_DRIFT",
    "CONST_CHEATING": "UNGROUNDED_CONST", "OMITTED_DOCUMENT_CLAUSE": "OMITTED_DOCUMENT_CLAUSE",
    "EMPTY_PROGRAM": "EMPTY_PROGRAM", "ORPHAN_BASKET": "ORPHAN_BASKET",
    "NON_EXECUTABLE_SOLVER_PROGRAM": "NON_EXECUTABLE_SOLVER_PROGRAM",
    "UNSCALED_TABLE_PROSE_BIND": "REJECTED_SCALE_OR_UNIT_DRIFT",
    "PROPOSER_ERROR": "PROPOSER_ERROR", "COST_CAP_EXCEEDED": "COST_CAP_EXCEEDED",
    "TRACE_ERROR": "TRACE_ERROR",
    "UNGROUNDED_DERIVED_LEAF": "REJECTED_UNGROUNDED",
    "UNGROUNDED_GOVERNANCE_VERBATIM": "REJECTED_UNGROUNDED",
    "RESERVED_CLAUSE": "RESERVED_CLAUSE",
    "UNGROUNDED_TRIGGER_LEAF": "REJECTED_UNGROUNDED",
    "TRIGGER_EVAL_FAILED": "TRACE_ERROR",
    "UNGROUNDED_STACKING_HINT": "REJECTED_UNGROUNDED"}

_SYN_SYSTEM = (
    "You synthesize one executable rule program from source passages. Return JSON only, no prose. "
    "The rule_program object carries program_id, a predicate object (predicate_id, statement of at least 20 operational "
    "chars, polarity_mode absence|unique|enumeration, target_entities, deontic_scope, as_of_date ISO date, optional threshold_ast), base_rule ALLOW|DENY|REQUIRE, exceptions (exception_id, effect, optional "
    "conditions/basket_id/temporal_window_id/nested exceptions), baskets (basket_id, explicit cycle_mode pre_cap|post_cap, per_item_cap and/or "
    "aggregate_cap expression), conditions (condition_id, boolean expr), temporal_windows (window_id, field, as_of, optional bounds). "
    "Expressions are data trees: field leaf {field: name}, table leaf {table: name, row: label, column: period}, const leaf {const: scalar}, "
    "ops with args. Put every source quote in bindings only, never inside rule_program nodes: bindings maps each leaf name to {value, verbatim} "
    "with verbatim copied exactly from the passages; table leaves bind with row_key and period_key from the catalog rows shown; clause quotes add "
    "exception_id/basket_id/condition_id/window_id. Every numeric cap or threshold constant must appear inside a bound verbatim. For table rows "
    "carrying several periods, bind the maximum period_key (the latest period), not a comparative prior-year column. Table figures MUST bind "
    "with row_key and period_key, and the bound value must be exactly the catalog latest_value for that row and period: copy that number, never "
    "lift a nearby percent/per-share figure or a figure from a neighboring row. For amount bindings, the value must be the figure named by the "
    "cited passage subject (the amount noun in that sentence), with the verbatim containing that figure character-exact. "
    "Predicate statement rule: phrase the statement as an operative boundary built from the query leaf names with a comparative/threshold verb, e.g. "
    "'<leaf> must not exceed <bound>', '<leaf> is at least <bound>', or 'no more than <bound>'. Never open with Determine/What/Find and never "
    "use bare amount wording without the comparative verb. Set threshold_ast to the same expression tree as the principal cap or condition in the "
    "program so predicate and program agree. Copy every verbatim character-for-character from the passages, including dashes and "
    "punctuation; do not normalize, re-punctuate, or paraphrase quotes. When passages conflict across documents, bind the figure from the "
    "latest amending passage and cite that passage. Emit base_rule DENY with at least one ALLOW exception referencing a basket whose cap is "
    "a bound field; add conditions ONLY when the passage states an explicit trigger or ratio guard (otherwise leave conditions: []). Include items "
    "only when the passage or question states an explicit current or proposed usage amount (never a computed answer; omit or use items: [] otherwise), "
    "and set threshold_ast to the cap or condition expression with no answer arithmetic. Numbers stated only in "
    "the question are premises: use them as const leaves, never as quoted bindings. Diagnostic hints are not verbatim sources: never "
    "quote hint JSON; copy row labels and figures from passage text. For every override "
    "entry listed under the ## Overrides heading (not ## Closure evidence), add one bindings.clauses entry {override_id, verbatim} "
    "whose verbatim copies the FULL override passage text exactly (entire passage, not the first line). "
    "Every declared basket must be referenced by at least one exception, a DENY program needs a reachable ALLOW exception or an active numeric "
    "bound, and every candidate must bind numeric, date, or table facts. Return {rule_program, bindings, items?}.\n"
    "Worked examples (copy exact structure; replace placeholder verbatims with exact quotes from the passages):\n"
    "1) Ratio or financial boundary covenant (headline maximum or minimum ratio, no extra conditions):\n"
    '{"rule_program":{"program_id":"fin_ratio","predicate":{"predicate_id":"p_fin",'
    '"statement":"leverage_ratio must not exceed max_ratio","polarity_mode":"absence",'
    '"target_entities":["Borrower"],"deontic_scope":["financial_covenant"],"as_of_date":"2024-01-01",'
    '"threshold_ast":{"field":"max_ratio"}},"base_rule":"DENY",'
    '"exceptions":[{"exception_id":"E1","effect":"ALLOW","conditions":[],"basket_id":"B1"}],'
    '"baskets":[{"basket_id":"B1","cycle_mode":"pre_cap","aggregate_cap":{"field":"max_ratio"}}],'
    '"conditions":[],"temporal_windows":[]},'
    '"bindings":{"max_ratio":{"value":"3.50","verbatim":"<exact passage sentence containing 3.50>"}},"items":[]}\n'
    "2) Capped basket covenant (one or more numeric dollar caps with const-true condition C1):\n"
    '{"rule_program":{"program_id":"cap_cov","predicate":{"predicate_id":"p_cap",'
    '"statement":"incurred_amount must not exceed general_cap","polarity_mode":"absence",'
    '"target_entities":["Borrower"],"deontic_scope":["indebtedness"],"as_of_date":"2024-01-01",'
    '"threshold_ast":{"field":"general_cap"}},"base_rule":"DENY",'
    '"exceptions":[{"exception_id":"E1","effect":"ALLOW","conditions":["C1"],"basket_id":"B1"}],'
    '"baskets":[{"basket_id":"B1","cycle_mode":"pre_cap","aggregate_cap":{"field":"general_cap"}}],'
    '"conditions":[{"condition_id":"C1","expr":{"const":true}}],"temporal_windows":[]},'
    '"bindings":{"general_cap":{"value":"$200,000,000","verbatim":"<exact passage clause containing $200,000,000>"}},"items":[]}\n'
    "3) Prohibition-only clause with no numeric dollar cap or ratio (bind any stated numeric day/period or percentage figure; keep baskets empty with one bare ALLOW exception):\n"
    '{"rule_program":{"program_id":"prohib_only","predicate":{"predicate_id":"p_prohib",'
    '"statement":"action is restricted within notice_days","polarity_mode":"absence",'
    '"target_entities":["Borrower"],"deontic_scope":["negative_covenant"],"as_of_date":"2024-01-01",'
    '"threshold_ast":{"field":"notice_days"}},"base_rule":"DENY",'
    '"exceptions":[{"exception_id":"E1","effect":"ALLOW","conditions":[]}],'
    '"baskets":[],"conditions":[],"temporal_windows":[]},'
    '"bindings":{"notice_days":{"value":"60 days","verbatim":"<exact passage phrase containing 60 days>"}},"items":[]}\n'
    "4) Repair discipline: when fixing diagnostics on a follow-up turn, keep every already-grounded binding verbatim from the source passages "
    "unless a diagnostic flags it, replace any missing or ungrounded verbatim with an exact character-for-character substring from the dossier, "
    "never drop a previously validated basket or override clause, and never return an empty program.\n"
    "5) Defined metrics and voting rules (only when the passages state them): when a passage states a defined-term formula "
    "(a percent cap over a defined metric, add-back or synergy caps), emit rule_program.derived_fields [{name, expr}] defining "
    "the metric over bound field leaves and reference the derived name as a field leaf in caps; bind every leaf the formula uses. "
    "Whenever a basket cap references a defined term whose definition states a formula or percentage cap in the passages, you "
    "MUST emit that definition as derived_fields and reference the derived name in the cap; do not inline the underlying "
    "figures as separate cap leaves. "
    "When passages state amendment or consent thresholds, emit rule_program.governance_rules: exactly one default rule "
    "{rule_id, threshold_pct at the stated majority percentage (e.g. 50.1 for 'a majority'), is_default true, section_id, verbatim} "
    "plus one rule per sacred/each-holder item {rule_id, threshold_pct 100.0, scope_tags from short snake_case item keywords, "
    "section_id, verbatim copied exactly}. Fragment: \"derived_fields\":[{\"name\":\"adj_metric\",\"expr\":{\"op\":\"add\",\"args\":"
    "[{\"field\":\"ebitda\"},{\"op\":\"mul\",\"args\":[{\"const\":0.25},{\"field\":\"synergy_cap_base\"}]}]}}], "
    "\"governance_rules\":[{\"rule_id\":\"G_DEF\",\"threshold_pct\":50.1,\"is_default\":true,\"section_id\":\"9.02\","
    "\"verbatim\":\"<exact majority-consent sentence>\"},{\"rule_id\":\"G_PAY\",\"threshold_pct\":100.0,"
    "\"scope_tags\":[\"payment_terms\"],\"section_id\":\"9.02\",\"verbatim\":\"<exact sacred-rights item text>\"}]. "
    "Never invent a threshold, formula, or verbatim that is not stated in the passages.\n"
    "6) Rich stack IR (only when the passages state each piece): derived_fields for defined metrics composed over bound "
    "leaves or safe primitives (total_assets, total_current_liabilities, cash_and_cash_equivalents, goodwill, "
    "intangible_assets, long_term_debt, total_debt) or explicit facts: CNTA-style net tangible assets as "
    "total_assets minus total_current_liabilities minus goodwill minus intangible_assets; capped add-backs as "
    "{\"op\":\"min\",\"args\":[{\"const\":<bound cap>},{\"field\":<addback_leaf>}]} inside an add chain; Fixed Charges "
    "as interest_expense plus scheduled principal leaves actually bound in the passages. "
    "Supermajority/bypass governance: a stated two-thirds (66-2/3%) gate is threshold_pct 66.6667 with scope_tags; "
    "when the passage gives a bypass (reclassification, open-market, refinancing carve-out), add bypass_assumption naming "
    "a declared assumptions entry whose verbatim is that bypass span. When a covenant heading or amendment provision reads "
    "[Reserved] in the passages, emit a governance rule for it with scope_tags naming it and verbatim exactly \"[Reserved]\" "
    "so downstream refuses; never invent a percentage for a reserved clause. "
    "Cross-program triggers: emit rule_program.cross_triggers [{trigger_id, source_program_id, on_event breach|accelerate, "
    "effect breach|accelerate, threshold_expr, cure_days?}] only when passages state cross-default/cross-acceleration or "
    "equal-and-ratable mechanics; threshold_expr field leaves must already be bound leaves, derived names, or "
    "capital_structure_* fields (capital_structure_secured_debt, capital_structure_unsecured_debt, "
    "capital_structure_maturity_wall_amount) or dollar/grower caps from bound leaves. "
    "Instrument identity: when passages name the instrument, emit instrument_meta {doc_id, label} with label the exact tranche "
    "name including coupon and due year when stated (e.g. \"5.625% Senior Notes due 2027\"). "
    "Stacking hint: return a TOP-LEVEL \"stacking_order\":\"simultaneous\" field (sibling of rule_program, never inside it) ONLY "
    "when a passage explicitly says a fixed basket is disregarded / incurred independently / without giving effect to the fixed "
    "basket for the ratio test; omit stacking_order entirely when the passages are silent (ratio_first/fixed_first top-level "
    "hints likewise only with explicit first-incurred wording). Fragment: "
    "\"cross_triggers\":[{\"trigger_id\":\"T1\",\"source_program_id\":\"<other program>\",\"on_event\":\"breach\","
    "\"effect\":\"accelerate\",\"threshold_expr\":{\"op\":\"gt\",\"args\":[{\"field\":\"capital_structure_secured_debt\"},"
    "{\"const\":\"$1M\"}]},\"cure_days\":10}], \"stacking_order\":\"simultaneous\". "
    "Never invent a trigger, hint, formula, or verbatim that is not stated in the passages."
)

_SYN_HINT = (
    '{"rule_program": {"program_id": "prog1", "predicate": {"predicate_id": "p1", '
    '"statement": "<leaf> must not exceed <bound>", "polarity_mode": "absence", '
    '"target_entities": ["<entity>"], "deontic_scope": ["<scope>"], '
    '"as_of_date": "YYYY-MM-DD", "threshold_ast": null}, "base_rule": "DENY", '
    '"exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": [], "basket_id": "B1"}], '
    '"baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": {"field": "<cap_leaf>"}}], '
    '"conditions": [], "temporal_windows": []}, '
    '"bindings": {"<leaf>": {"value": "<scalar>", "verbatim": "<exact passage>"}}, "items": []}')

def _syn_diag(code: str, path: str, layer: str, reason: str, **kw: Any) -> dict[str, Any]:
    diag: dict[str, Any] = {
        "code": code, "kind": kw.pop("kind", None) or _DIAG_KINDS.get(code, code),
        "path": path, "layer": layer, "reason": " ".join(str(reason or "").split())[:300]}
    diag.update(kw)
    return diag

def _syn_fingerprint(diags: list[dict[str, Any]]) -> frozenset:
    """(code, path) pairs; reason prefix folded in for SCHEMA_ERROR and
    UNGROUNDED_VERBATIM (distinct schema/verbatim attempts must not abort as repeats)."""
    return frozenset(
        (str(d.get("code")), str(d.get("path")),
         str(d.get("reason") or "")[:80] if str(d.get("code")) in ("SCHEMA_ERROR", "UNGROUNDED_VERBATIM") else "")
        for d in diags or [])

def _syn_jsonable(value: Any) -> Any:
    import copy as _copy
    import json as _json

    try:
        return _json.loads(_json.dumps(value, default=str))
    except Exception:
        try:
            return _copy.deepcopy(value)
        except Exception:
            return str(value)

def _syn_norm_ws(text: Any) -> str:
    return " ".join(str(text or "").split())

@dataclass
class SynthesizedProgram:
    """One compiled (or failed) synthesis outcome: ``program``, ``facts``,
    ``items``, ``trace``, ``rounds``, ``diagnostics_history``, ``cost_usd``,
    ``status`` (COMPILED|COMPILE_FAILED), ``meta``, plus solver context
    ``tables_reconciliation``/``derived_specs`` (None when absent)."""

    program: Any = None
    facts: dict[str, Any] = field(default_factory=dict)
    items: list[Any] = field(default_factory=list)
    trace: Any = None
    rounds: int = 0
    diagnostics_history: list[Any] = field(default_factory=list)
    cost_usd: float = 0.0
    status: str = "COMPILE_FAILED"
    meta: dict[str, Any] = field(default_factory=dict)
    tables_reconciliation: Any = None
    derived_specs: Any = None

    @property
    def ok(self) -> bool:
        return self.status == "COMPILED"

    def to_dict(self) -> dict[str, Any]:
        def _plain(v: Any) -> Any:
            if v is None or isinstance(v, dict):
                return v
            return v.to_dict() if hasattr(v, "to_dict") else _syn_jsonable(v)
        return {
            "program": _plain(self.program), "facts": _syn_jsonable(self.facts),
            "items": _syn_jsonable(self.items), "trace": _plain(self.trace),
            "rounds": int(self.rounds), "diagnostics_history": _syn_jsonable(self.diagnostics_history),
            "cost_usd": round(float(self.cost_usd or 0.0), 6), "status": self.status,
            "meta": _syn_jsonable(self.meta),
            "tables_reconciliation": _syn_jsonable(self.tables_reconciliation),
            "derived_specs": _syn_jsonable(self.derived_specs)}

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.to_dict()[key]
        except KeyError:
            return default

    def keys(self) -> list[str]:
        return list(self.to_dict().keys())

def _syn_entries(docs: Any) -> list[tuple[str, Any, str]]:
    """Normalize docs to [(doc_id, Document, role)] like the firewall."""
    entries, _cg = _doss_normalize_docs(docs, None)
    out = [(str(d), doc, str(r or ("base" if i == 0 else "amend")))
           for i, (d, doc, r) in enumerate(entries)]
    if not out:
        raise ValueError("docs must be a Document, CorpusGraph, dict, or sequence")
    return out

def _syn_dossier_get(dossier: Any, key: str) -> Any:
    if dossier is None:
        return None
    def _get(k: str) -> Any:
        try:
            return dossier.get(k)  # type: ignore[attr-defined]
        except Exception:
            return None
    val = _get(key)
    if val is not None:
        return val
    aliases = {"table_catalog": ("tables", "catalog", "items"),
               "overrides": ("amendments", "cross_doc_overrides"),
               "sections": ("cited_sections",), "text": ("prompt", "context", "content")}
    for alias in aliases.get(key, ()):
        val = _get(alias)
        if val is not None:
            return val
    return None

def _syn_validity_bounds(doc: Any, doc_id: str, section_text: str, eff_as_of: str | None) -> bool | None:
    """False when the snippet window is lapsed/not-yet-live at eff_as_of."""
    if not eff_as_of:
        return None
    try:
        from ..temporal import extract_validity as _ev

        vw = _ev(doc, doc_id, section_text=section_text or "")
    except Exception:
        return None
    valid_from = vw.get("valid_from")
    valid_to = vw.get("valid_to")
    if valid_from and eff_as_of < valid_from:
        return False
    if valid_to and eff_as_of > valid_to:
        return False
    return True

def _syn_context(docs: Any, entries: list[tuple[str, Any, str]], dossier: Any,
                 query: str, eff_as_of: str | None, eff_filed: Any) -> dict[str, Any]:
    missing: list[str] = []
    src: Any = dossier
    if src is None:
        try:
            src = build_dossier(docs, query, as_of=eff_as_of, filed_as_of=eff_filed)
        except Exception:
            src = None
    if src is None:
        return {"catalog": [], "overrides": [], "sections": [], "text": "", "snippets": {},
                "dossier_as_of": eff_as_of, "missing": ["dossier"], "raw": None, "query": query}
    def _raw_list(key: str, empty: Any) -> Any:
        val = _syn_dossier_get(src, key)
        if val is None:
            missing.append(key)
            return empty
        return val

    catalog_raw = _raw_list("table_catalog", [])
    overrides_raw = _raw_list("overrides", [])
    sections_raw = _raw_list("sections", [])
    text_raw = _raw_list("text", "")
    catalog = [dict(it) for it in catalog_raw if isinstance(it, dict)] \
        if isinstance(catalog_raw, (list, tuple)) else []
    overrides = [dict(it) for it in overrides_raw if isinstance(it, dict)] \
        if isinstance(overrides_raw, (list, tuple)) else []
    sections = [str(s) for s in sections_raw if str(s).strip()] \
        if isinstance(sections_raw, (list, tuple)) else []
    snippets = _syn_dossier_get(src, "override_snippets") or {}
    if not isinstance(snippets, dict):
        snippets = {}
    return {"catalog": catalog, "overrides": overrides, "sections": sections,
            "text": str(text_raw or ""), "snippets": dict(snippets),
            "dossier_as_of": _syn_dossier_get(src, "as_of") or eff_as_of,
            "missing": missing, "raw": src, "query": query}

class _SynRegistry:
    """Tier A anti-cheat state: must-include override seed, grounded node
    content keyed by (kind, id), grounded leaf refs keyed by ref. Nodes
    whose content never grounded stay freely deletable (legal repair)."""

    def __init__(self, must_include: list[dict[str, Any]]) -> None:
        self.must_include = must_include
        self.nodes: dict[tuple[str, str], frozenset[str]] = {}
        self.leaves: dict[str, dict[str, Any]] = {}

def _syn_target_in_sections(target: str, sections: list[str]) -> bool:
    if not sections:
        return True
    try:
        from ..normalize.canonical import _sec_match, _section_cores
    except Exception:
        norm = _syn_norm_ws(target).lower()
        return any(norm == _syn_norm_ws(s).lower() for s in sections)
    cores: set[str] = set()
    for sec in sections:
        cores |= _section_cores(str(sec))
        cores |= _section_cores(f"section {sec}")
    if _sec_match(str(target), cores):
        return True
    tnorm = _syn_norm_ws(target).lower()
    return any(tnorm == _syn_norm_ws(s).lower() for s in sections)

def _syn_must_include(ctx: dict[str, Any], entries: list[tuple[str, Any, str]],
                      eff_as_of: str | None) -> list[dict[str, Any]]:
    by_id = {d: doc for d, doc, _r in entries}
    sections = ctx.get("sections") or []
    seeded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ov in ctx.get("overrides") or []:
        if not isinstance(ov, dict):
            continue
        if ov.get("active") is False:
            continue
        target = str(ov.get("target_section_id") or ov.get("section_id")
                     or ov.get("target_node_id") or "")
        # Must-include = active overrides targeting CITED sections; with a
        # cited list, empty/unknown targets never seed.
        if sections and (not target or not _syn_target_in_sections(target, sections)):
            continue
        verb = str(ov.get("source_verbatim") or ov.get("verbatim") or "")
        src_doc = str(ov.get("source_doc_id") or ov.get("target_doc_id") or "")
        if eff_as_of and verb and src_doc in by_id:
            live = _syn_validity_bounds(by_id[src_doc], src_doc, verb, eff_as_of)
            if live is False:
                continue
        oid = str(ov.get("override_id") or f"{src_doc}:{target}")
        if oid in seen:
            continue
        seen.add(oid)
        seeded.append({
            "override_id": oid, "target_section_id": target, "source_doc_id": src_doc,
            "target_doc_id": str(ov.get("target_doc_id") or src_doc), "verbatim": verb,
            "page_number": ov.get("page_number", ov.get("source_page")),
            "kind": str(ov.get("kind") or "")})
    return seeded

def _syn_spans_of(raw: Any) -> list[str]:
    if isinstance(raw, str) and raw.strip():
        return [" ".join(raw.split())]
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(" ".join(item.split()))
        return out
    return []

def _syn_norm_binding(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return {"value": entry, "verbatim": None, "doc_id": None, "page_number": None,
                "row_key": None, "period_key": None, "basis": None,
                "scale_multiplier": None, "scale": None,
                "derivation": None, "depends_on": None, "expr": None}
    verb = entry.get("verbatim", entry.get("quote", entry.get("spans", entry.get("span"))))
    return {
        "value": entry.get("value", entry.get("amount")), "verbatim": verb,
        "doc_id": entry.get("doc_id", entry.get("doc")),
        "page_number": entry.get("page_number", entry.get("page")),
        "row_key": entry.get("row_key", entry.get("row", entry.get("label"))),
        "period_key": entry.get("period_key", entry.get("period", entry.get("column", entry.get("col")))),
        "basis": entry.get("basis", entry.get("accounting_basis")),
        "scale_multiplier": entry.get("scale_multiplier"), "scale": entry.get("scale"),
        "derivation": entry.get("derivation"), "depends_on": entry.get("depends_on"),
        "expr": entry.get("expr")}


_NODE_ID_KEYS = (
    ("exception_id", "exception"),
    ("basket_id", "basket"),
    ("condition_id", "condition"),
    ("window_id", "window"),
    ("override_id", "override"),
)

def _syn_norm_bindings(raw: Any) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Normalize proposer bindings to (named bindings, clause bindings)."""
    named: dict[str, dict[str, Any]] = {}
    clauses: list[dict[str, Any]] = []

    def _clause(entry: Mapping[str, Any]) -> dict[str, Any]:
        out = _syn_norm_binding(entry)
        for key, kind in _NODE_ID_KEYS:
            if entry.get(key):
                out["node_kind"] = kind
                out["node_id"] = str(entry[key])
                break
        return out

    if isinstance(raw, dict):
        for key, val in raw.items():
            if str(key) in ("clauses", "__clauses__") and isinstance(val, (list, tuple)):
                for entry in val:
                    if isinstance(entry, dict):
                        clauses.append(_clause(entry))
                continue
            named[str(key)] = _syn_norm_binding(val)
    return named, clauses

def _syn_parse_candidate(raw: Any, tracker_delta: float) -> tuple[dict[str, Any] | None, float, str | None]:
    """Parse proposer output to (bare candidate, cost_add, error)."""
    cost_add = float(tracker_delta or 0.0)
    obj: Any = raw
    if isinstance(obj, str):
        text = obj.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1] if len(lines) > 2 and lines[-1].strip().startswith("```") else lines[1:])
        try:
            import json as _json

            obj = _json.loads(text)
        except Exception as exc:
            return None, cost_add, f"proposer returned unparseable JSON: {exc}"
    if not isinstance(obj, dict):
        return None, cost_add, f"proposer returned {type(obj).__name__}, expected candidate object"
    cand: Any = obj
    if isinstance(obj.get("candidate"), dict):
        cand = obj["candidate"]
        env_cost = obj.get("cost_usd")
        if isinstance(env_cost, (int, float)) and not isinstance(env_cost, bool):
            cost_add = float(env_cost)
    elif isinstance(obj.get("cost_usd"), (int, float)) and not isinstance(obj.get("cost_usd"), bool) \
            and ("rule_program" in obj or "program" in obj or "bindings" in obj or "facts" in obj):
        cost_add = float(obj["cost_usd"])
        cand = {k: v for k, v in obj.items() if k != "cost_usd"}
    if not any(k in cand for k in ("rule_program", "program", "bindings", "facts", "base_rule", "predicate")):
        return None, cost_add, "proposer candidate lacks rule_program/bindings"
    bare = {"rule_program": cand.get("rule_program", cand.get("program")),
            "bindings": cand.get("bindings", cand.get("facts", {})),
            "items": cand.get("items", []), "derived_specs": cand.get("derived_specs"),
            "stacking_order": cand.get("stacking_order")}
    return bare, cost_add, None


def _syn_dispatch(fn: Any, system: str, user: str, hint: str, prompt: dict[str, Any],
                  model: str | None) -> Any:
    """Call a proposer by arity: 3-arg (system, user, hint), 1-arg
    (prompt dict), or 0-arg; None uses the lm.chat tier."""
    if fn is None:
        from ..lm import chat as _chat
        from ..lm import DEFAULT_MODEL as _DM

        hist = prompt.get("chat_history") if isinstance(prompt, dict) else None
        live_user = str(prompt.get("live_user") or user) if isinstance(prompt, dict) and hist else user
        return _chat(system, live_user, hint, model=model or _DM, history=hist)
    import inspect as _inspect

    try:
        params = list(_inspect.signature(fn).parameters.values())
    except Exception:
        return fn(system, user, hint)
    positional = [p for p in params if p.kind in (
        _inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if any(p.kind == _inspect.Parameter.VAR_POSITIONAL for p in params) or len(positional) >= 3:
        return fn(system, user, hint)
    if len(positional) == 1:
        return fn(prompt)
    return fn()

def _syn_call_proposer(fn: Any, system: str, user: str, hint: str,
                       prompt: dict[str, Any], model: str | None) -> tuple[Any, float, str | None]:
    from .. import costs as _costs

    raw: Any = None
    error: str | None = None
    with _costs.track_costs() as tracker:
        try:
            raw = _syn_dispatch(fn, system, user, hint, prompt, model)
        except Exception as exc:  # proposer faults become diagnostics, never crashes
            error = f"{type(exc).__name__}: {exc}"
    try:
        delta = float(tracker.snapshot().get("cost_usd", 0.0))
    except Exception:
        delta = 0.0
    return raw, delta, error

def _syn_diag_prompt_text(diags: list[dict[str, Any]]) -> str:
    import json as _json

    def _slim(d: Mapping[str, Any]) -> dict[str, Any]:
        item = {"code": d.get("code"), "path": d.get("path"), "reason": d.get("reason")}
        if d.get("hint") is not None:
            item["hint"] = d.get("hint")
        if d.get("override_id"):
            item["override_id"] = d.get("override_id")
        return item

    blob = _json.dumps([_slim(d) for d in diags or []], separators=(",", ":"), default=str)
    return blob[:MAX_DIAG_PROMPT_CHARS]

def _syn_snippets_for(ctx: dict[str, Any], diags: list[dict[str, Any]]) -> str:
    snippets = ctx.get("snippets") or {}
    wanted: list[str] = []
    for d in diags or []:
        hint = d.get("hint") if isinstance(d.get("hint"), dict) else {}
        for oid in (d.get("override_id"), hint.get("override_id")):
            if oid and str(oid) not in wanted:
                wanted.append(str(oid))
    lines: list[str] = []
    for oid in wanted[:4]:
        text = ""
        if ctx.get("raw") is not None:
            try:
                text = snippet_for(ctx["raw"], oid)
            except Exception:
                text = ""
        if not text and isinstance(snippets, dict):
            text = str(snippets.get(oid) or "")
        if text:
            lines.append(f"Override {oid}: {' '.join(text.split())[:700]}")
    return "\n".join(lines)

_SYN_NUM_RE = re.compile(
    r"[+-]?\d[\d,]*(?:\.\d+)?\s*(thousand|million|billion|trillion|[KMBT])?\b", re.I)
_SYN_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
              "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}

def _syn_numbers_in_text(text: str) -> list[float]:
    out: list[float] = []
    # Extraction quirk: "36. 0 million" is one figure, not two.
    text = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", text or "")
    for m in _SYN_NUM_RE.finditer(text):
        tok = m.group(0)
        try:
            num = float(re.sub(r"[^0-9.\-+]", "", tok.split()[0]) if tok.split() else "0")
        except ValueError:
            continue
        num *= _SYN_SCALE.get((m.group(1) or "").lower(), 1.0)
        out.append(num)
    return out

def _syn_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(0.01, 1e-4 * max(abs(a), abs(b)))

def _syn_currencies(text: Any) -> set[str]:
    """Explicit currency codes/symbols in text (USD, EUR, ...); empty if none."""
    s = str(text or "")
    if not s:
        return set()
    try:
        from ..normalize.canonical import _detect_currencies

        return {str(c).upper() for c in _detect_currencies(s) if c}
    except Exception:
        out = {code for sym, code in (("$", "USD"), ("€", "EUR"), ("£", "GBP"), ("¥", "JPY")) if sym in s}
        return out | {m.group(1).upper() for m in re.finditer(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\b", s, re.I)}

def _syn_currency_mismatch(value: Any, spans: Sequence[str]) -> tuple[set[str], set[str]] | None:
    """(value currencies, disjoint span currencies) when explicitly disjoint."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    val_cur = _syn_currencies(value)
    if not val_cur:
        return None
    for span in spans or []:
        span_cur = _syn_currencies(span)
        if span_cur and val_cur.isdisjoint(span_cur):
            return val_cur, span_cur
    return None

def _syn_locate_span(span: str, pref_doc_id: Any,
                     entries: list[tuple[str, Any, str]]) -> tuple[str, Any, int | None]:
    """Return (status, doc_id, page): status clean|struck|miss."""
    from .. import grounding as _grounding
    from ..struck import _span_is_struck as _sis

    order = list(entries)
    if pref_doc_id:
        pref = str(pref_doc_id)
        order.sort(key=lambda e: 0 if e[0] == pref else 1)
    # Punctuation-variant retry (curly quotes/dashes, decimal spacing).
    variant = str(span).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
                                   0x2014: "-", 0x2013: "-", 0x00A0: " "})
    variant = " ".join(re.sub(r"(\d)\.\s+(\d)", r"\1.\2", variant).split())
    spaced = " ".join(re.sub(r"(\d)\.(\d)", r"\1. \2", variant).split())
    struck_hit: tuple[Any, int | None] | None = None
    for doc_id, doc, _role in order:
        loc = None
        for cand_span in dict.fromkeys((span, variant, spaced)):
            try:
                loc = _grounding.locate(cand_span, doc.pages or [], exact=True)
            except Exception:
                loc = None
            if loc:
                break
        if not loc:
            continue
        page = loc.get("page_number")
        try:
            struck = bool(_sis(doc, span))
        except Exception:
            struck = False
        if struck:
            if struck_hit is None:
                struck_hit = (doc_id, page)
            continue
        return "clean", doc_id, page
    if struck_hit is not None:
        return "struck", *struck_hit
    return "miss", None, None

def _syn_const_grounded(value: Any, span_texts: list[str]) -> bool:
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        num = float(value)
        if num in (0.0, 1.0, -1.0):
            return True
        for t in span_texts:
            nums = _syn_numbers_in_text(t)
            if any(_syn_close(num, n) for n in nums):
                return True
            if 0.0 < abs(num) < 1.0 and ("%" in t or "percent" in t.lower()) \
                    and any(_syn_close(num * 100.0, n) for n in nums):
                return True
        return False
    text = str(value)
    from ..normalize.canonical import _l4_claim_value as _l4cv

    num, _tol = _l4cv(text)
    norm_text = _syn_norm_ws(text).lower()
    return any(
        (norm_text and norm_text in _syn_norm_ws(s).lower())
        or (num is not None and any(_syn_close(num, n) for n in _syn_numbers_in_text(s)))
        for s in span_texts)

def _syn_walk_expr(node: Any, path: str, out: list[dict[str, Any]]) -> None:
    if not isinstance(node, dict):
        return
    if "field" in node:
        out.append({"kind": "field", "name": str(node.get("field")), "path": path})
        return
    if "table" in node:
        out.append({"kind": "table", "table": str(node.get("table")),
                    "row": node.get("row", node.get("row_key", node.get("label"))),
                    "column": node.get("column", node.get("col", node.get("period", node.get("period_key")))),
                    "path": path})
        return
    if "const" in node:
        out.append({"kind": "const", "value": node.get("const"), "path": path})
        return
    for i, arg in enumerate(node.get("args") or []):
        _syn_walk_expr(arg, f"{path}.args[{i}]", out)
    for key in ("cond", "then", "else"):
        if key in node:
            _syn_walk_expr(node[key], f"{path}.{key}", out)

def _syn_collect_leaves(compiled: Any) -> list[dict[str, Any]]:
    leaves: list[dict[str, Any]] = []
    for basket in getattr(compiled, "baskets", ()) or ():
        for _cap_name, _cap in (("per_item_cap", basket.per_item_cap),
                                ("aggregate_cap", basket.aggregate_cap)):
            if _cap is not None:
                _syn_walk_expr(_cap, f"baskets.{basket.basket_id}.{_cap_name}", leaves)
    for cond in getattr(compiled, "conditions", ()) or ():
        _syn_walk_expr(cond.expr, f"conditions.{cond.condition_id}.expr", leaves)
    for spec in getattr(compiled, "derived_fields", ()) or ():
        _syn_walk_expr(spec.expr, f"derived_fields.{spec.name}.expr", leaves)
    for trig in getattr(compiled, "cross_triggers", ()) or ():
        if trig.threshold_expr is not None:
            _syn_walk_expr(trig.threshold_expr,
                           f"cross_triggers.{trig.trigger_id}.threshold_expr", leaves)
    pred = getattr(compiled, "predicate", None)
    thr = pred.get("threshold_ast") if isinstance(pred, Mapping) else getattr(pred, "threshold_ast", None)
    if isinstance(thr, dict):
        _syn_walk_expr(thr, "predicate.threshold_ast", leaves)
    return leaves

def _syn_canon_row(text: Any) -> str:
    return str(_canon_row_key(str(text or ""))[0])

def _syn_canon_period(text: Any) -> str:
    return str(_parse_col_period_and_qual(str(text or ""))[0])

def _syn_item_latest(item: Mapping[str, Any]) -> float | None:
    from ..normalize.canonical import _l4_num as _num

    for key in ("latest_value", "value", "scaled_value"):
        val = _num(item.get(key))
        if val is not None:
            return val
    return None

def _syn_typed_fill(item: Mapping[str, Any]) -> Any:
    """Catalog-resolved value keeping source kind: raw currency/% string >
    formatted money/percent latest > plain latest (bare floats fail closed)."""
    raw = item.get("raw_value", item.get("raw"))
    if isinstance(raw, str) and raw.strip() and any(
            sym in raw for sym in ("$", "\u20ac", "\u00a3", "\u00a5", "%")):
        return raw.strip()
    latest = _syn_item_latest(item)
    if latest is None:
        return None
    unit_kind = str(item.get("unit_kind") or "").lower()
    if unit_kind == "currency":
        text = f"{latest:,.0f}" if float(latest).is_integer() else f"{latest:,.2f}".rstrip("0").rstrip(".")
        return f"${text}"
    if unit_kind == "percent":
        return f"{latest:g}%"
    return latest

def _syn_item_superseded(item: Mapping[str, Any]) -> list[float]:
    from ..normalize.canonical import _l4_num as _num

    vals: list[float] = []
    for key in ("superseded_values", "superseded"):
        raw = item.get(key)
        if isinstance(raw, (list, tuple)):
            for entry in raw:
                num = _num(entry)
                if num is not None and num not in vals:
                    vals.append(num)
    return vals

def _syn_candidate(item: Mapping[str, Any], claim_num: float | None, claim_tol: float) -> dict[str, Any]:
    from ..normalize.canonical import _l4_close as _close

    latest = _syn_item_latest(item)
    superseded_vals = _syn_item_superseded(item)
    sup_match = bool(claim_num is not None and superseded_vals
                     and any(_close(claim_num, v, claim_tol) for v in superseded_vals)
                     and not _close(claim_num, latest, claim_tol))
    return {"row_key": item.get("row_key"), "period_key": item.get("period_key"),
            "latest_value": latest, "basis": item.get("basis") or "unknown",
            "unit_kind": item.get("unit_kind") or "unknown", "doc_id": item.get("doc_id"),
            "scale_multiplier": item.get("scale_multiplier"),
            "superseded": bool(superseded_vals or sup_match), "superseded_match": sup_match}

def _syn_rank_candidates(catalog: list[dict[str, Any]], row_text: str, period_text: Any,
                         claim_num: float | None, claim_tol: float, claim_basis: str,
                         limit: int = 3) -> list[dict[str, Any]]:
    import difflib as _difflib

    from ..normalize.canonical import _l4_close as _close, _l4_item_basis as _ibasis

    want_row = _syn_canon_row(row_text)
    want_period = _syn_canon_period(period_text) if period_text else ""
    want_toks = set(want_row.split())
    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for item in catalog:
        rk = str(item.get("row_key") or "")
        pk = str(item.get("period_key") or "")
        score = _difflib.SequenceMatcher(None, want_row, _syn_canon_row(rk)).ratio()
        toks = set(_syn_canon_row(rk).split())
        if want_toks and toks:
            score += 0.3 * (len(want_toks & toks) / max(len(want_toks | toks), 1))
        if want_period and _syn_canon_period(pk) == want_period:
            score += 0.2
        latest = _syn_item_latest(item)
        if claim_num is not None and latest is not None and _close(claim_num, latest, claim_tol):
            score += 0.5
        if claim_num is not None and any(_close(claim_num, v, claim_tol)
                                         for v in _syn_item_superseded(item)):
            score += 0.5
        if claim_basis and claim_basis != "unknown" and _ibasis(item) == claim_basis:
            score += 0.3
        scored.append((-score, rk, pk, item))
    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    return [_syn_candidate(item, claim_num, claim_tol) for _s, _r, _p, item in scored[:limit]]

def _syn_table_check(entry_name: str, binding: Mapping[str, Any], row_text: Any, period_text: Any,
                     catalog: list[dict[str, Any]], path: str) -> dict[str, Any] | None:
    """One catalog binding check; diagnostic dict or None when it binds."""
    from ..normalize.canonical import _PER_SHARE_RE, _l4_claim_basis, _l4_claim_value, _l4_close, _l4_item_basis, _l4_num, _l4_scale_ratio, _l4_signed

    claim_num, claim_tol = _l4_claim_value(binding.get("value"))
    fake_claim = {"value": binding.get("value"), "field": entry_name,
                  "row_key": binding.get("row_key") or row_text,
                  "basis": binding.get("basis"), "label": row_text}
    claim_basis = _l4_claim_basis(fake_claim)
    _UNSET = object()

    def _fail(code: str, msg: str, _item: Any = None, _num: Any = _UNSET, _tol: Any = _UNSET,
              _row: Any = None, **extra: Any) -> dict[str, Any]:
        num = claim_num if _num is _UNSET else _num
        tol = claim_tol if _tol is _UNSET else _tol
        cands = _syn_rank_candidates(catalog, str(_row if _row is not None else (row_text or "")),
                                     period_text, num, tol, claim_basis)
        closest = _syn_candidate(_item, num, tol) if _item is not None else (cands[0] if cands else None)
        return _syn_diag(code, path, "L4", msg, hint={"candidates": cands, "closest": closest, **extra})

    want_row = _syn_canon_row(row_text)
    want_period = _syn_canon_period(period_text) if period_text else ""
    row_items = [it for it in catalog if _syn_canon_row(it.get("row_key")) == want_row]
    exact: list[dict[str, Any]] = []
    if want_period:
        exact = [it for it in row_items if _syn_canon_period(it.get("period_key")) == want_period]
    if not exact and want_period and row_items:
        return _fail("TABLE_BINDING_MISMATCH",
                     f"no catalog row for period {period_text!r} on row {row_text!r}")
    if not exact:
        if len(row_items) == 1 and not want_period:
            exact = row_items
        elif len(row_items) > 1 and not want_period:
            return _fail("TABLE_BINDING_MISMATCH",
                         f"row {row_text!r} spans multiple periods; bind period_key explicitly")
        else:
            return _fail("TABLE_BINDING_MISMATCH", f"no catalog match for row {row_text!r}",
                         _row=row_text or entry_name)
    item = exact[0]
    latest = _syn_item_latest(item)
    superseded_vals = _syn_item_superseded(item)
    item_basis = _l4_item_basis(item)
    status = str(item.get("status") or "")
    # Basis gate first: never cross accounting bases silently.
    if claim_basis != "unknown" and item_basis != "unknown" and claim_basis != item_basis:
        return _fail("BASIS_MISMATCH", f"binding asserts {claim_basis} basis but catalog row "
                     f"{item.get('row_key')!r} is {item_basis}", item,
                     claim_basis=claim_basis, item_basis=item_basis, latest_value=latest)
    unreconciled = (latest is None or item.get("grounded") is False
                    or str(item.get("decision") or "") == "NEEDS_REVIEW"
                    or status in ("UNMOTIVATED_DRIFT", "PRIOR_BASELINE_MISMATCH"))
    if claim_num is None:
        if unreconciled:
            return _fail("TABLE_BINDING_MISMATCH",
                         f"catalog row {item.get('row_key')!r} is unreconciled ({status or 'no latest'})",
                         item, _num=None, _tol=0.0, latest_value=latest)
        return None  # value resolves from catalog latest after bind passes
    eff = _l4_signed(claim_num, latest, fake_claim)
    if unreconciled:
        return _fail("TABLE_BINDING_MISMATCH",
                     f"catalog row {item.get('row_key')!r} is unreconciled ({status or 'no latest'}); alternatives stay unbound",
                     item, latest_value=latest)
    if eff is not None and _l4_close(eff, latest, claim_tol):
        # Sibling-scaled guard: raw digits of a scaled duplicate row must
        # not bind silently (scale would drop); force the scaled row via hint.
        for _sib in catalog:
            if _sib is item or _syn_canon_row(_sib.get("row_key")) != want_row:
                continue
            _sib_scale = _l4_num(_sib.get("scale_multiplier")) or 1.0
            if _sib_scale == 1.0:
                continue
            if str(_sib.get("unit_kind") or "").lower() in ("per_share", "percent", "ratio"):
                continue
            _sib_latest = _syn_item_latest(_sib)
            _sib_raw = _l4_num(_sib.get("raw_value"))
            if _sib_raw is None:
                _sib_raw = _l4_num(_sib.get("numeric_value"))
            if _sib_raw is not None and _sib_latest is not None \
                    and _l4_close(eff, _sib_raw, claim_tol) \
                    and not _l4_close(eff, _sib_latest, claim_tol):
                return _fail("SCALE_OR_UNIT_DRIFT",
                             f"bound value {eff!r} matches the unscaled digits of scaled catalog row "
                             f"{_sib.get('row_key')!r} ({_sib.get('period_key')}, "
                             f"scale_multiplier={_sib_scale!r}, latest {_sib_latest!r}); bind that scaled row explicitly",
                             _sib, latest_value=_sib_latest)
        return None
    if superseded_vals and eff is not None \
            and any(_l4_close(eff, v, claim_tol) for v in superseded_vals):
        return _fail("SUPERSEDED_RESTATEMENT",
                     f"bound value {eff!r} is the superseded figure for {item.get('row_key')!r} "
                     f"({item.get('period_key')}); latest reconciled value is {latest!r}",
                     item, latest_value=latest)
    scale = _l4_num(item.get("scale_multiplier")) or 1.0
    raw_latest = _l4_num(item.get("raw_value"))
    if raw_latest is None:
        raw_latest = _l4_num(item.get("numeric_value"))
    label_text = " ".join(str(item.get(k) or "") for k in ("row_label", "row_key"))
    unit_kind = str(item.get("unit_kind") or "").lower()
    is_ps = (scale != 1.0 and (_PER_SHARE_RE.search(label_text)
                               or unit_kind in ("per_share", "percent", "ratio", "per-share")))
    if is_ps and eff is not None and raw_latest is not None \
            and (_l4_close(eff, raw_latest, claim_tol) or _l4_close(eff, latest, claim_tol)):
        return _fail("SCALE_OR_UNIT_DRIFT",
                     f"per-share/percent/ratio row {item.get('row_key')!r} carries "
                     f"scale_multiplier={scale!r}; bound figure is unit-suspect", item, latest_value=latest)
    explicit_scale = _l4_num(binding.get("scale_multiplier"))
    if explicit_scale is None and isinstance(binding.get("scale"), str):
        from ..normalize.canonical import _l4_scale_word_mult as _swm

        explicit_scale = _swm(binding.get("scale"))
    if explicit_scale is not None and scale and not _l4_close(explicit_scale, scale) \
            and raw_latest is not None and eff is not None \
            and _l4_close(eff, raw_latest * explicit_scale, claim_tol):
        return _fail("SCALE_OR_UNIT_DRIFT",
                     f"binding applies scale {explicit_scale!r} but catalog row "
                     f"{item.get('row_key')!r} is scaled by {scale!r}", item, latest_value=latest)
    if scale != 1.0 and raw_latest is not None and eff is not None \
            and _l4_close(eff, raw_latest, claim_tol) and not _l4_close(raw_latest, latest, claim_tol):
        return _fail("SCALE_OR_UNIT_DRIFT",
                     f"bound value {eff!r} is the unscaled catalog figure; "
                     f"scale_multiplier={scale!r} (latest {latest!r})", item, latest_value=latest)
    ratio = _l4_scale_ratio(eff, latest, claim_tol) if eff is not None and latest else None
    if ratio is not None:
        return _fail("SCALE_OR_UNIT_DRIFT",
                     f"bound value {eff!r} differs from catalog latest {latest!r} by scale ratio {ratio!r}",
                     item, latest_value=latest)
    return _fail("TABLE_BINDING_MISMATCH",
                 f"bound value {eff!r} does not match catalog latest {latest!r} "
                 f"for {item.get('row_key')!r} ({item.get('period_key')})", item, latest_value=latest)

def _syn_node_content(compiled: Any, clause_spans: dict[tuple[str, str], list[str]],
                      label_grounded: dict[tuple[str, str], str],
                      grounded_texts: list[str]) -> dict[tuple[str, str], frozenset[str]]:
    """Validated content per program node: grounded clause spans + labels."""
    content: dict[tuple[str, str], set[str]] = {}

    def _add(kind: str, node_id: str, extra: list[str] | None = None) -> None:
        spans = set(clause_spans.get((kind, node_id)) or [])
        label = label_grounded.get((kind, node_id))
        if label:
            spans.add(_syn_norm_ws(label).lower()[:200])
        for extra_span in extra or []:
            spans.add(_syn_norm_ws(extra_span).lower()[:200])
        content[(kind, node_id)] = spans

    def _walk(exceptions: Any) -> None:
        for exc in exceptions or ():
            _add("exception", str(exc.exception_id))
            _walk(exc.exceptions)

    _walk(getattr(compiled, "exceptions", ()) or ())
    for basket in getattr(compiled, "baskets", ()) or ():
        cap_spans: list[str] = []
        leaves: list[dict[str, Any]] = []
        for cap in (basket.per_item_cap, basket.aggregate_cap):
            if isinstance(cap, dict):
                _syn_walk_expr(cap, "cap", leaves)
        for leaf in leaves:
            if leaf.get("kind") == "const":
                hit = next((t for t in grounded_texts
                            if _syn_const_grounded(leaf.get("value"), [t])), None)
                if hit is not None:
                    cap_spans.append(hit)
        _add("basket", str(basket.basket_id), cap_spans)
    for _kind, _nodes, _idattr in (
            ("condition", getattr(compiled, "conditions", ()) or (), "condition_id"),
            ("window", getattr(compiled, "temporal_windows", ()) or (), "window_id")):
        for _node in _nodes:
            _add(_kind, str(getattr(_node, _idattr)))
    return {key: frozenset(val) for key, val in content.items()}

def _syn_skeleton_facts(named: Any) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        for name, binding in named.items():
            spans = _syn_spans_of(binding.get("verbatim"))
            rec: dict[str, Any] = {
                "value": binding.get("value"),
                "grounded": False,
                "verbatim": spans[0] if spans else "",
                "doc_id": binding.get("doc_id"),
                "page_number": binding.get("page_number"),
                "row_key": binding.get("row_key"),
                "period_key": binding.get("period_key"),
                "basis": binding.get("basis"),
                "scale_multiplier": binding.get("scale_multiplier"),
            }
            if binding.get("depends_on") is not None:
                rec["depends_on"] = binding.get("depends_on")
            if isinstance(binding.get("derivation"), dict):
                rec["derivation"] = binding.get("derivation")
            elif isinstance(binding.get("expr"), dict):
                rec["derivation"] = {"expr": binding.get("expr")}
            facts[name] = rec
        return facts


def _syn_table_diag_for(ctx: dict[str, Any], entry_name: str, binding: Mapping[str, Any], row_text: Any, period_text: Any, path: str) -> None:
    catalog = ctx.get("catalog")
    checked_entries = ctx.get("checked_entries")
    diags = ctx.get("diags")
    facts = ctx.get("facts")
    if entry_name in checked_entries:
        return
    checked_entries.add(entry_name)
    if not catalog:
        return
    diag = _syn_table_check(entry_name, binding, row_text, period_text, catalog, path)
    if diag is not None:
        diags.append(diag)
        return
    # Bind passed: resolve a missing value from catalog latest.
    rec = facts.get(entry_name)
    if isinstance(rec, dict) and rec.get("value") is None:
        want_row = _syn_canon_row(row_text)
        want_period = _syn_canon_period(period_text) if period_text else ""
        for item in catalog:
            if _syn_canon_row(item.get("row_key")) == want_row and (
                    not want_period or _syn_canon_period(item.get("period_key")) == want_period):
                rec["value"] = _syn_typed_fill(item)
                rec["row_key"] = item.get("row_key")
                rec["period_key"] = item.get("period_key")
                break


def _syn_grounding_section(ctx: dict[str, Any]):
    _l4cv = ctx.get("_l4cv")
    clauses = ctx.get("clauses")
    compiled = ctx.get("compiled")
    diags = ctx.get("diags")
    entries = ctx.get("entries")
    facts = ctx.get("facts")
    items = ctx.get("items")
    named = ctx.get("named")
    # -- 3. grounding: exact locate + struck on every span ------------------
    grounded_spans: list[tuple[str, str | None]] = []

    def _check_span(span: str, path: str, pref_doc: Any) -> tuple[str, Any, int | None]:
        status, doc_id, page = _syn_locate_span(span, pref_doc, entries)
        if status == "miss":
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   f"verbatim does not locate exact: {span[:120]!r}"))
        elif status == "struck":
            diags.append(_syn_diag("STRUCK_VERBATIM", path, "L2",
                                   f"verbatim sits under struck-through ink: {span[:120]!r}"))
        else:
            grounded_spans.append((span, str(doc_id) if doc_id else None))
        return status, doc_id, page

    binding_grounded: dict[str, bool] = {}
    binding_clean_spans: dict[str, list[str]] = {}
    for name, binding in named.items():
        spans = _syn_spans_of(binding.get("verbatim"))
        path = f"bindings.{name}"
        if not spans:
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   "binding carries no verbatim"))
            binding_grounded[name] = False
            binding_clean_spans[name] = []
            _rec0 = facts.get(name)
            if isinstance(_rec0, dict):
                _rec0["grounded"] = False
                _rec0["doc_id"] = None
                _rec0["page_number"] = None
            continue
        ok_all = True
        clean_spans: list[str] = []
        first_hit: tuple[str, Any, int | None] | None = None
        for span in spans:
            status, doc_id, page = _check_span(span, path, binding.get("doc_id"))
            if status != "clean":
                ok_all = False
            else:
                clean_spans.append(span)
                if first_hit is None:
                    first_hit = (status, doc_id, page)
        binding_grounded[name] = ok_all
        binding_clean_spans[name] = clean_spans
        rec = facts.get(name)
        if isinstance(rec, dict):
            rec["grounded"] = bool(ok_all)
            if first_hit is not None:
                # Provenance comes from the located hit, never from the
                # proposer-supplied doc/page (which may be fabricated).
                rec["doc_id"] = first_hit[1]
                rec["page_number"] = first_hit[2]
            else:
                rec["doc_id"] = None
                rec["page_number"] = None
        # Numeric parity for prose bindings (table rows are catalog-checked).
        if ok_all and binding.get("row_key") is None and binding.get("value") is not None:
            claim_num, claim_tol = _l4cv(binding.get("value"))
            if claim_num is not None:
                span_nums = [n for span in spans for n in _syn_numbers_in_text(span)]
                if span_nums and not any(_syn_close(claim_num, n) or abs(claim_num - n) <= claim_tol
                                         for n in span_nums):
                    diags.append(_syn_diag(
                        "UNGROUNDED_VERBATIM", path, "L1",
                        f"bound value {binding.get('value')!r} does not appear in its verbatim"))
        # Currency parity: an explicit currency on the bound value must
        # appear in a clean span, not merely match its magnitude.
        if ok_all and clean_spans:
            mismatch = _syn_currency_mismatch(binding.get("value"), clean_spans)
            if mismatch is not None:
                val_cur, span_cur = mismatch
                diags.append(_syn_diag(
                    "CURRENCY_MISMATCH", path, "L1",
                    f"bound value currency {sorted(val_cur)} contradicts verbatim "
                    f"currency {sorted(span_cur)}: {binding.get('value')!r}"))

    clause_spans: dict[tuple[str, str], list[str]] = {}
    for cal in clauses:
        kind = str(cal.get("node_kind") or "clause")
        nid = str(cal.get("node_id") or "")
        spans = _syn_spans_of(cal.get("verbatim"))
        path = f"clauses.{nid}" if nid else "clauses"
        if not spans:
            diags.append(_syn_diag("UNGROUNDED_VERBATIM", path, "L1",
                                   "clause binding carries no verbatim"))
            continue
        for span in spans:
            status, _doc_id, _page = _check_span(span, path, cal.get("doc_id"))
            if status == "clean":
                clause_spans.setdefault((kind, nid), []).append(span)

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        iid = str(item.get("item_id") or item.get("id") or idx)
        item_clean: list[str] = []
        for span in _syn_spans_of(item.get("verbatim")):
            _status, _did, _pg = _check_span(span, f"items.{iid}", item.get("doc_id"))
            if _status == "clean":
                item_clean.append(span)
        item_value = item.get("value", item.get("amount"))
        mismatch = _syn_currency_mismatch(item_value, item_clean)
        if mismatch is not None:
            val_cur, span_cur = mismatch
            diags.append(_syn_diag(
                "CURRENCY_MISMATCH", f"items.{iid}", "L1",
                f"item currency {sorted(val_cur)} contradicts verbatim "
                f"currency {sorted(span_cur)}: {item_value!r}"))

    facts.pop("__clause_fallback__", None)

    # Node labels that locate exact count as clause verbatims (struck-checked).
    label_grounded: dict[tuple[str, str], str] = {}

    def _check_label(kind: str, node_id: str, label: Any) -> None:
        text = _syn_norm_ws(label)
        if len(text) < 8:
            return
        status, doc_id, page = _syn_locate_span(text, None, entries)
        if status == "clean":
            label_grounded[(kind, node_id)] = str(label)
            grounded_spans.append((str(label), str(doc_id) if doc_id else None))
        elif status == "struck":
            diags.append(_syn_diag("STRUCK_VERBATIM", f"{kind}s.{node_id}.label", "L2",
                                   f"node label sits under struck-through ink: {text[:120]!r}"))

    def _walk_labels(exceptions: Any) -> None:
        for exc in exceptions or ():
            _check_label("exception", str(exc.exception_id), exc.label)
            _walk_labels(exc.exceptions)

    _walk_labels(getattr(compiled, "exceptions", ()) or ())
    for basket in getattr(compiled, "baskets", ()) or ():
        _check_label("basket", str(basket.basket_id), basket.label)
    for cond in getattr(compiled, "conditions", ()) or ():
        _check_label("condition", str(cond.condition_id), cond.label)
    for window in getattr(compiled, "temporal_windows", ()) or ():
        _check_label("window", str(window.window_id), window.label)
    for rule in getattr(compiled, "governance_rules", ()) or ():
        verb = _syn_norm_ws(rule.verbatim)
        if len(verb) < 8:
            continue
        status, doc_id, _page = _syn_locate_span(verb, None, entries)
        if status == "clean":
            grounded_spans.append((str(rule.verbatim), str(doc_id) if doc_id else None))
        elif status == "struck":
            diags.append(_syn_diag(
                "STRUCK_VERBATIM", f"governance_rules.{rule.rule_id}.verbatim", "L2",
                f"governance verbatim sits under struck-through ink: {verb[:120]!r}"))
        else:
            diags.append(_syn_diag(
                "UNGROUNDED_VERBATIM", f"governance_rules.{rule.rule_id}.verbatim", "L1",
                f"governance verbatim not found in source passages: {verb[:120]!r}"))

    grounded_texts = [text for text, _doc in grounded_spans]
    leaves = _syn_collect_leaves(compiled)

    return (grounded_spans, clause_spans, label_grounded, binding_clean_spans, grounded_texts, leaves, binding_grounded)


def _syn_leaf_section(ctx: dict[str, Any]):
    _query_span_texts = ctx.get("_query_span_texts")
    binding_clean_spans = ctx.get("binding_clean_spans")
    compiled = ctx.get("compiled")
    cycle_seen = ctx.get("cycle_seen")
    diags = ctx.get("diags")
    grounded_texts = ctx.get("grounded_texts")
    leaves = ctx.get("leaves")
    named = ctx.get("named")
    # -- 4. leaf bindings + constants ---------------------------------------
    # Tier A registry keys leaves by REF (field/table name), never by AST
    # path: paths shift on reorder, refs are the stable provenance unit.
    current_leaves: dict[str, dict[str, Any]] = {}
    const_leaves_now: list[dict[str, Any]] = []
    _derived_names = {str(s.name) for s in (getattr(compiled, "derived_fields", ()) or ())}
    for leaf in leaves:
        if leaf["kind"] == "field":
            lname = leaf["name"]
            if lname in _derived_names and lname not in named:
                continue
            if str(lname).startswith("capital_structure_"):
                # Solver-time derived facts (Note 10 aggregates), never
                # bound from passages; exempt from binding requirement.
                continue
            if lname not in named:
                _cat0 = [dict(it) for it in (ctx.get("catalog") or []) if isinstance(it, dict)]
                diags.append(_syn_diag("UNGROUNDED_LEAF", str(leaf["path"]), "L1",
                                       f"field leaf {lname!r} has no binding",
                                       hint={"field": lname,
                                             "candidates": _syn_rank_candidates(
                                                 _cat0, lname, None, None, 0.0, "unknown")}))
            else:
                current_leaves[lname] = {
                    "value": named[lname].get("value"),
                    "spans": list(binding_clean_spans.get(lname) or []),
                    "kind": "field", "path": str(leaf["path"])}
        elif leaf["kind"] == "table":
            _cat = [it for it in (ctx.get("catalog") or []) if isinstance(it, dict) and _syn_item_latest(it) is not None]
            _want_t = re.sub(r"[^a-z0-9]+", "_", str(leaf.get("table") or "").lower()).strip("_")
            _want_r = _syn_canon_row(leaf.get("row")) if leaf.get("row") is not None else ""
            _want_c = _syn_canon_period(leaf.get("column")) if leaf.get("column") is not None else ""
            def _tmatch(it: Mapping[str, Any]) -> bool:
                if _want_r and _syn_canon_row(it.get("row_key") or it.get("row_label")) != _want_r:
                    return False
                if _want_c and _syn_canon_period(it.get("period_key") or it.get("col_header")) != _want_c:
                    return False
                if _want_t:
                    _hay = " ".join(str(it.get(k) or "") for k in ("table", "table_id", "statement_type", "scope_id", "title")).lower()
                    _hay_n = re.sub(r"[^a-z0-9]+", "_", _hay)
                    if _want_t not in _hay_n:
                        return False
                return True
            _hit = any(_tmatch(it) for it in _cat)
            if not _hit:
                diags.append(_syn_diag(
                    "UNGROUNDED_TABLE_REF", str(leaf["path"]), "L1",
                    f"table leaf {leaf.get('table')!r} (row={leaf.get('row')!r}, column={leaf.get('column')!r}) "
                    f"has no grounded row in the table catalog; bind a plain numeric field from the passage instead",
                    hint={"table": leaf.get("table"), "row": leaf.get("row"), "column": leaf.get("column")}))
        elif leaf["kind"] == "const":
            const_leaves_now.append(leaf)
            if not _syn_const_grounded(leaf.get("value"), grounded_texts + _query_span_texts):
                diags.append(_syn_diag(
                    "CONST_CHEATING", str(leaf["path"]), "L4",
                    f"constant {leaf.get('value')!r} has no grounded verbatim",
                    hint={"value": leaf.get("value")}))
    # post_cap own-item cycle pre-screen (facts passthrough also feeds the
    # evaluator screen; this keeps the diagnostic deterministic regardless).
    if not cycle_seen:
        _deps: dict[str, set[str]] = {}
        for _bn, _bb in named.items():
            _ds: set[str] = set()
            for _d in (_bb.get("depends_on") or []) if isinstance(_bb.get("depends_on"), (list, tuple)) else []:
                _ds.add(str(_d))
            _deriv = _bb.get("derivation") if isinstance(_bb.get("derivation"), dict) else None
            _dexpr = (_deriv or {}).get("expr") if _deriv else _bb.get("expr")
            if isinstance(_dexpr, dict):
                _tmp: list[dict[str, Any]] = []
                _syn_walk_expr(_dexpr, "derivation", _tmp)
                for _tl in _tmp:
                    if _tl.get("kind") == "field":
                        _ds.add(str(_tl.get("name")))
                    elif _tl.get("kind") == "table":
                        _ds.add(str(_tl.get("table")))
            _deps[_bn] = _ds
        for _basket in getattr(compiled, "baskets", ()) or ():
            if str(getattr(_basket, "cycle_mode", "")) != "post_cap":
                continue
            _cap_leaves: list[dict[str, Any]] = []
            for _cap in (_basket.per_item_cap, _basket.aggregate_cap):
                if isinstance(_cap, dict):
                    _syn_walk_expr(_cap, f"baskets.{_basket.basket_id}", _cap_leaves)
            _starts = [str(_cl.get("name") or _cl.get("table") or "")
                       for _cl in _cap_leaves if _cl.get("kind") in ("field", "table")]
            _visited: set[str] = set()
            _frontier = list(_starts)
            _hit_items = False
            while _frontier:
                _cur = _frontier.pop(0)
                if _cur in _visited:
                    continue
                _visited.add(_cur)
                for _dep in sorted(_deps.get(_cur, set())):
                    if _dep == "items":
                        _hit_items = True
                    elif _dep not in _visited:
                        _frontier.append(_dep)
            if _hit_items:
                diags.append(_syn_diag(
                    "PROGRAM_CYCLE", f"baskets.{_basket.basket_id}", "compile",
                    f"basket {_basket.basket_id!r} post_cap metric chain reaches its own items"))
                cycle_seen = True

    return (current_leaves, const_leaves_now, cycle_seen)


def _syn_table_section(ctx: dict[str, Any]):
    trace = ctx.get("trace")
    _l4cv = ctx.get("_l4cv")
    _l4num = ctx.get("_l4num")
    _query_span_texts = ctx.get("_query_span_texts")
    binding_clean_spans = ctx.get("binding_clean_spans")
    binding_grounded = ctx.get("binding_grounded")
    candidate = ctx.get("candidate")
    compiled = ctx.get("compiled")
    current_leaves = ctx.get("current_leaves")
    diags = ctx.get("diags")
    eff_as_of = ctx.get("eff_as_of")
    eff_filed = ctx.get("eff_filed")
    facts = ctx.get("facts")
    grounded_texts = ctx.get("grounded_texts")
    items = ctx.get("items")
    leaves = ctx.get("leaves")
    named = ctx.get("named")
    # -- 5. table bindings -----------------------------------------------------
    catalog = [dict(it) for it in (ctx.get("catalog") or []) if isinstance(it, dict)]
    checked_entries: set[str] = set()

    def _table_diag_for(entry_name: str, binding: Mapping[str, Any], row_text: Any, period_text: Any, path: str) -> None:
        return _syn_table_diag_for({**ctx, "checked_entries": checked_entries, "catalog": catalog}, entry_name, binding, row_text, period_text, path)

    for leaf in leaves:
        if leaf["kind"] != "table":
            continue
        row_text = leaf.get("row")
        period_text = leaf.get("column")
        matched_name: str | None = None
        matched_binding: dict[str, Any] | None = None
        for bname, binding in named.items():
            if binding.get("row_key") is not None and (
                    _syn_canon_row(binding.get("row_key")) == _syn_canon_row(row_text)
                    and (period_text in (None, "")
                         or _syn_canon_period(binding.get("period_key")) == _syn_canon_period(period_text))):
                matched_name, matched_binding = bname, binding
                break
        if matched_name is None:
            for bname, binding in named.items():
                if bname == str(leaf.get("table")) or _syn_canon_row(bname) == _syn_canon_row(row_text):
                    matched_name, matched_binding = bname, binding
                    break
        _tref = matched_name or f"{leaf.get('table')}:{row_text}|{period_text}"
        current_leaves[_tref] = {
            "value": (matched_binding or {}).get("value"),
            "spans": list(binding_clean_spans.get(matched_name) or []) if matched_name else [],
            "kind": "table", "path": str(leaf["path"])}
        if matched_binding is None:
            if catalog:
                cands = _syn_rank_candidates(catalog, str(row_text or ""), period_text, None, 0.0, "unknown")
                diags.append(_syn_diag("TABLE_BINDING_MISMATCH", str(leaf["path"]), "L4",
                                       f"table leaf row {row_text!r} has no binding",
                                       hint={"candidates": cands,
                                             "closest": cands[0] if cands else None}))
            continue
        _table_diag_for(matched_name, matched_binding, row_text, period_text, str(leaf["path"]))

    catalog_rows = {_syn_canon_row(it.get("row_key")) for it in catalog if it.get("row_key")}
    for bname, binding in named.items():
        if bname in checked_entries:
            continue
        if binding.get("row_key") is not None:
            _table_diag_for(bname, binding, binding.get("row_key"),
                            binding.get("period_key"), f"bindings.{bname}")
        elif _syn_canon_row(bname) in catalog_rows:
            # Prose-style table binds (no row_key) still hit the catalog:
            # name canon-matching a row is a table claim. A missing period
            # on a multi-period row fails with candidates, never a guess.
            _table_diag_for(bname, binding, bname, binding.get("period_key"),
                            f"bindings.{bname}")

    # -- evaluation on grounded/resolved facts (cycle + trace diagnostics) --
    public_items: list[dict[str, Any]] = []
    for item in ctx.get("catalog") or []:
        latest = _syn_item_latest(item)
        if latest is None:
            continue
        public_items.append({
            "row_key": item.get("row_key"),
            "period_key": item.get("period_key"),
            "scaled_value": latest,
            "numeric_value": latest,
            "raw_value": item.get("raw_value"),
            "verbatim": item.get("verbatim"),
            "doc_id": item.get("doc_id"),
            "page_number": item.get("page_number"),
        })
    try:
        from ..program import ProgramCycleError as _PCE
        from ..program import evaluate_program as _eval_prog

        _derived_specs = candidate.get("derived_specs")
        trace = _eval_prog(
            compiled, facts,
            tables_reconciliation={"items": public_items} if public_items else None,
            items=items or None,
            derived_specs=list(_derived_specs) if isinstance(_derived_specs, (list, tuple)) else None,
            valid_as_of=eff_as_of if isinstance(eff_as_of, str) else None,
            filed_as_of=eff_filed if isinstance(eff_filed, str) else None,
        )
    except _PCE as exc:
        cycle_seen = True
        diags.append(_syn_diag("PROGRAM_CYCLE", "", "compile", str(exc)[:300]))
    except Exception as exc:
        code = "PROGRAM_CYCLE" if "cycle" in str(exc).lower() and "PROGRAM_CYCLE" in str(exc) \
            else "SCHEMA_ERROR"
        if code == "PROGRAM_CYCLE":
            cycle_seen = True
        diags.append(_syn_diag(code, "", "compile", str(exc)[:300],
                               kind=str(getattr(exc, "code", "") or code)))
    if trace is not None:
        try:
            payload = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
        except Exception:
            payload = {}
        for entry in payload.get("errors") or []:
            if not isinstance(entry, dict):
                continue
            ecode = str(entry.get("code") or "TRACE_ERROR")
            # A compiled RuleProgram is reusable over future items; no items
            # supplied at synthesis time is valid for cap-binding / stacking.
            if ecode == "MISSING_ITEMS" and not items:
                continue
            node_id = str(entry.get("node_id") or "")
            diags.append(_syn_diag(ecode, node_id, "L4", str(entry.get("reason") or "")[:300]))

    # -- 5b. vacuity gate (structural only) -------------------------------------
    # Counts over the compiled AST, resolved facts, and the table catalog:
    # len(facts), len(baskets), len(exceptions), reachable refs, leaf kinds.
    # A shell that compiles to a trace but binds nothing, references no
    # basket, or bounds nothing numerically is dead structure, not a program.
    return (public_items, trace)


def _syn_vacuity_section(ctx: dict[str, Any]) -> None:
    _l4cv = ctx.get("_l4cv")
    _l4num = ctx.get("_l4num")
    _query_span_texts = ctx.get("_query_span_texts")
    binding_clean_spans = ctx.get("binding_clean_spans")
    binding_grounded = ctx.get("binding_grounded")
    catalog = ctx.get("catalog")
    compiled = ctx.get("compiled")
    diags = ctx.get("diags")
    facts = ctx.get("facts")
    grounded_texts = ctx.get("grounded_texts")
    leaves = ctx.get("leaves")
    named = ctx.get("named")
    def _flat_exceptions(nodes: Any) -> list[Any]:
        out: list[Any] = []
        for exc in nodes or ():
            out.append(exc)
            out.extend(_flat_exceptions(getattr(exc, "exceptions", ()) or ()))
        return out

    _all_exceptions = _flat_exceptions(getattr(compiled, "exceptions", ()) or ())
    _declared_baskets = [str(b.basket_id) for b in getattr(compiled, "baskets", ()) or ()]
    _referenced_baskets = {str(e.basket_id) for e in _all_exceptions
                           if getattr(e, "basket_id", None)}
    _reachable_allow = any(str(getattr(e, "effect", "") or "") == "ALLOW"
                           for e in _all_exceptions)
    _date_re = re.compile(r"\d{4}-\d{2}-\d{2}")

    def _rec_is_bound(rec: Any) -> bool:
        if not isinstance(rec, dict):
            return False
        if rec.get("row_key") is not None or rec.get("period_key") is not None:
            return True
        val = rec.get("value")
        if isinstance(val, bool):
            return False
        if isinstance(val, (int, float)):
            return True
        if _l4cv(val)[0] is not None:
            return True
        return bool(_date_re.fullmatch(str(val or "").strip()))

    def _leaf_is_active(leaf: Mapping[str, Any]) -> bool:
        kind = leaf.get("kind")
        if kind == "field":
            name = str(leaf.get("name") or "")
            if not (binding_clean_spans.get(name) or []):
                return False
            return _rec_is_bound(facts.get(name))
        if kind == "table":
            want_row = _syn_canon_row(leaf.get("row"))
            for rec in facts.values():
                if isinstance(rec, dict) and rec.get("grounded") \
                        and _syn_canon_row(rec.get("row_key")) == want_row \
                        and _rec_is_bound(rec):
                    return True
            return False
        if kind == "const":
            return _l4cv(leaf.get("value"))[0] is not None \
                and _syn_const_grounded(leaf.get("value"), grounded_texts + _query_span_texts)
        return False

    # Active bound = a basket cap or a condition leaf only. A threshold
    # tree alone (answer arithmetic over leaves) bounds nothing the
    # evaluator can execute, so it never counts here.
    _capcond_leaves: list[dict[str, Any]] = []
    for _bk in getattr(compiled, "baskets", ()) or ():
        for _cap in (_bk.per_item_cap, _bk.aggregate_cap):
            if isinstance(_cap, dict):
                _syn_walk_expr(_cap, f"baskets.{_bk.basket_id}", _capcond_leaves)
    for _cd in getattr(compiled, "conditions", ()) or ():
        if isinstance(_cd.expr, dict):
            _syn_walk_expr(_cd.expr, f"conditions.{_cd.condition_id}.expr", _capcond_leaves)
    _active_numeric = any(_leaf_is_active(leaf) for leaf in _capcond_leaves)
    _solver_shaped = bool(leaves) or bool(_declared_baskets) \
        or bool(getattr(compiled, "conditions", ()) or ()) or bool(_all_exceptions)
    _query_text = str(ctx.get("query") or "")
    _query_solver = any(ch.isdigit() for ch in _query_text) \
        or "%" in _query_text or "$" in _query_text
    _bound_count = sum(1 for rec in facts.values() if _rec_is_bound(rec))
    _first_field_leaf = next((str(l.get("name")) for l in leaves
                              if l.get("kind") == "field" and l.get("name")), "")
    _empty_cands = _syn_rank_candidates(
        catalog, _first_field_leaf or _query_text, None, None, 0.0, "unknown", limit=2) \
        if catalog else []
    _gov_rules = getattr(compiled, "governance_rules", ()) or ()
    _has_grounded_gov = (
        bool(_gov_rules)
        and all(len(_syn_norm_ws(getattr(r, "verbatim", ""))) >= 8 for r in _gov_rules)
        and not any(str(d.get("path") or "").startswith("governance_rules.") for d in diags))
    _derived_specs_prog = getattr(compiled, "derived_fields", ()) or ()
    _derived_leaves: list[dict[str, Any]] = []
    for _ds in _derived_specs_prog:
        if isinstance(_ds.expr, dict):
            _syn_walk_expr(_ds.expr, f"derived_fields.{_ds.name}.expr", _derived_leaves)
    _has_grounded_derived = bool(_derived_specs_prog) and any(
        _leaf_is_active(lf) for lf in _derived_leaves)
    _derived_names_vac = {str(s.name) for s in _derived_specs_prog}
    if _has_grounded_derived and any(
            lf.get("kind") == "field" and str(lf.get("name") or "") in _derived_names_vac
            for lf in _capcond_leaves):
        _active_numeric = True
    if not facts and not _has_grounded_gov:
        diags.append(_syn_diag(
            "EMPTY_PROGRAM", "bindings", "compile",
            "candidate binds no facts (facts is empty); bind a grounded "
            "numeric, date, or table fact for every leaf",
            hint={"bound_fact_count": 0, "fact_names": [], "candidates": _empty_cands}))
    elif _bound_count == 0 and (_solver_shaped or _query_solver) \
            and not _has_grounded_gov and not _has_grounded_derived:
        diags.append(_syn_diag(
            "EMPTY_PROGRAM", "bindings", "compile",
            "candidate binds zero numeric, date, or table facts; string-only "
            "values cannot execute a solver program",
            hint={"bound_fact_count": 0, "fact_names": sorted(facts),
                  "candidates": _empty_cands}))
    if _declared_baskets and not (set(_declared_baskets) & _referenced_baskets):
        for _bid in _declared_baskets:
            diags.append(_syn_diag(
                "ORPHAN_BASKET", f"baskets.{_bid}", "compile",
                f"declared basket {_bid!r} is referenced by no exception; "
                f"every declared basket must be reachable from an exception",
                hint={"basket_id": _bid,
                      "referenced_basket_ids": sorted(_referenced_baskets)}))
    _base_rule = str(getattr(compiled, "base_rule", "") or "")
    _empty_shell = not _all_exceptions and not _declared_baskets
    if (_base_rule == "DENY" or _solver_shaped or _query_solver or _empty_shell) \
            and not _reachable_allow and not _active_numeric and not _has_grounded_gov:
        diags.append(_syn_diag(
            "NON_EXECUTABLE_SOLVER_PROGRAM", "program", "compile",
            "program has no reachable ALLOW exception and no active numeric "
            "bound in any basket cap, condition, or threshold tree; "
            "an empty exception/basket shell cannot be solved",
            hint={"base_rule": _base_rule,
                  "exception_count": len(_all_exceptions),
                  "basket_count": len(_declared_baskets),
                  "bound_fact_count": _bound_count}))
    if catalog and named:
        for _bname, _binding in named.items():
            if _binding.get("row_key") is not None \
                    or _binding.get("period_key") is not None:
                continue
            if not binding_grounded.get(_bname):
                continue
            _spans = binding_clean_spans.get(_bname) or []
            if not _spans:
                continue
            _claim_num, _claim_tol = _l4cv(_binding.get("value"))
            if _claim_num is None or _date_re.fullmatch(str(_binding.get("value") or "").strip()):
                continue
            _span_text = _syn_norm_ws(" ".join(_spans)).lower()
            _hits: list[dict[str, Any]] = []
            for _item in catalog:
                _scale = _l4num(_item.get("scale_multiplier"))
                if _scale is None or _scale == 1.0:
                    continue
                if str(_item.get("unit_kind") or "").lower() in ("per_share", "percent", "ratio"):
                    continue
                _latest = _syn_item_latest(_item)
                if _latest is None or _syn_close(_claim_num, _latest) \
                        or abs(_claim_num - _latest) <= _claim_tol:
                    continue
                _raw = _l4num(_item.get("raw_value"))
                if _raw is None:
                    _raw = _l4num(_item.get("numeric_value"))
                if _raw is None or not (_syn_close(_claim_num, _raw)
                                        or abs(_claim_num - _raw) <= _claim_tol):
                    continue
                _labels = {_syn_norm_ws(_item.get("row_key") or "").lower(),
                           _syn_canon_row(_item.get("row_key")),
                           _syn_norm_ws(_item.get("row_label") or "").lower()}
                _cat_verb = _syn_norm_ws(_item.get("verbatim") or "").lower()
                # Bare-number quotes carry no label: the binding name itself
                # naming the row (token overlap, plural-tolerant) also binds.
                _name_toks = set(re.findall(r"[a-z0-9]+", str(_bname or "").lower()))
                _row_toks = set(re.findall(r"[a-z0-9]+", str(_item.get("row_key") or "").lower()))
                _name_hit = any(t == u or t + "s" == u or u + "s" == t
                                for t in _name_toks for u in _row_toks)
                if any(lbl and lbl in _span_text for lbl in _labels) \
                        or (_cat_verb and _cat_verb in _span_text) or _name_hit:
                    _hits.append(_item)
            if _hits:
                _hits.sort(key=lambda it: str(it.get("period_key") or ""), reverse=True)
                _hit = _hits[0]
                diags.append(_syn_diag(
                    "UNSCALED_TABLE_PROSE_BIND", f"bindings.{_bname}", "L4",
                    f"prose-bound value {_binding.get('value')!r} is the unscaled "
                    f"catalog figure; bind through catalog row "
                    f"{_hit.get('row_key')!r} ({_hit.get('period_key')}) at its "
                    f"scaled latest value instead",
                    hint={"row_key": _hit.get("row_key"),
                          "period_key": _hit.get("period_key"),
                          "latest_value": _syn_item_latest(_hit),
                          "scale_multiplier": _hit.get("scale_multiplier")}))

    return None




def _syn_verify_round(candidate: dict[str, Any], ctx: dict[str, Any],
                      entries: list[tuple[str, Any, str]], registry: _SynRegistry,
                      eff_as_of: str | None, eff_filed: Any) -> tuple[
        list[dict[str, Any]], Any, dict[str, Any], list[Any], Any, Any, Any]:
    """Run one $0 compiler pass.

    Returns (diags, compiled, facts, items, trace, tables_reconciliation,
    derived_specs) — the last two are the solver context the trace
    evaluated with, surfaced on the envelope for downstream solvers.
    """
    from ..normalize.canonical import _l4_claim_value as _l4cv
    from ..normalize.canonical import _l4_num as _l4num

    _cand_derived = candidate.get("derived_specs")
    _derived_norm = list(_cand_derived) \
        if isinstance(_cand_derived, (list, tuple)) else None
    diags: list[dict[str, Any]] = []
    _query_span_texts = [str(ctx.get("query") or "")] if ctx.get("query") else []
    named, clauses = _syn_norm_bindings(candidate.get("bindings") or {})
    raw_program = candidate.get("rule_program")
    items_raw = candidate.get("items") or []
    items: list[Any] = []
    if isinstance(items_raw, (list, tuple)):
        items = [dict(x) if isinstance(x, dict) else {"value": x} for x in items_raw]
    elif isinstance(items_raw, dict):
        items = []
        for key, val in items_raw.items():
            if isinstance(val, dict):
                row = dict(val)
                row.setdefault("item_id", str(key))
                items.append(row)
    elif items_raw:
        diags.append(_syn_diag("SCHEMA_ERROR", "items", "compile",
                               f"items must be a list of records, got {type(items_raw).__name__}"))
        items = []

    def _skeleton_facts() -> dict[str, Any]:
        return _syn_skeleton_facts(named)

    # -- 1. schema + AST compilation -------------------------------------
    if not isinstance(raw_program, dict):
        diags.append(_syn_diag("SCHEMA_ERROR", "rule_program", "compile",
                               "candidate rule_program must be a JSON object"))
        return diags, None, _skeleton_facts(), items, None, None, _derived_norm
    # Stacking hint: stamp only when disregard/first-incurred wording is
    # grounded in the dossier/entry text; silent passages get no hint
    # (downstream stacking_sensitivity then surfaces the spread).
    from .cegis import _syn_stamp_stacking_hint
    raw_program = _syn_stamp_stacking_hint(candidate, raw_program, named, entries, _syn_spans_of)
    compiled: Any = None
    try:
        from ..program import compile_rule_program as _compile_rp

        compiled = _compile_rp(raw_program)
    except Exception as exc:
        diags.append(_syn_diag("SCHEMA_ERROR", "rule_program", "compile", str(exc)[:300],
                               kind=str(getattr(exc, "code", "") or "RULE_UNDERSPECIFIED")))
        return diags, None, _skeleton_facts(), items, None, None, _derived_norm

    # -- tentative facts for evaluation (grounding re-checks below) ----------
    facts: dict[str, Any] = {}
    for name, binding in named.items():
        spans = _syn_spans_of(binding.get("verbatim"))
        rec: dict[str, Any] = {
            "value": binding.get("value"),
            "grounded": bool(spans),
            "verbatim": spans[0] if spans else (str(binding.get("value")) if binding.get("value") is not None else ""),
            "doc_id": binding.get("doc_id"),
            "page_number": binding.get("page_number"),
            "row_key": binding.get("row_key"),
            "period_key": binding.get("period_key"),
            "basis": binding.get("basis"),
            "scale_multiplier": binding.get("scale_multiplier"),
            "scale": binding.get("scale"),
        }
        # Derivation passthrough: the evaluator cycle screen reads
        # depends_on / derivation.expr off fact records directly.
        if binding.get("depends_on") is not None:
            rec["depends_on"] = binding.get("depends_on")
        if isinstance(binding.get("derivation"), dict):
            rec["derivation"] = binding.get("derivation")
        elif isinstance(binding.get("expr"), dict):
            rec["derivation"] = {"expr": binding.get("expr")}
        facts[name] = rec
    for cal in clauses:
        cspans = _syn_spans_of(cal.get("verbatim"))
        if cspans:
            facts.setdefault("__clause_fallback__", {
                "value": cspans[0], "grounded": True, "verbatim": cspans[0]})

    # Evaluation runs after grounding + catalog resolution below, on the
    # resolved facts (located provenance, catalog-filled values).
    cycle_seen = False
    trace: Any = None

    _vctx: dict[str, Any] = {
        "candidate": candidate, "ctx": ctx, "entries": entries, "registry": registry,
        "eff_as_of": eff_as_of, "eff_filed": eff_filed, "diags": diags, "named": named,
        "clauses": clauses, "compiled": compiled, "facts": facts, "items": items,
        "_query_span_texts": _query_span_texts, "_l4cv": _l4cv, "_l4num": _l4num, "trace": trace,
        "catalog": ctx.get("catalog"), "query": ctx.get("query"),
    }
    grounded_spans, clause_spans, label_grounded, binding_clean_spans, grounded_texts, leaves, binding_grounded = _syn_grounding_section(_vctx)
    _vctx.update({"grounded_spans": grounded_spans, "clause_spans": clause_spans,
                "label_grounded": label_grounded, "binding_clean_spans": binding_clean_spans,
                "grounded_texts": grounded_texts, "leaves": leaves, "binding_grounded": binding_grounded})

    current_leaves, const_leaves_now, cycle_seen = _syn_leaf_section(_vctx)
    _vctx.update({"current_leaves": current_leaves, "const_leaves_now": const_leaves_now,
                "cycle_seen": cycle_seen})

    public_items, trace = _syn_table_section(_vctx)
    _syn_vacuity_section(_vctx)
    if compiled is not None and not any(
            d.get("code") in ("SCHEMA_ERROR", "PROGRAM_CYCLE") for d in diags):
        from .cegis import run_cegis_checks as _run_cegis

        diags.extend(_run_cegis(compiled, facts, named, clause_spans, entries, _syn_locate_span))

    # -- 6. completeness: must-include overrides + anti-cheat registry ----------
    grounded_norm = [_syn_norm_ws(t).lower() for t, _doc in grounded_spans]

    def _override_covered(ov: Mapping[str, Any]) -> bool:
        verb_norm = _syn_norm_ws(ov.get("verbatim") or "").lower()
        if verb_norm and len(verb_norm) >= 12:
            for span_norm in grounded_norm:
                # Forward containment always counts; reverse containment
                # needs a clause-grade span (>=40 chars) so short generic
                # labels cannot cover an active override by accident.
                if verb_norm in span_norm:
                    return True
                if len(span_norm) >= 40 and span_norm in verb_norm:
                    return True
        try:
            from ..normalize.canonical import _section_cores as _cores
            from ..normalize.canonical import _sec_match as _smatch
        except Exception:
            return False
        target = str(ov.get("target_section_id") or "")
        if not target:
            return False
        src_doc = str(ov.get("source_doc_id") or "")
        for text, doc_id in grounded_spans:
            if src_doc and doc_id == src_doc and _smatch(target, _cores(text)):
                return True
        return False

    for ov in registry.must_include:
        if not _override_covered(ov):
            diags.append(_syn_diag(
                "OMITTED_DOCUMENT_CLAUSE", f"overrides.{ov.get('override_id')}", "L2",
                f"active override targeting {ov.get('target_section_id')!r} from "
                f"{ov.get('source_doc_id')!r} is not covered by any grounded binding",
                override_id=ov.get("override_id"),
                hint={"override_id": ov.get("override_id"),
                      "target_section_id": ov.get("target_section_id"),
                      "source_doc_id": ov.get("source_doc_id"),
                      "verbatim": str(ov.get("verbatim") or "")[:200]}))

    current_nodes = _syn_node_content(compiled, clause_spans, label_grounded, grounded_texts)
    current_contents = set(current_nodes.values())
    for (kind, nid), stored in list(registry.nodes.items()):
        path = f"{kind}s.{nid}"
        if (kind, nid) in current_nodes:
            if stored and not current_nodes[(kind, nid)]:
                diags.append(_syn_diag(
                    "OMITTED_DOCUMENT_CLAUSE", path, "L2",
                    f"validated {kind} {nid!r} was emptied (grounded content removed)"))
            continue
        if stored and stored in current_contents:
            continue  # renamed with content preserved
        diags.append(_syn_diag(
            "OMITTED_DOCUMENT_CLAUSE", path, "L2",
            f"validated {kind} {nid!r} disappeared from the program"))
    for (kind, nid), content in current_nodes.items():
        if content:
            registry.nodes[(kind, nid)] = content
    # F2 ref-keyed check (Tier A): a previously grounded leaf ref that
    # vanishes, or is replaced by a const carrying its old value, fires
    # even when the const text happens to ground elsewhere (history wins).
    _const_values_now: list[tuple[Any, str]] = [
        (cl.get("value"), str(cl.get("path"))) for cl in const_leaves_now]
    for _ref, _stored in list(registry.leaves.items()):
        if _ref in current_leaves:
            continue
        # Rename preservation (mirrors the node content skip): the ref
        # key changed but its grounded spans survive under a NEW ref,
        # so provenance is intact. A span surviving only under an
        # already-registered sibling leaf does NOT skip: that masks a
        # dropped+const-replaced ref sharing the same long span.
        # (Rename onto a previously-registered ref fails closed here.)
        # True vanish and value-matched const replacement still fire.
        _stored_spans = {_syn_norm_ws(s).lower() for s in (_stored.get("spans") or [])}
        if _stored_spans and any(
                _cl_ref not in registry.leaves
                and _stored_spans & {_syn_norm_ws(s).lower() for s in (_cl.get("spans") or [])}
                for _cl_ref, _cl in current_leaves.items()):
            continue
        _stored_value = _stored.get("value")
        _stored_num, _stored_tol = _l4cv(_stored_value)
        _replaced_path: str | None = None
        for _cval, _cpath in _const_values_now:
            if _stored_value is not None and _cval == _stored_value:
                _replaced_path = _cpath
                break
            _cnum, _ctol = _l4cv(_cval)
            if _stored_num is not None and _cnum is not None and _syn_close(_stored_num, _cnum):
                _replaced_path = _cpath
                break
            if isinstance(_cval, str) and isinstance(_stored_value, str) \
                    and _syn_norm_ws(_cval).lower() == _syn_norm_ws(_stored_value).lower():
                _replaced_path = _cpath
                break
        if _replaced_path is not None:
            diags.append(_syn_diag(
                "UNGROUNDED_CONST", _replaced_path, "L4",
                f"grounded leaf {_ref!r} was replaced by an ungrounded-history const",
                hint={"ref": _ref, "previous_value": _stored.get("value")}))
        else:
            diags.append(_syn_diag(
                "OMITTED_DOCUMENT_CLAUSE", f"bindings.{_ref}", "L2",
                f"previously grounded leaf {_ref!r} vanished from the program",
                hint={"ref": _ref}))
    for _ref, _linfo in current_leaves.items():
        if _linfo.get("spans"):
            registry.leaves[_ref] = {
                "value": _linfo.get("value"),
                "spans": list(_linfo.get("spans") or []),
                "kind": _linfo.get("kind"),
                "path": _linfo.get("path"),
            }

    # Dedupe identical (code, path) keeping the first (richest) diagnostic.
    seen_keys: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for diag in diags:
        key = (str(diag.get("code")), str(diag.get("path")))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(diag)
    _tables_rec = {"items": public_items} if public_items else None
    return deduped, compiled, facts, items, trace, _tables_rec, _derived_norm


def _coerce_and_compile(
    docs: Any,
    query: str,
    *,
    dossier: Any = None,
    as_of: str | None = None,
    filed_as_of: Any = None,
    proposer_fn: Any = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_cost_usd: float | None = DEFAULT_MAX_COST_USD,
    model: str | None = None,
    escalate_model: str | None = None,
) -> SynthesizedProgram:
    """Coerce proposer JSON and verify-compile a RuleProgram at $0.

    ``docs``: Document/mapping/sequence/CorpusGraph (grounding runs against
    it). ``dossier`` supplies catalog/overrides/sections/text (built via
    ``build_dossier`` when None; missing keys logged in ``meta``).
    ``proposer_fn(system, user, schema_hint)`` returns a bare candidate
    ``{"rule_program", "bindings", "items"?}`` (``program``/``facts``
    aliases accepted), an envelope ``{"candidate", "cost_usd"}``, or JSON
    text; None uses the lazy ``lm.chat`` tier (fails closed without a key).
    At most ``max_rounds`` calls (default 4), spend checked against
    ``max_cost_usd`` (default 1.0) before each. With ``escalate_model``,
    rounds 3+ run on it with a fresh registry (full dossier, not a patch).
    Aborts fail-closed on fingerprint repeat, two-round plateau, or cost cap.
    """
    try:
        rounds_cap = int(max_rounds)
    except Exception:
        rounds_cap = DEFAULT_MAX_ROUNDS
    rounds_cap = max(0, rounds_cap)
    try:
        cost_cap = float(max_cost_usd) if max_cost_usd is not None else None
    except Exception:
        cost_cap = DEFAULT_MAX_COST_USD
    question = str(query or "")
    meta: dict[str, Any] = {"abort_reason": None, "escalate_model": escalate_model,
                            "round_models": []}
    try:
        entries = _syn_entries(docs)
    except Exception as exc:
        diag = _syn_diag("SCHEMA_ERROR", "docs", "compile", str(exc)[:300])
        return SynthesizedProgram(
            program=None, facts={}, items=[], trace=None, rounds=0,
            diagnostics_history=[[diag]], cost_usd=0.0,
            status="COMPILE_FAILED", meta={**meta, "abort_reason": "invalid_docs"})
    eff_as_of = as_of
    ctx = _syn_context(docs, entries, dossier, question, eff_as_of, filed_as_of)
    if eff_as_of is None:
        eff_as_of = ctx.get("dossier_as_of")
    meta["dossier_missing_keys"] = list(ctx.get("missing") or [])
    registry = _SynRegistry(_syn_must_include(ctx, entries, eff_as_of))

    history: list[list[dict[str, Any]]] = []
    cost_total = 0.0
    rounds_done = 0
    prev_fp: frozenset | None = None
    prev_diags: list[dict[str, Any]] = []
    last_candidate: dict[str, Any] | None = None
    last_facts: dict[str, Any] = {}
    last_items: list[Any] = []
    last_compiled = last_trace = last_tables = last_derived = None
    best_count: int | None = None
    stall = 0
    abort_reason: str | None = None
    chat_turns: list[dict[str, str]] = []

    def _guard(round_diags: list[dict[str, Any]]) -> str | None:
        nonlocal prev_fp, best_count, stall
        fp = _syn_fingerprint(round_diags)
        if fp == prev_fp:
            return "fingerprint_repeat"
        prev_fp = fp
        if best_count is None:
            best_count = len(round_diags)
        elif len(round_diags) < best_count:
            best_count, stall = len(round_diags), 0
        else:
            stall += 1
            if stall >= 2:
                return "plateau"
        return None

    for round_no in range(1, rounds_cap + 1):
        if cost_cap is not None and cost_total >= cost_cap:
            history.append([_syn_diag("COST_CAP_EXCEEDED", "cost", "compile",
                                      f"cost_usd {cost_total} reached cap {cost_cap} before round {round_no}")])
            abort_reason = "cost_cap"
            break
        round_model = model
        _escalating_fresh = False
        if escalate_model and round_no >= 3 \
                and (cost_cap is None or cost_total < cost_cap):
            round_model = escalate_model
            if round_no == 3 and escalate_model != model:
                # Fresh-start on escalation: clear cheap-tier registry, keep
                # must-include seed, give the stronger tier the full dossier.
                registry.nodes.clear()
                registry.leaves.clear()
                prev_fp = None
                stall = 0
                best_count = None
                _escalating_fresh = True
        if round_no == 1 or last_candidate is None or _escalating_fresh:
            chat_turns = []
            _prior_note = ""
            if _escalating_fresh and prev_diags:
                _codes_brief = sorted({str(d.get("code") or "") for d in prev_diags if d.get("code")})
                _prior_note = (
                    f"Prior cheap-tier attempt failed with diagnostics: {_codes_brief}. "
                    "Build a clean, grounded candidate from scratch.\n\n"
                )
            user = (f"Question: {question}\n\nAs of: {eff_as_of or '-'}\n\n" + _prior_note
                    + f"DOSSIER:\n{ctx.get('text') or ''}\n\nReturn the bare candidate JSON object now.")
            live_user = user
        else:
            import json as _json

            cand_blob = _json.dumps(last_candidate, separators=(",", ":"), default=str)
            snippet_block = _syn_snippets_for(ctx, prev_diags)
            diag_txt = _syn_diag_prompt_text(prev_diags)
            snip_txt = f"Override snippets:\n{snippet_block}\n\n" if snippet_block else ""
            user = (f"Question: {question}\n\nPrevious candidate (compact): {cand_blob}\n\n"
                    f"Compiler diagnostics (fix all): {diag_txt}\n\n{snip_txt}"
                    "Return the corrected bare candidate JSON object only.")
            live_user = (f"Compiler diagnostics (fix all): {diag_txt}\n\n{snip_txt}"
                         "Return the corrected bare candidate JSON object only.")
        # Sanitized payload: inventory + dossier text/snippets only.
        _inventory = [{"doc_id": d, "role": r, "page_count": len(getattr(doc, "pages", None) or [])}
                      for d, doc, r in entries]
        prompt = {
            "system": _SYN_SYSTEM, "user": user, "live_user": live_user,
            "chat_history": list(chat_turns) if chat_turns else None,
            "schema_hint": _SYN_HINT, "question": question,
            "docs": _inventory,
            "dossier": {"text": ctx.get("text") or "", "override_snippets": ctx.get("snippets") or {},
                        "sections": list(ctx.get("sections") or [])},
            "diagnostics": prev_diags if round_no > 1 else [], "candidate": last_candidate,
            "round": round_no, "as_of": eff_as_of,
            "filed_as_of": filed_as_of if isinstance(filed_as_of, str) else None}
        meta["round_models"].append(round_model)
        prompt["model"] = round_model
        raw_out, delta, call_error = _syn_call_proposer(
            proposer_fn, _SYN_SYSTEM, user, _SYN_HINT, prompt, round_model)
        candidate, cost_add, parse_error = _syn_parse_candidate(raw_out, delta)
        cost_total = round(cost_total + float(cost_add or 0.0), 6)
        rounds_done += 1
        if call_error is not None or parse_error is not None or candidate is None:
            reason = call_error or parse_error or "proposer returned no candidate"
            diags = [_syn_diag("PROPOSER_ERROR", "proposer", "compile", reason)]
            history.append(diags)
            prev_diags = diags
            if escalate_model and round_no in (2, 3) and rounds_cap >= 3 \
                    and (cost_cap is None or cost_total < cost_cap) \
                    and (round_no == 2 or round_model == escalate_model):
                prev_fp, stall = None, 0  # escalated tier gets a fresh guard window
            abort_reason = _guard(diags)
            if abort_reason:
                break
            last_candidate = None
            chat_turns = []
            continue
        diags, compiled, facts, items, trace, tables_rec, derived_norm = \
            _syn_verify_round(candidate, ctx, entries, registry,
                              eff_as_of, filed_as_of)
        history.append(diags)
        last_candidate = candidate
        import json as _json_hist
        chat_turns.append({"role": "user", "content": live_user})
        chat_turns.append({"role": "assistant", "content": _json_hist.dumps(candidate, separators=(",", ":"), default=str)})
        last_facts = facts
        last_items = items
        last_tables = tables_rec
        last_derived = derived_norm
        if compiled is not None:
            last_compiled = compiled
        last_trace = trace
        if not diags:
            meta["abort_reason"] = None
            return SynthesizedProgram(
                program=compiled, facts=facts, items=items, trace=trace,
                rounds=rounds_done, diagnostics_history=history,
                cost_usd=cost_total, status="COMPILED", meta=meta,
                tables_reconciliation=tables_rec, derived_specs=derived_norm)
        prev_diags = diags
        if escalate_model and round_no == 2 and rounds_cap >= 3 \
                and (cost_cap is None or cost_total < cost_cap):
            prev_fp, stall = None, 0  # escalated tier gets a fresh guard window
        abort_reason = _guard(diags)
        if abort_reason:
            break
    else:
        abort_reason = abort_reason or "max_rounds"
    meta["abort_reason"] = abort_reason
    return SynthesizedProgram(
        program=None, facts=last_facts, items=last_items, trace=None,
        rounds=rounds_done, diagnostics_history=history,
        cost_usd=cost_total, status="COMPILE_FAILED", meta=meta,
        tables_reconciliation=last_tables, derived_specs=last_derived)

def compile_from_docs(
    docs: Any,
    query: str,
    *,
    dossier: Any = None,
    as_of: str | None = None,
    filed_as_of: Any = None,
    proposer_fn: Any = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_cost_usd: float | None = DEFAULT_MAX_COST_USD,
    model: str | None = None,
    escalate_model: str | None = None,
) -> SynthesizedProgram:
    """Public name for :func:`_coerce_and_compile` (see its docstring)."""
    return _coerce_and_compile(
        docs, query, dossier=dossier, as_of=as_of, filed_as_of=filed_as_of,
        proposer_fn=proposer_fn, max_rounds=max_rounds, max_cost_usd=max_cost_usd,
        model=model, escalate_model=escalate_model)


__all__ = [
    "SYNTH_VERSION", "DEFAULT_MAX_ROUNDS", "DEFAULT_MAX_COST_USD",
    "SHARDED_MAX_ROUNDS_PER_SHARD", "SHARDED_MAX_COST_USD",
    "MAX_DIAG_PROMPT_CHARS", "SynthesizedProgram", "compile_from_docs",
    "compile_sharded_from_docs", "_coerce_and_compile",  # noqa: F822 (via __getattr__ below)
]


def __getattr__(name: str) -> Any:
    # compile_sharded_from_docs lives in .sharded (moved to keep this module
    # under the LOC ceiling); resolve lazily so either import order works.
    if name == "compile_sharded_from_docs":
        from .sharded import compile_sharded_from_docs

        return compile_sharded_from_docs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
