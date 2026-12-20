"""qleric: compile SEC filings and credit agreements into queryable financial state.

Public surface only, lazily resolved: `import qleric` drags no heavy tiers;
each name imports its canonical submodule on first touch.
"""
from __future__ import annotations

import importlib

__all__ = [
    # Parse
    "parse", "Document", "Page", "to_ir", "to_markdown",
    "stitch_tables", "table_to_json", "tables_to_json",
    # Reconcile & corpus
    "build_corpus_graph", "expand_corpus_closure", "extract_table_claims",
    "reconcile_tables", "scan_comparative_drift",
    "diff_reconciliation_formulas",
    "extract_validity",
    "diff_defined_terms", "locate_covenant_deltas",
    "diff_covenant_capacity", "propagate_filing", "normalize_verdict",
    # Synthesize & IR
    "compile_rule_program", "evaluate_program", "validate_program_trace",
    "AssumptionSpec", "apply_assumptions", "bind_state_facts",
    "build_dossier", "compile_from_docs",
    "render_redline", "render_amendment_redline",
    # Solve
    "simulate_program", "sensitivity_sweep", "find_temporal_cliffs",
    "solve_tipping_point", "solve_drawn_tipping_point", "solve_max_capacity",
    "find_stacking_paths", "solve_pro_forma_capacity", "solve_optimal_path",
    "solve_interpretation_spread", "solve_multi_instrument_stack",
    "solve_consent_requirements", "solve_lme_path", "solve_minimal_amendment",
    "SAFE_AUTO_BIND_FIELDS", "capital_structure_summary",
    "guard_program_diff", "diff_program_capacity",
    # Persistent state
    "IssuerState", "load_state", "save_state", "verify_state_pins",
    # Table identity
    "classify_table", "classify_tables",
    # Surface (1-verb front door + internal orchestration)
    "solve_docs", "compile_docs", "diff_state", "stress_state",
]

_LAZY: dict[str, str] = {
    "parse": ".ingest.api",
    "Document": ".ingest.types",
    "Page": ".ingest.types",
    "to_ir": ".ir",
    "to_markdown": ".ir",
    "stitch_tables": ".tables.stitch",
    "table_to_json": ".tables.hierarchy",
    "tables_to_json": ".tables.hierarchy",
    "build_corpus_graph": ".corpus",
    "expand_corpus_closure": ".corpus",
    "extract_table_claims": ".tables.claims",
    "reconcile_tables": ".tables.drift",
    "scan_comparative_drift": ".tables.drift",
    "diff_reconciliation_formulas": ".tables.formulas",
    "extract_validity": ".temporal",
    "diff_defined_terms": ".diff",
    "locate_covenant_deltas": ".diff",
    "diff_covenant_capacity": ".diff",
    "propagate_filing": ".diff",
    "normalize_verdict": ".diff",
    "compile_rule_program": ".program",
    "evaluate_program": ".program",
    "validate_program_trace": ".program",
    "AssumptionSpec": ".program",
    "apply_assumptions": ".program",
    "bind_state_facts": ".program",
    "build_dossier": ".synth",
    "compile_from_docs": ".synth",
    "render_redline": ".synth.redline",
    "render_amendment_redline": ".synth.redline",
    "simulate_program": ".solve",
    "sensitivity_sweep": ".solve",
    "find_temporal_cliffs": ".solve",
    "solve_tipping_point": ".solve",
    "solve_drawn_tipping_point": ".solve",
    "solve_max_capacity": ".solve",
    "find_stacking_paths": ".solve",
    "solve_pro_forma_capacity": ".solve",
    "solve_optimal_path": ".solve",
    "solve_interpretation_spread": ".solve",
    "solve_multi_instrument_stack": ".solve",
    "solve_consent_requirements": ".solve",
    "solve_lme_path": ".solve",
    "SAFE_AUTO_BIND_FIELDS": ".solve",
    "capital_structure_summary": ".solve",
    "solve_minimal_amendment": ".solve",
    "guard_program_diff": ".diff",
    "diff_program_capacity": ".diff",
    "IssuerState": ".state",
    "load_state": ".state",
    "save_state": ".state",
    "verify_state_pins": ".state",
    "classify_table": ".identity",
    "classify_tables": ".identity",
    "solve_docs": ".surface",
    "compile_docs": ".surface",
    "diff_state": ".surface",
    "stress_state": ".surface",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)
