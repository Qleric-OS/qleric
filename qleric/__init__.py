"""qleric: grounded document extraction. Keyless core, BYOK intelligence."""
from __future__ import annotations

__all__ = [
    "query",
    "parse",
    "resolve",
    "annotate",
    "to_ir",
    "to_markdown",
    "stitch_tables",
    "table_to_json",
    "tables_to_json",
    "verify_result",
    "CompiledSchema",
    "SchemaError",
    "compile_schema",
    "load_schema",
    "query_schema",
    "build_corpus_graph",
    "expand_corpus_closure",
    "reconcile_tables",
    "reconcile_table_prose",
    "scan_comparative_drift",
    "scan_internal_breaks",
    "diff_reconciliation_formulas",
    "discover_internal_breaks",
    "select_visual_crops",
    "extract_visual_crops",
    "select_chart_crops",
    "extract_chart_tables",
    "ensure_vector_regions",
    "chart_value_field",
    "detect_strikethroughs",
    "extract_vector_regions",
    "rank_findings",
    "rank_findings_report",
    "score_finding",
    "ConfirmConfig",
    "confirm_ambiguous_findings",
    "classify_ambiguous_finding",
    "is_ambiguous_finding",
    "ambiguous_reasons",
    "triage_finding",
    "normalize_duration",
    "compile_expr",
    "evaluate",
    "evaluate_derived_fields",
    "resolve_as_of",
    "diff_corpus_versions",
    "diff_defined_terms",
    "locate_covenant_deltas",
    "build_temporal_index",
    "TemporalRule",
    "LogicError",
    "RuleProgram",
    "compile_rule_program",
    "validate_rule_program",
    "ProgramTrace",
    "ProgramCycleError",
    "evaluate_program",
    "validate_program_trace",
    "SynthesisDossier",
    "build_dossier",
    "build_synthesis_dossier",
    "snippet_for",
    "SynthesizedProgram",
    "compile_from_docs",
    "simulate_program",
    "sensitivity_sweep",
    "find_temporal_cliffs",
    "SolveError",
    "SOLVE_VERSION",
    "solve_max_capacity",
    "find_stacking_paths",
    "TIPPING_POINT_VERSION",
    "solve_tipping_point",
    "solve_tipping_points",
    "find_tipping_points",
    "GUARD_VERSION",
    "UNRESOLVED_CLAUSE_DIFF",
    "guard_program_diff",
    "diff_program_capacity",
    "DIFF_CAPACITY_VERSION",
    "diff_covenant_capacity",
    "DIFF_COVENANT_VERSION",
]


def __getattr__(name: str):
    """Lazy re-exports: `import qleric.documents` must not drag core/LM/packs.

    Ingest stays importable on stdlib + fitz alone (portable); heavy tiers
    load only when their names are touched.
    """
    if name == "query":
        from .core import query
        return query
    if name == "parse":
        from .ingest.api import parse
        return parse
    if name == "resolve":
        from .resolve import resolve
        return resolve
    if name == "annotate":
        from .highlight import annotate
        return annotate
    if name == "to_ir":
        from .ir import to_ir
        return to_ir
    if name == "to_markdown":
        from .ir import to_markdown
        return to_markdown
    if name == "stitch_tables":
        from .tables.stitch import stitch_tables
        return stitch_tables
    if name == "table_to_json":
        from .tables.hierarchy import table_to_json
        return table_to_json
    if name == "tables_to_json":
        from .tables.hierarchy import tables_to_json
        return tables_to_json
    if name == "verify_result":
        from .verify import verify_result
        return verify_result
    if name in ("CompiledSchema", "SchemaError", "compile_schema", "load_schema", "query_schema"):
        from . import schema as _schema
        return getattr(_schema, name)
    if name in ("build_corpus_graph", "expand_corpus_closure"):
        from . import corpus as _corpus
        return getattr(_corpus, name)
    if name in ("reconcile_tables", "reconcile_table_prose", "scan_comparative_drift",
                "scan_internal_breaks", "diff_reconciliation_formulas"):
        from .tables import reconcile as _tr
        return getattr(_tr, name)
    if name == "discover_internal_breaks":
        from .discover import discover_internal_breaks
        return discover_internal_breaks
    if name in ("rank_findings", "rank_findings_report", "score_finding", "RankConfig", "Finding"):
        from .discover import Finding, RankConfig, rank_findings, rank_findings_report, score_finding
        return {"rank_findings": rank_findings, "rank_findings_report": rank_findings_report,
                "score_finding": score_finding, "RankConfig": RankConfig, "Finding": Finding}[name]
    if name in ("ConfirmConfig", "confirm_ambiguous_findings", "classify_ambiguous_finding",
                "is_ambiguous_finding", "ambiguous_reasons", "triage_finding", "normalize_duration"):
        from .confirm import (ConfirmConfig, ambiguous_reasons, classify_ambiguous_finding,
                              confirm_ambiguous_findings, is_ambiguous_finding, normalize_duration,
                              triage_finding)
        return {"ConfirmConfig": ConfirmConfig, "confirm_ambiguous_findings": confirm_ambiguous_findings,
                "classify_ambiguous_finding": classify_ambiguous_finding,
                "is_ambiguous_finding": is_ambiguous_finding, "ambiguous_reasons": ambiguous_reasons,
                "triage_finding": triage_finding, "normalize_duration": normalize_duration}[name]
    if name in ("select_visual_crops", "extract_visual_crops", "select_chart_crops",
                "extract_chart_tables", "ensure_vector_regions", "chart_value_field",
                "maybe_run_chart_tables"):
        from . import visual as _vis
        return getattr(_vis, name)
    if name in ("detect_strikethroughs", "extract_vector_regions", "vector_regions_for_page",
                "find_struck_spans", "detect_struck_words", "is_struck", "is_underline"):
        from .ingest import vectors as _vec
        return getattr(_vec, name)
    if name in ("compile_expr", "evaluate", "evaluate_derived_fields"):
        from . import algebra as _alg
        return getattr(_alg, name)
    if name in ("resolve_as_of", "diff_corpus_versions", "diff_defined_terms",
                "locate_covenant_deltas", "diff_covenant_capacity",
                "DIFF_COVENANT_VERSION",
                "build_temporal_index",
                "TemporalRule", "extract_validity", "normalize_as_of", "polarity"):
        from . import temporal as _temporal
        return getattr(_temporal, name)
    if name in ("LogicError", "RuleProgram",
                "compile_rule_program", "validate_rule_program",
                "ProgramTrace", "ProgramCycleError", "evaluate_program",
                "validate_program_trace"):
        from . import program as _prog
        return getattr(_prog, name)
    if name in ("simulate_program", "sensitivity_sweep", "find_temporal_cliffs",
                "SolveError", "SOLVE_VERSION",
                "solve_max_capacity", "find_stacking_paths",
                "TIPPING_POINT_VERSION", "solve_tipping_point",
                "solve_tipping_points", "find_tipping_points",
                "GUARD_VERSION", "UNRESOLVED_CLAUSE_DIFF", "guard_program_diff",
                "diff_program_capacity", "DIFF_CAPACITY_VERSION"):
        from . import solve as _solve
        return getattr(_solve, name)
    if name in ("SynthesisDossier", "build_dossier", "build_synthesis_dossier",
                "build_precompilation_dossier", "precompile_dossier", "make_dossier",
                "snippet_for", "get_override",
                "SynthesizedProgram", "compile_from_docs"):
        from . import synth as _synth
        return getattr(_synth, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
