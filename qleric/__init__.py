"""qleric: grounded document extraction. Keyless core, BYOK intelligence."""
from __future__ import annotations

__all__ = [
    "query",
    "parse",
    "annotate",
    "to_ir",
    "to_markdown",
    "stitch_tables",
    "table_to_json",
    "tables_to_json",
    "verify_result",
    "export_proof",
    "verify_proof",
    "CompiledSchema",
    "SchemaError",
    "compile_schema",
    "load_schema",
    "query_schema",
    "build_corpus_graph",
    "expand_corpus_closure",
    "reconcile_tables",
    "reconcile_table_prose",
    "corpus_digest",
    "export_corpus_proof",
    "verify_corpus_proof",
    "select_visual_crops",
    "extract_visual_crops",
    "select_chart_crops",
    "extract_chart_tables",
    "ensure_vector_regions",
    "chart_value_field",
    "detect_strikethroughs",
    "extract_vector_regions",
    "localize_sum_eq",
    "localize_violations",
    "rank_suspects",
    "heal_field_result",
    "heal_table_prose_result",
    "maybe_heal_result",
    "verify_repair_trace",
    "parse_heal_number",
    "compile_expr",
    "evaluate",
    "evaluate_derived_fields",
    "replay_derivation",
    "resolve_as_of",
    "diff_corpus_versions",
    "build_temporal_index",
    "TemporalRule",
    "compile_from_corrections",
    "certify_external",
    "PredicateSpec",
    "PredicateError",
    "compile_predicate",
    "validate_predicate",
    "LogicError",
    "RuleProgram",
    "compile_rule_program",
    "validate_rule_program",
    "ProgramTrace",
    "ProgramCycleError",
    "evaluate_program",
    "replay_program_trace",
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
    if name == "export_proof":
        from .verify import export_proof
        return export_proof
    if name == "verify_proof":
        from .verify import verify_proof
        return verify_proof
    if name in ("CompiledSchema", "SchemaError", "compile_schema", "load_schema", "query_schema"):
        from . import schema as _schema
        return getattr(_schema, name)
    if name in ("build_corpus_graph", "expand_corpus_closure"):
        from . import corpus as _corpus
        return getattr(_corpus, name)
    if name in ("reconcile_tables", "reconcile_table_prose"):
        from .tables import reconcile as _tr
        return getattr(_tr, name)
    if name in ("corpus_digest", "export_corpus_proof", "verify_corpus_proof"):
        from .verify import corpus_proof as _cp
        return getattr(_cp, name)
    if name in ("select_visual_crops", "extract_visual_crops", "select_chart_crops",
                "extract_chart_tables", "ensure_vector_regions", "chart_value_field",
                "maybe_run_chart_tables"):
        from . import visual as _vis
        return getattr(_vis, name)
    if name in ("detect_strikethroughs", "extract_vector_regions", "vector_regions_for_page",
                "find_struck_spans", "detect_struck_words", "is_struck", "is_underline"):
        from .ingest import vectors as _vec
        return getattr(_vec, name)
    if name in ("localize_sum_eq", "localize_violations", "localize_residual",
                "localize_violation", "localize_table_sum_eq",
                "localize_table_prose_eq", "localize_table_prose_sum_eq",
                "rank_suspects", "heal_field_result", "heal_invariants",
                "heal_result", "heal_table_prose_result", "heal_tables",
                "heal_localizations", "maybe_heal_result", "maybe_run_heal",
                "verify_repair_trace", "parse_heal_number",
                "parse_heal_reply", "transcription_to_number"):
        from . import heal as _heal
        return getattr(_heal, name)
    if name in ("compile_expr", "evaluate", "evaluate_derived_fields", "replay_derivation"):
        from . import algebra as _alg
        return getattr(_alg, name)
    if name in ("resolve_as_of", "diff_corpus_versions", "build_temporal_index",
                "TemporalRule", "extract_validity", "normalize_as_of", "polarity"):
        from . import temporal as _temporal
        return getattr(_temporal, name)
    if name == "compile_from_corrections":
        from .compile.feedback import compile_from_corrections as _cfc
        return _cfc
    if name == "certify_external":
        from .firewall import certify_external as _ce
        return _ce
    if name in ("PredicateSpec", "PredicateError", "compile_predicate", "validate_predicate",
                "PREDICATE_UNDERSPECIFIED", "LogicError", "RuleProgram",
                "compile_rule_program", "validate_rule_program",
                "ProgramTrace", "ProgramCycleError", "evaluate_program",
                "replay_program_trace", "validate_program_trace"):
        from . import certify as _cert
        return getattr(_cert, name)
    if name in ("simulate_program", "sensitivity_sweep", "find_temporal_cliffs",
                "SolveError", "SOLVE_VERSION",
                "solve_max_capacity", "find_stacking_paths",
                "TIPPING_POINT_VERSION", "solve_tipping_point",
                "solve_tipping_points", "find_tipping_points"):
        from . import solve as _solve
        return getattr(_solve, name)
    if name in ("SynthesisDossier", "build_dossier", "build_synthesis_dossier",
                "build_precompilation_dossier", "precompile_dossier", "make_dossier",
                "snippet_for", "get_override",
                "SynthesizedProgram", "compile_from_docs"):
        from . import synth as _synth
        return getattr(_synth, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
