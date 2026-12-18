"""Synth layer: deterministic dossier (dossier.py) + synthesis loop (compile.py)."""
from __future__ import annotations

from .compile import (DEFAULT_MAX_COST_USD, DEFAULT_MAX_ROUNDS, MAX_DIAG_PROMPT_CHARS,
                      SHARDED_MAX_COST_USD, SHARDED_MAX_ROUNDS_PER_SHARD, SYNTH_VERSION,
                      SynthesizedProgram, compile_from_docs)
from .context import (DEFAULT_CONTEXT_MAX_CHARS, DEFAULT_SKELETON_MAX_CHARS,
                      build_doc_index, merge_doc_index, pack_query_context,
                      render_skeleton)
from .redline import render_amendment_redline, render_redline, synthesize_redline
from .sharded import compile_sharded_from_docs
from .dossier import (DEFAULT_MAX_CHARS, DOSSIER_MAX_CHARS, MAX_DOSSIER_CHARS, Dossier,
                      PreCompilationDossier, SynthesisDossier, build_dossier,
                      build_precompilation_dossier, build_shard_dossier,
                      build_synthesis_dossier, discover_covenant_shards, get_override,
                      make_dossier, precompile_dossier, shard_cross_edges, snippet_for)


def _coerce_and_compile(*args: object, **kwargs: object) -> SynthesizedProgram:
    """Shared entry for covenants/synth callers; forwards through the
    package-level ``compile_from_docs`` so that single seam stays patchable."""
    return compile_from_docs(*args, **kwargs)  # type: ignore[arg-type]


__all__ = [
    "MAX_DOSSIER_CHARS", "DOSSIER_MAX_CHARS", "DEFAULT_MAX_CHARS", "SynthesisDossier",
    "Dossier", "PreCompilationDossier", "build_dossier", "build_synthesis_dossier",
    "build_precompilation_dossier", "precompile_dossier", "make_dossier", "snippet_for",
    "get_override", "SYNTH_VERSION", "DEFAULT_MAX_ROUNDS", "DEFAULT_MAX_COST_USD",
    "SHARDED_MAX_ROUNDS_PER_SHARD", "SHARDED_MAX_COST_USD",
    "MAX_DIAG_PROMPT_CHARS", "SynthesizedProgram", "compile_from_docs",
    "compile_sharded_from_docs", "discover_covenant_shards", "build_shard_dossier",
    "shard_cross_edges", "_coerce_and_compile", "render_redline",
    "render_amendment_redline", "synthesize_redline",
    "DEFAULT_CONTEXT_MAX_CHARS", "DEFAULT_SKELETON_MAX_CHARS",
    "build_doc_index", "merge_doc_index", "render_skeleton",
    "pack_query_context"]
