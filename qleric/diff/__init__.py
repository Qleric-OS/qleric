"""Unified v7 diff & event-propagation subpackage (Leg 50).

Consolidates clause-delta location, defined-term AST diffing,
symmetric before/after covenant-capacity diffing (with grounding guard
and interpretation-spread delta), and live ``IssuerState`` causal
event propagation.
"""
from __future__ import annotations

from .capacity import DIFF_CAPACITY_VERSION, diff_program_capacity
from .clauses import _dc_strip_struck, locate_covenant_deltas
from .det import (
    DIFF_COVENANT_VERSION,
    _dc_added_renames,
    _dc_attribution,
    _dc_deltas_represented,
    _dc_det_proposer,
    _dc_pair_baskets,
    build_delta_mini_doc,
    pair_covenant_deltas,
    synthesize_delta_pair,
)
from .guard import GUARD_VERSION, UNRESOLVED_CLAUSE_DIFF, guard_program_diff
from .pipeline import diff_covenant_capacity
from .propagate import normalize_verdict, propagate_filing
from .terms import diff_defined_terms

__all__ = [
    "DIFF_CAPACITY_VERSION",
    "DIFF_COVENANT_VERSION",
    "GUARD_VERSION",
    "UNRESOLVED_CLAUSE_DIFF",
    "locate_covenant_deltas",
    "diff_defined_terms",
    "guard_program_diff",
    "diff_program_capacity",
    "diff_covenant_capacity",
    "pair_covenant_deltas",
    "build_delta_mini_doc",
    "synthesize_delta_pair",
    "propagate_filing",
    "normalize_verdict",
    "_dc_added_renames",
    "_dc_attribution",
    "_dc_deltas_represented",
    "_dc_det_proposer",
    "_dc_pair_baskets",
    "_dc_strip_struck",
]
