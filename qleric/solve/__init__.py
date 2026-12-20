"""Solve layer: simulate -> sweep/cliffs -> tipping -> stacking -> paths/spread."""
from __future__ import annotations

from .amend import solve_minimal_amendment
from .bind import (
    SAFE_AUTO_BIND_FIELDS,
    bind_solver_facts,
    capital_structure_facts,
    capital_structure_summary,
    is_bespoke_field,
    is_safe_auto_bind_field,
)
from .common import SOLVE_MAX_POINTS, SOLVE_UNDERSPECIFIED, SOLVE_VERSION, SolveError
from .consent import solve_consent_requirements, solve_lme_path
from .paths import solve_optimal_path, solve_pro_forma_capacity
from .simulate import find_temporal_cliffs, sensitivity_sweep, simulate_program
from .spread import solve_interpretation_spread
from .stack import solve_multi_instrument_stack
from .stacking import find_stacking_paths, solve_max_capacity
from .tipping import (
    find_tipping_points,
    solve_drawn_tipping_point,
    solve_tipping_point,
    solve_tipping_points,
)

_DIFF_COMPAT = frozenset({
    "GUARD_VERSION",
    "UNRESOLVED_CLAUSE_DIFF",
    "guard_program_diff",
    "diff_program_capacity",
})


def __getattr__(name: str):
    if name in _DIFF_COMPAT:
        from .. import diff as _diff
        return getattr(_diff, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SOLVE_VERSION",
    "SOLVE_UNDERSPECIFIED",
    "SOLVE_MAX_POINTS",
    "SolveError",
    "simulate_program",
    "sensitivity_sweep",
    "find_temporal_cliffs",
    "solve_tipping_point",
    "solve_tipping_points",
    "find_tipping_points",
    "solve_drawn_tipping_point",
    "find_stacking_paths",
    "solve_max_capacity",
    "solve_pro_forma_capacity",
    "solve_optimal_path",
    "solve_interpretation_spread",
    "solve_multi_instrument_stack",
    "solve_consent_requirements",
    "solve_lme_path",
    "solve_minimal_amendment",
    "SAFE_AUTO_BIND_FIELDS",
    "bind_solver_facts",
    "capital_structure_facts",
    "capital_structure_summary",
    "is_bespoke_field",
    "is_safe_auto_bind_field",
    "GUARD_VERSION",
    "UNRESOLVED_CLAUSE_DIFF",
    "guard_program_diff",
    "diff_program_capacity",
]
