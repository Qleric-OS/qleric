"""Solve layer: simulate -> sweep/cliffs -> tipping -> stacking -> paths/spread."""
from __future__ import annotations

from .common import SOLVE_MAX_POINTS, SOLVE_UNDERSPECIFIED, SOLVE_VERSION, SolveError
from .paths import solve_optimal_path, solve_pro_forma_capacity
from .simulate import find_temporal_cliffs, sensitivity_sweep, simulate_program
from .spread import solve_interpretation_spread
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
    "GUARD_VERSION",
    "UNRESOLVED_CLAUSE_DIFF",
    "guard_program_diff",
    "diff_program_capacity",
]
