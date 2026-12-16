"""Bitemporal deal-room state machine and grounded semantic impact diff.

Thin re-exports over :mod:`qleric.temporal.validity` and :mod:`qleric.diff`.
Zero logic here.
"""

from __future__ import annotations

from .validity import (
    TEMPORAL_VERSION,
    TemporalRule,
    _scan_dates as _scan_dates,
    extract_validity,
    normalize_as_of,
    polarity,
)

_DIFF_COMPAT = frozenset({
    "DIFF_COVENANT_VERSION",
    "_dc_added_renames",
    "_dc_attribution",
    "_dc_deltas_represented",
    "_dc_det_proposer",
    "_dc_pair_baskets",
    "_dc_strip_struck",
    "build_delta_mini_doc",
    "diff_covenant_capacity",
    "diff_defined_terms",
    "locate_covenant_deltas",
    "pair_covenant_deltas",
    "synthesize_delta_pair",
})


def __getattr__(name: str):
    if name in _DIFF_COMPAT:
        from .. import diff as _diff
        return getattr(_diff, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TEMPORAL_VERSION",
    "DIFF_COVENANT_VERSION",
    "TemporalRule",
    "normalize_as_of",
    "extract_validity",
    "polarity",
    "diff_defined_terms",
    "locate_covenant_deltas",
    "diff_covenant_capacity",
    "pair_covenant_deltas",
    "build_delta_mini_doc",
    "synthesize_delta_pair",
]
