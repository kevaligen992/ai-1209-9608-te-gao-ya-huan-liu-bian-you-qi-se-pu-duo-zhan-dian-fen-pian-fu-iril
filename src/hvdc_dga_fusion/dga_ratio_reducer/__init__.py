"""Deterministic cross-station DGA ratio feature reduction and shard merging."""

from hvdc_dga_fusion.dga_ratio_reducer.contracts import (
    DGA_RATIO_KEYS,
    ReducedStationSummary,
    ReductionIntegrityError,
    StationPartialAccumulator,
)
from hvdc_dga_fusion.dga_ratio_reducer.service import (
    DgaRatioReducer,
    compute_frame_ratios,
    merge_partial_accumulators,
)

__all__ = [
    "DGA_RATIO_KEYS",
    "DgaRatioReducer",
    "ReducedStationSummary",
    "ReductionIntegrityError",
    "StationPartialAccumulator",
    "compute_frame_ratios",
    "merge_partial_accumulators",
]
