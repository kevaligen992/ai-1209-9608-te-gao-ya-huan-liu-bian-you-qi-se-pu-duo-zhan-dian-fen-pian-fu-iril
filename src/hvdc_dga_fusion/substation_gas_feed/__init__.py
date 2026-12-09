"""Substation DGA telemetry intake, causal cutoff, and micro-batch slicing."""

from hvdc_dga_fusion.substation_gas_feed.contracts import (
    DEFAULT_SENTINELS,
    GAS_CHANNELS,
    ChromatographBatch,
    FeedValidationError,
    GasTelemetrySample,
    StationFeedReport,
)
from hvdc_dga_fusion.substation_gas_feed.service import (
    FeedBatchSlicer,
    canonical_sample_key,
    is_valid_reading,
    parse_telemetry_payload,
)

__all__ = [
    "ChromatographBatch",
    "DEFAULT_SENTINELS",
    "FeedBatchSlicer",
    "FeedValidationError",
    "GAS_CHANNELS",
    "GasTelemetrySample",
    "StationFeedReport",
    "canonical_sample_key",
    "is_valid_reading",
    "parse_telemetry_payload",
]
