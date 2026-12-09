"""Contracts for deterministic cross-station DGA ratio feature reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

DGA_RATIO_KEYS: tuple[str, ...] = (
    "ch4_h2",
    "c2h2_c2h4",
    "c2h4_c2h6",
    "co_h2",
)


class ReductionIntegrityError(ValueError):
    """Raised when merging incompatible calibration versions or malformed accumulators."""


@dataclass(frozen=True)
class StationPartialAccumulator:
    """Associative high-precision accumulator across station shards and micro-batches."""

    calib_version: str
    active_count: int = 0
    masked_count: int = 0
    z_sums: dict[str, Decimal] = field(default_factory=dict)
    z_counts: dict[str, int] = field(default_factory=dict)
    ratio_sums: dict[str, Decimal] = field(default_factory=dict)
    ratio_counts: dict[str, int] = field(default_factory=dict)
    station_active_counts: dict[str, int] = field(default_factory=dict)
    shard_ids: frozenset[str] = frozenset()

    def is_empty(self) -> bool:
        return self.active_count <= 0


@dataclass(frozen=True)
class ReducedStationSummary:
    """Finalized cross-station DGA feature summary for downstream fault scoring."""

    calib_version: str
    active_count: int
    masked_count: int
    mean_scaled_z: dict[str, float]
    mean_ratios: dict[str, float]
    station_active_counts: dict[str, int]
    shard_ids: tuple[str, ...]
    feature_vector: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "calib_version": self.calib_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "mean_scaled_z": dict(self.mean_scaled_z),
            "mean_ratios": dict(self.mean_ratios),
            "station_active_counts": dict(self.station_active_counts),
            "shard_ids": list(self.shard_ids),
            "feature_vector": list(self.feature_vector),
        }
