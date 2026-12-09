"""Contracts for masked DGA channel normalization and offset-safe moments."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


class SensorScalingError(ValueError):
    """Raised when calibration scaling parameters or gas frames are invalid."""


@dataclass(frozen=True)
class ChannelMomentState:
    """Associative high-precision moment accumulator for one dissolved gas channel."""

    channel: str
    count: int = 0
    anchor: Decimal = Decimal("0")
    shifted_sum: Decimal = Decimal("0")
    centered_sq_sum: Decimal = Decimal("0")
    max_abs: Decimal = Decimal("0")

    def mean_decimal(self) -> Decimal:
        if self.count <= 0:
            return Decimal("0")
        return self.anchor + (self.shifted_sum / Decimal(self.count))

    def variance_decimal(self) -> Decimal:
        if self.count <= 1:
            return Decimal("0")
        var = self.centered_sq_sum / Decimal(self.count)
        return var if var > Decimal("0") else Decimal("0")

    def to_summary(self, variance_floor: float = 1e-12) -> dict[str, float | int]:
        mean_val = float(self.mean_decimal()) if self.count > 0 else 0.0
        var_val = float(self.variance_decimal()) if self.count > 1 else 0.0
        if var_val <= variance_floor:
            var_val = 0.0
        return {
            "count": self.count,
            "mean": mean_val,
            "variance": var_val,
            "std": (var_val ** 0.5) if var_val > 0.0 else 0.0,
        }


@dataclass(frozen=True)
class NormalizedSampleFrame:
    """Calibration-scaled gas vector with explicit zero-weight channel mask."""

    station_id: str
    transformer_id: str
    sample_ts_ms: int
    seq_id: int
    shard_id: str
    calib_version: str
    active_weight: float
    scaled_z: dict[str, float]
    channel_mask: dict[str, int]
    raw_valid_ppm: dict[str, float]

    def is_contributing(self) -> bool:
        return self.active_weight > 0.0 and any(v == 1 for v in self.channel_mask.values())


@dataclass(frozen=True)
class ScaledBatchStats:
    """Per-channel moment summary and normalized frames for a micro-batch."""

    calib_version: str
    active_frame_count: int
    masked_frame_count: int
    channel_moments: dict[str, ChannelMomentState] = field(default_factory=dict)
    frames: tuple[NormalizedSampleFrame, ...] = ()

    def channel_summary(self, variance_floor: float = 1e-12) -> dict[str, dict[str, float | int]]:
        return {
            gas: state.to_summary(variance_floor=variance_floor)
            for gas, state in sorted(self.channel_moments.items())
        }
