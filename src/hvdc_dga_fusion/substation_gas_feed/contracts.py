"""Contracts for HVDC converter station dissolved gas telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

GAS_CHANNELS: tuple[str, ...] = ("h2", "ch4", "c2h2", "co", "c2h4", "c2h6")
DEFAULT_SENTINELS: frozenset[float] = frozenset({-9999.0, -999.0})


class FeedValidationError(ValueError):
    """Raised when an incoming substation DGA telemetry payload is malformed."""


@dataclass(frozen=True)
class GasTelemetrySample:
    """Single online oil-chromatograph reading from a converter transformer."""

    station_id: str
    transformer_id: str
    sample_ts_ms: int
    seq_id: int
    shard_id: str
    concentrations_ppm: dict[str, float | None]
    is_calibration_slot: bool = False
    slot_mask: int = 1
    calib_version: str = "calib-v1"

    def __post_init__(self) -> None:
        if not self.station_id or not self.station_id.strip():
            raise FeedValidationError("station_id must be non-empty")
        if not self.transformer_id or not self.transformer_id.strip():
            raise FeedValidationError("transformer_id must be non-empty")
        if not self.shard_id or not self.shard_id.strip():
            raise FeedValidationError("shard_id must be non-empty")
        if self.sample_ts_ms < 0:
            raise FeedValidationError("sample_ts_ms must be non-negative")
        if self.slot_mask not in (0, 1):
            raise FeedValidationError("slot_mask must be 0 or 1")

    def is_slot_active(self) -> bool:
        """Return True when this frame represents live online oil telemetry."""
        return (not self.is_calibration_slot) and self.slot_mask == 1

    def active_channels(
        self, sentinels: frozenset[float] = DEFAULT_SENTINELS
    ) -> dict[str, float]:
        """Extract valid finite channel readings when the slot itself is active."""
        if not self.is_slot_active():
            return {}
        valid: dict[str, float] = {}
        for gas in GAS_CHANNELS:
            raw = self.concentrations_ppm.get(gas)
            if raw is None or isinstance(raw, bool):
                continue
            val = float(raw)
            if not math.isfinite(val) or val in sentinels:
                continue
            valid[gas] = val
        return valid


@dataclass(frozen=True)
class ChromatographBatch:
    """Ordered micro-batch of DGA frames scoped to an optional causal cutoff."""

    batch_id: str
    samples: tuple[GasTelemetrySample, ...]
    cutoff_ts_ms: int | None = None
    calib_version: str = "calib-v1"

    @property
    def total_slots(self) -> int:
        return len(self.samples)

    @property
    def active_slots(self) -> int:
        return sum(1 for item in self.samples if item.is_slot_active())


@dataclass(frozen=True)
class StationFeedReport:
    """Diagnostic summary produced after causal cutoff and canonical intake."""

    total_received: int
    active_accepted: int
    calibration_or_pad_masked: int
    causal_future_excluded: int
    station_counts: dict[str, int] = field(default_factory=dict)
    canonical_digest: str = ""
    retained_samples: tuple[GasTelemetrySample, ...] = ()
    excluded_future_shards: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "total_received": self.total_received,
            "active_accepted": self.active_accepted,
            "calibration_or_pad_masked": self.calibration_or_pad_masked,
            "causal_future_excluded": self.causal_future_excluded,
            "station_counts": dict(self.station_counts),
            "canonical_digest": self.canonical_digest,
            "excluded_future_shards": list(self.excluded_future_shards),
        }


def coerce_channel_map(raw_map: Mapping[str, object]) -> dict[str, float | None]:
    """Normalize incoming channel map keys to canonical lowercase gas names."""
    normalized: dict[str, float | None] = {}
    lowered = {str(k).strip().lower(): v for k, v in raw_map.items()}
    for gas in GAS_CHANNELS:
        val = lowered.get(gas)
        if val is None:
            normalized[gas] = None
        elif isinstance(val, bool):
            raise FeedValidationError(f"channel {gas} cannot be boolean")
        else:
            try:
                normalized[gas] = float(val)
            except (TypeError, ValueError) as exc:
                raise FeedValidationError(f"channel {gas} invalid numeric value") from exc
    return normalized
