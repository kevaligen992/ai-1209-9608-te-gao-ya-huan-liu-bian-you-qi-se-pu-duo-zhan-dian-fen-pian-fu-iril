"""Contracts for switching-transient gating and calibration snapshot fencing."""

from __future__ import annotations

from dataclasses import dataclass, field


class ArbiterFenceError(RuntimeError):
    """Raised when a batch violates the active calibration version or shard fence."""


@dataclass(frozen=True)
class SnapshotFenceState:
    """Active version and shard fence synchronized from the checkpoint ledger."""

    active_calib_version: str
    active_lock_rev: int
    invalidated_versions: frozenset[str] = frozenset()
    retracted_shards: frozenset[str] = frozenset()

    def is_version_allowed(self, calib_version: str) -> bool:
        return (
            calib_version == self.active_calib_version
            and calib_version not in self.invalidated_versions
        )

    def find_retracted(self, shard_ids: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(sid for sid in shard_ids if sid in self.retracted_shards))


@dataclass(frozen=True)
class ArbitrationDecision:
    """Result of transient-spike gating and snapshot fence evaluation."""

    accepted: bool
    attenuation_factor: float
    classification: str
    reason: str
    calib_version: str
    peak_z_magnitude: float
    coherent_elevated_channels: int
    blocked_shards: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "attenuation_factor": self.attenuation_factor,
            "classification": self.classification,
            "reason": self.reason,
            "calib_version": self.calib_version,
            "peak_z_magnitude": self.peak_z_magnitude,
            "coherent_elevated_channels": self.coherent_elevated_channels,
            "blocked_shards": list(self.blocked_shards),
        }
