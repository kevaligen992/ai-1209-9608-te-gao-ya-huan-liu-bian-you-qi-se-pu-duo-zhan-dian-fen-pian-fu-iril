"""Contracts for HVDC transformer oil fault weight accumulation and scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

FAULT_CLASSES: tuple[str, ...] = (
    "normal",
    "partial_discharge",
    "thermal_overheat",
    "arc_discharge",
)
SIGNATURE_KEYS: tuple[str, ...] = (
    "pd_hydrogen",
    "thermal_ethylene",
    "arc_acetylene",
    "cellulose_co",
)
FAULT_WEIGHT_LEN: int = len(FAULT_CLASSES) * len(SIGNATURE_KEYS)


class FaultAccumulationError(ValueError):
    """Raised on weight dimension mismatch or invalidated version accumulation."""


@dataclass(frozen=True)
class WeightUpdateDelta:
    """Clipped per-batch classifier weight delta bound to a calibration version."""

    calib_version: str
    shard_ids: tuple[str, ...]
    active_samples: int
    raw_norm: float
    clipped_norm: float
    was_clipped: bool
    delta_flat: tuple[float, ...]
    signatures: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "calib_version": self.calib_version,
            "shard_ids": list(self.shard_ids),
            "active_samples": self.active_samples,
            "raw_norm": self.raw_norm,
            "clipped_norm": self.clipped_norm,
            "was_clipped": self.was_clipped,
            "delta_flat": list(self.delta_flat),
            "signatures": list(self.signatures),
        }


@dataclass(frozen=True)
class FaultScoreSnapshot:
    """Predicted transformer fault probabilities and updated accumulator weights."""

    calib_version: str
    predicted_fault: str
    class_probabilities: dict[str, float]
    logits: dict[str, float]
    weights_flat: tuple[float, ...]
    step_count: int
    quarantined_versions: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "calib_version": self.calib_version,
            "predicted_fault": self.predicted_fault,
            "class_probabilities": dict(self.class_probabilities),
            "logits": dict(self.logits),
            "weights_flat": list(self.weights_flat),
            "step_count": self.step_count,
            "quarantined_versions": list(self.quarantined_versions),
        }
