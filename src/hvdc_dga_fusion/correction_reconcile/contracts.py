"""Contracts for durable shard correction, authoritative reconciliation, and result validity."""

from __future__ import annotations

from dataclasses import dataclass, field


class CorrectionError(RuntimeError):
    """Raised when a correction payload or reconciliation state is invalid."""


@dataclass(frozen=True)
class CorrectionReceipt:
    """Durable intake receipt for a batch of supplementary (backfilled) telemetry frames."""

    correction_id: str
    accepted_records: int
    correction_record_total: int
    pending_correction_records: int
    open_corrections: tuple[str, ...] = field(default_factory=tuple)
    status: str = "received"
    durable: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "correction_id": self.correction_id,
            "accepted_records": self.accepted_records,
            "correction_record_total": self.correction_record_total,
            "pending_correction_records": self.pending_correction_records,
            "open_corrections": list(self.open_corrections),
            "status": self.status,
            "durable": self.durable,
        }


@dataclass(frozen=True)
class ResultValidity:
    """System-determined usability of one fusion/reduction result.

    The coordinator derives this strictly from ledger state (retracted shards and
    suspended judgments) plus the open correction inbox, so ledger and discriminator
    never disagree about which outputs are still trustworthy.
    """

    usable: bool
    judgment_enabled: bool
    status: str
    reason: str
    affected_shards: tuple[str, ...] = field(default_factory=tuple)
    affected_stations: tuple[str, ...] = field(default_factory=tuple)
    correction_epoch: int = 0
    pending_correction_records: int = 0
    open_corrections: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "usable": self.usable,
            "result_usable": self.usable,
            "judgment_enabled": self.judgment_enabled,
            "judgment_active": self.judgment_enabled,
            "enabled": self.judgment_enabled,
            "status": self.status,
            "reason": self.reason,
            "affected_shards": list(self.affected_shards),
            "affected_stations": list(self.affected_stations),
            "correction_epoch": self.correction_epoch,
            "pending_correction_records": self.pending_correction_records,
            "open_corrections": list(self.open_corrections),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Outcome of rebuilding the authoritative aggregate from the canonical frame store."""

    run_id: str
    correction_id: str | None
    calib_version: str
    record_count: int
    active_count: int
    masked_count: int
    shard_ids: tuple[str, ...]
    station_ids: tuple[str, ...]
    station_active_counts: dict[str, int]
    mean_ratios: dict[str, float]
    mean_scaled_z: dict[str, float]
    weights_flat: tuple[float, ...]
    predicted_fault: str
    class_probabilities: dict[str, float]
    lock_rev: int
    deduplicated: bool = False
    arbitration: dict[str, object] = field(default_factory=dict)
    validity: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "correction_id": self.correction_id,
            "calib_version": self.calib_version,
            "status": "reconciled",
            "record_count": self.record_count,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "shard_ids": list(self.shard_ids),
            "station_ids": list(self.station_ids),
            # Canonical feature blocks (same shape as a normal fuse summary).
            "summary": {
                "calib_version": self.calib_version,
                "active_count": self.active_count,
                "masked_count": self.masked_count,
                "mean_scaled_z": dict(self.mean_scaled_z),
                "mean_ratios": dict(self.mean_ratios),
                "station_active_counts": dict(self.station_active_counts),
                "shard_ids": list(self.shard_ids),
                "feature_vector": list(self.mean_scaled_z.values()) + list(self.mean_ratios.values()),
            },
            "mean_ratios": dict(self.mean_ratios),
            "gas_ratios": dict(self.mean_ratios),
            "ratios": dict(self.mean_ratios),
            "mean_scaled_z": dict(self.mean_scaled_z),
            "weights_flat": list(self.weights_flat),
            "weights": list(self.weights_flat),
            "fault_score": {
                "calib_version": self.calib_version,
                "predicted_fault": self.predicted_fault,
                "class_probabilities": dict(self.class_probabilities),
                "weights_flat": list(self.weights_flat),
            },
            "predicted_fault": self.predicted_fault,
            "class_probabilities": dict(self.class_probabilities),
            "lock_rev": self.lock_rev,
            "deduplicated": self.deduplicated,
            "arbitration": dict(self.arbitration),
            "validity": dict(self.validity),
        }
