"""Contracts for SQLite WAL calibration snapshots, optimistic locks, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_BASELINES_PPM: dict[str, float] = {
    "h2": 28.0,
    "ch4": 14.0,
    "c2h2": 0.4,
    "co": 220.0,
    "c2h4": 16.0,
    "c2h6": 11.0,
}

DEFAULT_SCALES_PPM: dict[str, float] = {
    "h2": 18.0,
    "ch4": 9.5,
    "c2h2": 1.2,
    "co": 85.0,
    "c2h4": 12.0,
    "c2h6": 7.5,
}


class LedgerStateError(RuntimeError):
    """Base error for calibration ledger persistence failures."""


class OptimisticLockConflict(LedgerStateError):
    """Raised when expected_lock_rev does not match current ledger lock_rev."""

    def __init__(self, expected_rev: int, actual_rev: int) -> None:
        self.expected_rev = expected_rev
        self.actual_rev = actual_rev
        super().__init__(
            f"optimistic lock conflict: expected lock_rev={expected_rev}, actual={actual_rev}"
        )


class VersionNotFoundError(LedgerStateError):
    """Raised when referencing an unregistered calibration snapshot version."""


@dataclass(frozen=True)
class CalibrationSnapshot:
    """Versioned converter transformer DGA calibration rule and weight state."""

    calib_version: str
    baselines_ppm: dict[str, float]
    scales_ppm: dict[str, float]
    decay_factor: float = 0.92
    clip_norm: float = 4.5
    lock_rev: int = 0
    weights_flat: tuple[float, ...] = ()
    active_commit_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "calib_version": self.calib_version,
            "baselines_ppm": dict(self.baselines_ppm),
            "scales_ppm": dict(self.scales_ppm),
            "decay_factor": self.decay_factor,
            "clip_norm": self.clip_norm,
            "lock_rev": self.lock_rev,
            "weights_flat": list(self.weights_flat),
            "active_commit_count": self.active_commit_count,
        }


@dataclass(frozen=True)
class LedgerCommitReceipt:
    """Receipt returned after an idempotent calibration-bound fusion commit."""

    commit_id: str
    calib_version: str
    shard_ids: tuple[str, ...]
    lock_rev: int
    deduplicated: bool
    weights_flat: tuple[float, ...]
    status: str = "committed"

    def to_dict(self) -> dict[str, object]:
        return {
            "commit_id": self.commit_id,
            "calib_version": self.calib_version,
            "shard_ids": list(self.shard_ids),
            "lock_rev": self.lock_rev,
            "deduplicated": self.deduplicated,
            "weights_flat": list(self.weights_flat),
            "status": self.status,
        }


@dataclass(frozen=True)
class RollbackReport:
    """Audit outcome of reverting active calibration version and isolating stale state."""

    previous_version: str
    restored_version: str
    new_lock_rev: int
    invalidated_commits: int
    invalidated_versions: tuple[str, ...] = field(default_factory=tuple)
    restored_weights_flat: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "previous_version": self.previous_version,
            "restored_version": self.restored_version,
            "new_lock_rev": self.new_lock_rev,
            "invalidated_commits": self.invalidated_commits,
            "invalidated_versions": list(self.invalidated_versions),
            "restored_weights_flat": list(self.restored_weights_flat),
        }


@dataclass(frozen=True)
class RetractionReport:
    """Audit outcome of retracting a late/faulty station shard."""

    shard_id: str
    affected_commits: int
    new_lock_rev: int
    active_calib_version: str
    reset_weights_flat: tuple[float, ...] = ()
    suspended_verdicts: tuple[str, ...] = ()
    retracted_record_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "affected_commits": self.affected_commits,
            "new_lock_rev": self.new_lock_rev,
            "active_calib_version": self.active_calib_version,
            "reset_weights_flat": list(self.reset_weights_flat),
            "suspended_verdicts": list(self.suspended_verdicts),
            "retracted_record_count": self.retracted_record_count,
        }


@dataclass(frozen=True)
class ReconciliationReceipt:
    """Audit receipt for an authoritative correction rebuild committed to the ledger."""

    run_id: str
    correction_id: str | None
    calib_version: str
    lock_rev: int
    record_count: int
    active_count: int
    shard_ids: tuple[str, ...]
    weights_flat: tuple[float, ...]
    deduplicated: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "correction_id": self.correction_id,
            "calib_version": self.calib_version,
            "lock_rev": self.lock_rev,
            "record_count": self.record_count,
            "active_count": self.active_count,
            "shard_ids": list(self.shard_ids),
            "weights_flat": list(self.weights_flat),
            "deduplicated": self.deduplicated,
        }
