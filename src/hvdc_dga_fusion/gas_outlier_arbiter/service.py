"""Switching-transient gas spike arbitration and calibration snapshot fencing."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from hvdc_dga_fusion.dga_ratio_reducer.contracts import ReducedStationSummary
from hvdc_dga_fusion.gas_outlier_arbiter.contracts import (
    ArbiterFenceError,
    ArbitrationDecision,
    SnapshotFenceState,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import CalibrationSnapshot
from hvdc_dga_fusion.oil_fault_accum.contracts import WeightUpdateDelta


class GasOutlierArbiter:
    """Guards fault weight commits against stale snapshots and switching-transient spikes."""

    def __init__(
        self,
        snapshot: CalibrationSnapshot,
        spike_z_threshold: float = 6.5,
        spike_attenuation: float = 0.35,
        coherent_z_floor: float = 1.25,
    ) -> None:
        self._fence = SnapshotFenceState(
            active_calib_version=snapshot.calib_version,
            active_lock_rev=snapshot.lock_rev,
        )
        self._spike_z_threshold = float(spike_z_threshold)
        self._spike_attenuation = float(spike_attenuation)
        self._coherent_z_floor = float(coherent_z_floor)
        self._quarantined_events: list[dict[str, object]] = []

    @property
    def fence(self) -> SnapshotFenceState:
        return self._fence

    @property
    def quarantined_events(self) -> tuple[dict[str, object], ...]:
        return tuple(self._quarantined_events)

    def sync_fence(
        self,
        snapshot: CalibrationSnapshot,
        invalidated_versions: Iterable[str] = (),
        retracted_shards: Iterable[str] = (),
    ) -> SnapshotFenceState:
        """Synchronize active version and retracted shard fence after ledger mutation."""
        self._fence = SnapshotFenceState(
            active_calib_version=snapshot.calib_version,
            active_lock_rev=snapshot.lock_rev,
            invalidated_versions=frozenset(invalidated_versions),
            retracted_shards=frozenset(retracted_shards),
        )
        return self._fence

    def evaluate_summary(
        self,
        summary: ReducedStationSummary,
        strict_fence: bool = False,
    ) -> ArbitrationDecision:
        """Evaluate version fence and transient vs incipient fault profile."""
        blocked_shards = self._fence.find_retracted(summary.shard_ids)
        if blocked_shards:
            decision = ArbitrationDecision(
                accepted=False,
                attenuation_factor=0.0,
                classification="retracted_shard_blocked",
                reason=f"retracted shard(s) detected: {', '.join(blocked_shards)}",
                calib_version=summary.calib_version,
                peak_z_magnitude=0.0,
                coherent_elevated_channels=0,
                blocked_shards=blocked_shards,
            )
            self._record_quarantine(decision)
            if strict_fence:
                raise ArbiterFenceError(decision.reason)
            return decision

        if not self._fence.is_version_allowed(summary.calib_version):
            decision = ArbitrationDecision(
                accepted=False,
                attenuation_factor=0.0,
                classification="stale_snapshot_blocked",
                reason=(
                    f"summary version {summary.calib_version!r} blocked by active "
                    f"version {self._fence.active_calib_version!r}"
                ),
                calib_version=summary.calib_version,
                peak_z_magnitude=0.0,
                coherent_elevated_channels=0,
            )
            self._record_quarantine(decision)
            if strict_fence:
                raise ArbiterFenceError(decision.reason)
            return decision

        if summary.active_count <= 0:
            return ArbitrationDecision(
                accepted=True,
                attenuation_factor=0.0,
                classification="empty_active_window",
                reason="no unmasked active frames in batch",
                calib_version=summary.calib_version,
                peak_z_magnitude=0.0,
                coherent_elevated_channels=0,
            )

        z_vals = [abs(float(v)) for v in summary.mean_scaled_z.values()]
        if any(not math.isfinite(v) for v in z_vals):
            decision = ArbitrationDecision(
                accepted=False,
                attenuation_factor=0.0,
                classification="non_finite_reading",
                reason="non-finite z-score encountered",
                calib_version=summary.calib_version,
                peak_z_magnitude=0.0,
                coherent_elevated_channels=0,
            )
            self._record_quarantine(decision)
            return decision

        peak_z = max(z_vals) if z_vals else 0.0
        coherent_channels = sum(1 for v in z_vals if v >= self._coherent_z_floor)

        if peak_z >= self._spike_z_threshold:
            if coherent_channels <= 1:
                decision = ArbitrationDecision(
                    accepted=True,
                    attenuation_factor=self._spike_attenuation,
                    classification="switching_transient_attenuated",
                    reason=(
                        f"isolated single-channel spike z={peak_z:.2f} attenuated to "
                        f"{self._spike_attenuation:.2f}"
                    ),
                    calib_version=summary.calib_version,
                    peak_z_magnitude=peak_z,
                    coherent_elevated_channels=coherent_channels,
                )
                self._record_quarantine(decision)
                return decision

            # Multi-channel coherent elevation indicates true incipient fault: preserve signal
            gentle_factor = 0.85 if peak_z > self._spike_z_threshold * 2.0 else 1.0
            return ArbitrationDecision(
                accepted=True,
                attenuation_factor=gentle_factor,
                classification="coherent_incipient_fault",
                reason=(
                    f"multi-gas correlated surge ({coherent_channels} channels >= "
                    f"{self._coherent_z_floor:.2f}) preserved"
                ),
                calib_version=summary.calib_version,
                peak_z_magnitude=peak_z,
                coherent_elevated_channels=coherent_channels,
            )

        return ArbitrationDecision(
            accepted=True,
            attenuation_factor=1.0,
            classification="nominal_accepted",
            reason="within nominal converter operating envelope",
            calib_version=summary.calib_version,
            peak_z_magnitude=peak_z,
            coherent_elevated_channels=coherent_channels,
        )

    def verify_delta_fence(self, delta: WeightUpdateDelta) -> None:
        """Enforce calibration version and retracted shard fence prior to ledger commit."""
        blocked = self._fence.find_retracted(delta.shard_ids)
        if blocked:
            raise ArbiterFenceError(f"delta references retracted shard(s): {', '.join(blocked)}")
        if not self._fence.is_version_allowed(delta.calib_version):
            raise ArbiterFenceError(
                f"delta version {delta.calib_version!r} does not match active "
                f"{self._fence.active_calib_version!r}"
            )

    def _record_quarantine(self, decision: ArbitrationDecision) -> None:
        self._quarantined_events.append(decision.to_dict())
        if len(self._quarantined_events) > 256:
            self._quarantined_events = self._quarantined_events[-256:]

    def clear_quarantine_history(self) -> None:
        self._quarantined_events.clear()
