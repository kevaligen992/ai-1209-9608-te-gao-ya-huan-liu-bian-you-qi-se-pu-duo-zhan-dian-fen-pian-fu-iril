"""End-to-end coordinator wiring all seven HVDC DGA fusion subsystems."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)
from hvdc_dga_fusion.dead_sensor_zero.service import ChannelMaskNormalizer
from hvdc_dga_fusion.dga_ratio_reducer.contracts import StationPartialAccumulator
from hvdc_dga_fusion.dga_ratio_reducer.service import (
    DgaRatioReducer,
    merge_partial_accumulators,
)
from hvdc_dga_fusion.gas_outlier_arbiter.contracts import ArbiterFenceError
from hvdc_dga_fusion.gas_outlier_arbiter.service import GasOutlierArbiter
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.grid_ckpt_ledger.service import GridCheckpointLedger
from hvdc_dga_fusion.oil_fault_accum.service import OilFaultAccumulator, extract_fault_signatures
from hvdc_dga_fusion.substation_gas_feed.contracts import DEFAULT_SENTINELS
from hvdc_dga_fusion.substation_gas_feed.service import (
    FeedBatchSlicer,
    parse_telemetry_payload,
)


def load_runtime_defaults(config_path: str | Path | None = None) -> dict[str, object]:
    """Load runtime thresholds from config/defaults.json if present."""
    candidate = Path(config_path) if config_path else (
        Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "default_calib_version": "calib-v1",
        "sentinel_values": list(DEFAULT_SENTINELS),
        "ratio_floor_ppm": 1e-6,
        "variance_floor": 1e-12,
        "spike_z_threshold": 6.5,
        "spike_attenuation": 0.35,
    }


class HvdcDgaCoordinator:
    """Orchestrates substation telemetry fusion, arbitration, and WAL ledger commits."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        cfg = load_runtime_defaults(config_path)
        sentinels = frozenset(float(x) for x in cfg.get("sentinel_values", [-9999.0, -999.0]))
        self._ledger = GridCheckpointLedger(db_path)
        snap = self._ledger.get_active_snapshot()

        self._slicer = FeedBatchSlicer(sentinels=sentinels, default_calib_version=snap.calib_version)
        self._normalizer = ChannelMaskNormalizer(
            snapshot=snap, sentinels=sentinels, variance_floor=float(cfg.get("variance_floor", 1e-12))
        )
        self._reducer = DgaRatioReducer(ratio_floor_ppm=float(cfg.get("ratio_floor_ppm", 1e-6)))
        self._accumulator = OilFaultAccumulator(snapshot=snap)
        self._arbiter = GasOutlierArbiter(
            snapshot=snap,
            spike_z_threshold=float(cfg.get("spike_z_threshold", 6.5)),
            spike_attenuation=float(cfg.get("spike_attenuation", 0.35)),
        )
        self._verifier = ChromaReplayVerifier()
        self._sync_subsystems()

    def close(self) -> None:
        self._ledger.close()

    def _sync_subsystems(self) -> CalibrationSnapshot:
        snap = self._ledger.get_active_snapshot()
        invalidated = self._ledger.get_invalidated_versions()
        retracted = self._ledger.get_retracted_shards()
        self._normalizer.update_snapshot(snap)
        self._accumulator.sync_from_snapshot(snap, quarantined_versions=tuple(sorted(invalidated)))
        self._arbiter.sync_fence(snap, invalidated_versions=invalidated, retracted_shards=retracted)
        return snap

    def get_active_snapshot(self) -> CalibrationSnapshot:
        return self._ledger.get_active_snapshot()

    def fuse_station_records(
        self,
        records: Sequence[Mapping[str, object]],
        commit_id: str,
        expected_lock_rev: int | None = None,
        cutoff_ts_ms: int | None = None,
        micro_batch_size: int = 8,
    ) -> dict[str, object]:
        """Execute full DGA fusion pipeline and commit atomically to the WAL ledger."""
        snap = self._sync_subsystems()
        samples = parse_telemetry_payload(records, default_calib_version=snap.calib_version)
        retracted = self._ledger.get_retracted_shards()
        feed_report = self._slicer.ingest_stream(
            samples,
            cutoff_ts_ms=cutoff_ts_ms,
            retracted_shards=retracted,
        )

        # Preserve explicit version tags from incoming frames if present for fence checks
        frame_versions = {s.calib_version for s in feed_report.retained_samples}
        if len(frame_versions) == 1:
            target_version = next(iter(frame_versions))
        else:
            target_version = snap.calib_version

        if target_version != snap.calib_version:
            raise ArbiterFenceError(
                f"incoming telemetry version {target_version!r} blocked by active {snap.calib_version!r}"
            )

        micro_batches = self._slicer.slice_micro_batches(
            feed_report.retained_samples,
            batch_size=max(1, micro_batch_size),
            cutoff_ts_ms=cutoff_ts_ms,
            calib_version=snap.calib_version,
        )
        acc = StationPartialAccumulator(calib_version=snap.calib_version)
        for mb in micro_batches:
            scaled = self._normalizer.normalize_batch(mb.samples)
            part = self._reducer.accumulate_frames(scaled.frames, calib_version=snap.calib_version)
            acc = merge_partial_accumulators(acc, part)

        summary = self._reducer.finalize_summary(acc)
        decision = self._arbiter.evaluate_summary(summary, strict_fence=True)
        delta = self._accumulator.compute_delta(summary, attenuation=decision.attenuation_factor)
        self._arbiter.verify_delta_fence(delta)
        score = self._accumulator.apply_delta(delta)

        lock_rev = snap.lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        receipt = self._ledger.commit_fusion_snapshot(
            commit_id=commit_id,
            calib_version=snap.calib_version,
            shard_ids=summary.shard_ids,
            updated_weights=score.weights_flat,
            expected_lock_rev=lock_rev,
        )
        if receipt.deduplicated:
            self._sync_subsystems()

        return {
            "feed": feed_report.to_dict(),
            "summary": summary.to_dict(),
            "arbitration": decision.to_dict(),
            "fault_score": score.to_dict(),
            "commit": receipt.to_dict(),
        }

    def publish_calibration(
        self,
        calib_version: str,
        baselines_ppm: Mapping[str, float] | None = None,
        scales_ppm: Mapping[str, float] | None = None,
        decay_factor: float = 0.92,
        clip_norm: float = 4.5,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        """Publish a new calibration snapshot and synchronize downstream modules."""
        snap = self._ledger.register_calibration_version(
            calib_version=calib_version,
            baselines_ppm=baselines_ppm or DEFAULT_BASELINES_PPM,
            scales_ppm=scales_ppm or DEFAULT_SCALES_PPM,
            decay_factor=decay_factor,
            clip_norm=clip_norm,
            expected_lock_rev=expected_lock_rev,
        )
        self._sync_subsystems()
        return snap.to_dict()

    def rollback_calibration(
        self,
        target_version: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        """Roll back calibration snapshot and propagate stale state isolation."""
        report = self._ledger.rollback_to_version(
            target_version=target_version,
            expected_lock_rev=expected_lock_rev,
        )
        self._sync_subsystems()
        return {
            "rollback": report.to_dict(),
            "active_snapshot": self._ledger.get_active_snapshot().to_dict(),
            "quarantined_versions": sorted(self._ledger.get_invalidated_versions()),
        }

    def retract_station_shard(
        self,
        shard_id: str,
        reason: str = "late_sensor_fault",
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        """Retract a late/corrupted station shard and reset affected accumulator state."""
        report = self._ledger.retract_shard(
            shard_id=shard_id,
            reason=reason,
            expected_lock_rev=expected_lock_rev,
        )
        self._sync_subsystems()
        return {
            "retraction": report.to_dict(),
            "active_snapshot": self._ledger.get_active_snapshot().to_dict(),
            "retracted_shards": sorted(self._ledger.get_retracted_shards()),
        }

    def get_snapshot_status(self) -> dict[str, object]:
        snap = self._ledger.get_active_snapshot()
        return {
            "journal_mode": self._ledger.get_journal_mode(),
            "active_snapshot": snap.to_dict(),
            "invalidated_versions": sorted(self._ledger.get_invalidated_versions()),
            "retracted_shards": sorted(self._ledger.get_retracted_shards()),
            "recent_commits": self._ledger.list_commits(limit=20),
            "quarantined_events": list(self._arbiter.quarantined_events[-10:]),
            "accumulator_signatures": list(extract_fault_signatures(
                self._reducer.finalize_summary(StationPartialAccumulator(calib_version=snap.calib_version))
            )),
        }

    def run_parity_check(self, count: int = 36) -> dict[str, object]:
        snap = self._ledger.get_active_snapshot()
        samples = generate_synthetic_station_stream(count=count, seed=42, calib_version=snap.calib_version)
        return self._verifier.run_parity_suite(samples, snapshot=snap, micro_batch_size=5).to_dict()

    def run_demo_cycle(self) -> dict[str, object]:
        """Execute an end-to-end HVDC fusion, version upgrade, rollback, and parity demo."""
        samples = generate_synthetic_station_stream(count=24, seed=2026, calib_version="calib-v1")
        raw_records = [
            {
                "station_id": s.station_id,
                "transformer_id": s.transformer_id,
                "sample_ts_ms": s.sample_ts_ms,
                "seq_id": s.seq_id,
                "shard_id": s.shard_id,
                "concentrations_ppm": s.concentrations_ppm,
                "is_calibration_slot": s.is_calibration_slot,
                "slot_mask": s.slot_mask,
                "calib_version": s.calib_version,
            }
            for s in samples
        ]
        fuse_v1 = self.fuse_station_records(raw_records, commit_id="demo-commit-v1")
        snap_v2 = self.publish_calibration(
            "calib-v2",
            baselines_ppm={**DEFAULT_BASELINES_PPM, "h2": 34.0},
            scales_ppm=DEFAULT_SCALES_PPM,
        )
        rollback_info = self.rollback_calibration("calib-v1")
        parity = self.run_parity_check(count=30)
        return {
            "status": "ok",
            "fuse_v1_commit": fuse_v1["commit"],
            "fault_prediction": fuse_v1["fault_score"]["predicted_fault"],
            "published_v2_lock_rev": snap_v2["lock_rev"],
            "rollback_restored_version": rollback_info["rollback"]["restored_version"],
            "parity_equivalent": parity["all_modes_equivalent"],
            "max_feature_diff": parity["max_feature_diff"],
            "ledger_status": self.get_snapshot_status(),
        }
