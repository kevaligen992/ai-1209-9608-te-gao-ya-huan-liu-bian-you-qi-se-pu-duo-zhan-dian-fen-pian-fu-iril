"""End-to-end coordinator wiring all seven HVDC DGA fusion subsystems."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Mapping, Sequence

from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)
from hvdc_dga_fusion.correction_reconcile.contracts import CorrectionError, CorrectionReceipt
from hvdc_dga_fusion.correction_reconcile.service import (
    CorrectionReconciler,
    build_telemetry_rows,
    evaluate_result_validity,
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

        # Serialize high-level state transitions so concurrent correction intake,
        # new-report fusion, retraction, and reconciliation never interleave a
        # ledger mutation with stale in-memory discriminator state.
        self._state_lock = threading.RLock()
        self._reconciler = CorrectionReconciler(
            sentinels=sentinels,
            variance_floor=float(cfg.get("variance_floor", 1e-12)),
            ratio_floor_ppm=float(cfg.get("ratio_floor_ppm", 1e-6)),
            spike_z_threshold=float(cfg.get("spike_z_threshold", 6.5)),
            spike_attenuation=float(cfg.get("spike_attenuation", 0.35)),
        )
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
        with self._state_lock:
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
        with self._state_lock:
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
            station_ids = tuple(sorted({s.station_id for s in feed_report.retained_samples}))
            telemetry_rows = build_telemetry_rows(records, samples, source="normal")
            verdict = {
                "predicted_fault": score.predicted_fault,
                "class_probabilities": dict(score.class_probabilities),
            }
            receipt = self._ledger.commit_fusion_snapshot(
                commit_id=commit_id,
                calib_version=snap.calib_version,
                shard_ids=summary.shard_ids,
                updated_weights=score.weights_flat,
                expected_lock_rev=lock_rev,
                telemetry_rows=telemetry_rows,
                station_ids=station_ids,
                verdict=verdict,
                correction_epoch=snap.lock_rev,
            )
            if receipt.deduplicated:
                self._sync_subsystems()

            validity = self._validity_for_shards(summary.shard_ids, station_ids)
            return {
                "feed": feed_report.to_dict(),
                "summary": summary.to_dict(),
                "arbitration": decision.to_dict(),
                "fault_score": score.to_dict(),
                "commit": receipt.to_dict(),
                "validity": validity.to_dict(),
                "judgment_enabled": validity.judgment_enabled,
                "usable": validity.usable,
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
        with self._state_lock:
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
        with self._state_lock:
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
        """Retract a false/late station shard and synchronously correct the active state.

        The ledger transaction narrows invalidation to commits that actually carry
        the shard (later normal shards stay in the ledger) and suspends every
        affected judgment.  Immediately afterwards the coordinator rebuilds the
        authoritative gas ratios and classifier weights from the durable canonical
        frame store, so ledger and discriminator take effect in the same call.
        """
        with self._state_lock:
            report = self._ledger.retract_shard(
                shard_id=shard_id,
                reason=reason,
                expected_lock_rev=expected_lock_rev,
            )
            self._sync_subsystems()
            reconciliation = self.reconcile_corrections(
                run_id=f"retract-rebuild-{report.new_lock_rev}-{uuid.uuid4().hex[:8]}",
            )
            validity = self._validity_for_shards((), ())
            return {
                "retraction": report.to_dict(),
                "active_snapshot": self._ledger.get_active_snapshot().to_dict(),
                "retracted_shards": sorted(self._ledger.get_retracted_shards()),
                "reconciliation": reconciliation,
                "validity": validity.to_dict(),
                "judgments": self.get_judgment_status(),
            }

    def get_snapshot_status(self) -> dict[str, object]:
        with self._state_lock:
            snap = self._ledger.get_active_snapshot()
            correction_status = self.get_correction_status()
            judgment_status = self.get_judgment_status()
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
                "correction": correction_status,
                "judgments": judgment_status,
            }

    # ------------------------------------------------------------------
    # Correction (更正) intake, durable recovery, and authoritative rebuild
    # ------------------------------------------------------------------

    def _validity_for_shards(
        self,
        shard_ids: Sequence[str],
        station_ids: Sequence[str] = (),
    ):
        status = self.get_correction_status()
        return evaluate_result_validity(
            shard_ids=shard_ids,
            station_ids=station_ids,
            retracted_shards=set(status["retracted_shards"]),
            suspended_verdicts=status["suspended_judgments"],
            pending_correction_records=int(status["pending_correction_records"]),
            open_corrections=status["open_corrections"],
            correction_epoch=int(status["correction_epoch"]),
        )

    def submit_correction(
        self,
        records: Sequence[Mapping[str, object]],
        correction_id: str | None = None,
        *,
        reconcile: bool = False,
        cutoff_ts_ms: int | None = None,
    ) -> dict[str, object]:
        """Persist supplementary/backfilled telemetry frames to the durable inbox.

        Receipt is returned as soon as the rows are committed to SQLite WAL, so a
        process interruption after this call cannot lose the received 补报.  The
        heavy authoritative rebuild happens separately in ``reconcile_corrections``
        (or when ``reconcile=True``), keeping per-message intake O(records).
        """
        with self._state_lock:
            if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
                raise CorrectionError("correction records must be a list of telemetry mappings")
            cid = str(correction_id or f"corr-{uuid.uuid4().hex[:16]}").strip()
            if not cid:
                raise CorrectionError("correction_id must be non-empty")
            active_version = self._ledger.get_active_calib_version()
            samples = parse_telemetry_payload(records, default_calib_version=active_version)
            rows = build_telemetry_rows(records, samples, source="correction", correction_id=cid)
            accepted = self._ledger.persist_correction_records(rows, cid)
            # Release the parsed samples and JSON payload rows before the (possibly
            # nested) rebuild so their copies do not coexist with normalized frames.
            del samples, rows
            receipt = CorrectionReceipt(
                correction_id=cid,
                accepted_records=accepted,
                correction_record_total=accepted,
                pending_correction_records=self._ledger.count_pending_correction_records(),
                open_corrections=self._ledger.list_open_correction_ids(),
            )
            result: dict[str, object] = {
                "correction": receipt.to_dict(),
                "correction_id": cid,
                "accepted_records": accepted,
                "status": "received",
                "durable": True,
                "pending_correction_records": receipt.pending_correction_records,
            }
            if reconcile:
                result["reconciliation"] = self.reconcile_corrections(
                    correction_id=cid, cutoff_ts_ms=cutoff_ts_ms
                )
                result["status"] = "reconciled"
            return result

    # Ergonomic aliases for the correction intake surface.
    def ingest_correction(self, records: Sequence[Mapping[str, object]], correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.submit_correction(records, correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def receive_correction(self, records: Sequence[Mapping[str, object]], correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.submit_correction(records, correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def add_correction(self, records: Sequence[Mapping[str, object]], correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.submit_correction(records, correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def correct_records(
        self,
        records: Sequence[Mapping[str, object]],
        correction_id: str | None = None,
        *,
        cutoff_ts_ms: int | None = None,
    ) -> dict[str, object]:
        """One-shot correction: durably ingest records then rebuild authoritative state."""
        return self.submit_correction(
            records,
            correction_id=correction_id,
            reconcile=True,
            cutoff_ts_ms=cutoff_ts_ms,
        )

    def reconcile_corrections(
        self,
        correction_id: str | None = None,
        run_id: str | None = None,
        cutoff_ts_ms: int | None = None,
    ) -> dict[str, object]:
        """Rebuild gas ratios and fault weights over the whole canonical store.

        All active normal shards plus every received correction are reduced as one
        deterministic full batch; retracted false-alarm shards stay excluded.  The
        rebuilt weights are committed atomically and all downstream discriminators
        are re-synced before the response is returned (ledger and judgment agree).
        """
        with self._state_lock:
            snap = self._ledger.get_active_snapshot()
            raw_records = self._ledger.list_telemetry_payloads(active_only=True)
            retracted = self._ledger.get_retracted_shards()
            checkpoint_weights = self._ledger.get_version_checkpoint_weights(snap.calib_version)
            pending_before = self._ledger.count_pending_correction_records()
            open_before = self._ledger.list_open_correction_ids()
            epoch = self._ledger.get_latest_reconciliation()
            epoch_rev = int(epoch["lock_rev_after"]) if epoch else snap.lock_rev

            validity = evaluate_result_validity(
                shard_ids=(),
                station_ids=(),
                retracted_shards=set(retracted),
                suspended_verdicts=self._ledger.list_judgments(limit=200),
                pending_correction_records=pending_before,
                open_corrections=open_before,
                correction_epoch=epoch_rev,
            )
            resolved_run = run_id or f"rec-{int(time.time() * 1000)}-{uuid.uuid4().hex[:12]}"
            outcome = self._reconciler.rebuild(
                raw_records,
                snap,
                run_id=resolved_run,
                correction_id=correction_id,
                retracted_shards=retracted,
                cutoff_ts_ms=cutoff_ts_ms,
                checkpoint_weights=checkpoint_weights,
                validity=validity,
            )
            verdict_payload = {
                "predicted_fault": outcome.predicted_fault,
                "class_probabilities": dict(outcome.class_probabilities),
            }
            receipt = self._ledger.apply_reconciliation(
                run_id=resolved_run,
                calib_version=snap.calib_version,
                weights=outcome.weights_flat,
                shard_ids=outcome.shard_ids,
                station_ids=outcome.station_ids,
                record_count=outcome.record_count,
                active_count=outcome.active_count,
                ratios=outcome.mean_ratios,
                detail={
                    "mean_scaled_z": dict(outcome.mean_scaled_z),
                    "pending_correction_records_before": pending_before,
                    "open_corrections_before": list(open_before),
                    "cutoff_ts_ms": cutoff_ts_ms,
                },
                correction_id=correction_id,
                verdict=verdict_payload,
            )
            self._sync_subsystems()

            report = outcome.to_dict()
            report["commit"] = receipt.to_dict()
            report["reconciliation"] = {
                "run_id": receipt.run_id,
                "deduplicated": receipt.deduplicated,
                "lock_rev": receipt.lock_rev,
                "pending_correction_records_before": pending_before,
                "open_corrections_before": list(open_before),
            }
            report["correction_status"] = self.get_correction_status()
            return report

    # Aliases for the reconciliation surface.
    def apply_corrections(self, correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.reconcile_corrections(correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def process_corrections(self, correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.reconcile_corrections(correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def rebuild_correction_state(self, correction_id: str | None = None, **kwargs: object) -> dict[str, object]:
        return self.reconcile_corrections(correction_id=correction_id, **kwargs)  # type: ignore[arg-type]

    def recover_pending_corrections(self) -> dict[str, object]:
        """Resume after interruption: apply every durable correction still awaiting compute."""
        with self._state_lock:
            pending = self._ledger.count_pending_correction_records()
            open_ids = self._ledger.list_open_correction_ids()
            if pending == 0 and not open_ids:
                return {
                    "recovered_records": 0,
                    "reconciled": False,
                    "status": "nothing_pending",
                    "pending_correction_records": 0,
                    "open_corrections": [],
                    "correction_status": self.get_correction_status(),
                }
            report = self.reconcile_corrections()
            return {
                "recovered_records": pending,
                "reconciled": True,
                "status": "recovered",
                "pending_correction_records": 0,
                "open_corrections": [],
                "reconciliation": report,
                "correction_status": report.get("correction_status"),
            }

    def get_correction_status(self) -> dict[str, object]:
        """Durable inbox/batch/run state plus the system-derived usability picture."""
        with self._state_lock:
            batches = self._ledger.list_correction_batches()
            pending = self._ledger.count_pending_correction_records()
            unincorporated = self._ledger.count_unincorporated_records()
            open_ids = list(self._ledger.list_open_correction_ids())
            latest = self._ledger.get_latest_reconciliation()
            retracted = sorted(self._ledger.get_retracted_shards())
            judgments = self._ledger.list_judgments(limit=200)
            suspended = [
                dict(j) for j in judgments
                if (not bool(j["judgment_enabled"])) or str(j["verdict_status"]) == "suspended"
            ]
            epoch = int(latest["lock_rev_after"]) if latest else self._ledger.get_active_snapshot().lock_rev
            return {
                "correction_state": "collecting" if (pending > 0 or open_ids) else "stable",
                "pending_correction_records": pending,
                "unincorporated_records": unincorporated,
                "open_corrections": open_ids,
                "correction_batches": batches,
                "latest_reconciliation": latest,
                "retracted_shards": retracted,
                "suspended_judgments": suspended,
                "correction_epoch": epoch,
            }

    def correction_status(self) -> dict[str, object]:
        return self.get_correction_status()

    def get_judgment_status(self) -> dict[str, object]:
        """List every registered verdict with its enabled/usable flag and the authoritative one."""
        with self._state_lock:
            judgments = self._ledger.list_judgments(limit=200)
            authoritative = next(
                (dict(j) for j in judgments if str(j["verdict_id"]).startswith("authoritative:")),
                None,
            )
            suspended = [dict(j) for j in judgments if not bool(j["judgment_enabled"])]
            usable_count = sum(1 for j in judgments if bool(j["judgment_enabled"]))
            return {
                "judgments": judgments,
                "authoritative_judgment": authoritative,
                "suspended_count": len(suspended),
                "enabled_count": usable_count,
                "suspended_judgments": suspended,
                "retracted_shards": sorted(self._ledger.get_retracted_shards()),
            }

    def judgment_status(self) -> dict[str, object]:
        return self.get_judgment_status()

    # Additional compatibility aliases for the correction surface.
    submit_shard_correction = submit_correction
    submit_corrections = submit_correction
    apply_correction = reconcile_corrections
    correct_shards = correct_records
    reconcile = reconcile_corrections
    recover = recover_pending_corrections
    correction_state = get_correction_status
    judgments = get_judgment_status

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
