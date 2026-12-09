"""Parity verification, fault replay, and linear scaling benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from hvdc_dga_fusion.chroma_replay_bench.contracts import (
    BenchProbeReport,
    FaultReplayReport,
    ParityCheckReport,
)
from hvdc_dga_fusion.dead_sensor_zero.service import (
    ChannelMaskNormalizer,
    compute_safe_channel_stats,
)
from hvdc_dga_fusion.dga_ratio_reducer.contracts import StationPartialAccumulator
from hvdc_dga_fusion.dga_ratio_reducer.service import (
    DgaRatioReducer,
    merge_partial_accumulators,
)
from hvdc_dga_fusion.gas_outlier_arbiter.service import GasOutlierArbiter
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
    OptimisticLockConflict,
)
from hvdc_dga_fusion.grid_ckpt_ledger.service import GridCheckpointLedger
from hvdc_dga_fusion.oil_fault_accum.service import OilFaultAccumulator, safe_l2_norm
from hvdc_dga_fusion.substation_gas_feed.contracts import GasTelemetrySample
from hvdc_dga_fusion.substation_gas_feed.service import FeedBatchSlicer


def generate_synthetic_station_stream(
    count: int,
    seed: int = 42,
    include_calibration_slots: bool = True,
    calib_version: str = "calib-v1",
) -> tuple[GasTelemetrySample, ...]:
    """Generate deterministic multi-station HVDC converter transformer DGA samples."""
    rng = random.Random(seed)
    stations = ("CS-NORTH", "CS-SOUTH", "CS-EAST", "CS-WEST")
    base_ts = 1_700_000_000_000
    samples: list[GasTelemetrySample] = []

    for idx in range(count):
        station = stations[idx % len(stations)]
        xfmr = f"T{(idx % 3) + 1:02d}"
        shard = f"shard-{station}-{(idx // 8):03d}"
        is_calib = include_calibration_slots and (idx % 9 == 4)
        slot_mask = 0 if (include_calibration_slots and idx % 13 == 7) else 1
        fault_boost = 2.4 if (idx % 11 == 0) else 0.0
        channels: dict[str, float | None] = {
            "h2": 26.0 + rng.uniform(0.0, 14.0) + fault_boost * 9.0,
            "ch4": 12.0 + rng.uniform(0.0, 7.0) + fault_boost * 4.5,
            "c2h2": 0.3 + rng.uniform(0.0, 0.9) + (1.8 if idx % 17 == 0 else 0.0),
            "co": 210.0 + rng.uniform(0.0, 50.0),
            "c2h4": 15.0 + rng.uniform(0.0, 8.0) + fault_boost * 5.0,
            "c2h6": 10.0 + rng.uniform(0.0, 4.5),
        }
        if include_calibration_slots and idx % 15 == 5:
            channels["c2h2"] = -9999.0
        samples.append(
            GasTelemetrySample(
                station_id=station,
                transformer_id=xfmr,
                sample_ts_ms=base_ts + idx * 5000,
                seq_id=idx,
                shard_id=shard,
                concentrations_ppm=channels,
                is_calibration_slot=is_calib,
                slot_mask=slot_mask,
                calib_version=calib_version,
            )
        )
    return tuple(samples)


def _max_vec_diff(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return float("inf")
    if not left:
        return 0.0
    return max(abs(float(a) - float(b)) for a, b in zip(left, right))


class ChromaReplayVerifier:
    """Runs multi-mode parity verification, fault replays, and O(N) probes."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = float(tolerance)

    def _run_batch_plan(
        self,
        batches: Sequence[Sequence[GasTelemetrySample]],
        snapshot: CalibrationSnapshot,
        cutoff_ts_ms: int | None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], int]:
        slicer = FeedBatchSlicer(default_calib_version=snapshot.calib_version)
        normalizer = ChannelMaskNormalizer(snapshot)
        reducer = DgaRatioReducer()
        acc = StationPartialAccumulator(calib_version=snapshot.calib_version)

        for chunk in batches:
            report = slicer.ingest_stream(chunk, cutoff_ts_ms=cutoff_ts_ms)
            if not report.retained_samples:
                continue
            scaled = normalizer.normalize_batch(report.retained_samples)
            part = reducer.accumulate_frames(scaled.frames, calib_version=snapshot.calib_version)
            acc = merge_partial_accumulators(acc, part)

        summary = reducer.finalize_summary(acc)
        accum = OilFaultAccumulator(snapshot)
        delta = accum.compute_delta(summary, attenuation=1.0)
        score = accum.apply_delta(delta)
        return summary.feature_vector, score.weights_flat, summary.active_count

    def run_parity_suite(
        self,
        samples: Sequence[GasTelemetrySample],
        snapshot: CalibrationSnapshot,
        micro_batch_size: int = 5,
        cutoff_ts_ms: int | None = None,
        seed: int = 17,
    ) -> ParityCheckReport:
        """Compare single-item, micro-batch, full-batch, shuffled, and padded execution."""
        slicer = FeedBatchSlicer(default_calib_version=snapshot.calib_version)

        single_batches = [[s] for s in samples]
        micro_batches = [
            list(samples[i : i + micro_batch_size])
            for i in range(0, len(samples), micro_batch_size)
        ]
        full_batches = [list(samples)]

        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        station_shards = [
            list(b.samples)
            for b in slicer.group_by_station_shards(shuffled, cutoff_ts_ms=cutoff_ts_ms)
        ]

        padded: list[GasTelemetrySample] = list(shuffled)
        for p_idx in range(6):
            padded.insert(
                (p_idx * 3) % (len(padded) + 1),
                GasTelemetrySample(
                    station_id=f"CS-PAD-{p_idx % 2}",
                    transformer_id="T99",
                    sample_ts_ms=1_700_000_000_000 + p_idx * 1000,
                    seq_id=90_000 + p_idx,
                    shard_id="shard-pad",
                    concentrations_ppm={
                        "h2": 5000.0 if p_idx % 2 == 0 else -9999.0,
                        "ch4": 2500.0,
                        "c2h2": 900.0,
                        "co": 8000.0,
                        "c2h4": 1200.0,
                        "c2h6": 400.0,
                    },
                    is_calibration_slot=(p_idx % 2 == 0),
                    slot_mask=(0 if p_idx % 2 == 1 else 1),
                    calib_version=snapshot.calib_version,
                ),
            )
        padded_batches = [
            padded[i : i + max(2, micro_batch_size - 1)]
            for i in range(0, len(padded), max(2, micro_batch_size - 1))
        ]

        modes = {
            "single_item": self._run_batch_plan(single_batches, snapshot, cutoff_ts_ms),
            "micro_batch": self._run_batch_plan(micro_batches, snapshot, cutoff_ts_ms),
            "full_batch": self._run_batch_plan(full_batches, snapshot, cutoff_ts_ms),
            "shuffled_multi_shard": self._run_batch_plan(station_shards, snapshot, cutoff_ts_ms),
            "calibration_padded": self._run_batch_plan(padded_batches, snapshot, cutoff_ts_ms),
        }

        ref_feat, ref_weights, active_cnt = modes["full_batch"]
        max_f_diff = 0.0
        max_w_diff = 0.0
        mode_feats: dict[str, tuple[float, ...]] = {}
        mode_norms: dict[str, float] = {}
        for name, (feat, weights, _) in modes.items():
            mode_feats[name] = feat
            mode_norms[name] = safe_l2_norm(weights)
            max_f_diff = max(max_f_diff, _max_vec_diff(ref_feat, feat))
            max_w_diff = max(max_w_diff, _max_vec_diff(ref_weights, weights))

        equivalent = (
            max_f_diff <= self._tolerance
            and max_w_diff <= self._tolerance
            and math.isfinite(max_f_diff)
            and math.isfinite(max_w_diff)
        )
        return ParityCheckReport(
            calib_version=snapshot.calib_version,
            active_samples=active_cnt,
            total_input_frames=len(samples),
            max_feature_diff=max_f_diff,
            max_weight_diff=max_w_diff,
            tolerance=self._tolerance,
            all_modes_equivalent=equivalent,
            mode_feature_vectors=mode_feats,
            mode_weight_norms=mode_norms,
        )

    def _run_pipeline_timed(
        self,
        samples: Sequence[GasTelemetrySample],
        snapshot: CalibrationSnapshot,
        micro_batch_size: int,
    ) -> tuple[float, list[float]]:
        slicer = FeedBatchSlicer(default_calib_version=snapshot.calib_version)
        normalizer = ChannelMaskNormalizer(snapshot)
        reducer = DgaRatioReducer()
        accum = OilFaultAccumulator(snapshot)
        latencies_ms: list[float] = []

        t_start = time.perf_counter()
        batches = slicer.slice_micro_batches(samples, batch_size=micro_batch_size)
        for batch in batches:
            b_start = time.perf_counter()
            report = slicer.ingest_stream(batch.samples)
            scaled = normalizer.normalize_batch(report.retained_samples)
            part = reducer.accumulate_frames(scaled.frames, calib_version=snapshot.calib_version)
            summary = reducer.finalize_summary(part)
            delta = accum.compute_delta(summary)
            accum.apply_delta(delta)
            latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return elapsed_ms, latencies_ms

    def run_linear_benchmark(
        self,
        items: int = 2000,
        micro_batch_size: int = 16,
    ) -> BenchProbeReport:
        """Measure linear runtime, P95 micro-batch latency, and peak tracemalloc memory."""
        snapshot = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        half_n = max(64, items // 2)
        half_samples = generate_synthetic_station_stream(half_n, seed=101)
        full_samples = generate_synthetic_station_stream(items, seed=101)

        half_ms, _ = self._run_pipeline_timed(half_samples, snapshot, micro_batch_size)
        full_ms, latencies = self._run_pipeline_timed(full_samples, snapshot, micro_batch_size)

        tracemalloc.start()
        try:
            self._run_pipeline_timed(full_samples, snapshot, micro_batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(latencies) if latencies else [0.0]
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        p95_ms = sorted_lat[p95_idx]
        throughput = (items / (full_ms / 1000.0)) if full_ms > 0 else 0.0
        ratio = full_ms / max(half_ms, 0.05)
        linear_ok = ratio < 3.6 and (peak_bytes / 1024.0) < 32768.0
        return BenchProbeReport(
            items=items,
            elapsed_ms=full_ms,
            throughput_samples_per_sec=throughput,
            p95_batch_latency_ms=p95_ms,
            peak_memory_kib=peak_bytes / 1024.0,
            scaling_ratio_2n_to_n=ratio,
            linear_budget_ok=linear_ok,
        )

    def run_adversarial_fault_replay(self) -> FaultReplayReport:
        """Replay cancellation, extreme scales, causal cutoff, and rollback isolation."""
        snapshot = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        # 1. Large-offset variance stability & zero-variance safety
        offset_vals = [1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0]
        offset_stats = compute_safe_channel_stats(offset_vals, channel="co")
        zero_var_stats = compute_safe_channel_stats([42.5, 42.5, 42.5], channel="h2")
        offset_ok = abs(float(offset_stats["variance"]) - 1.25) < 1e-9
        zero_var_ok = float(zero_var_stats["std"]) == 0.0

        # 2. Extreme magnitude overflow/underflow guard
        extreme_norm = safe_l2_norm([1.0e150, 1.0e150, 1.0e-160])
        extreme_ok = math.isfinite(extreme_norm) and extreme_norm > 0.0

        # 3. Five-mode parity check
        parity = self.run_parity_suite(
            generate_synthetic_station_stream(36, seed=77),
            snapshot=snapshot,
            micro_batch_size=5,
        )

        # 4. Ledger rollback, shard retraction, and optimistic lock conflict
        ledger = GridCheckpointLedger(":memory:")
        try:
            snap_v1 = ledger.get_active_snapshot()
            snap_v2 = ledger.register_calibration_version(
                "calib-v2",
                baselines_ppm={**DEFAULT_BASELINES_PPM, "h2": 32.0},
                scales_ppm=DEFAULT_SCALES_PPM,
                expected_lock_rev=snap_v1.lock_rev,
            )
            lock_conflict_caught = False
            try:
                ledger.commit_fusion_snapshot(
                    "c-stale-rev",
                    "calib-v2",
                    ["shard-a"],
                    [0.1] * 16,
                    expected_lock_rev=snap_v1.lock_rev,
                )
            except OptimisticLockConflict:
                lock_conflict_caught = True

            ledger.commit_fusion_snapshot(
                "c-v2-1",
                "calib-v2",
                ["shard-a"],
                [0.25] * 16,
                expected_lock_rev=snap_v2.lock_rev,
            )
            rb = ledger.rollback_to_version("calib-v1")
            arbiter = GasOutlierArbiter(ledger.get_active_snapshot())
            arbiter.sync_fence(
                ledger.get_active_snapshot(),
                invalidated_versions=ledger.get_invalidated_versions(),
                retracted_shards=ledger.get_retracted_shards(),
            )
            fence_ok = not arbiter.fence.is_version_allowed("calib-v2")
            rollback_ok = (rb.restored_version == "calib-v1") and (rb.invalidated_commits == 1)
        finally:
            ledger.close()

        checks = {
            "large_offset_variance": offset_ok,
            "zero_variance_safe": zero_var_ok,
            "extreme_scale_finite": extreme_ok,
            "five_mode_parity": parity.all_modes_equivalent,
            "optimistic_lock_conflict": lock_conflict_caught,
            "rollback_and_fence_isolation": rollback_ok and fence_ok,
        }
        return FaultReplayReport(
            passed=all(checks.values()),
            checks=checks,
            details={
                "offset_variance": offset_stats["variance"],
                "max_feature_diff": parity.max_feature_diff,
                "max_weight_diff": parity.max_weight_diff,
            },
        )
