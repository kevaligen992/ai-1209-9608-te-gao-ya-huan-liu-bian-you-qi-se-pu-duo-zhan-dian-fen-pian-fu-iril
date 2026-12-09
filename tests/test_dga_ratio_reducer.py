"""Unit tests for deterministic DGA ratio reduction and shard merging."""

import math
import random
import unittest

from hvdc_dga_fusion.dead_sensor_zero.service import ChannelMaskNormalizer
from hvdc_dga_fusion.dga_ratio_reducer.contracts import (
    ReductionIntegrityError,
    StationPartialAccumulator,
)
from hvdc_dga_fusion.dga_ratio_reducer.service import (
    DgaRatioReducer,
    compute_frame_ratios,
    merge_partial_accumulators,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.substation_gas_feed.contracts import GasTelemetrySample


def _build_frames(count: int = 12, calib_version: str = "calib-v1"):
    snap = CalibrationSnapshot(
        calib_version=calib_version,
        baselines_ppm=dict(DEFAULT_BASELINES_PPM),
        scales_ppm=dict(DEFAULT_SCALES_PPM),
    )
    normalizer = ChannelMaskNormalizer(snap)
    samples = []
    for i in range(count):
        samples.append(
            GasTelemetrySample(
                station_id=f"CS-{(i % 3) + 1}",
                transformer_id="T01",
                sample_ts_ms=1000 + i * 100,
                seq_id=i,
                shard_id=f"sh-{i % 3}",
                concentrations_ppm={
                    "h2": 25.0 + i * 2.5,
                    "ch4": 13.0 + i * 1.1,
                    "c2h2": 0.4 + (i % 4) * 0.6,
                    "co": 210.0 + i * 6.0,
                    "c2h4": 15.0 + i * 1.8,
                    "c2h6": 10.0 + i * 0.7,
                },
                calib_version=calib_version,
            )
        )
    return normalizer.normalize_batch(samples).frames


class TestDgaRatioReducer(unittest.TestCase):
    def test_single_micro_full_batch_equivalence(self) -> None:
        frames = _build_frames(12)
        reducer = DgaRatioReducer()

        single = reducer.reduce_sharded_batches([[f] for f in frames], calib_version="calib-v1")
        micro = reducer.reduce_sharded_batches(
            [frames[i : i + 3] for i in range(0, len(frames), 3)],
            calib_version="calib-v1",
        )
        full = reducer.reduce_sharded_batches([frames], calib_version="calib-v1")

        for a, b, c in zip(single.feature_vector, micro.feature_vector, full.feature_vector):
            self.assertAlmostEqual(a, c, places=13)
            self.assertAlmostEqual(b, c, places=13)

    def test_arbitrary_shuffle_and_shard_order_invariance(self) -> None:
        frames = list(_build_frames(15))
        reducer = DgaRatioReducer()
        ref = reducer.reduce_sharded_batches([frames], calib_version="calib-v1")

        shuffled = list(frames)
        random.Random(99).shuffle(shuffled)
        sharded = [shuffled[0:4], shuffled[4:9], shuffled[9:]]
        out = reducer.reduce_sharded_batches(sharded, calib_version="calib-v1")

        self.assertEqual(ref.station_active_counts, out.station_active_counts)
        for a, b in zip(ref.feature_vector, out.feature_vector):
            self.assertAlmostEqual(a, b, places=13)

    def test_extreme_ratio_concentrations_stay_finite(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        normalizer = ChannelMaskNormalizer(snap)
        extreme_sample = GasTelemetrySample(
            station_id="CS-EXT",
            transformer_id="T01",
            sample_ts_ms=5000,
            seq_id=1,
            shard_id="sh-ext",
            concentrations_ppm={
                "h2": 1.0e-150,
                "ch4": 1.0e150,
                "c2h2": 1.0e150,
                "co": 1.0e-150,
                "c2h4": 1.0e-150,
                "c2h6": 1.0e150,
            },
        )
        frame = normalizer.normalize_sample(extreme_sample)
        ratios, masks = compute_frame_ratios(frame)
        self.assertEqual(sum(masks.values()), 4)
        for val in ratios.values():
            self.assertTrue(math.isfinite(val))
            self.assertLessEqual(abs(val), 1.0)

    def test_masked_frame_zero_contribution_to_ratios(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        normalizer = ChannelMaskNormalizer(snap)
        frames = list(_build_frames(6))
        masked_sample = GasTelemetrySample(
            station_id="CS-1",
            transformer_id="T01",
            sample_ts_ms=9000,
            seq_id=99,
            shard_id="sh-pad",
            concentrations_ppm={"h2": 5000.0, "ch4": 1.0, "c2h2": 5000.0, "c2h4": 1.0},
            is_calibration_slot=True,
        )
        masked_frame = normalizer.normalize_sample(masked_sample)
        reducer = DgaRatioReducer()
        clean = reducer.reduce_sharded_batches([frames], calib_version="calib-v1")
        with_masked = reducer.reduce_sharded_batches([frames + [masked_frame]], calib_version="calib-v1")
        self.assertEqual(clean.feature_vector, with_masked.feature_vector)
        self.assertEqual(with_masked.masked_count, 1)

    def test_version_mismatch_rejected_on_merge_and_accumulate(self) -> None:
        acc_v1 = StationPartialAccumulator(calib_version="calib-v1", active_count=1)
        acc_v2 = StationPartialAccumulator(calib_version="calib-v2", active_count=1)
        with self.assertRaises(ReductionIntegrityError):
            merge_partial_accumulators(acc_v1, acc_v2)

        frames_v1 = _build_frames(2, calib_version="calib-v1")
        reducer = DgaRatioReducer()
        with self.assertRaises(ReductionIntegrityError):
            reducer.accumulate_frames(frames_v1, calib_version="calib-v2")

    def test_empty_accumulator_finalizes_to_zero_features(self) -> None:
        reducer = DgaRatioReducer()
        empty = StationPartialAccumulator(calib_version="calib-v1")
        summary = reducer.finalize_summary(empty)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.feature_vector, (0.0,) * 10)


if __name__ == "__main__":
    unittest.main()
