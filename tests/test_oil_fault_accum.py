"""Unit tests for oil fault classifier accumulation, clipping, and version isolation."""

import math
import unittest

from hvdc_dga_fusion.dga_ratio_reducer.contracts import ReducedStationSummary
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.oil_fault_accum.contracts import (
    FAULT_CLASSES,
    FAULT_WEIGHT_LEN,
    FaultAccumulationError,
)
from hvdc_dga_fusion.oil_fault_accum.service import (
    OilFaultAccumulator,
    safe_l2_norm,
    stable_softmax,
)


def _summary(
    calib_version: str = "calib-v1",
    active_count: int = 4,
    c2h2_z: float = 0.2,
    h2_z: float = 0.3,
) -> ReducedStationSummary:
    mean_z = {
        "h2": h2_z,
        "ch4": 0.4,
        "c2h2": c2h2_z,
        "co": 0.1,
        "c2h4": 0.5,
        "c2h6": 0.2,
    }
    mean_r = {
        "ch4_h2": -0.1,
        "c2h2_c2h4": 0.2 if c2h2_z > 1.0 else -0.4,
        "c2h4_c2h6": 0.1,
        "co_h2": 0.2,
    }
    return ReducedStationSummary(
        calib_version=calib_version,
        active_count=active_count,
        masked_count=0,
        mean_scaled_z=mean_z,
        mean_ratios=mean_r,
        station_active_counts={"CS-01": active_count},
        shard_ids=("sh-1",),
        feature_vector=tuple(mean_z.values()) + tuple(mean_r.values()),
    )


class TestOilFaultAccum(unittest.TestCase):
    def test_stable_softmax_handles_extreme_logits(self) -> None:
        probs = stable_softmax([10000.0, 9999.0, 9998.0, -5000.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertGreater(probs[0], probs[1])

    def test_safe_l2_norm_handles_extreme_magnitudes(self) -> None:
        n_big = safe_l2_norm([1.0e160, 1.0e160])
        self.assertTrue(math.isfinite(n_big))
        self.assertAlmostEqual(n_big / 1.0e160, math.sqrt(2.0), places=10)
        self.assertEqual(safe_l2_norm([0.0, 0.0]), 0.0)

    def test_norm_clipping_bounds_large_delta(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
            clip_norm=0.05,
        )
        acc = OilFaultAccumulator(snap, learning_rate=1.0)
        delta = acc.compute_delta(_summary(c2h2_z=5.0, h2_z=3.0))
        self.assertTrue(delta.was_clipped)
        self.assertAlmostEqual(safe_l2_norm(delta.delta_flat), 0.05, places=10)

    def test_empty_or_zero_attenuation_produces_zero_delta(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        acc = OilFaultAccumulator(snap)
        delta_empty = acc.compute_delta(_summary(active_count=0))
        delta_zero = acc.compute_delta(_summary(active_count=4), attenuation=0.0)
        self.assertEqual(delta_empty.delta_flat, (0.0,) * FAULT_WEIGHT_LEN)
        self.assertEqual(delta_zero.delta_flat, (0.0,) * FAULT_WEIGHT_LEN)

    def test_exponential_decay_and_prediction_probabilities(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
            decay_factor=0.9,
        )
        acc = OilFaultAccumulator(snap)
        delta = acc.compute_delta(_summary(c2h2_z=4.0, h2_z=1.5))
        score = acc.apply_delta(delta)
        self.assertIn(score.predicted_fault, FAULT_CLASSES)
        self.assertAlmostEqual(sum(score.class_probabilities.values()), 1.0, places=10)
        self.assertEqual(score.step_count, 1)

    def test_quarantined_and_mismatched_version_blocked(self) -> None:
        snap_v1 = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        snap_v2 = CalibrationSnapshot(
            calib_version="calib-v2",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        acc = OilFaultAccumulator(snap_v2)
        stale_delta = acc.compute_delta(_summary(calib_version="calib-v2"))

        # Roll back to v1 and quarantine v2
        acc.sync_from_snapshot(snap_v1, quarantined_versions=["calib-v2"])
        with self.assertRaises(FaultAccumulationError):
            acc.apply_delta(stale_delta)
        with self.assertRaises(FaultAccumulationError):
            acc.compute_delta(_summary(calib_version="calib-v2"))


if __name__ == "__main__":
    unittest.main()
