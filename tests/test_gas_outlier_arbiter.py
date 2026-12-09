"""Unit tests for switching-transient gas gating and snapshot fence."""

import unittest

from hvdc_dga_fusion.dga_ratio_reducer.contracts import ReducedStationSummary
from hvdc_dga_fusion.gas_outlier_arbiter.contracts import ArbiterFenceError
from hvdc_dga_fusion.gas_outlier_arbiter.service import GasOutlierArbiter
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.oil_fault_accum.contracts import WeightUpdateDelta


def _summary(
    z_map: dict[str, float],
    calib_version: str = "calib-v1",
    shard_ids: tuple[str, ...] = ("sh-1",),
    active_count: int = 4,
) -> ReducedStationSummary:
    mean_r = {"ch4_h2": 0.1, "c2h2_c2h4": 0.1, "c2h4_c2h6": 0.1, "co_h2": 0.1}
    return ReducedStationSummary(
        calib_version=calib_version,
        active_count=active_count,
        masked_count=0,
        mean_scaled_z=z_map,
        mean_ratios=mean_r,
        station_active_counts={"CS-01": active_count},
        shard_ids=shard_ids,
        feature_vector=tuple(z_map.values()) + tuple(mean_r.values()),
    )


def _snap(version: str = "calib-v1", lock_rev: int = 1) -> CalibrationSnapshot:
    return CalibrationSnapshot(
        calib_version=version,
        baselines_ppm=dict(DEFAULT_BASELINES_PPM),
        scales_ppm=dict(DEFAULT_SCALES_PPM),
        lock_rev=lock_rev,
    )


class TestGasOutlierArbiter(unittest.TestCase):
    def test_nominal_operating_envelope_accepted_unattenuated(self) -> None:
        arbiter = GasOutlierArbiter(_snap())
        summary = _summary({"h2": 0.6, "ch4": 0.4, "c2h2": 0.2, "co": 0.5, "c2h4": 0.3, "c2h6": 0.1})
        decision = arbiter.evaluate_summary(summary)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.attenuation_factor, 1.0)
        self.assertEqual(decision.classification, "nominal_accepted")

    def test_isolated_switching_transient_spike_is_attenuated(self) -> None:
        arbiter = GasOutlierArbiter(_snap(), spike_z_threshold=6.5, spike_attenuation=0.35)
        summary = _summary({"h2": 11.5, "ch4": 0.2, "c2h2": 0.1, "co": 0.2, "c2h4": 0.1, "c2h6": 0.1})
        decision = arbiter.evaluate_summary(summary)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.attenuation_factor, 0.35)
        self.assertEqual(decision.classification, "switching_transient_attenuated")

    def test_coherent_multi_gas_fault_preserved(self) -> None:
        arbiter = GasOutlierArbiter(_snap(), spike_z_threshold=6.5, spike_attenuation=0.35)
        summary = _summary({"h2": 7.8, "ch4": 3.4, "c2h2": 4.2, "co": 0.5, "c2h4": 2.9, "c2h6": 0.8})
        decision = arbiter.evaluate_summary(summary)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.attenuation_factor, 1.0)
        self.assertEqual(decision.classification, "coherent_incipient_fault")

    def test_stale_calibration_version_blocked_by_fence(self) -> None:
        arbiter = GasOutlierArbiter(_snap("calib-v1", lock_rev=3))
        arbiter.sync_fence(_snap("calib-v1", lock_rev=4), invalidated_versions=["calib-v2"])
        stale_summary = _summary({"h2": 1.0, "ch4": 0.5, "c2h2": 0.2, "co": 0.4, "c2h4": 0.3, "c2h6": 0.2}, calib_version="calib-v2")
        decision = arbiter.evaluate_summary(stale_summary, strict_fence=False)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.classification, "stale_snapshot_blocked")

        with self.assertRaises(ArbiterFenceError):
            arbiter.evaluate_summary(stale_summary, strict_fence=True)

    def test_retracted_shard_blocked_on_summary_and_delta(self) -> None:
        arbiter = GasOutlierArbiter(_snap("calib-v1", lock_rev=2))
        arbiter.sync_fence(_snap("calib-v1", lock_rev=3), retracted_shards=["sh-bad"])
        bad_summary = _summary({"h2": 0.5, "ch4": 0.5, "c2h2": 0.1, "co": 0.1, "c2h4": 0.1, "c2h6": 0.1}, shard_ids=("sh-good", "sh-bad"))
        decision = arbiter.evaluate_summary(bad_summary)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.blocked_shards, ("sh-bad",))

        delta = WeightUpdateDelta(
            calib_version="calib-v1",
            shard_ids=("sh-bad",),
            active_samples=2,
            raw_norm=0.2,
            clipped_norm=0.2,
            was_clipped=False,
            delta_flat=(0.01,) * 16,
            signatures=(0.1, 0.1, 0.1, 0.1),
        )
        with self.assertRaises(ArbiterFenceError):
            arbiter.verify_delta_fence(delta)

    def test_non_finite_summary_quarantined(self) -> None:
        arbiter = GasOutlierArbiter(_snap())
        nan_summary = _summary({"h2": float("nan"), "ch4": 0.5, "c2h2": 0.1, "co": 0.1, "c2h4": 0.1, "c2h6": 0.1})
        decision = arbiter.evaluate_summary(nan_summary)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.classification, "non_finite_reading")
        self.assertGreaterEqual(len(arbiter.quarantined_events), 1)


if __name__ == "__main__":
    unittest.main()
