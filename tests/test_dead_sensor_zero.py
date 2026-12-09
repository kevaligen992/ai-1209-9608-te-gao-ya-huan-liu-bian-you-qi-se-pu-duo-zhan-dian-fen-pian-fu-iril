"""Unit tests for masked PPM channel normalization and moment stability."""

import math
import unittest

from hvdc_dga_fusion.dead_sensor_zero.service import (
    ChannelMaskNormalizer,
    combine_channel_moments,
    compute_safe_channel_stats,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.substation_gas_feed.contracts import GasTelemetrySample


def _snap(version: str = "calib-v1") -> CalibrationSnapshot:
    return CalibrationSnapshot(
        calib_version=version,
        baselines_ppm=dict(DEFAULT_BASELINES_PPM),
        scales_ppm=dict(DEFAULT_SCALES_PPM),
    )


class TestDeadSensorZero(unittest.TestCase):
    def test_calibration_and_padding_slots_yield_strict_zero_contribution(self) -> None:
        normalizer = ChannelMaskNormalizer(_snap())
        live = GasTelemetrySample(
            station_id="CS-01", transformer_id="T01", sample_ts_ms=1000, seq_id=1, shard_id="sh-1",
            concentrations_ppm={"h2": 46.0, "ch4": 23.5, "c2h2": 1.6, "co": 305.0, "c2h4": 28.0, "c2h6": 18.5},
        )
        calib_pad = GasTelemetrySample(
            station_id="CS-01", transformer_id="T01", sample_ts_ms=1001, seq_id=2, shard_id="sh-1",
            concentrations_ppm={"h2": 99999.0, "ch4": 99999.0, "c2h2": 9999.0, "co": 99999.0, "c2h4": 9999.0, "c2h6": 9999.0},
            is_calibration_slot=True,
        )
        zero_mask = GasTelemetrySample(
            station_id="CS-01", transformer_id="T01", sample_ts_ms=1002, seq_id=3, shard_id="sh-1",
            concentrations_ppm={"h2": 77777.0, "ch4": 77777.0}, slot_mask=0,
        )
        stats_clean = normalizer.normalize_batch([live])
        stats_padded = normalizer.normalize_batch([live, calib_pad, zero_mask])

        self.assertEqual(stats_padded.active_frame_count, 1)
        self.assertEqual(stats_padded.masked_frame_count, 2)
        self.assertEqual(stats_clean.channel_summary(), stats_padded.channel_summary())

    def test_sentinel_channels_masked_individually(self) -> None:
        normalizer = ChannelMaskNormalizer(_snap())
        sample = GasTelemetrySample(
            station_id="CS-01", transformer_id="T01", sample_ts_ms=1000, seq_id=1, shard_id="sh-1",
            concentrations_ppm={"h2": 46.0, "ch4": -9999.0, "c2h2": -999.0, "co": None, "c2h4": float("inf"), "c2h6": 18.5},
        )
        frame = normalizer.normalize_sample(sample)
        self.assertEqual(frame.channel_mask["h2"], 1)
        self.assertEqual(frame.channel_mask["ch4"], 0)
        self.assertEqual(frame.channel_mask["c2h2"], 0)
        self.assertEqual(frame.channel_mask["co"], 0)
        self.assertEqual(frame.channel_mask["c2h4"], 0)
        self.assertEqual(frame.channel_mask["c2h6"], 1)
        self.assertEqual(frame.scaled_z["ch4"], 0.0)

    def test_large_offset_variance_no_cancellation_loss(self) -> None:
        offset = 1.0e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        summary = compute_safe_channel_stats(vals, channel="co")
        self.assertAlmostEqual(float(summary["mean"]), offset + 2.5, places=6)
        self.assertAlmostEqual(float(summary["variance"]), 1.25, places=9)

    def test_zero_variance_guard_avoids_divide_by_zero(self) -> None:
        normalizer = ChannelMaskNormalizer(_snap())
        constant_vals = [55.25, 55.25, 55.25, 55.25]
        summary = compute_safe_channel_stats(constant_vals, channel="h2")
        self.assertEqual(summary["variance"], 0.0)
        self.assertEqual(summary["std"], 0.0)

        samples = [
            GasTelemetrySample(
                station_id="CS-01",
                transformer_id="T01",
                sample_ts_ms=1000 + i,
                seq_id=i,
                shard_id="sh-1",
                concentrations_ppm={"h2": 55.25},
            )
            for i in range(4)
        ]
        batch_stats = normalizer.normalize_batch(samples)
        z_scores = normalizer.zscore_against_moments(constant_vals, batch_stats.channel_moments["h2"])
        self.assertEqual(z_scores, (0.0, 0.0, 0.0, 0.0))

    def test_extreme_magnitude_overflow_and_underflow_protection(self) -> None:
        huge = compute_safe_channel_stats([1.0e150, 2.0e150, 3.0e150], channel="h2")
        tiny = compute_safe_channel_stats([1.0e-150, 2.0e-150, 3.0e-150], channel="c2h2")
        self.assertTrue(math.isfinite(float(huge["std"])))
        self.assertGreater(float(huge["std"]), 0.0)
        self.assertTrue(math.isfinite(float(tiny["mean"])))
        self.assertGreater(float(tiny["mean"]), 0.0)

    def test_associative_moment_merge_matches_full_batch(self) -> None:
        normalizer = ChannelMaskNormalizer(_snap())
        samples = [
            GasTelemetrySample(
                station_id="CS-01",
                transformer_id="T01",
                sample_ts_ms=1000 + i * 10,
                seq_id=i,
                shard_id="sh-1",
                concentrations_ppm={"h2": 20.0 + i * 3.5, "co": 1.0e8 + i * 2.0},
            )
            for i in range(6)
        ]
        full = normalizer.normalize_batch(samples)
        part_a = normalizer.normalize_batch(samples[:2])
        part_b = normalizer.normalize_batch(samples[2:])
        merged_h2 = combine_channel_moments(part_a.channel_moments["h2"], part_b.channel_moments["h2"])
        merged_co = combine_channel_moments(part_a.channel_moments["co"], part_b.channel_moments["co"])

        self.assertAlmostEqual(
            float(merged_h2.to_summary()["variance"]),
            float(full.channel_moments["h2"].to_summary()["variance"]),
            places=10,
        )
        self.assertAlmostEqual(
            float(merged_co.to_summary()["variance"]),
            float(full.channel_moments["co"].to_summary()["variance"]),
            places=10,
        )


if __name__ == "__main__":
    unittest.main()
