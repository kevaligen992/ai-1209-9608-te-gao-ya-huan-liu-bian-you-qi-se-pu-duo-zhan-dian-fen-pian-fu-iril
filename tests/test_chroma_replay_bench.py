"""Unit tests for five-mode parity verification, fault replay, and bench probe."""

import unittest

from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)


def _snap() -> CalibrationSnapshot:
    return CalibrationSnapshot(
        calib_version="calib-v1",
        baselines_ppm=dict(DEFAULT_BASELINES_PPM),
        scales_ppm=dict(DEFAULT_SCALES_PPM),
    )


class TestChromaReplayBench(unittest.TestCase):
    def test_five_mode_parity_strictly_equivalent(self) -> None:
        samples = generate_synthetic_station_stream(36, seed=42)
        verifier = ChromaReplayVerifier(tolerance=1e-12)
        report = verifier.run_parity_suite(samples, snapshot=_snap(), micro_batch_size=5)
        self.assertTrue(report.all_modes_equivalent)
        self.assertLessEqual(report.max_feature_diff, 1e-12)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_parity_with_causal_cutoff_excludes_future_equally(self) -> None:
        samples = generate_synthetic_station_stream(30, seed=7)
        cutoff = samples[18].sample_ts_ms
        verifier = ChromaReplayVerifier(tolerance=1e-12)
        report = verifier.run_parity_suite(
            samples,
            snapshot=_snap(),
            micro_batch_size=4,
            cutoff_ts_ms=cutoff,
        )
        self.assertTrue(report.all_modes_equivalent)
        self.assertGreater(report.active_samples, 0)
        self.assertLess(report.active_samples, len(samples))

    def test_adversarial_fault_replay_all_checks_pass(self) -> None:
        verifier = ChromaReplayVerifier()
        report = verifier.run_adversarial_fault_replay()
        self.assertTrue(report.passed)
        self.assertTrue(all(report.checks.values()))

    def test_linear_benchmark_lightweight_probe(self) -> None:
        verifier = ChromaReplayVerifier()
        report = verifier.run_linear_benchmark(items=160, micro_batch_size=16)
        self.assertTrue(report.linear_budget_ok)
        self.assertGreater(report.throughput_samples_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)

    def test_synthetic_stream_generation_deterministic(self) -> None:
        s1 = generate_synthetic_station_stream(20, seed=123)
        s2 = generate_synthetic_station_stream(20, seed=123)
        self.assertEqual(s1, s2)
        self.assertTrue(any(item.is_calibration_slot for item in s1))
        self.assertTrue(any(item.slot_mask == 0 for item in s1))

    def test_empty_stream_parity_returns_zero_diffs(self) -> None:
        verifier = ChromaReplayVerifier()
        report = verifier.run_parity_suite([], snapshot=_snap(), micro_batch_size=3)
        self.assertTrue(report.all_modes_equivalent)
        self.assertEqual(report.active_samples, 0)
        self.assertEqual(report.max_feature_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
