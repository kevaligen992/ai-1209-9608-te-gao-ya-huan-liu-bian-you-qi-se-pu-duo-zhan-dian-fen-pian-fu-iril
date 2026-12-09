"""Unit tests for substation DGA telemetry intake, causal cutoff, and slicing."""

import unittest

from hvdc_dga_fusion.substation_gas_feed.contracts import (
    FeedValidationError,
    GasTelemetrySample,
)
from hvdc_dga_fusion.substation_gas_feed.service import (
    FeedBatchSlicer,
    canonical_sample_key,
    parse_telemetry_payload,
)


def _sample(
    station: str = "CS-01",
    ts_ms: int = 1000,
    seq: int = 1,
    shard: str = "sh-1",
    is_calib: bool = False,
    slot_mask: int = 1,
    h2: float | None = 30.0,
    c2h2: float | None = 0.5,
) -> GasTelemetrySample:
    return GasTelemetrySample(
        station_id=station,
        transformer_id="T01",
        sample_ts_ms=ts_ms,
        seq_id=seq,
        shard_id=shard,
        concentrations_ppm={
            "h2": h2,
            "ch4": 15.0,
            "c2h2": c2h2,
            "co": 220.0,
            "c2h4": 14.0,
            "c2h6": 10.0,
        },
        is_calibration_slot=is_calib,
        slot_mask=slot_mask,
    )


class TestSubstationGasFeed(unittest.TestCase):
    def test_parse_valid_and_invalid_payloads(self) -> None:
        records = [
            {
                "station_id": "CS-EAST",
                "transformer_id": "T02",
                "sample_ts_ms": 1700000001000,
                "seq_id": 7,
                "shard_id": "sh-east-1",
                "concentrations_ppm": {"H2": 32.5, "CH4": 14.0, "C2H2": 0.6, "CO": 215.0},
            }
        ]
        parsed = parse_telemetry_payload(records)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].concentrations_ppm["h2"], 32.5)
        self.assertIsNone(parsed[0].concentrations_ppm["c2h4"])

        with self.assertRaises(FeedValidationError):
            parse_telemetry_payload([{"station_id": "", "transformer_id": "T01", "sample_ts_ms": 10, "concentrations_ppm": {}}])

    def test_causal_cutoff_excludes_future_samples(self) -> None:
        slicer = FeedBatchSlicer()
        items = [
            _sample(ts_ms=1000, seq=1, shard="sh-past"),
            _sample(ts_ms=2000, seq=2, shard="sh-boundary"),
            _sample(ts_ms=2001, seq=3, shard="sh-future-a"),
            _sample(ts_ms=9999, seq=4, shard="sh-future-b"),
        ]
        report = slicer.ingest_stream(items, cutoff_ts_ms=2000)
        self.assertEqual(report.active_accepted, 2)
        self.assertEqual(report.causal_future_excluded, 2)
        self.assertEqual(report.excluded_future_shards, ("sh-future-a", "sh-future-b"))

    def test_calibration_slot_and_padding_mask_excluded(self) -> None:
        slicer = FeedBatchSlicer()
        items = [
            _sample(ts_ms=1000, seq=1, is_calib=False, slot_mask=1),
            _sample(ts_ms=1100, seq=2, is_calib=True, slot_mask=1, h2=9999.0),
            _sample(ts_ms=1200, seq=3, is_calib=False, slot_mask=0, h2=8888.0),
        ]
        report = slicer.ingest_stream(items)
        self.assertEqual(report.active_accepted, 1)
        self.assertEqual(report.calibration_or_pad_masked, 2)

    def test_sentinel_only_sample_masked(self) -> None:
        dead = GasTelemetrySample(
            station_id="CS-01",
            transformer_id="T01",
            sample_ts_ms=1000,
            seq_id=1,
            shard_id="sh-dead",
            concentrations_ppm={"h2": -9999.0, "ch4": None, "c2h2": float("nan")},
        )
        slicer = FeedBatchSlicer()
        report = slicer.ingest_stream([dead])
        self.assertEqual(report.active_accepted, 0)
        self.assertEqual(report.calibration_or_pad_masked, 1)

    def test_canonical_digest_invariant_to_arrival_order(self) -> None:
        slicer = FeedBatchSlicer()
        ordered = [
            _sample(station="CS-A", ts_ms=1000, seq=1),
            _sample(station="CS-B", ts_ms=1000, seq=2),
            _sample(station="CS-A", ts_ms=2000, seq=3),
        ]
        reversed_items = list(reversed(ordered))
        rep1 = slicer.ingest_stream(ordered)
        rep2 = slicer.ingest_stream(reversed_items)
        self.assertEqual(rep1.canonical_digest, rep2.canonical_digest)
        self.assertEqual(
            [canonical_sample_key(s) for s in rep1.retained_samples],
            [canonical_sample_key(s) for s in rep2.retained_samples],
        )

    def test_micro_batch_and_station_shard_slicing(self) -> None:
        slicer = FeedBatchSlicer()
        items = [_sample(station=f"CS-{i % 2}", ts_ms=1000 + i * 10, seq=i) for i in range(7)]
        batches = slicer.slice_micro_batches(items, batch_size=3)
        self.assertEqual([len(b.samples) for b in batches], [3, 3, 1])

        shards = slicer.group_by_station_shards(items)
        self.assertEqual([b.batch_id for b in shards], ["shard-CS-0", "shard-CS-1"])
        with self.assertRaises(FeedValidationError):
            slicer.slice_micro_batches(items, batch_size=0)


if __name__ == "__main__":
    unittest.main()
