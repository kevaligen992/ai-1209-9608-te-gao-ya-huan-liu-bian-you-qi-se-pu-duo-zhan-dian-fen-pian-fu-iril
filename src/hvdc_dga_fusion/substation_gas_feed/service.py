"""Intake parsing, causal cutoff filtering, and micro-batch slicing service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from hvdc_dga_fusion.substation_gas_feed.contracts import (
    DEFAULT_SENTINELS,
    GAS_CHANNELS,
    ChromatographBatch,
    FeedValidationError,
    GasTelemetrySample,
    StationFeedReport,
    coerce_channel_map,
)


def is_valid_reading(
    value: float | None,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
) -> bool:
    """Return True if a single gas concentration reading is finite and unmasked."""
    if value is None or isinstance(value, bool):
        return False
    num = float(value)
    return math.isfinite(num) and (num not in sentinels)


def canonical_sample_key(sample: GasTelemetrySample) -> tuple[str, int, int, str, str]:
    """Deterministic cross-station sort key immune to arrival interleaving."""
    return (
        sample.station_id,
        sample.sample_ts_ms,
        sample.seq_id,
        sample.transformer_id,
        sample.shard_id,
    )


def parse_telemetry_payload(
    records: Sequence[Mapping[str, object]],
    default_calib_version: str = "calib-v1",
) -> tuple[GasTelemetrySample, ...]:
    """Convert raw JSON-like telemetry dictionaries into validated sample records."""
    parsed: list[GasTelemetrySample] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise FeedValidationError(f"record[{idx}] must be an object")
        raw_channels = rec.get("concentrations_ppm")
        if not isinstance(raw_channels, Mapping):
            raise FeedValidationError(f"record[{idx}] missing concentrations_ppm map")
        station_id = str(rec.get("station_id", "")).strip()
        transformer_id = str(rec.get("transformer_id", "")).strip()
        shard_id = str(rec.get("shard_id", f"shard-{idx}")).strip()
        try:
            sample_ts_ms = int(rec["sample_ts_ms"])  # type: ignore[arg-type]
            seq_id = int(rec.get("seq_id", idx))  # type: ignore[arg-type]
            slot_mask = int(rec.get("slot_mask", 1))  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as exc:
            raise FeedValidationError(f"record[{idx}] invalid timestamp/sequence") from exc
        is_calib = bool(rec.get("is_calibration_slot", False))
        calib_version = str(rec.get("calib_version") or default_calib_version).strip()
        parsed.append(
            GasTelemetrySample(
                station_id=station_id,
                transformer_id=transformer_id,
                sample_ts_ms=sample_ts_ms,
                seq_id=seq_id,
                shard_id=shard_id,
                concentrations_ppm=coerce_channel_map(raw_channels),
                is_calibration_slot=is_calib,
                slot_mask=slot_mask,
                calib_version=calib_version,
            )
        )
    return tuple(parsed)


def _digest_samples(samples: Sequence[GasTelemetrySample]) -> str:
    hasher = hashlib.sha256()
    for item in samples:
        payload = {
            "station_id": item.station_id,
            "transformer_id": item.transformer_id,
            "sample_ts_ms": item.sample_ts_ms,
            "seq_id": item.seq_id,
            "shard_id": item.shard_id,
            "channels": {
                gas: item.concentrations_ppm.get(gas)
                for gas in GAS_CHANNELS
                if is_valid_reading(item.concentrations_ppm.get(gas))
            },
        }
        hasher.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()[:16]


class FeedBatchSlicer:
    """Sanitizes incoming station streams, enforces causal cutoffs, and slices micro-batches."""

    def __init__(
        self,
        sentinels: frozenset[float] = DEFAULT_SENTINELS,
        default_calib_version: str = "calib-v1",
    ) -> None:
        self._sentinels = sentinels
        self._default_calib_version = default_calib_version

    def ingest_stream(
        self,
        samples: Iterable[GasTelemetrySample],
        cutoff_ts_ms: int | None = None,
        retracted_shards: frozenset[str] = frozenset(),
    ) -> StationFeedReport:
        """Filter causal future frames, retracted shards, and masked slots canonically."""
        total = 0
        masked_count = 0
        future_count = 0
        station_counts: dict[str, int] = {}
        excluded_future_shards: set[str] = set()
        retained: list[GasTelemetrySample] = []

        for sample in samples:
            total += 1
            if cutoff_ts_ms is not None and sample.sample_ts_ms > cutoff_ts_ms:
                future_count += 1
                excluded_future_shards.add(sample.shard_id)
                continue
            if sample.shard_id in retracted_shards:
                masked_count += 1
                continue
            if not sample.is_slot_active():
                masked_count += 1
                continue
            if not sample.active_channels(self._sentinels):
                masked_count += 1
                continue
            retained.append(sample)
            station_counts[sample.station_id] = station_counts.get(sample.station_id, 0) + 1

        retained.sort(key=canonical_sample_key)
        digest = _digest_samples(retained)
        return StationFeedReport(
            total_received=total,
            active_accepted=len(retained),
            calibration_or_pad_masked=masked_count,
            causal_future_excluded=future_count,
            station_counts=dict(sorted(station_counts.items())),
            canonical_digest=digest,
            retained_samples=tuple(retained),
            excluded_future_shards=tuple(sorted(excluded_future_shards)),
        )

    def slice_micro_batches(
        self,
        samples: Sequence[GasTelemetrySample],
        batch_size: int,
        cutoff_ts_ms: int | None = None,
        calib_version: str | None = None,
        batch_prefix: str = "mb",
    ) -> tuple[ChromatographBatch, ...]:
        """Slice canonically ordered samples into deterministic micro-batches."""
        if batch_size <= 0:
            raise FeedValidationError("batch_size must be positive")
        ordered = sorted(samples, key=canonical_sample_key)
        ver = calib_version or self._default_calib_version
        batches: list[ChromatographBatch] = []
        for idx in range(0, len(ordered), batch_size):
            chunk = tuple(ordered[idx : idx + batch_size])
            batches.append(
                ChromatographBatch(
                    batch_id=f"{batch_prefix}-{idx // batch_size:04d}",
                    samples=chunk,
                    cutoff_ts_ms=cutoff_ts_ms,
                    calib_version=ver,
                )
            )
        return tuple(batches)

    def group_by_station_shards(
        self,
        samples: Sequence[GasTelemetrySample],
        cutoff_ts_ms: int | None = None,
        calib_version: str | None = None,
    ) -> tuple[ChromatographBatch, ...]:
        """Group samples by station_id to simulate distributed multi-substation shards."""
        by_station: dict[str, list[GasTelemetrySample]] = {}
        for sample in samples:
            by_station.setdefault(sample.station_id, []).append(sample)
        ver = calib_version or self._default_calib_version
        shards: list[ChromatographBatch] = []
        for station_id in sorted(by_station):
            ordered = tuple(sorted(by_station[station_id], key=canonical_sample_key))
            shards.append(
                ChromatographBatch(
                    batch_id=f"shard-{station_id}",
                    samples=ordered,
                    cutoff_ts_ms=cutoff_ts_ms,
                    calib_version=ver,
                )
            )
        return tuple(shards)
