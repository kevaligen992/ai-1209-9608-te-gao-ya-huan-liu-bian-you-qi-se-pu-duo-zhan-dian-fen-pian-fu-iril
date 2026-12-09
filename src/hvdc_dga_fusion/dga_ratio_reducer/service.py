"""Deterministic DGA ratio extraction and associative multi-shard reduction."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from hvdc_dga_fusion.dead_sensor_zero.contracts import NormalizedSampleFrame
from hvdc_dga_fusion.dga_ratio_reducer.contracts import (
    DGA_RATIO_KEYS,
    ReducedStationSummary,
    ReductionIntegrityError,
    StationPartialAccumulator,
)
from hvdc_dga_fusion.substation_gas_feed.contracts import GAS_CHANNELS

_REDUCE_PREC = 38
_RATIO_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("ch4_h2", "ch4", "h2"),
    ("c2h2_c2h4", "c2h2", "c2h4"),
    ("c2h4_c2h6", "c2h4", "c2h6"),
    ("co_h2", "co", "h2"),
)


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _bounded_log_ratio(num: float, denom: float, floor_ppm: float) -> float:
    """Compute overflow-free log-ratio squashed smoothly into (-1, 1)."""
    safe_num = max(abs(float(num)), floor_ppm)
    safe_denom = max(abs(float(denom)), floor_ppm)
    log_diff = math.log(safe_num) - math.log(safe_denom)
    return math.tanh(log_diff / 6.0)


def compute_frame_ratios(
    frame: NormalizedSampleFrame,
    floor_ppm: float = 1e-6,
) -> tuple[dict[str, float], dict[str, int]]:
    """Derive stabilized gas ratio indicators from active channels only."""
    if not frame.is_contributing():
        return {k: 0.0 for k in DGA_RATIO_KEYS}, {k: 0 for k in DGA_RATIO_KEYS}

    ratios: dict[str, float] = {}
    masks: dict[str, int] = {}
    for ratio_key, num_gas, denom_gas in _RATIO_PAIRS:
        if (
            frame.channel_mask.get(num_gas, 0) == 1
            and frame.channel_mask.get(denom_gas, 0) == 1
        ):
            num_val = frame.raw_valid_ppm[num_gas]
            denom_val = frame.raw_valid_ppm[denom_gas]
            ratios[ratio_key] = _bounded_log_ratio(num_val, denom_val, floor_ppm)
            masks[ratio_key] = 1
        else:
            ratios[ratio_key] = 0.0
            masks[ratio_key] = 0
    return ratios, masks


def merge_partial_accumulators(
    left: StationPartialAccumulator,
    right: StationPartialAccumulator,
) -> StationPartialAccumulator:
    """Associatively combine two partial station accumulators."""
    if left.calib_version != right.calib_version:
        raise ReductionIntegrityError(
            f"cannot merge accumulators across versions: {left.calib_version} vs {right.calib_version}"
        )
    if right.active_count == 0 and right.masked_count == 0:
        return left
    if left.active_count == 0 and left.masked_count == 0:
        return right

    with localcontext() as ctx:
        ctx.prec = _REDUCE_PREC
        z_sums = {
            gas: left.z_sums.get(gas, Decimal("0")) + right.z_sums.get(gas, Decimal("0"))
            for gas in GAS_CHANNELS
        }
        z_counts = {
            gas: left.z_counts.get(gas, 0) + right.z_counts.get(gas, 0)
            for gas in GAS_CHANNELS
        }
        ratio_sums = {
            rk: left.ratio_sums.get(rk, Decimal("0")) + right.ratio_sums.get(rk, Decimal("0"))
            for rk in DGA_RATIO_KEYS
        }
        ratio_counts = {
            rk: left.ratio_counts.get(rk, 0) + right.ratio_counts.get(rk, 0)
            for rk in DGA_RATIO_KEYS
        }
    station_counts = dict(left.station_active_counts)
    for st_id, cnt in right.station_active_counts.items():
        station_counts[st_id] = station_counts.get(st_id, 0) + cnt

    return StationPartialAccumulator(
        calib_version=left.calib_version,
        active_count=left.active_count + right.active_count,
        masked_count=left.masked_count + right.masked_count,
        z_sums=z_sums,
        z_counts=z_counts,
        ratio_sums=ratio_sums,
        ratio_counts=ratio_counts,
        station_active_counts=dict(sorted(station_counts.items())),
        shard_ids=left.shard_ids | right.shard_ids,
    )


class DgaRatioReducer:
    """Reduces normalized substation frames into invariant feature summaries."""

    def __init__(self, ratio_floor_ppm: float = 1e-6) -> None:
        self._ratio_floor_ppm = float(ratio_floor_ppm)

    def accumulate_frames(
        self,
        frames: Iterable[NormalizedSampleFrame],
        calib_version: str,
    ) -> StationPartialAccumulator:
        """Accumulate canonicalized frames with strict zero-contribution for masked slots."""
        sorted_frames = sorted(
            frames,
            key=lambda f: (f.station_id, f.sample_ts_ms, f.seq_id, f.transformer_id, f.shard_id),
        )
        z_sums: dict[str, Decimal] = {gas: Decimal("0") for gas in GAS_CHANNELS}
        z_counts: dict[str, int] = {gas: 0 for gas in GAS_CHANNELS}
        ratio_sums: dict[str, Decimal] = {rk: Decimal("0") for rk in DGA_RATIO_KEYS}
        ratio_counts: dict[str, int] = {rk: 0 for rk in DGA_RATIO_KEYS}
        station_counts: dict[str, int] = {}
        shard_ids: set[str] = set()
        active_count = 0
        masked_count = 0

        with localcontext() as ctx:
            ctx.prec = _REDUCE_PREC
            for frame in sorted_frames:
                if frame.calib_version != calib_version:
                    raise ReductionIntegrityError(
                        f"frame version {frame.calib_version} != target {calib_version}"
                    )
                if not frame.is_contributing():
                    masked_count += 1
                    continue
                active_count += 1
                shard_ids.add(frame.shard_id)
                station_counts[frame.station_id] = station_counts.get(frame.station_id, 0) + 1
                for gas in GAS_CHANNELS:
                    if frame.channel_mask.get(gas, 0) == 1:
                        z_sums[gas] += _dec(frame.scaled_z[gas])
                        z_counts[gas] += 1
                ratios, r_masks = compute_frame_ratios(frame, self._ratio_floor_ppm)
                for rk in DGA_RATIO_KEYS:
                    if r_masks[rk] == 1:
                        ratio_sums[rk] += _dec(ratios[rk])
                        ratio_counts[rk] += 1

        return StationPartialAccumulator(
            calib_version=calib_version,
            active_count=active_count,
            masked_count=masked_count,
            z_sums=z_sums,
            z_counts=z_counts,
            ratio_sums=ratio_sums,
            ratio_counts=ratio_counts,
            station_active_counts=dict(sorted(station_counts.items())),
            shard_ids=frozenset(shard_ids),
        )

    def finalize_summary(
        self,
        acc: StationPartialAccumulator,
    ) -> ReducedStationSummary:
        """Convert high-precision partial accumulator into deterministic float64 summary."""
        mean_z: dict[str, float] = {}
        mean_ratios: dict[str, float] = {}
        with localcontext() as ctx:
            ctx.prec = _REDUCE_PREC
            for gas in GAS_CHANNELS:
                cnt = acc.z_counts.get(gas, 0)
                mean_z[gas] = float(acc.z_sums[gas] / Decimal(cnt)) if cnt > 0 else 0.0
            for rk in DGA_RATIO_KEYS:
                cnt = acc.ratio_counts.get(rk, 0)
                mean_ratios[rk] = float(acc.ratio_sums[rk] / Decimal(cnt)) if cnt > 0 else 0.0

        feature_vec = tuple(mean_z[g] for g in GAS_CHANNELS) + tuple(
            mean_ratios[k] for k in DGA_RATIO_KEYS
        )
        return ReducedStationSummary(
            calib_version=acc.calib_version,
            active_count=acc.active_count,
            masked_count=acc.masked_count,
            mean_scaled_z=mean_z,
            mean_ratios=mean_ratios,
            station_active_counts=dict(sorted(acc.station_active_counts.items())),
            shard_ids=tuple(sorted(acc.shard_ids)),
            feature_vector=feature_vec,
        )

    def reduce_sharded_batches(
        self,
        batch_frames: Sequence[Sequence[NormalizedSampleFrame]],
        calib_version: str,
    ) -> ReducedStationSummary:
        """Reduce multiple micro-batches or station shards via associative tree merge."""
        acc = StationPartialAccumulator(calib_version=calib_version)
        for chunk in batch_frames:
            part = self.accumulate_frames(chunk, calib_version=calib_version)
            acc = merge_partial_accumulators(acc, part)
        return self.finalize_summary(acc)
