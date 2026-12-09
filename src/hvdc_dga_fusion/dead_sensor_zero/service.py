"""Masked channel normalization, sentinel zeroing, and stable moment service."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Mapping, Sequence

from hvdc_dga_fusion.dead_sensor_zero.contracts import (
    ChannelMomentState,
    NormalizedSampleFrame,
    ScaledBatchStats,
    SensorScalingError,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import CalibrationSnapshot
from hvdc_dga_fusion.substation_gas_feed.contracts import (
    DEFAULT_SENTINELS,
    GAS_CHANNELS,
    GasTelemetrySample,
)

_HIGH_PREC = 38


def _is_usable_channel(
    raw: float | None,
    sentinels: frozenset[float],
) -> bool:
    if raw is None or isinstance(raw, bool):
        return False
    val = float(raw)
    return math.isfinite(val) and (val not in sentinels)


def _to_decimal_safe(val: float) -> Decimal:
    return Decimal(repr(float(val)))


def combine_channel_moments(
    left: ChannelMomentState,
    right: ChannelMomentState,
) -> ChannelMomentState:
    """Merge two partial channel moment accumulators associatively without cancellation."""
    if left.channel != right.channel:
        raise SensorScalingError(
            f"channel mismatch in merge: {left.channel} vs {right.channel}"
        )
    if right.count == 0:
        return left
    if left.count == 0:
        return right

    with localcontext() as ctx:
        ctx.prec = _HIGH_PREC
        total_n = left.count + right.count
        anchor = left.anchor
        # Express right's shifted sum relative to left's anchor
        right_shifted = (
            Decimal(right.count) * (right.anchor - anchor) + right.shifted_sum
        )
        total_shifted = left.shifted_sum + right_shifted

        mean_l = left.anchor + (left.shifted_sum / Decimal(left.count))
        mean_r = right.anchor + (right.shifted_sum / Decimal(right.count))
        delta = mean_r - mean_l
        merged_sq = (
            left.centered_sq_sum
            + right.centered_sq_sum
            + (delta * delta) * (Decimal(left.count) * Decimal(right.count) / Decimal(total_n))
        )
        max_abs = max(left.max_abs, right.max_abs)
        return ChannelMomentState(
            channel=left.channel,
            count=total_n,
            anchor=anchor,
            shifted_sum=total_shifted,
            centered_sq_sum=merged_sq,
            max_abs=max_abs,
        )


def compute_safe_channel_stats(
    values: Sequence[float],
    channel: str = "h2",
    variance_floor: float = 1e-12,
) -> dict[str, float | int]:
    """Compute offset-stable mean, variance, and std for a sequence of channel readings."""
    if not values:
        return ChannelMomentState(channel=channel).to_summary(variance_floor=variance_floor)

    with localcontext() as ctx:
        ctx.prec = _HIGH_PREC
        d_vals = [_to_decimal_safe(v) for v in values]
        anchor = d_vals[0]
        max_abs = max(abs(x) for x in d_vals)
        scale = max_abs if max_abs > Decimal("0") else Decimal("1")

        shifted_sum = Decimal("0")
        for x in d_vals:
            shifted_sum += x - anchor
        mean_dec = anchor + (shifted_sum / Decimal(len(d_vals)))

        # Scale deviations by max_abs prior to squaring to avoid overflow/underflow
        scaled_sq_sum = Decimal("0")
        for x in d_vals:
            norm_dev = (x - mean_dec) / scale
            scaled_sq_sum += norm_dev * norm_dev
        centered_sq_sum = scaled_sq_sum * scale * scale

        state = ChannelMomentState(
            channel=channel,
            count=len(d_vals),
            anchor=anchor,
            shifted_sum=shifted_sum,
            centered_sq_sum=centered_sq_sum,
            max_abs=max_abs,
        )
        return state.to_summary(variance_floor=variance_floor)


class ChannelMaskNormalizer:
    """Applies calibration baselines/scales while zeroing masked slots and sentinels."""

    def __init__(
        self,
        snapshot: CalibrationSnapshot,
        sentinels: frozenset[float] = DEFAULT_SENTINELS,
        variance_floor: float = 1e-12,
    ) -> None:
        self._snapshot = snapshot
        self._sentinels = sentinels
        self._variance_floor = float(variance_floor)

    @property
    def calib_version(self) -> str:
        return self._snapshot.calib_version

    def update_snapshot(self, snapshot: CalibrationSnapshot) -> None:
        self._snapshot = snapshot

    def normalize_sample(self, sample: GasTelemetrySample) -> NormalizedSampleFrame:
        """Scale a single frame under active calibration snapshot with strict masking."""
        if not sample.is_slot_active():
            zero_z = {gas: 0.0 for gas in GAS_CHANNELS}
            zero_mask = {gas: 0 for gas in GAS_CHANNELS}
            return NormalizedSampleFrame(
                station_id=sample.station_id,
                transformer_id=sample.transformer_id,
                sample_ts_ms=sample.sample_ts_ms,
                seq_id=sample.seq_id,
                shard_id=sample.shard_id,
                calib_version=self._snapshot.calib_version,
                active_weight=0.0,
                scaled_z=zero_z,
                channel_mask=zero_mask,
                raw_valid_ppm={},
            )

        scaled_z: dict[str, float] = {}
        channel_mask: dict[str, int] = {}
        raw_valid: dict[str, float] = {}

        for gas in GAS_CHANNELS:
            raw = sample.concentrations_ppm.get(gas)
            if not _is_usable_channel(raw, self._sentinels):
                scaled_z[gas] = 0.0
                channel_mask[gas] = 0
                continue
            val = float(raw)  # type: ignore[arg-type]
            raw_valid[gas] = val
            channel_mask[gas] = 1
            base = float(self._snapshot.baselines_ppm.get(gas, 0.0))
            scale = float(self._snapshot.scales_ppm.get(gas, 1.0))
            if not math.isfinite(scale) or abs(scale) <= self._variance_floor:
                scaled_z[gas] = 0.0
            else:
                # Use Decimal for baseline subtraction to avoid large-offset cancellation
                with localcontext() as ctx:
                    ctx.prec = _HIGH_PREC
                    diff = _to_decimal_safe(val) - _to_decimal_safe(base)
                    z_dec = diff / _to_decimal_safe(scale)
                    scaled_z[gas] = float(z_dec)

        active_weight = 1.0 if raw_valid else 0.0
        return NormalizedSampleFrame(
            station_id=sample.station_id,
            transformer_id=sample.transformer_id,
            sample_ts_ms=sample.sample_ts_ms,
            seq_id=sample.seq_id,
            shard_id=sample.shard_id,
            calib_version=self._snapshot.calib_version,
            active_weight=active_weight,
            scaled_z=scaled_z,
            channel_mask=channel_mask,
            raw_valid_ppm=raw_valid,
        )

    def normalize_batch(
        self,
        samples: Iterable[GasTelemetrySample],
    ) -> ScaledBatchStats:
        """Normalize a batch of telemetry samples and accumulate channel moments."""
        frames: list[NormalizedSampleFrame] = []
        active_count = 0
        masked_count = 0
        channel_values: dict[str, list[float]] = {gas: [] for gas in GAS_CHANNELS}

        for sample in samples:
            frame = self.normalize_sample(sample)
            frames.append(frame)
            if frame.is_contributing():
                active_count += 1
                for gas, val in frame.raw_valid_ppm.items():
                    channel_values[gas].append(val)
            else:
                masked_count += 1

        moments: dict[str, ChannelMomentState] = {}
        for gas in GAS_CHANNELS:
            vals = channel_values[gas]
            if not vals:
                moments[gas] = ChannelMomentState(channel=gas)
                continue
            with localcontext() as ctx:
                ctx.prec = _HIGH_PREC
                d_vals = [_to_decimal_safe(v) for v in vals]
                anchor = d_vals[0]
                max_abs = max(abs(x) for x in d_vals)
                scale = max_abs if max_abs > Decimal("0") else Decimal("1")
                shifted_sum = Decimal("0")
                for x in d_vals:
                    shifted_sum += x - anchor
                mean_dec = anchor + (shifted_sum / Decimal(len(d_vals)))
                scaled_sq_sum = Decimal("0")
                for x in d_vals:
                    norm_dev = (x - mean_dec) / scale
                    scaled_sq_sum += norm_dev * norm_dev
                moments[gas] = ChannelMomentState(
                    channel=gas,
                    count=len(d_vals),
                    anchor=anchor,
                    shifted_sum=shifted_sum,
                    centered_sq_sum=scaled_sq_sum * scale * scale,
                    max_abs=max_abs,
                )

        return ScaledBatchStats(
            calib_version=self._snapshot.calib_version,
            active_frame_count=active_count,
            masked_frame_count=masked_count,
            channel_moments=moments,
            frames=tuple(frames),
        )

    def zscore_against_moments(
        self,
        values: Sequence[float],
        moment: ChannelMomentState,
    ) -> tuple[float, ...]:
        """Compute zero-variance-safe z-scores for a channel using moment state."""
        if moment.count <= 1:
            return tuple(0.0 for _ in values)
        summary = moment.to_summary(variance_floor=self._variance_floor)
        std = float(summary["std"])
        if std <= self._variance_floor:
            return tuple(0.0 for _ in values)
        mean_dec = moment.mean_decimal()
        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            std_dec = _to_decimal_safe(std)
            return tuple(float((_to_decimal_safe(v) - mean_dec) / std_dec) for v in values)
