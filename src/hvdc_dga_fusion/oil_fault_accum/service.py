"""Fault signature projection, norm-clipped accumulation, and version-isolated decay."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from hvdc_dga_fusion.dga_ratio_reducer.contracts import ReducedStationSummary
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import CalibrationSnapshot
from hvdc_dga_fusion.oil_fault_accum.contracts import (
    FAULT_CLASSES,
    FAULT_WEIGHT_LEN,
    FaultAccumulationError,
    FaultScoreSnapshot,
    WeightUpdateDelta,
)

_ACCUM_PREC = 38


def safe_l2_norm(vec: Sequence[float]) -> float:
    """Compute overflow-free Euclidean norm across arbitrary finite scales."""
    if not vec:
        return 0.0
    mags = [abs(float(x)) for x in vec if math.isfinite(float(x))]
    if not mags:
        return 0.0
    max_mag = max(mags)
    if max_mag == 0.0:
        return 0.0
    scaled_sq = sum((m / max_mag) ** 2 for m in mags)
    return max_mag * math.sqrt(scaled_sq)


def stable_softmax(logits: Sequence[float]) -> tuple[float, ...]:
    """Compute shift-invariant class probabilities immune to logit overflow."""
    if not logits:
        return ()
    finite_vals = [float(x) if math.isfinite(float(x)) else 0.0 for x in logits]
    peak = max(finite_vals)
    exps = [math.exp(max(-700.0, min(0.0, val - peak))) for val in finite_vals]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(finite_vals)
        return tuple(uniform for _ in finite_vals)
    return tuple(val / total for val in exps)


def extract_fault_signatures(summary: ReducedStationSummary) -> tuple[float, float, float, float]:
    """Project reduced gas z-scores and ratios into 4 transformer fault signatures."""
    if summary.active_count <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    z = summary.mean_scaled_z
    r = summary.mean_ratios
    pd_sig = math.tanh(0.65 * z.get("h2", 0.0) + 0.35 * r.get("ch4_h2", 0.0))
    thermal_sig = math.tanh(
        0.55 * z.get("c2h4", 0.0) + 0.25 * z.get("ch4", 0.0) + 0.20 * r.get("c2h4_c2h6", 0.0)
    )
    arc_sig = math.tanh(0.70 * z.get("c2h2", 0.0) + 0.30 * r.get("c2h2_c2h4", 0.0))
    co_sig = math.tanh(0.65 * z.get("co", 0.0) + 0.35 * r.get("co_h2", 0.0))
    return (pd_sig, thermal_sig, arc_sig, co_sig)


def _target_affinity(signatures: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    pd_sig, thermal_sig, arc_sig, co_sig = signatures
    score_normal = 1.0 - 0.5 * (abs(pd_sig) + abs(thermal_sig) + abs(arc_sig) + 0.5 * abs(co_sig))
    score_pd = 1.15 * pd_sig - 0.25 * arc_sig
    score_thermal = 0.85 * thermal_sig + 0.45 * co_sig
    score_arc = 1.35 * arc_sig + 0.25 * pd_sig
    return stable_softmax((score_normal, score_pd, score_thermal, score_arc))


class OilFaultAccumulator:
    """Maintains calibration-version-bound fault classifier weights with decay and clipping."""

    def __init__(
        self,
        snapshot: CalibrationSnapshot,
        learning_rate: float = 0.25,
    ) -> None:
        self._calib_version = snapshot.calib_version
        self._decay_factor = float(snapshot.decay_factor)
        self._clip_norm = float(snapshot.clip_norm)
        self._learning_rate = float(learning_rate)
        self._weights = self._normalize_weight_len(snapshot.weights_flat)
        self._step_count = 0
        self._pending_by_version: dict[str, list[WeightUpdateDelta]] = {}
        self._quarantined_versions: set[str] = set()

    @staticmethod
    def _normalize_weight_len(weights: Sequence[float]) -> list[float]:
        if not weights:
            return [0.0] * FAULT_WEIGHT_LEN
        if len(weights) != FAULT_WEIGHT_LEN:
            raise FaultAccumulationError(
                f"expected {FAULT_WEIGHT_LEN} weights, got {len(weights)}"
            )
        return [float(w) for w in weights]

    @property
    def calib_version(self) -> str:
        return self._calib_version

    @property
    def weights_flat(self) -> tuple[float, ...]:
        return tuple(self._weights)

    def sync_from_snapshot(
        self,
        snapshot: CalibrationSnapshot,
        quarantined_versions: Sequence[str] = (),
    ) -> None:
        """Synchronize accumulator weights and rules with ledger checkpoint, isolating stale versions."""
        for ver in quarantined_versions:
            self._quarantined_versions.add(ver)
            self._pending_by_version.pop(ver, None)
        self._calib_version = snapshot.calib_version
        self._decay_factor = float(snapshot.decay_factor)
        self._clip_norm = float(snapshot.clip_norm)
        self._weights = self._normalize_weight_len(snapshot.weights_flat)
        self._quarantined_versions.discard(snapshot.calib_version)

    def compute_delta(
        self,
        summary: ReducedStationSummary,
        attenuation: float = 1.0,
    ) -> WeightUpdateDelta:
        """Compute L2-clipped classifier weight delta from a reduced DGA summary."""
        if summary.calib_version != self._calib_version:
            raise FaultAccumulationError(
                f"version mismatch: summary={summary.calib_version}, active={self._calib_version}"
            )
        if summary.calib_version in self._quarantined_versions:
            raise FaultAccumulationError(
                f"version {summary.calib_version} is quarantined"
            )
        if summary.active_count <= 0 or attenuation <= 0.0:
            zeros = (0.0,) * FAULT_WEIGHT_LEN
            return WeightUpdateDelta(
                calib_version=summary.calib_version,
                shard_ids=summary.shard_ids,
                active_samples=0,
                raw_norm=0.0,
                clipped_norm=0.0,
                was_clipped=False,
                delta_flat=zeros,
                signatures=(0.0, 0.0, 0.0, 0.0),
            )

        sigs = extract_fault_signatures(summary)
        probs = _target_affinity(sigs)
        cur_probs = self.predict_probabilities(sigs)
        raw_delta: list[float] = []
        scale = self._learning_rate * float(attenuation)
        with localcontext() as ctx:
            ctx.prec = _ACCUM_PREC
            for cls_idx in range(len(FAULT_CLASSES)):
                err = Decimal(repr(probs[cls_idx])) - Decimal(repr(cur_probs[cls_idx]))
                for sig_val in sigs:
                    d_val = Decimal(repr(scale)) * err * Decimal(repr(sig_val))
                    raw_delta.append(float(d_val))

        raw_norm = safe_l2_norm(raw_delta)
        was_clipped = False
        if self._clip_norm > 0.0 and raw_norm > self._clip_norm:
            clip_scale = self._clip_norm / raw_norm
            clipped = [d * clip_scale for d in raw_delta]
            was_clipped = True
            clipped_norm = self._clip_norm
        else:
            clipped = raw_delta
            clipped_norm = raw_norm

        delta = WeightUpdateDelta(
            calib_version=summary.calib_version,
            shard_ids=summary.shard_ids,
            active_samples=summary.active_count,
            raw_norm=raw_norm,
            clipped_norm=clipped_norm,
            was_clipped=was_clipped,
            delta_flat=tuple(clipped),
            signatures=sigs,
        )
        self._pending_by_version.setdefault(summary.calib_version, []).append(delta)
        return delta

    def apply_delta(self, delta: WeightUpdateDelta) -> FaultScoreSnapshot:
        """Apply exponential decay and add clipped delta if version matches active fence."""
        if delta.calib_version != self._calib_version:
            raise FaultAccumulationError(
                f"stale delta version {delta.calib_version} blocked by active {self._calib_version}"
            )
        if delta.calib_version in self._quarantined_versions:
            raise FaultAccumulationError(
                f"quarantined delta version {delta.calib_version} blocked"
            )
        if delta.active_samples <= 0:
            return self.score_signatures(delta.signatures)

        with localcontext() as ctx:
            ctx.prec = _ACCUM_PREC
            dec_decay = Decimal(repr(self._decay_factor))
            updated: list[float] = []
            for w_old, d_val in zip(self._weights, delta.delta_flat):
                val = Decimal(repr(w_old)) * dec_decay + Decimal(repr(d_val))
                updated.append(float(val))
        self._weights = updated
        self._step_count += 1
        self._pending_by_version.pop(delta.calib_version, None)
        return self.score_signatures(delta.signatures)

    def predict_probabilities(self, signatures: Sequence[float]) -> tuple[float, ...]:
        """Evaluate current linear fault head logits -> shift-safe probabilities."""
        logits: list[float] = []
        sig_len = 4
        for cls_idx in range(len(FAULT_CLASSES)):
            offset = cls_idx * sig_len
            dot = sum(
                self._weights[offset + j] * float(signatures[j])
                for j in range(sig_len)
            )
            logits.append(dot)
        return stable_softmax(logits)

    def score_signatures(self, signatures: Sequence[float]) -> FaultScoreSnapshot:
        """Return full structured fault prediction snapshot for given signatures."""
        sig_len = 4
        logits_map: dict[str, float] = {}
        logits_vec: list[float] = []
        for cls_idx, cls_name in enumerate(FAULT_CLASSES):
            offset = cls_idx * sig_len
            dot = sum(
                self._weights[offset + j] * float(signatures[j])
                for j in range(sig_len)
            )
            logits_map[cls_name] = dot
            logits_vec.append(dot)
        probs = stable_softmax(logits_vec)
        prob_map = {cls_name: probs[i] for i, cls_name in enumerate(FAULT_CLASSES)}
        best_cls = max(FAULT_CLASSES, key=lambda name: prob_map[name])
        return FaultScoreSnapshot(
            calib_version=self._calib_version,
            predicted_fault=best_cls,
            class_probabilities=prob_map,
            logits=logits_map,
            weights_flat=tuple(self._weights),
            step_count=self._step_count,
            quarantined_versions=tuple(sorted(self._quarantined_versions)),
        )
