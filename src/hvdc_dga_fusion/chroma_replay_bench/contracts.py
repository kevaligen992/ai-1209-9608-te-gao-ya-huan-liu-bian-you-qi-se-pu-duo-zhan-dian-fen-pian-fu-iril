"""Contracts for parity verification, fault replay, and linear scalability probes."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParityCheckReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and padded modes."""

    calib_version: str
    active_samples: int
    total_input_frames: int
    max_feature_diff: float
    max_weight_diff: float
    tolerance: float
    all_modes_equivalent: bool
    mode_feature_vectors: dict[str, tuple[float, ...]] = field(default_factory=dict)
    mode_weight_norms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "calib_version": self.calib_version,
            "active_samples": self.active_samples,
            "total_input_frames": self.total_input_frames,
            "max_feature_diff": self.max_feature_diff,
            "max_weight_diff": self.max_weight_diff,
            "tolerance": self.tolerance,
            "all_modes_equivalent": self.all_modes_equivalent,
            "mode_weight_norms": dict(self.mode_weight_norms),
        }


@dataclass(frozen=True)
class BenchProbeReport:
    """Throughput, P95 latency, memory footprint, and linear scaling metrics."""

    items: int
    elapsed_ms: float
    throughput_samples_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    scaling_ratio_2n_to_n: float
    linear_budget_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "scaling_ratio_2n_to_n": round(self.scaling_ratio_2n_to_n, 3),
            "linear_budget_ok": self.linear_budget_ok,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Summary of adversarial numerical, causal, and ledger rollback checks."""

    passed: bool
    checks: dict[str, bool]
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "details": dict(self.details),
        }
