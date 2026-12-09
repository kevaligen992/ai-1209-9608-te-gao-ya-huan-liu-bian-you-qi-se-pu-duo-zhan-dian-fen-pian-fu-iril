"""Fault-classifier weight accumulation, norm clipping, and exponential decay."""

from hvdc_dga_fusion.oil_fault_accum.contracts import (
    FAULT_CLASSES,
    FAULT_WEIGHT_LEN,
    SIGNATURE_KEYS,
    FaultAccumulationError,
    FaultScoreSnapshot,
    WeightUpdateDelta,
)
from hvdc_dga_fusion.oil_fault_accum.service import (
    OilFaultAccumulator,
    extract_fault_signatures,
    safe_l2_norm,
    stable_softmax,
)

__all__ = [
    "FAULT_CLASSES",
    "FAULT_WEIGHT_LEN",
    "FaultAccumulationError",
    "FaultScoreSnapshot",
    "OilFaultAccumulator",
    "SIGNATURE_KEYS",
    "WeightUpdateDelta",
    "extract_fault_signatures",
    "safe_l2_norm",
    "stable_softmax",
]
