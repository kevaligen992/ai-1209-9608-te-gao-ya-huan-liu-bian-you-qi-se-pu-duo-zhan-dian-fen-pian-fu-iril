"""HVDC converter transformer multi-station DGA shard fusion engine."""

from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator
from hvdc_dga_fusion.correction_reconcile import (
    CorrectionError,
    CorrectionReconciler,
    ReconciliationReport,
    ResultValidity,
)

__version__ = "0.1.0"

__all__ = [
    "HvdcDgaCoordinator",
    "CorrectionError",
    "CorrectionReconciler",
    "ReconciliationReport",
    "ResultValidity",
    "__version__",
]
