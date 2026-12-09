"""Durable shard correction intake, authoritative reconciliation, and result validity."""

from hvdc_dga_fusion.correction_reconcile.contracts import (
    CorrectionError,
    CorrectionReceipt,
    ReconciliationReport,
    ResultValidity,
)
from hvdc_dga_fusion.correction_reconcile.service import (
    CorrectionReconciler,
    build_telemetry_rows,
    correction_record_key,
    evaluate_result_validity,
    records_from_generated_stream,
    run_correction_budget_probe,
)

__all__ = [
    "CorrectionError",
    "CorrectionReceipt",
    "CorrectionReconciler",
    "ReconciliationReport",
    "ResultValidity",
    "build_telemetry_rows",
    "correction_record_key",
    "evaluate_result_validity",
    "records_from_generated_stream",
    "run_correction_budget_probe",
]
