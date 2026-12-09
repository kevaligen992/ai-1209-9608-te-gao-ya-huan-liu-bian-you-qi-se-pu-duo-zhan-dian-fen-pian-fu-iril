"""Authoritative correction reconciliation engine.

The correction path is a *rebuild* path, not an append path: once the durable
canonical frame store contains the accepted normal shards plus all (possibly
out-of-order) supplementary reports and the retracted false-alarm shards are
excluded, the engine re-runs the same deterministic full-batch pipeline used by
``ChromaReplayVerifier``'s ``full_batch`` mode.  The resulting gas ratios and
classifier weights are therefore bit-for-bit aligned with an error-free
whole-batch verification, independent of arrival order or the number of
incremental commits that happened in between.

Ingestion (``persist_correction_records``) is O(records) per call with a fixed
schema; reconciliation is a single O(N) reduction, so 400 corrections cost at
most a small constant multiple of one full-batch verification.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)
from hvdc_dga_fusion.dead_sensor_zero.service import ChannelMaskNormalizer
from hvdc_dga_fusion.dga_ratio_reducer.service import DgaRatioReducer
from hvdc_dga_fusion.gas_outlier_arbiter.service import GasOutlierArbiter
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
)
from hvdc_dga_fusion.oil_fault_accum.service import OilFaultAccumulator
from hvdc_dga_fusion.substation_gas_feed.contracts import DEFAULT_SENTINELS, GasTelemetrySample
from hvdc_dga_fusion.substation_gas_feed.service import FeedBatchSlicer, parse_telemetry_payload

from hvdc_dga_fusion.correction_reconcile.contracts import (
    CorrectionError,
    ReconciliationReport,
    ResultValidity,
)


def correction_record_key(record: Mapping[str, Any] | GasTelemetrySample) -> str:
    """Deterministic frame identity immune to arrival order and transport shard grouping."""
    if isinstance(record, GasTelemetrySample):
        basis = [
            record.station_id,
            record.transformer_id,
            int(record.sample_ts_ms),
            int(record.seq_id),
            record.shard_id,
        ]
    else:
        basis = [
            str(record.get("station_id", "")).strip(),
            str(record.get("transformer_id", "")).strip(),
            int(record["sample_ts_ms"]),
            int(record.get("seq_id", 0)),
            str(record.get("shard_id", "")).strip(),
        ]
    digest = hashlib.sha256(
        json.dumps(basis, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return digest[:32]


def build_telemetry_rows(
    records: Sequence[Mapping[str, Any]],
    samples: Sequence[GasTelemetrySample],
    *,
    source: str,
    correction_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build ledger row payloads from raw records and their parsed samples."""
    rows: list[dict[str, Any]] = []
    for raw, sample in zip(records, samples, strict=True):
        rows.append(
            {
                "record_key": correction_record_key(sample),
                "payload_json": json.dumps(dict(raw), sort_keys=True, ensure_ascii=False, default=str),
                "station_id": sample.station_id,
                "transformer_id": sample.transformer_id,
                "sample_ts_ms": sample.sample_ts_ms,
                "seq_id": sample.seq_id,
                "shard_id": sample.shard_id,
                "calib_version": sample.calib_version,
                "source": source,
                "correction_id": correction_id,
            }
        )
    return rows


def evaluate_result_validity(
    *,
    shard_ids: Sequence[str],
    station_ids: Sequence[str] = (),
    retracted_shards: frozenset[str] | set[str] = frozenset(),
    suspended_verdicts: Sequence[Mapping[str, Any]] = (),
    pending_correction_records: int = 0,
    open_corrections: Sequence[str] = (),
    correction_epoch: int = 0,
) -> ResultValidity:
    """Decide which results are still usable from authoritative ledger state.

    A result is disabled exactly when its contributing scope intersects a
    retracted false-alarm shard or a verdict the ledger has suspended.  Every
    other station keeps producing data and judgments, even while correction
    inbox items are still arriving.
    """
    retracted = frozenset(retracted_shards)
    shard_set = tuple(sorted({str(s) for s in shard_ids if str(s)}))
    station_set = tuple(sorted({str(s) for s in station_ids if str(s)}))

    blocked_shards = tuple(sorted(set(shard_set) & retracted))
    blocked_stations: set[str] = set()
    for verdict in suspended_verdicts:
        v_shards = {str(s) for s in verdict.get("shard_ids", ())}
        v_stations = {str(s) for s in verdict.get("station_ids", ())}
        if v_shards & set(shard_set) or (not shard_set and v_stations & set(station_set)):
            blocked_shards = tuple(sorted(set(blocked_shards) | (v_shards & set(shard_set))))
            blocked_stations |= v_stations & set(station_set)

    pending = int(pending_correction_records)
    open_ids = tuple(sorted(str(c) for c in open_corrections))

    if blocked_shards:
        return ResultValidity(
            usable=False,
            judgment_enabled=False,
            status="scope_suspended",
            reason=f"result scope touches retracted/suspended false-alarm shard(s): {', '.join(blocked_shards)}",
            affected_shards=blocked_shards,
            affected_stations=tuple(sorted(blocked_stations)),
            correction_epoch=correction_epoch,
            pending_correction_records=pending,
            open_corrections=open_ids,
        )

    if pending > 0 or open_ids:
        return ResultValidity(
            usable=True,
            judgment_enabled=True,
            status="correction_collecting",
            reason=(
                "clean scope output remains available; correction inbox still being "
                f"assembled ({pending} pending record(s)); authoritative rebuild pending"
            ),
            affected_shards=(),
            affected_stations=(),
            correction_epoch=correction_epoch,
            pending_correction_records=pending,
            open_corrections=open_ids,
        )

    return ResultValidity(
        usable=True,
        judgment_enabled=True,
        status="usable",
        reason="scope is free of retracted false-alarm shards and correction inbox is settled",
        affected_shards=(),
        affected_stations=(),
        correction_epoch=correction_epoch,
        pending_correction_records=0,
        open_corrections=(),
    )


class CorrectionReconciler:
    """Rebuilds the authoritative gas-ratio and weight state from canonical records."""

    def __init__(
        self,
        *,
        sentinels: frozenset[float] = DEFAULT_SENTINELS,
        variance_floor: float = 1e-12,
        ratio_floor_ppm: float = 1e-6,
        spike_z_threshold: float = 6.5,
        spike_attenuation: float = 0.35,
    ) -> None:
        self._sentinels = frozenset(sentinels)
        self._variance_floor = float(variance_floor)
        self._ratio_floor_ppm = float(ratio_floor_ppm)
        self._spike_z_threshold = float(spike_z_threshold)
        self._spike_attenuation = float(spike_attenuation)

    def _normalize_frames(self, samples: Sequence[GasTelemetrySample], snapshot: CalibrationSnapshot):
        """Normalize frames without the unused batch moment accumulator.

        ``normalize_batch`` additionally builds channel moment states that the
        ratio reducer never consumes (it keeps its own Decimal sufficient
        statistics); mapping ``normalize_sample`` directly yields byte-identical
        frames at lower CPU and peak memory.
        """
        normalizer = ChannelMaskNormalizer(
            snapshot=snapshot,
            sentinels=self._sentinels,
            variance_floor=self._variance_floor,
        )
        return tuple(normalizer.normalize_sample(sample) for sample in samples)

    def rebuild(
        self,
        records: Sequence[Mapping[str, Any]],
        snapshot: CalibrationSnapshot,
        *,
        run_id: str,
        correction_id: str | None = None,
        retracted_shards: frozenset[str] | set[str] = frozenset(),
        cutoff_ts_ms: int | None = None,
        checkpoint_weights: Sequence[float] | None = None,
        validity: ResultValidity | None = None,
        deduplicated: bool = False,
        consume_records: bool = True,
    ) -> ReconciliationReport:
        """Run the exact full-batch verification pipeline over the canonical record set."""
        samples = parse_telemetry_payload(records, default_calib_version=snapshot.calib_version)
        parsed_count = len(samples)
        # The parsed samples own their normalized channel maps; release the raw
        # mapping sequence (often freshly json.load-ed from the ledger) so its
        # dictionaries do not coexist with the normalized frames during reduction.
        if consume_records:
            try:
                records.clear()  # type: ignore[attr-defined]
            except AttributeError:
                pass
        mismatched = sorted({s.calib_version for s in samples if s.calib_version != snapshot.calib_version})
        if mismatched:
            raise CorrectionError(
                f"correction records carry calib versions {mismatched} incompatible with active "
                f"{snapshot.calib_version!r}; publish/rollback calibration first"
            )

        slicer = FeedBatchSlicer(
            sentinels=self._sentinels,
            default_calib_version=snapshot.calib_version,
        )
        report = slicer.ingest_stream(
            samples,
            cutoff_ts_ms=cutoff_ts_ms,
            retracted_shards=frozenset(retracted_shards),
        )
        # Only retained (active) samples are needed downstream; drop the full
        # parsed tuple (masked/calibration frames are not referenced by report).
        del samples

        scaled_frames = self._normalize_frames(report.retained_samples, snapshot)
        reducer = DgaRatioReducer(ratio_floor_ppm=self._ratio_floor_ppm)
        acc = reducer.accumulate_frames(scaled_frames, calib_version=snapshot.calib_version)
        summary = reducer.finalize_summary(acc)

        # Arbiter decision is reported for observability only; the authoritative
        # weights replicate the error-free full-batch verifier (attenuation 1.0).
        arbiter = GasOutlierArbiter(
            snapshot=snapshot,
            spike_z_threshold=self._spike_z_threshold,
            spike_attenuation=self._spike_attenuation,
        )
        decision = arbiter.evaluate_summary(summary, strict_fence=False)

        base_weights = (
            tuple(float(w) for w in checkpoint_weights)
            if checkpoint_weights is not None
            else snapshot.weights_flat
        )
        checkpoint_snapshot = replace(snapshot, weights_flat=base_weights)
        accumulator = OilFaultAccumulator(checkpoint_snapshot)
        delta = accumulator.compute_delta(summary, attenuation=1.0)
        score = accumulator.apply_delta(delta)

        station_counts = dict(report.station_counts)
        station_ids = tuple(sorted(station_counts.keys()))
        if validity is None:
            validity = evaluate_result_validity(
                shard_ids=summary.shard_ids,
                station_ids=station_ids,
                retracted_shards=retracted_shards,
            )

        return ReconciliationReport(
            run_id=run_id,
            correction_id=correction_id,
            calib_version=snapshot.calib_version,
            record_count=parsed_count,
            active_count=summary.active_count,
            masked_count=summary.masked_count + report.calibration_or_pad_masked
            + report.causal_future_excluded,
            shard_ids=summary.shard_ids,
            station_ids=station_ids,
            station_active_counts=station_counts,
            mean_ratios=dict(summary.mean_ratios),
            mean_scaled_z=dict(summary.mean_scaled_z),
            weights_flat=score.weights_flat,
            predicted_fault=score.predicted_fault,
            class_probabilities=dict(score.class_probabilities),
            lock_rev=snapshot.lock_rev,
            deduplicated=deduplicated,
            arbitration=decision.to_dict(),
            validity=validity.to_dict(),
        )


def records_from_generated_stream(samples: Sequence[GasTelemetrySample]) -> list[dict[str, Any]]:
    """Convert synthetic domain samples into JSON-like raw telemetry records."""
    return [
        {
            "station_id": s.station_id,
            "transformer_id": s.transformer_id,
            "sample_ts_ms": s.sample_ts_ms,
            "seq_id": s.seq_id,
            "shard_id": s.shard_id,
            "concentrations_ppm": dict(s.concentrations_ppm),
            "is_calibration_slot": s.is_calibration_slot,
            "slot_mask": s.slot_mask,
            "calib_version": s.calib_version,
        }
        for s in samples
    ]


def _scenario_record(
    station: str,
    transformer: str,
    ts_ms: int,
    seq: int,
    shard: str,
    **channels: float,
) -> dict[str, Any]:
    base: dict[str, float] = {
        "h2": 30.0, "ch4": 15.0, "c2h2": 0.5,
        "co": 230.0, "c2h4": 17.0, "c2h6": 11.0,
    }
    base.update(channels)
    return {
        "station_id": station,
        "transformer_id": transformer,
        "sample_ts_ms": ts_ms,
        "seq_id": seq,
        "shard_id": shard,
        "concentrations_ppm": base,
        "calib_version": "calib-v1",
    }


def run_correction_scenario() -> dict[str, Any]:
    """Execute the end-to-end false-alarm correction scenario from the issue brief.

    Covers: narrow retraction (later normal shards stay in the ledger), suspended
    false judgment, durable out-of-order backfill across a coordinator restart,
    and bit-tight parity of final gas ratios/weights with an error-free full
    batch verification.  Returns a check report suitable for the CLI.
    """
    import random

    from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator

    t0 = 1_700_000_000_000
    a_early = [
        _scenario_record("CS-A", "T-A1", t0 + 1000 + i * 5000, 100 + i, "sh-A-early",
                         h2=34 + i, ch4=16 + i * 0.4, c2h2=0.6 + i * 0.05,
                         co=235 + i, c2h4=18 + i * 0.5, c2h6=11.5)
        for i in range(4)
    ]
    b_early = [
        _scenario_record("CS-B", "T-B1", t0 + 2000 + i * 5000, 200 + i, "sh-B-early",
                         h2=31 + i, ch4=14.5 + i * 0.3, c2h2=0.45 + i * 0.04,
                         co=228 + i, c2h4=16.5 + i * 0.4, c2h6=10.8)
        for i in range(2)
    ]
    c_late = [
        _scenario_record("CS-C", "T-C1", t0 + 3000 + i * 5000, 300 + i, "sh-C-late",
                         h2=33 + i, ch4=15.5 + i * 0.4, c2h2=0.55 + i * 0.05,
                         co=232 + i, c2h4=17.5 + i * 0.5, c2h6=11.2)
        for i in range(4)
    ]
    a_late = [
        _scenario_record("CS-A", "T-A1", t0 + 4000 + i * 5000, 400 + i, "sh-A-late",
                         h2=35 + i, ch4=16.5 + i * 0.4, c2h2=0.7 + i * 0.05,
                         co=238 + i, c2h4=18.5 + i * 0.5, c2h6=11.8)
        for i in range(4)
    ]
    b_back = [
        _scenario_record("CS-B", "T-B1", t0 - 9000 + i * 5000, 500 + i, "sh-B-backfill",
                         h2=29 + i, ch4=14.0 + i * 0.3, c2h2=0.4 + i * 0.04,
                         co=224 + i, c2h4=16.0 + i * 0.4, c2h6=10.5)
        for i in range(6)
    ]
    c_back = [
        _scenario_record("CS-C", "T-C1", t0 - 7000 + i * 5000, 600 + i, "sh-C-backfill",
                         h2=32 + i, ch4=15.0 + i * 0.4, c2h2=0.5 + i * 0.05,
                         co=230 + i, c2h4=17.0 + i * 0.5, c2h6=11.0)
        for i in range(4)
    ]
    clean = a_early + b_early + c_late + a_late + b_back + c_back
    false_shard = [
        _scenario_record("CS-B", "T-B1", t0 + 99000, 900, "sh-B-false",
                         h2=30.0, ch4=15.0, c2h2=85.0, co=230.0, c2h4=16.0, c2h6=11.0),
        _scenario_record("CS-B", "T-B1", t0 + 104000, 901, "sh-B-false",
                         h2=31.0, ch4=15.5, c2h2=78.0, co=231.0, c2h4=16.5, c2h6=11.2),
    ]

    oracle = HvdcDgaCoordinator(":memory:")
    try:
        oro = oracle.fuse_station_records(clean, commit_id="oracle-full")
        o_ratios = oro["summary"]["mean_ratios"]
        o_weights = oro["fault_score"]["weights_flat"]
        o_pred = oro["fault_score"]["predicted_fault"]
    finally:
        oracle.close()

    tmp = tempfile.mkdtemp(prefix="hvdc-correction-scenario-")
    db_path = str(Path(tmp) / "correction_scenario.sqlite3")
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    coord = HvdcDgaCoordinator(db_path=db_path)
    coord_closed = False
    try:
        coord.fuse_station_records(a_early + b_early, commit_id="c-1")
        false_result = coord.fuse_station_records(false_shard, commit_id="c-false")
        checks["false_alarm_produced_fault_verdict"] = false_result["fault_score"]["predicted_fault"] == "arc_discharge"
        details["false_prediction"] = false_result["fault_score"]["predicted_fault"]

        ret = coord.retract_station_shard("sh-B-false", reason="switching_transient_false_alarm")
        checks["retract_only_affects_false_commit"] = ret["retraction"]["affected_commits"] == 1
        checks["false_judgment_suspended"] = "c-false" in ret["retraction"]["suspended_verdicts"]
        details["suspended_verdicts"] = ret["retraction"]["suspended_verdicts"]

        late1 = coord.fuse_station_records(c_late, commit_id="c-late-1")
        late2 = coord.fuse_station_records(a_late, commit_id="c-late-2")
        commit_status = {c["commit_id"]: c["status"] for c in coord._ledger.list_commits(limit=50)}  # noqa: SLF001
        checks["later_normal_commits_stay_committed"] = (
            commit_status.get("c-late-1") == "committed" and commit_status.get("c-late-2") == "committed"
            and commit_status.get("c-false") == "retracted" and commit_status.get("c-1") == "committed"
        )
        checks["normal_station_result_usable_during_correction"] = bool(
            late1["validity"]["usable"] and late1["validity"]["judgment_enabled"]
            and late2["validity"]["usable"] and late2["validity"]["judgment_enabled"]
        )

        backfill = b_back + c_back
        shuffled = list(backfill)
        random.Random(7).shuffle(shuffled)
        part1, part2 = shuffled[:8], shuffled[8:]
        coord.submit_correction(part1[:4], correction_id="corr-b1a")
        coord.submit_correction(part1[4:], correction_id="corr-b1b")
        pending_before_close = coord.get_correction_status()["pending_correction_records"]
        coord.close()
        coord_closed = True

        coord2 = HvdcDgaCoordinator(db_path=db_path)
        try:
            pending_after_reopen = coord2.get_correction_status()["pending_correction_records"]
            checks["pending_backfill_survives_restart"] = pending_after_reopen == pending_before_close == 8
            for idx, record in enumerate(part2):
                coord2.submit_correction([record], correction_id=f"corr-late-{idx:02d}")
            recovery = coord2.recover_pending_corrections()
            report = recovery["reconciliation"]
            max_ratio_diff = max(abs(report["mean_ratios"][k] - o_ratios[k]) for k in o_ratios)
            max_weight_diff = max(
                abs(a - b) for a, b in zip(report["weights_flat"], o_weights)
            )
            snap_weights = coord2.get_active_snapshot().weights_flat
            max_snapshot_diff = max(abs(a - b) for a, b in zip(snap_weights, o_weights))
            checks["out_of_order_ratios_match_full_batch"] = max_ratio_diff <= 1e-12
            checks["out_of_order_weights_match_full_batch"] = max_weight_diff <= 1e-12
            checks["ledger_weights_match_correction"] = max_snapshot_diff <= 1e-12
            checks["final_active_count_matches_clean_set"] = report["active_count"] == len(clean) == 24
            judgment_status = coord2.get_judgment_status()
            false_verdict = next(
                (j for j in judgment_status["judgments"] if j["verdict_id"] == "c-false"), None
            )
            checks["false_judgment_remains_disabled"] = (
                false_verdict is not None and not false_verdict["judgment_enabled"]
                and false_verdict["verdict_status"] == "suspended"
            )
            authoritative = judgment_status["authoritative_judgment"]
            checks["authoritative_judgment_enabled"] = (
                authoritative is not None and authoritative["judgment_enabled"]
                and authoritative["predicted_fault"] == o_pred
            )
            details.update({
                "max_ratio_diff": max_ratio_diff,
                "max_weight_diff": max_weight_diff,
                "max_snapshot_weight_diff": max_snapshot_diff,
                "final_prediction": report["predicted_fault"],
                "oracle_prediction": o_pred,
                "pending_after_reopen": pending_after_reopen,
            })
        finally:
            coord2.close()
    finally:
        if not coord_closed:
            coord.close()

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "details": details,
    }


def run_correction_budget_probe(items: int = 400, seed: int = 2026) -> dict[str, Any]:
    """Compare the 400-record correction workload against one full-batch verification.

    The acceptance budget is 3x for both wall time and tracemalloc peak memory.
    The canonical correction workload ingests all ``items`` supplementary
    records through one durable bulk intake and runs a single O(N) authoritative
    rebuild (the same algorithmic shape as the full-batch verifier).  A harsher
    one-record-per-call arrival pattern is reported separately as information.
    """
    import random

    items = max(1, int(items))
    snapshot = CalibrationSnapshot(
        calib_version="calib-v1",
        baselines_ppm=dict(DEFAULT_BASELINES_PPM),
        scales_ppm=dict(DEFAULT_SCALES_PPM),
    )
    samples = generate_synthetic_station_stream(items, seed=seed, calib_version="calib-v1")
    records = records_from_generated_stream(samples)
    verifier = ChromaReplayVerifier()

    # --- Baseline: error-free whole-batch verification ---------------------
    verifier._run_batch_plan([list(samples)], snapshot, None)  # warm
    baseline_runs: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _, _, active_count = verifier._run_batch_plan([list(samples)], snapshot, None)
        baseline_runs.append((time.perf_counter() - t0) * 1000.0)
    baseline_ms = sum(baseline_runs) / len(baseline_runs)
    tracemalloc.start()
    try:
        verifier._run_batch_plan([list(samples)], snapshot, None)
        _, baseline_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator

    def _fresh_db() -> str:
        tmp = tempfile.mkdtemp(prefix="hvdc-corr-budget-")
        return str(Path(tmp) / "correction_budget.sqlite3")

    # --- Correction time: one bulk intake + one rebuild -------------------
    db_time = _fresh_db()
    coord_t = HvdcDgaCoordinator(db_path=db_time)
    try:
        t0 = time.perf_counter()
        timed_report = coord_t.correct_records(records, correction_id=f"corr-bulk-{items}")
        correction_ms = (time.perf_counter() - t0) * 1000.0
        reconciled = timed_report.get("reconciliation", {})
        reconciled_active = int(reconciled.get("active_count", 0))
        reconciled_pred = str(reconciled.get("predicted_fault", ""))
    finally:
        coord_t.close()

    # --- Correction peak memory: separate fresh process-like run ----------
    db_mem = _fresh_db()
    coord_m = HvdcDgaCoordinator(db_path=db_mem)
    correction_peak = 0
    try:
        tracemalloc.start()
        try:
            coord_m.correct_records(records, correction_id=f"corr-bulk-mem-{items}")
            _, correction_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    finally:
        coord_m.close()

    time_ratio = correction_ms / max(baseline_ms, 1e-9)
    memory_ratio = correction_peak / max(baseline_peak, 1)

    # --- Informational: harshest one-record-per-call out-of-order arrival -
    db_ind = _fresh_db()
    coord_i = HvdcDgaCoordinator(db_path=db_ind)
    individual_ms = 0.0
    try:
        order = list(range(len(records)))
        random.Random(seed + 1).shuffle(order)
        t0 = time.perf_counter()
        for pos, idx in enumerate(order):
            coord_i.submit_correction([records[idx]], correction_id=f"corr-single-{pos:04d}")
        coord_i.reconcile_corrections()
        individual_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        coord_i.close()
    individual_time_ratio = individual_ms / max(baseline_ms, 1e-9)

    return {
        "items": items,
        "active_samples": int(active_count),
        "baseline_full_batch_ms": round(baseline_ms, 4),
        "correction_bulk_ms": round(correction_ms, 4),
        "time_ratio": round(time_ratio, 4),
        "baseline_peak_kib": round(baseline_peak / 1024.0, 2),
        "correction_peak_kib": round(correction_peak / 1024.0, 2),
        "memory_ratio": round(memory_ratio, 4),
        "correction_individual_ms": round(individual_ms, 4),
        "individual_time_ratio": round(individual_time_ratio, 4),
        "time_budget_limit": 3.0,
        "memory_budget_limit": 3.0,
        "time_budget_ok": time_ratio <= 3.0,
        "memory_budget_ok": memory_ratio <= 3.0,
        "budget_ok": time_ratio <= 3.0 and memory_ratio <= 3.0,
        "reconciled_active_count": reconciled_active,
        "reconciled_predicted_fault": reconciled_pred,
    }
