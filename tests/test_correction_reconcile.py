"""Tests for the false-alarm correction workflow: narrow retraction, durable
out-of-order backfill, restart recovery, result validity gating, exact
full-batch parity, concurrency availability, and the 3x performance budget.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)
from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator
from hvdc_dga_fusion.correction_reconcile.contracts import ResultValidity
from hvdc_dga_fusion.correction_reconcile.service import (
    CorrectionReconciler,
    evaluate_result_validity,
    run_correction_budget_probe,
    run_correction_scenario,
    records_from_generated_stream,
)
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
    LedgerStateError,
)
from hvdc_dga_fusion.grid_ckpt_ledger.service import GridCheckpointLedger
from hvdc_dga_fusion.http_api import DgaRouter
from hvdc_dga_fusion.oil_fault_accum.contracts import FAULT_CLASSES


def _record(station: str, transformer: str, ts: int, seq: int, shard: str, **gas: float) -> dict:
    channels = {
        "h2": 30.0, "ch4": 15.0, "c2h2": 0.5,
        "co": 230.0, "c2h4": 17.0, "c2h6": 11.0,
    }
    channels.update(gas)
    return {
        "station_id": station,
        "transformer_id": transformer,
        "sample_ts_ms": ts,
        "seq_id": seq,
        "shard_id": shard,
        "concentrations_ppm": channels,
        "calib_version": "calib-v1",
    }


def _clean_scenario_records() -> tuple[list[dict], list[dict], list[dict]]:
    """Return (clean_universe, false_alarm_shard, out_of_order_backfill)."""
    t0 = 1_700_000_000_000
    early = [
        _record("CS-A", "T-A1", t0 + 1000 + i * 5000, 100 + i, "sh-A-early",
                h2=34 + i, ch4=16 + i * 0.4, c2h2=0.6 + i * 0.05,
                co=235 + i, c2h4=18 + i * 0.5, c2h6=11.5)
        for i in range(4)
    ]
    b_early = [
        _record("CS-B", "T-B1", t0 + 2000 + i * 5000, 200 + i, "sh-B-early",
                h2=31 + i, ch4=14.5 + i * 0.3, c2h2=0.45 + i * 0.04,
                co=228 + i, c2h4=16.5 + i * 0.4, c2h6=10.8)
        for i in range(2)
    ]
    late_c = [
        _record("CS-C", "T-C1", t0 + 3000 + i * 5000, 300 + i, "sh-C-late",
                h2=33 + i, ch4=15.5 + i * 0.4, c2h2=0.55 + i * 0.05,
                co=232 + i, c2h4=17.5 + i * 0.5, c2h6=11.2)
        for i in range(4)
    ]
    late_a = [
        _record("CS-A", "T-A1", t0 + 4000 + i * 5000, 400 + i, "sh-A-late",
                h2=35 + i, ch4=16.5 + i * 0.4, c2h2=0.7 + i * 0.05,
                co=238 + i, c2h4=18.5 + i * 0.5, c2h6=11.8)
        for i in range(4)
    ]
    back_b = [
        _record("CS-B", "T-B1", t0 - 9000 + i * 5000, 500 + i, "sh-B-backfill",
                h2=29 + i, ch4=14.0 + i * 0.3, c2h2=0.4 + i * 0.04,
                co=224 + i, c2h4=16.0 + i * 0.4, c2h6=10.5)
        for i in range(6)
    ]
    back_c = [
        _record("CS-C", "T-C1", t0 - 7000 + i * 5000, 600 + i, "sh-C-backfill",
                h2=32 + i, ch4=15.0 + i * 0.4, c2h2=0.5 + i * 0.05,
                co=230 + i, c2h4=17.0 + i * 0.5, c2h6=11.0)
        for i in range(4)
    ]
    clean = early + b_early + late_c + late_a + back_b + back_c
    false_shard = [
        _record("CS-B", "T-B1", t0 + 99000, 900, "sh-B-false",
                h2=30.0, ch4=15.0, c2h2=85.0, co=230.0, c2h4=16.0, c2h6=11.0),
        _record("CS-B", "T-B1", t0 + 104000, 901, "sh-B-false",
                h2=31.0, ch4=15.5, c2h2=78.0, co=231.0, c2h4=16.5, c2h6=11.2),
    ]
    backfill = back_b + back_c
    return clean, false_shard, backfill


class TestRetractionScoping(unittest.TestCase):
    """The original cascade bug marked every commit after the false shard."""

    def test_retract_only_invalidates_commits_containing_shard(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            snap = ledger.get_active_snapshot()
            r1 = ledger.commit_fusion_snapshot("c-early", "calib-v1", ["sh-early"], [0.1] * 16, snap.lock_rev)
            r2 = ledger.commit_fusion_snapshot("c-false", "calib-v1", ["sh-false"], [0.2] * 16, r1.lock_rev)
            r3 = ledger.commit_fusion_snapshot("c-late-1", "calib-v1", ["sh-late-1"], [0.3] * 16, r2.lock_rev)
            r4 = ledger.commit_fusion_snapshot("c-late-2", "calib-v1", ["sh-late-2"], [0.4] * 16, r3.lock_rev)

            ret = ledger.retract_shard("sh-false", reason="false_alarm")
            self.assertEqual(ret.affected_commits, 1)
            statuses = {c["commit_id"]: c["status"] for c in ledger.list_commits(limit=50)}
            self.assertEqual(statuses["c-false"], "retracted")
            self.assertEqual(statuses["c-early"], "committed")
            self.assertEqual(statuses["c-late-1"], "committed")
            self.assertEqual(statuses["c-late-2"], "committed")

            # Later normal shards are still committable (not on the retract fence).
            ledger.commit_fusion_snapshot(
                "c-late-retry", "calib-v1", ["sh-late-1"], [0.31] * 16, ret.new_lock_rev
            )
            # The retracted shard itself stays blocked.
            with self.assertRaises(LedgerStateError):
                ledger.commit_fusion_snapshot(
                    "c-bad-retry", "calib-v1", ["sh-false"], [0.9] * 16,
                    ledger.get_active_snapshot().lock_rev,
                )
        finally:
            ledger.close()

    def test_retract_suspends_matching_verdicts_and_marks_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "l.sqlite3"
            ledger = GridCheckpointLedger(db)
            try:
                snap = ledger.get_active_snapshot()
                rows = [
                    {"record_key": "k1", "payload_json": json_dumps({"a": 1}),
                     "station_id": "CS-B", "transformer_id": "T1", "sample_ts_ms": 1, "seq_id": 1,
                     "shard_id": "sh-false", "calib_version": "calib-v1", "source": "normal",
                     "correction_id": None},
                ]
                ledger.commit_fusion_snapshot(
                    "c-false", "calib-v1", ["sh-false"], [0.2] * 16, snap.lock_rev,
                    telemetry_rows=rows, station_ids=["CS-B"],
                    verdict={"predicted_fault": "arc_discharge",
                             "class_probabilities": {"arc_discharge": 0.9}},
                )
                ret = ledger.retract_shard("sh-false")
                self.assertEqual(ret.suspended_verdicts, ("c-false",))
                self.assertEqual(ret.retracted_record_count, 1)
                judgments = {j["verdict_id"]: j for j in ledger.list_judgments()}
                self.assertFalse(judgments["c-false"]["judgment_enabled"])
                self.assertEqual(judgments["c-false"]["verdict_status"], "suspended")
                records = ledger.list_telemetry_records()
                self.assertEqual(records[0]["record_state"], "retracted")
            finally:
                ledger.close()


def json_dumps(value: object) -> str:
    import json

    return json.dumps(value)


class TestCorrectionScenarioParity(unittest.TestCase):
    """End-to-end issue scenario with the exact prompt ordering."""

    def test_full_prompt_scenario_exact_parity_and_recovery(self) -> None:
        clean, false_shard, backfill = _clean_scenario_records()

        # Oracle: error-free full-batch verification on a fresh coordinator.
        oracle = HvdcDgaCoordinator(":memory:")
        try:
            oro = oracle.fuse_station_records(clean, commit_id="oracle-full")
        finally:
            oracle.close()
        o_ratios = oro["summary"]["mean_ratios"]
        o_weights = oro["fault_score"]["weights_flat"]
        o_pred = oro["fault_score"]["predicted_fault"]
        self.assertEqual(o_pred, "normal")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "correction.sqlite3")
            coord = HvdcDgaCoordinator(db_path=db_path)
            try:
                early = clean[:6]  # early A(4) + B(2)
                coord.fuse_station_records(early, commit_id="c-early")
                false_res = coord.fuse_station_records(false_shard, commit_id="c-false")
                self.assertEqual(false_res["fault_score"]["predicted_fault"], "arc_discharge")

                # Later normal shards arrive while the false alarm is still active.
                late_records = clean[6:14]  # late C(4) + late A(4)
                late1 = coord.fuse_station_records(late_records[:4], commit_id="c-late-c")
                late2 = coord.fuse_station_records(late_records[4:], commit_id="c-late-a")
                self.assertTrue(late1["validity"]["usable"])
                self.assertTrue(late2["validity"]["usable"])

                # Operator retracts the false alarm: the cascade must not eat c-late-*.
                ret = coord.retract_station_shard("sh-B-false", reason="false_alarm")
                self.assertEqual(ret["retraction"]["affected_commits"], 1)
                self.assertIn("c-false", ret["retraction"]["suspended_verdicts"])
                statuses = {c["commit_id"]: c["status"] for c in coord._ledger.list_commits(limit=50)}
                self.assertEqual(statuses["c-false"], "retracted")
                self.assertEqual(statuses["c-late-c"], "committed")
                self.assertEqual(statuses["c-late-a"], "committed")
                self.assertEqual(statuses["c-early"], "committed")

                # The retract-triggered synchronous rebuild already removes the
                # false contribution from the live ledger/discriminator.
                post_retract = ret["reconciliation"]
                self.assertEqual(post_retract["active_count"], 14)  # 6 early + 8 late

                # Out-of-order supplementary old messages, split across a restart.
                import random

                shuffled = list(backfill)
                random.Random(11).shuffle(shuffled)
                first_part, second_part = shuffled[:6], shuffled[6:]
                coord.submit_correction(first_part[:3], correction_id="corr-part-a")
                coord.submit_correction(first_part[3:], correction_id="corr-part-b")
                self.assertEqual(
                    coord.get_correction_status()["pending_correction_records"], len(first_part)
                )
            finally:
                coord.close()

            # Interruption recovery: durable inbox must survive in a new process/coordinator.
            coord2 = HvdcDgaCoordinator(db_path=db_path)
            try:
                status = coord2.get_correction_status()
                self.assertEqual(status["pending_correction_records"], 6)
                self.assertEqual({b["correction_id"] for b in status["correction_batches"]},
                                 {"corr-part-a", "corr-part-b"})
                for i, rec in enumerate(second_part):
                    coord2.submit_correction([rec], correction_id=f"corr-late-{i}")

                recovery = coord2.recover_pending_corrections()
                self.assertTrue(recovery["reconciled"])
                rep = recovery["reconciliation"]
                self.assertEqual(rep["active_count"], len(clean))
                self.assertLessEqual(
                    max(abs(rep["mean_ratios"][k] - o_ratios[k]) for k in o_ratios), 1e-12
                )
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(rep["weights_flat"], o_weights)), 1e-12
                )
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(
                        coord2.get_active_snapshot().weights_flat, o_weights)), 1e-12
                )

                judgments = coord2.get_judgment_status()
                false_verdict = next(j for j in judgments["judgments"] if j["verdict_id"] == "c-false")
                self.assertFalse(false_verdict["judgment_enabled"])
                self.assertEqual(false_verdict["verdict_status"], "suspended")
                auth = judgments["authoritative_judgment"]
                self.assertTrue(auth["judgment_enabled"])
                self.assertEqual(auth["predicted_fault"], o_pred)

                # Repeated reconciliation is stable and idempotent in outcome.
                again = coord2.reconcile_corrections()
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(again["weights_flat"], o_weights)), 1e-12
                )
            finally:
                coord2.close()

    def test_cli_scenario_runner_all_checks_pass(self) -> None:
        report = run_correction_scenario()
        self.assertTrue(report["passed"], msg=str(report.get("checks")))
        self.assertEqual(report["details"]["max_weight_diff"], 0.0)


class TestGenerated400ParityAndBudget(unittest.TestCase):
    def test_shuffled_400_corrections_match_full_batch_bit_exactly(self) -> None:
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        samples = generate_synthetic_station_stream(400, seed=2026)
        records = records_from_generated_stream(samples)
        verifier = ChromaReplayVerifier()
        ref_feat, ref_weights, ref_active = verifier._run_batch_plan([list(samples)], snap, None)

        with tempfile.TemporaryDirectory() as tmp:
            coord = HvdcDgaCoordinator(db_path=str(Path(tmp) / "p.sqlite3"))
            try:
                import random

                shuffled = list(records)
                random.Random(2026).shuffle(shuffled)
                coord.submit_correction(shuffled, correction_id="corr-400-shuffled")
                rep = coord.reconcile_corrections()
                self.assertEqual(rep["active_count"], ref_active)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(rep["summary"]["feature_vector"], ref_feat)), 1e-12)
                self.assertEqual(tuple(rep["weights_flat"]), tuple(ref_weights))
            finally:
                coord.close()

    def test_400_correction_time_and_memory_within_three_x(self) -> None:
        report = run_correction_budget_probe(items=400, seed=2026)
        self.assertTrue(report["time_budget_ok"], msg=f"time ratio {report['time_ratio']}")
        self.assertTrue(report["memory_budget_ok"], msg=f"memory ratio {report['memory_ratio']}")
        self.assertLessEqual(report["time_ratio"], 3.0)
        self.assertLessEqual(report["memory_ratio"], 3.0)
        self.assertEqual(report["reconciled_active_count"], 328)


class TestValidityGating(unittest.TestCase):
    def test_clean_scope_usable_while_inbox_collecting(self) -> None:
        v = evaluate_result_validity(
            shard_ids=("sh-good",), station_ids=("CS-A",),
            retracted_shards=frozenset({"sh-bad"}),
            suspended_verdicts=[{"shard_ids": ["sh-bad"], "station_ids": ["CS-B"]}],
            pending_correction_records=12, open_corrections=("corr-1",),
        )
        self.assertIsInstance(v, ResultValidity)
        self.assertTrue(v.usable)
        self.assertTrue(v.judgment_enabled)
        self.assertEqual(v.status, "correction_collecting")

    def test_retracted_scope_disabled_by_system(self) -> None:
        v = evaluate_result_validity(
            shard_ids=("sh-good", "sh-bad"), station_ids=("CS-A", "CS-B"),
            retracted_shards=frozenset({"sh-bad"}),
            suspended_verdicts=(),
        )
        self.assertFalse(v.usable)
        self.assertFalse(v.judgment_enabled)
        self.assertEqual(v.status, "scope_suspended")
        self.assertIn("sh-bad", v.affected_shards)

    def test_reconciler_empty_stream_is_safe(self) -> None:
        reconciler = CorrectionReconciler()
        snap = CalibrationSnapshot(
            calib_version="calib-v1",
            baselines_ppm=dict(DEFAULT_BASELINES_PPM),
            scales_ppm=dict(DEFAULT_SCALES_PPM),
        )
        report = reconciler.rebuild([], snap, run_id="empty")
        self.assertEqual(report.active_count, 0)
        self.assertEqual(len(report.weights_flat), 16)
        self.assertTrue(all(math.isfinite(w) for w in report.weights_flat))


class TestConcurrentCorrectionAndNewReports(unittest.TestCase):
    def test_normal_stations_keep_fusing_under_concurrent_correction(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            false_records = [_record("CS-BAD", "T-B", 1_700_000_100_000 + i * 5000, 900 + i,
                                     "sh-conc-false", c2h2=90.0) for i in range(2)]
            coord.fuse_station_records(false_records, commit_id="conc-false")
            coord.retract_station_shard("sh-conc-false")

            backfill = [
                _record("CS-D", "T-D1", 1_699_999_000_000 + i * 4000, 800 + i, "sh-D-back",
                        h2=30 + i * 0.2)
                for i in range(24)
            ]

            def fuse_worker(worker_id: int) -> dict:
                recs = [
                    _record(f"CS-W{worker_id}", f"T-W{worker_id}",
                            1_700_000_200_000 + worker_id * 10000 + i * 5000,
                            10_000 + worker_id * 100 + i, f"sh-w{worker_id}-{i // 3}",
                            h2=32 + i, ch4=15 + i * 0.3)
                    for i in range(6)
                ]
                return coord.fuse_station_records(recs, commit_id=f"conc-w{worker_id}")

            def submit_backfill() -> int:
                chunks = [backfill[i:i + 3] for i in range(0, len(backfill), 3)]
                total = 0
                for idx, chunk in enumerate(chunks):
                    res = coord.submit_correction(chunk, correction_id=f"conc-corr-{idx:02d}")
                    total += res["accepted_records"]
                return total

            with ThreadPoolExecutor(max_workers=10) as pool:
                fuse_futs = [pool.submit(fuse_worker, w) for w in range(8)]
                corr_fut = pool.submit(submit_backfill)
                fuse_results = [f.result(timeout=15) for f in fuse_futs]
                accepted = corr_fut.result(timeout=15)

            self.assertEqual(accepted, 24)
            for res in fuse_results:
                self.assertEqual(res["commit"]["status"], "committed")
                self.assertTrue(res["validity"]["usable"], msg=res["validity"])
                self.assertTrue(res["validity"]["judgment_enabled"])
                self.assertIn(res["fault_score"]["predicted_fault"], FAULT_CLASSES)
                self.assertTrue(all(math.isfinite(v) for v in res["fault_score"]["weights_flat"]))

            report = coord.reconcile_corrections()
            self.assertEqual(report["active_count"], 24 + 48)  # 8 workers * 6 + 24 backfill
            self.assertTrue(all(math.isfinite(w) for w in report["weights_flat"]))
            judgments = coord.get_judgment_status()
            self.assertGreaterEqual(judgments["suspended_count"], 1)
            suspended_ids = {j["verdict_id"] for j in judgments["suspended_judgments"]}
            self.assertIn("conc-false", suspended_ids)

            # Direct ledger recommit of the retracted shard is fenced.
            with self.assertRaises(LedgerStateError):
                coord._ledger.commit_fusion_snapshot(  # noqa: SLF001
                    "conc-bad-retry", "calib-v1", ["sh-conc-false"], [0.1] * 16,
                    coord.get_active_snapshot().lock_rev,
                )
        finally:
            coord.close()


class TestCorrectionHttpRoutes(unittest.TestCase):
    def test_correction_routes_via_router(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            router = DgaRouter(coord)
            records, _, backfill = _clean_scenario_records()

            code, body = router.dispatch("GET", "/api/v1/corrections")
            self.assertEqual(code, 200)
            self.assertEqual(body["correction_state"], "stable")

            code, body = router.dispatch(
                "POST", "/api/v1/corrections",
                {"records": backfill[:4], "correction_id": "http-corr-1"},
            )
            self.assertEqual(code, 200, msg=body)
            self.assertEqual(body["accepted_records"], 4)
            self.assertTrue(body["durable"])

            code, body = router.dispatch("GET", "/api/v1/corrections")
            self.assertEqual(code, 200)
            self.assertEqual(body["pending_correction_records"], 4)
            self.assertIn("http-corr-1", body["open_corrections"])

            code, body = router.dispatch(
                "POST", "/api/v1/corrections/reconcile", {"correction_id": "http-corr-1"}
            )
            self.assertEqual(code, 200, msg=body)
            self.assertIn("mean_ratios", body)
            self.assertEqual(len(body["weights_flat"]), 16)
            self.assertEqual(body["correction_status"]["pending_correction_records"], 0)

            code, body = router.dispatch("GET", "/api/v1/judgments")
            self.assertEqual(code, 200)
            self.assertIn("judgments", body)
            self.assertIsNotNone(body["authoritative_judgment"])

            # One-shot correct endpoint with a fresh batch.
            code, body = router.dispatch(
                "POST", "/api/v1/dga/correct",
                {"records": records[:6], "correction_id": "http-correct-once"},
            )
            self.assertEqual(code, 200, msg=body)
            self.assertIn("reconciliation", body)
            self.assertEqual(body["status"], "reconciled")

            # Invalid payload -> 422 rather than 500.
            code, body = router.dispatch("POST", "/api/v1/corrections", {"records": "nope"})
            self.assertEqual(code, 400)
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
