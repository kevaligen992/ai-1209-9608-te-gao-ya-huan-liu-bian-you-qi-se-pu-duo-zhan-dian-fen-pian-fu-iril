"""Unit tests for SQLite WAL calibration ledger, optimistic locks, and rollbacks."""

from pathlib import Path
import tempfile
import unittest

from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    LedgerStateError,
    OptimisticLockConflict,
    VersionNotFoundError,
)
from hvdc_dga_fusion.grid_ckpt_ledger.service import GridCheckpointLedger


class TestGridCkptLedger(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ledger.sqlite3"
            ledger = GridCheckpointLedger(db_path)
            try:
                self.assertEqual(ledger.get_journal_mode().lower(), "wal")
                snap = ledger.get_active_snapshot()
                self.assertEqual(snap.calib_version, "calib-v1")
                self.assertEqual(snap.lock_rev, 1)
            finally:
                ledger.close()

    def test_optimistic_lock_conflict_rejects_stale_revision(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            snap = ledger.get_active_snapshot()
            r1 = ledger.commit_fusion_snapshot("commit-1", "calib-v1", ["sh-1"], [0.1] * 16, expected_lock_rev=snap.lock_rev)
            self.assertEqual(r1.lock_rev, 2)
            with self.assertRaises(OptimisticLockConflict) as ctx:
                ledger.commit_fusion_snapshot("commit-2", "calib-v1", ["sh-2"], [0.2] * 16, expected_lock_rev=snap.lock_rev)
            self.assertEqual(ctx.exception.actual_rev, 2)
        finally:
            ledger.close()

    def test_idempotency_key_deduplicates_without_advancing_lock(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            snap = ledger.get_active_snapshot()
            first = ledger.commit_fusion_snapshot("idem-key-101", "calib-v1", ["sh-a"], [0.3] * 16, expected_lock_rev=snap.lock_rev)
            replay = ledger.commit_fusion_snapshot("idem-key-101", "calib-v1", ["sh-a"], [0.9] * 16, expected_lock_rev=999)
            self.assertFalse(first.deduplicated)
            self.assertTrue(replay.deduplicated)
            self.assertEqual(replay.weights_flat, first.weights_flat)
            self.assertEqual(ledger.get_active_snapshot().lock_rev, first.lock_rev)
        finally:
            ledger.close()

    def test_version_upgrade_and_rollback_invalidates_newer_commits(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            s1 = ledger.get_active_snapshot()
            r_v1 = ledger.commit_fusion_snapshot("c-v1", "calib-v1", ["sh-1"], [0.15] * 16, expected_lock_rev=s1.lock_rev)
            s2 = ledger.register_calibration_version(
                "calib-v2", baselines_ppm={**DEFAULT_BASELINES_PPM, "h2": 36.0},
                scales_ppm=DEFAULT_SCALES_PPM, expected_lock_rev=r_v1.lock_rev,
            )
            ledger.commit_fusion_snapshot("c-v2", "calib-v2", ["sh-2"], [0.85] * 16, expected_lock_rev=s2.lock_rev)
            rb = ledger.rollback_to_version("calib-v1")
            self.assertEqual(rb.restored_version, "calib-v1")
            self.assertEqual(rb.invalidated_commits, 1)
            self.assertIn("calib-v2", ledger.get_invalidated_versions())
            self.assertAlmostEqual(ledger.get_active_snapshot().weights_flat[0], 0.15, places=9)
        finally:
            ledger.close()

    def test_retract_shard_rolls_back_affected_commits_and_blocks_recommit(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            s1 = ledger.get_active_snapshot()
            r1 = ledger.commit_fusion_snapshot("c-good", "calib-v1", ["sh-good"], [0.2] * 16, expected_lock_rev=s1.lock_rev)
            ledger.commit_fusion_snapshot("c-bad", "calib-v1", ["sh-bad"], [0.9] * 16, expected_lock_rev=r1.lock_rev)
            ret = ledger.retract_shard("sh-bad", reason="chromatograph_drift")
            self.assertEqual(ret.affected_commits, 1)
            self.assertAlmostEqual(ledger.get_active_snapshot().weights_flat[0], 0.2, places=9)
            with self.assertRaises(LedgerStateError):
                ledger.commit_fusion_snapshot("c-retry-bad", "calib-v1", ["sh-bad"], [0.5] * 16, expected_lock_rev=ret.new_lock_rev)
        finally:
            ledger.close()

    def test_unknown_version_rollback_raises_not_found(self) -> None:
        ledger = GridCheckpointLedger(":memory:")
        try:
            with self.assertRaises(VersionNotFoundError):
                ledger.rollback_to_version("calib-does-not-exist")
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
