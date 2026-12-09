"""SQLite WAL persistence ledger for HVDC calibration versions and fusion commits."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Mapping, Sequence

from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
    LedgerCommitReceipt,
    LedgerStateError,
    OptimisticLockConflict,
    RetractionReport,
    RollbackReport,
    VersionNotFoundError,
)


class GridCheckpointLedger:
    """Transactional SQLite WAL store managing calibration snapshots and shard commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()
        self._seed_default_version()

    def close(self) -> None:
        self._conn.close()

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calibration_versions (
                calib_version TEXT PRIMARY KEY, version_seq INTEGER NOT NULL,
                baselines_json TEXT NOT NULL, scales_json TEXT NOT NULL,
                decay_factor REAL NOT NULL, clip_norm REAL NOT NULL,
                checkpoint_weights_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
                created_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ledger_meta (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active_calib_version TEXT NOT NULL, lock_rev INTEGER NOT NULL,
                weights_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshot_commits (
                commit_id TEXT PRIMARY KEY, calib_version TEXT NOT NULL,
                shard_ids_json TEXT NOT NULL, weights_json TEXT NOT NULL,
                prev_weights_json TEXT NOT NULL, lock_rev_after INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'committed', created_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retracted_shards (
                shard_id TEXT PRIMARY KEY, reason TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL
            );
            """
        )

    def _seed_default_version(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT active_calib_version FROM ledger_meta WHERE singleton_id = 1"
            ).fetchone()
            if row is None:
                now_ms = int(time.time() * 1000)
                init_w = json.dumps([0.0] * 16)
                self._conn.execute(
                    "INSERT OR IGNORE INTO calibration_versions "
                    "(calib_version, version_seq, baselines_json, scales_json, decay_factor, "
                    "clip_norm, checkpoint_weights_json, status, created_at_ms) "
                    "VALUES (?, 1, ?, ?, 0.92, 4.5, ?, 'active', ?)",
                    ("calib-v1", json.dumps(DEFAULT_BASELINES_PPM, sort_keys=True), json.dumps(DEFAULT_SCALES_PPM, sort_keys=True), init_w, now_ms),
                )
                self._conn.execute(
                    "INSERT INTO ledger_meta (singleton_id, active_calib_version, lock_rev, weights_json, updated_at_ms) "
                    "VALUES (1, 'calib-v1', 1, ?, ?)",
                    (init_w, now_ms),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]) if row else ""

    def get_active_snapshot(self) -> CalibrationSnapshot:
        meta = self._conn.execute(
            "SELECT active_calib_version, lock_rev, weights_json FROM ledger_meta WHERE singleton_id = 1"
        ).fetchone()
        if meta is None:
            raise LedgerStateError("ledger_meta missing")
        ver = self._conn.execute(
            "SELECT * FROM calibration_versions WHERE calib_version = ?", (meta["active_calib_version"],)
        ).fetchone()
        if ver is None:
            raise VersionNotFoundError(meta["active_calib_version"])
        cnt_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM snapshot_commits WHERE status = 'committed' AND calib_version = ?",
            (meta["active_calib_version"],),
        ).fetchone()
        return CalibrationSnapshot(
            calib_version=str(ver["calib_version"]),
            baselines_ppm=json.loads(ver["baselines_json"]),
            scales_ppm=json.loads(ver["scales_json"]),
            decay_factor=float(ver["decay_factor"]),
            clip_norm=float(ver["clip_norm"]),
            lock_rev=int(meta["lock_rev"]),
            weights_flat=tuple(float(x) for x in json.loads(meta["weights_json"])),
            active_commit_count=int(cnt_row["cnt"]) if cnt_row else 0,
        )

    def register_calibration_version(
        self,
        calib_version: str,
        baselines_ppm: Mapping[str, float],
        scales_ppm: Mapping[str, float],
        decay_factor: float = 0.92,
        clip_norm: float = 4.5,
        expected_lock_rev: int | None = None,
        checkpoint_weights: Sequence[float] | None = None,
    ) -> CalibrationSnapshot:
        """Publish a new calibration snapshot version under BEGIN IMMEDIATE lock."""
        if not calib_version or not calib_version.strip():
            raise LedgerStateError("calib_version must be non-empty")
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute("SELECT lock_rev, weights_json FROM ledger_meta WHERE singleton_id = 1").fetchone()
            cur_rev = int(meta["lock_rev"])
            if expected_lock_rev is not None and expected_lock_rev != cur_rev:
                raise OptimisticLockConflict(expected_lock_rev, cur_rev)
            seq_row = self._conn.execute("SELECT COALESCE(MAX(version_seq), 0) AS mseq FROM calibration_versions").fetchone()
            next_seq = int(seq_row["mseq"]) + 1
            ckpt = [float(x) for x in checkpoint_weights] if checkpoint_weights is not None else [float(x) for x in json.loads(meta["weights_json"])]
            self._conn.execute(
                "INSERT INTO calibration_versions "
                "(calib_version, version_seq, baselines_json, scales_json, decay_factor, clip_norm, checkpoint_weights_json, status, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?) "
                "ON CONFLICT(calib_version) DO UPDATE SET "
                "version_seq=excluded.version_seq, baselines_json=excluded.baselines_json, scales_json=excluded.scales_json, "
                "decay_factor=excluded.decay_factor, clip_norm=excluded.clip_norm, checkpoint_weights_json=excluded.checkpoint_weights_json, status='active'",
                (calib_version, next_seq, json.dumps(dict(baselines_ppm), sort_keys=True), json.dumps(dict(scales_ppm), sort_keys=True), float(decay_factor), float(clip_norm), json.dumps(ckpt), now_ms),
            )
            self._conn.execute(
                "UPDATE ledger_meta SET active_calib_version = ?, lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1",
                (calib_version, cur_rev + 1, json.dumps(ckpt), now_ms),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_active_snapshot()

    def commit_fusion_snapshot(
        self,
        commit_id: str,
        calib_version: str,
        shard_ids: Sequence[str],
        updated_weights: Sequence[float],
        expected_lock_rev: int,
    ) -> LedgerCommitReceipt:
        """Atomically commit updated classifier weights with idempotency & lock guard."""
        if not commit_id or not commit_id.strip():
            raise LedgerStateError("commit_id must be non-empty")
        now_ms = int(time.time() * 1000)
        clean_shards = tuple(sorted({str(s).strip() for s in shard_ids if str(s).strip()}))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute("SELECT * FROM snapshot_commits WHERE commit_id = ?", (commit_id,)).fetchone()
            if existing is not None:
                self._conn.execute("COMMIT")
                return LedgerCommitReceipt(
                    commit_id=str(existing["commit_id"]), calib_version=str(existing["calib_version"]),
                    shard_ids=tuple(json.loads(existing["shard_ids_json"])), lock_rev=int(existing["lock_rev_after"]),
                    deduplicated=True, weights_flat=tuple(float(x) for x in json.loads(existing["weights_json"])), status=str(existing["status"]),
                )
            meta = self._conn.execute("SELECT active_calib_version, lock_rev, weights_json FROM ledger_meta WHERE singleton_id = 1").fetchone()
            cur_rev, active_ver = int(meta["lock_rev"]), str(meta["active_calib_version"])
            if expected_lock_rev != cur_rev:
                raise OptimisticLockConflict(expected_lock_rev, cur_rev)
            if calib_version != active_ver:
                raise LedgerStateError(f"stale calibration version {calib_version!r}; active is {active_ver!r}")
            if clean_shards:
                placeholders = ",".join("?" for _ in clean_shards)
                retracted_row = self._conn.execute(f"SELECT shard_id FROM retracted_shards WHERE shard_id IN ({placeholders}) LIMIT 1", clean_shards).fetchone()
                if retracted_row is not None:
                    raise LedgerStateError(f"cannot commit retracted shard {retracted_row['shard_id']!r}")
            new_rev = cur_rev + 1
            new_weights = [float(x) for x in updated_weights]
            self._conn.execute(
                "INSERT INTO snapshot_commits (commit_id, calib_version, shard_ids_json, weights_json, prev_weights_json, lock_rev_after, status, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                (commit_id, calib_version, json.dumps(list(clean_shards)), json.dumps(new_weights), str(meta["weights_json"]), new_rev, now_ms),
            )
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1",
                (new_rev, json.dumps(new_weights), now_ms),
            )
            self._conn.execute("COMMIT")
            return LedgerCommitReceipt(commit_id=commit_id, calib_version=calib_version, shard_ids=clean_shards, lock_rev=new_rev, deduplicated=False, weights_flat=tuple(new_weights), status="committed")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_version(self, target_version: str, expected_lock_rev: int | None = None) -> RollbackReport:
        """Roll back to target_version and invalidate all newer-version commits."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute("SELECT active_calib_version, lock_rev FROM ledger_meta WHERE singleton_id = 1").fetchone()
            cur_rev, prev_ver = int(meta["lock_rev"]), str(meta["active_calib_version"])
            if expected_lock_rev is not None and expected_lock_rev != cur_rev:
                raise OptimisticLockConflict(expected_lock_rev, cur_rev)
            target_row = self._conn.execute(
                "SELECT version_seq, checkpoint_weights_json FROM calibration_versions WHERE calib_version = ?", (target_version,)
            ).fetchone()
            if target_row is None:
                raise VersionNotFoundError(f"unknown calibration version {target_version!r}")
            newer_rows = self._conn.execute(
                "SELECT calib_version FROM calibration_versions WHERE version_seq > ? ORDER BY version_seq", (int(target_row["version_seq"]),)
            ).fetchall()
            invalidated_versions = tuple(str(r["calib_version"]) for r in newer_rows)
            invalidated_commits = 0
            if invalidated_versions:
                placeholders = ",".join("?" for _ in invalidated_versions)
                self._conn.execute(f"UPDATE calibration_versions SET status = 'rolled_back' WHERE calib_version IN ({placeholders})", invalidated_versions)
                cur = self._conn.execute(f"UPDATE snapshot_commits SET status = 'invalidated' WHERE calib_version IN ({placeholders}) AND status = 'committed'", invalidated_versions)
                invalidated_commits = int(cur.rowcount)
            last_valid = self._conn.execute(
                "SELECT weights_json FROM snapshot_commits WHERE calib_version = ? AND status = 'committed' ORDER BY lock_rev_after DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            restored_json = str(last_valid["weights_json"]) if last_valid is not None else str(target_row["checkpoint_weights_json"])
            new_rev = cur_rev + 1
            self._conn.execute("UPDATE calibration_versions SET status = 'active' WHERE calib_version = ?", (target_version,))
            self._conn.execute(
                "UPDATE ledger_meta SET active_calib_version = ?, lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1",
                (target_version, new_rev, restored_json, now_ms),
            )
            self._conn.execute("COMMIT")
            return RollbackReport(
                previous_version=prev_ver, restored_version=target_version, new_lock_rev=new_rev,
                invalidated_commits=invalidated_commits, invalidated_versions=invalidated_versions,
                restored_weights_flat=tuple(float(x) for x in json.loads(restored_json)),
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_shard(self, shard_id: str, reason: str = "late_sensor_fault", expected_lock_rev: int | None = None) -> RetractionReport:
        """Retract a late/corrupted station shard and reset affected commits."""
        if not shard_id or not shard_id.strip():
            raise LedgerStateError("shard_id must be non-empty")
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute("SELECT active_calib_version, lock_rev, weights_json FROM ledger_meta WHERE singleton_id = 1").fetchone()
            cur_rev, active_ver = int(meta["lock_rev"]), str(meta["active_calib_version"])
            if expected_lock_rev is not None and expected_lock_rev != cur_rev:
                raise OptimisticLockConflict(expected_lock_rev, cur_rev)
            self._conn.execute(
                "INSERT INTO retracted_shards (shard_id, reason, retracted_at_ms) VALUES (?, ?, ?) "
                "ON CONFLICT(shard_id) DO UPDATE SET reason=excluded.reason, retracted_at_ms=excluded.retracted_at_ms",
                (shard_id, reason, now_ms),
            )
            rows = self._conn.execute(
                "SELECT commit_id, shard_ids_json, prev_weights_json FROM snapshot_commits WHERE status = 'committed' ORDER BY lock_rev_after ASC"
            ).fetchall()
            affected_ids: list[str] = []
            reset_weights_json: str | None = None
            for r in rows:
                if shard_id in json.loads(r["shard_ids_json"]) or affected_ids:
                    affected_ids.append(str(r["commit_id"]))
                    if reset_weights_json is None:
                        reset_weights_json = str(r["prev_weights_json"])
            if affected_ids:
                placeholders = ",".join("?" for _ in affected_ids)
                self._conn.execute(f"UPDATE snapshot_commits SET status = 'retracted' WHERE commit_id IN ({placeholders})", affected_ids)
            target_weights_json = reset_weights_json if affected_ids and reset_weights_json else str(meta["weights_json"])
            new_rev = cur_rev + 1
            self._conn.execute("UPDATE ledger_meta SET lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1", (new_rev, target_weights_json, now_ms))
            self._conn.execute("COMMIT")
            return RetractionReport(
                shard_id=shard_id, affected_commits=len(affected_ids), new_lock_rev=new_rev,
                active_calib_version=active_ver, reset_weights_flat=tuple(float(x) for x in json.loads(target_weights_json)),
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_retracted_shards(self) -> frozenset[str]:
        return frozenset(str(r["shard_id"]) for r in self._conn.execute("SELECT shard_id FROM retracted_shards").fetchall())

    def get_invalidated_versions(self) -> frozenset[str]:
        return frozenset(str(r["calib_version"]) for r in self._conn.execute("SELECT calib_version FROM calibration_versions WHERE status != 'active'").fetchall())

    def list_commits(self, limit: int = 50) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT commit_id, calib_version, shard_ids_json, lock_rev_after, status, created_at_ms FROM snapshot_commits ORDER BY lock_rev_after DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "commit_id": str(r["commit_id"]), "calib_version": str(r["calib_version"]),
                "shard_ids": json.loads(r["shard_ids_json"]), "lock_rev_after": int(r["lock_rev_after"]),
                "status": str(r["status"]), "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]
