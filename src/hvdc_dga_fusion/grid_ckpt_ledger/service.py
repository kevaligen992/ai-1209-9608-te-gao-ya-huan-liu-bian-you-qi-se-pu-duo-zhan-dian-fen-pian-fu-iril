"""SQLite WAL persistence ledger for HVDC calibration versions and fusion commits."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    DEFAULT_BASELINES_PPM,
    DEFAULT_SCALES_PPM,
    CalibrationSnapshot,
    LedgerCommitReceipt,
    LedgerStateError,
    OptimisticLockConflict,
    ReconciliationReceipt,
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
        # One shared connection is used by the ThreadingHTTPServer workers and the
        # correction/recovery paths; serialize every SQLite access reentrantly.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()
        self._seed_default_version()

    def close(self) -> None:
        with self._lock:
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
            CREATE TABLE IF NOT EXISTS telemetry_records (
                record_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                station_id TEXT NOT NULL,
                transformer_id TEXT NOT NULL,
                sample_ts_ms INTEGER NOT NULL,
                seq_id INTEGER NOT NULL,
                shard_id TEXT NOT NULL,
                calib_version TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'normal',
                correction_id TEXT,
                content_rev INTEGER NOT NULL DEFAULT 1,
                record_state TEXT NOT NULL DEFAULT 'active',
                incorporated_run_id TEXT,
                first_seen_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_telemetry_shard ON telemetry_records(shard_id);
            CREATE INDEX IF NOT EXISTS idx_telemetry_correction ON telemetry_records(correction_id);
            CREATE INDEX IF NOT EXISTS idx_telemetry_state ON telemetry_records(record_state);
            CREATE TABLE IF NOT EXISTS correction_batches (
                correction_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'received',
                record_count INTEGER NOT NULL DEFAULT 0,
                applied_run_id TEXT,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                report_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS reconciliation_runs (
                run_id TEXT PRIMARY KEY,
                correction_id TEXT,
                status TEXT NOT NULL DEFAULT 'applied',
                calib_version TEXT NOT NULL,
                record_count INTEGER NOT NULL DEFAULT 0,
                active_count INTEGER NOT NULL DEFAULT 0,
                shard_ids_json TEXT NOT NULL DEFAULT '[]',
                ratios_json TEXT NOT NULL DEFAULT '{}',
                weights_json TEXT NOT NULL DEFAULT '[]',
                lock_rev_after INTEGER NOT NULL,
                created_at_ms INTEGER NOT NULL,
                detail_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS judgment_verdicts (
                verdict_id TEXT PRIMARY KEY,
                commit_id TEXT NOT NULL,
                calib_version TEXT NOT NULL,
                station_ids_json TEXT NOT NULL DEFAULT '[]',
                shard_ids_json TEXT NOT NULL DEFAULT '[]',
                predicted_fault TEXT,
                class_probabilities_json TEXT NOT NULL DEFAULT '{}',
                judgment_enabled INTEGER NOT NULL DEFAULT 1,
                verdict_status TEXT NOT NULL DEFAULT 'active',
                reason TEXT NOT NULL DEFAULT '',
                correction_epoch INTEGER NOT NULL DEFAULT 0,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_judgment_status ON judgment_verdicts(verdict_status);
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
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]) if row else ""

    def get_active_snapshot(self) -> CalibrationSnapshot:
        with self._lock:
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
        telemetry_rows: Sequence[Mapping[str, Any]] | None = None,
        station_ids: Sequence[str] | None = None,
        verdict: Mapping[str, Any] | None = None,
        correction_epoch: int = 0,
    ) -> LedgerCommitReceipt:
        """Atomically commit updated classifier weights with idempotency & lock guard."""
        if not commit_id or not commit_id.strip():
            raise LedgerStateError("commit_id must be non-empty")
        now_ms = int(time.time() * 1000)
        clean_shards = tuple(sorted({str(s).strip() for s in shard_ids if str(s).strip()}))
        clean_stations = tuple(sorted({str(s).strip() for s in (station_ids or ()) if str(s).strip()}))
        with self._lock:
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
                self._upsert_telemetry_rows_locked(telemetry_rows or (), now_ms)
                if verdict is not None:
                    self._insert_judgment_locked(
                        verdict_id=commit_id,
                        commit_id=commit_id,
                        calib_version=calib_version,
                        station_ids=clean_stations,
                        shard_ids=clean_shards,
                        verdict=verdict,
                        epoch=correction_epoch,
                        now_ms=now_ms,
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
        """Retract a late/corrupted station shard and invalidate only commits that contain it.

        Historical bug: the previous loop kept marking every later commit once the
        retracted shard was found (``if shard_id in ... or affected_ids``), so normal
        shards reported after the false alarm were cascade-retracted and vanished from
        the active ledger.  Retraction is now strictly scoped to commits whose shard set
        actually contains ``shard_id``; later independent normal commits stay committed.
        """
        if not shard_id or not shard_id.strip():
            raise LedgerStateError("shard_id must be non-empty")
        now_ms = int(time.time() * 1000)
        with self._lock:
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
                    # Strict membership: only the commit(s) actually carrying this shard.
                    if shard_id in json.loads(r["shard_ids_json"]):
                        affected_ids.append(str(r["commit_id"]))
                        if reset_weights_json is None:
                            reset_weights_json = str(r["prev_weights_json"])
                if affected_ids:
                    placeholders = ",".join("?" for _ in affected_ids)
                    self._conn.execute(f"UPDATE snapshot_commits SET status = 'retracted' WHERE commit_id IN ({placeholders})", affected_ids)

                # Mark the durable frame registry for this shard inactive so rebuilds
                # exclude the false-alarm frames while every other shard stays live.
                rec_cur = self._conn.execute(
                    "UPDATE telemetry_records SET record_state = 'retracted', updated_at_ms = ? WHERE shard_id = ? AND record_state = 'active'",
                    (now_ms, shard_id),
                )
                retracted_record_count = int(rec_cur.rowcount or 0)

                # Synchronously disable every judgment whose scope touches the retracted
                # shard (the false-alarm verdict and any batch that carried it).
                suspended_verdicts: list[str] = []
                verdict_rows = self._conn.execute(
                    "SELECT verdict_id, commit_id, shard_ids_json, verdict_status FROM judgment_verdicts"
                ).fetchall()
                for vr in verdict_rows:
                    v_shards = json.loads(vr["shard_ids_json"])
                    touches = shard_id in v_shards or str(vr["commit_id"]) in affected_ids
                    if touches and str(vr["verdict_status"]) == "active":
                        self._conn.execute(
                            "UPDATE judgment_verdicts SET judgment_enabled = 0, verdict_status = 'suspended', "
                            "reason = ?, updated_at_ms = ? WHERE verdict_id = ?",
                            (f"retracted shard {shard_id}: {reason}", now_ms, str(vr["verdict_id"])),
                        )
                        suspended_verdicts.append(str(vr["verdict_id"]))

                target_weights_json = reset_weights_json if affected_ids and reset_weights_json else str(meta["weights_json"])
                new_rev = cur_rev + 1
                self._conn.execute("UPDATE ledger_meta SET lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1", (new_rev, target_weights_json, now_ms))
                self._conn.execute("COMMIT")
                return RetractionReport(
                    shard_id=shard_id, affected_commits=len(affected_ids), new_lock_rev=new_rev,
                    active_calib_version=active_ver, reset_weights_flat=tuple(float(x) for x in json.loads(target_weights_json)),
                    suspended_verdicts=tuple(suspended_verdicts), retracted_record_count=retracted_record_count,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_retracted_shards(self) -> frozenset[str]:
        with self._lock:
            rows = self._conn.execute("SELECT shard_id FROM retracted_shards").fetchall()
        return frozenset(str(r["shard_id"]) for r in rows)

    def get_invalidated_versions(self) -> frozenset[str]:
        with self._lock:
            rows = self._conn.execute("SELECT calib_version FROM calibration_versions WHERE status != 'active'").fetchall()
        return frozenset(str(r["calib_version"]) for r in rows)

    def list_commits(self, limit: int = 50) -> list[dict[str, object]]:
        with self._lock:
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

    # ------------------------------------------------------------------
    # Durable correction inbox, canonical frame registry, and judgments
    # ------------------------------------------------------------------

    @staticmethod
    def _json_dumps(value: Any) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)

    def _upsert_telemetry_rows_locked(
        self,
        rows: Sequence[Mapping[str, Any]],
        now_ms: int,
    ) -> int:
        """Upsert canonical frame payloads inside the caller's open transaction."""
        written = 0
        for row in rows:
            record_key = str(row["record_key"])
            payload_json = str(row["payload_json"])
            self._conn.execute(
                """
                INSERT INTO telemetry_records (
                    record_key, payload_json, station_id, transformer_id, sample_ts_ms, seq_id,
                    shard_id, calib_version, source, correction_id, content_rev, record_state,
                    incorporated_run_id, first_seen_at_ms, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'active', NULL, ?, ?)
                ON CONFLICT(record_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    station_id = excluded.station_id,
                    transformer_id = excluded.transformer_id,
                    sample_ts_ms = excluded.sample_ts_ms,
                    seq_id = excluded.seq_id,
                    shard_id = excluded.shard_id,
                    calib_version = excluded.calib_version,
                    source = excluded.source,
                    correction_id = COALESCE(excluded.correction_id, telemetry_records.correction_id),
                    content_rev = telemetry_records.content_rev + 1,
                    updated_at_ms = excluded.updated_at_ms,
                    incorporated_run_id = CASE
                        WHEN excluded.payload_json = telemetry_records.payload_json
                        THEN telemetry_records.incorporated_run_id ELSE NULL END,
                    record_state = CASE
                        WHEN telemetry_records.record_state = 'retracted' THEN 'retracted'
                        ELSE excluded.record_state END
                """,
                (
                    record_key, payload_json, str(row["station_id"]), str(row["transformer_id"]),
                    int(row["sample_ts_ms"]), int(row["seq_id"]), str(row["shard_id"]),
                    str(row["calib_version"]), str(row.get("source", "normal")),
                    row.get("correction_id"), now_ms, now_ms,
                ),
            )
            written += 1
        return written

    def persist_correction_records(
        self,
        rows: Sequence[Mapping[str, Any]],
        correction_id: str,
    ) -> int:
        """Durably store received correction frames and register their correction batch."""
        if not correction_id or not correction_id.strip():
            raise LedgerStateError("correction_id must be non-empty")
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                written = self._upsert_telemetry_rows_locked(rows, now_ms)
                self._conn.execute(
                    """
                    INSERT INTO correction_batches (correction_id, status, record_count, applied_run_id,
                                                    created_at_ms, updated_at_ms, report_json)
                    VALUES (?, 'received', ?, NULL, ?, ?, '{}')
                    ON CONFLICT(correction_id) DO UPDATE SET
                        record_count = correction_batches.record_count + excluded.record_count,
                        status = CASE WHEN correction_batches.status = 'applied'
                                      THEN 'received' ELSE correction_batches.status END,
                        applied_run_id = NULL,
                        updated_at_ms = excluded.updated_at_ms
                    """,
                    (correction_id, written, now_ms, now_ms),
                )
                self._conn.execute("COMMIT")
                return written
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def upsert_correction_batch_report(
        self,
        correction_id: str,
        report: Mapping[str, Any],
        status: str = "received",
    ) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO correction_batches (correction_id, status, record_count, applied_run_id,
                                                created_at_ms, updated_at_ms, report_json)
                VALUES (?, ?, 0, NULL, ?, ?, ?)
                ON CONFLICT(correction_id) DO UPDATE SET
                    status = excluded.status, report_json = excluded.report_json, updated_at_ms = excluded.updated_at_ms
                """,
                (correction_id, status, now_ms, now_ms, self._json_dumps(report)),
            )

    def list_telemetry_records(self, active_only: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT record_key, payload_json, station_id, transformer_id, sample_ts_ms, seq_id, "
            "shard_id, calib_version, source, correction_id, record_state, incorporated_run_id "
            "FROM telemetry_records"
        )
        if active_only:
            sql += " WHERE record_state = 'active'"
        sql += " ORDER BY sample_ts_ms ASC, seq_id ASC, record_key ASC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "record_key": str(r["record_key"]),
                    "payload": json.loads(str(r["payload_json"])),
                    "station_id": str(r["station_id"]),
                    "transformer_id": str(r["transformer_id"]),
                    "sample_ts_ms": int(r["sample_ts_ms"]),
                    "seq_id": int(r["seq_id"]),
                    "shard_id": str(r["shard_id"]),
                    "calib_version": str(r["calib_version"]),
                    "source": str(r["source"]),
                    "correction_id": r["correction_id"],
                    "record_state": str(r["record_state"]),
                    "incorporated_run_id": r["incorporated_run_id"],
                }
            )
        return result

    def list_telemetry_payloads(self, active_only: bool = True) -> list[dict[str, Any]]:
        """Return parsed raw payload mappings for canonical rebuilds (lean read path)."""
        sql = "SELECT payload_json FROM telemetry_records"
        if active_only:
            sql += " WHERE record_state = 'active'"
        sql += " ORDER BY sample_ts_ms ASC, seq_id ASC, record_key ASC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [json.loads(str(r["payload_json"])) for r in rows]

    def get_active_calib_version(self) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_calib_version FROM ledger_meta WHERE singleton_id = 1"
            ).fetchone()
        return str(row["active_calib_version"]) if row else "calib-v1"

    def count_pending_correction_records(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM telemetry_records "
                "WHERE source = 'correction' AND record_state = 'active' AND incorporated_run_id IS NULL"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def count_unincorporated_records(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM telemetry_records "
                "WHERE record_state = 'active' AND incorporated_run_id IS NULL"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_open_correction_ids(self) -> tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT correction_id FROM correction_batches WHERE status = 'received' ORDER BY created_at_ms ASC"
            ).fetchall()
        return tuple(str(r["correction_id"]) for r in rows)

    def list_correction_batches(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT correction_id, status, record_count, applied_run_id, created_at_ms, updated_at_ms, report_json "
                "FROM correction_batches ORDER BY created_at_ms ASC"
            ).fetchall()
        return [
            {
                "correction_id": str(r["correction_id"]),
                "status": str(r["status"]),
                "record_count": int(r["record_count"]),
                "applied_run_id": r["applied_run_id"],
                "created_at_ms": int(r["created_at_ms"]),
                "updated_at_ms": int(r["updated_at_ms"]),
                "report": json.loads(str(r["report_json"])),
            }
            for r in rows
        ]

    def get_version_checkpoint_weights(self, calib_version: str) -> list[float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT checkpoint_weights_json FROM calibration_versions WHERE calib_version = ?",
                (calib_version,),
            ).fetchone()
        if row is None:
            snap = self.get_active_snapshot()
            return list(snap.weights_flat)
        return [float(x) for x in json.loads(str(row["checkpoint_weights_json"]))]

    def _insert_judgment_locked(
        self,
        *,
        verdict_id: str,
        commit_id: str,
        calib_version: str,
        station_ids: Sequence[str],
        shard_ids: Sequence[str],
        verdict: Mapping[str, Any],
        epoch: int,
        now_ms: int,
        enabled: bool = True,
        status: str = "active",
        reason: str = "",
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO judgment_verdicts (
                verdict_id, commit_id, calib_version, station_ids_json, shard_ids_json,
                predicted_fault, class_probabilities_json, judgment_enabled, verdict_status,
                reason, correction_epoch, created_at_ms, updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(verdict_id) DO UPDATE SET
                predicted_fault = excluded.predicted_fault,
                class_probabilities_json = excluded.class_probabilities_json,
                judgment_enabled = excluded.judgment_enabled,
                verdict_status = excluded.verdict_status,
                reason = excluded.reason,
                correction_epoch = excluded.correction_epoch,
                updated_at_ms = excluded.updated_at_ms
            """,
            (
                verdict_id, commit_id, calib_version,
                self._json_dumps(tuple(station_ids)),
                self._json_dumps(tuple(shard_ids)),
                str(verdict.get("predicted_fault") or ""),
                self._json_dumps(verdict.get("class_probabilities", {})),
                1 if enabled else 0, status, reason, int(epoch), now_ms, now_ms,
            ),
        )

    def list_judgments(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT verdict_id, commit_id, calib_version, station_ids_json, shard_ids_json, "
                "predicted_fault, class_probabilities_json, judgment_enabled, verdict_status, reason, "
                "correction_epoch, created_at_ms, updated_at_ms "
                "FROM judgment_verdicts ORDER BY updated_at_ms DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "verdict_id": str(r["verdict_id"]),
                    "commit_id": str(r["commit_id"]),
                    "calib_version": str(r["calib_version"]),
                    "station_ids": json.loads(str(r["station_ids_json"])),
                    "shard_ids": json.loads(str(r["shard_ids_json"])),
                    "predicted_fault": str(r["predicted_fault"]),
                    "class_probabilities": json.loads(str(r["class_probabilities_json"])),
                    "judgment_enabled": bool(int(r["judgment_enabled"])),
                    "verdict_status": str(r["verdict_status"]),
                    "reason": str(r["reason"]),
                    "correction_epoch": int(r["correction_epoch"]),
                    "created_at_ms": int(r["created_at_ms"]),
                    "updated_at_ms": int(r["updated_at_ms"]),
                }
            )
        return result

    def apply_reconciliation(
        self,
        *,
        run_id: str,
        calib_version: str,
        weights: Sequence[float],
        shard_ids: Sequence[str],
        station_ids: Sequence[str],
        record_count: int,
        active_count: int,
        ratios: Mapping[str, float],
        detail: Mapping[str, Any] | None = None,
        correction_id: str | None = None,
        verdict: Mapping[str, Any] | None = None,
        expected_lock_rev: int | None = None,
    ) -> ReconciliationReceipt:
        """Commit an authoritative correction rebuild atomically with lock & idempotency."""
        if not run_id or not run_id.strip():
            raise LedgerStateError("run_id must be non-empty")
        now_ms = int(time.time() * 1000)
        clean_shards = tuple(sorted({str(s).strip() for s in shard_ids if str(s).strip()}))
        clean_stations = tuple(sorted({str(s).strip() for s in station_ids if str(s).strip()}))
        new_weights = [float(x) for x in weights]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing_run = self._conn.execute(
                    "SELECT * FROM reconciliation_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if existing_run is not None:
                    self._conn.execute("COMMIT")
                    return ReconciliationReceipt(
                        run_id=run_id, correction_id=correction_id,
                        calib_version=str(existing_run["calib_version"]),
                        lock_rev=int(existing_run["lock_rev_after"]),
                        record_count=int(existing_run["record_count"]),
                        active_count=int(existing_run["active_count"]),
                        shard_ids=tuple(json.loads(existing_run["shard_ids_json"])),
                        weights_flat=tuple(float(x) for x in json.loads(existing_run["weights_json"])),
                        deduplicated=True,
                    )
                meta = self._conn.execute(
                    "SELECT active_calib_version, lock_rev, weights_json FROM ledger_meta WHERE singleton_id = 1"
                ).fetchone()
                cur_rev, active_ver = int(meta["lock_rev"]), str(meta["active_calib_version"])
                if expected_lock_rev is not None and expected_lock_rev != cur_rev:
                    raise OptimisticLockConflict(expected_lock_rev, cur_rev)
                if calib_version != active_ver:
                    raise LedgerStateError(
                        f"reconciliation version {calib_version!r}; active is {active_ver!r}"
                    )
                new_rev = cur_rev + 1
                self._conn.execute(
                    "INSERT INTO snapshot_commits (commit_id, calib_version, shard_ids_json, weights_json, "
                    "prev_weights_json, lock_rev_after, status, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                    (run_id, calib_version, self._json_dumps(clean_shards), self._json_dumps(new_weights),
                     str(meta["weights_json"]), new_rev, now_ms),
                )
                self._conn.execute(
                    "UPDATE ledger_meta SET lock_rev = ?, weights_json = ?, updated_at_ms = ? WHERE singleton_id = 1",
                    (new_rev, self._json_dumps(new_weights), now_ms),
                )
                self._conn.execute(
                    """
                    INSERT INTO reconciliation_runs (
                        run_id, correction_id, status, calib_version, record_count, active_count,
                        shard_ids_json, ratios_json, weights_json, lock_rev_after, created_at_ms, detail_json
                    ) VALUES (?, ?, 'applied', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id, correction_id, calib_version, int(record_count), int(active_count),
                        self._json_dumps(clean_shards), self._json_dumps(dict(ratios)),
                        self._json_dumps(new_weights), new_rev, now_ms,
                        self._json_dumps(detail or {}),
                    ),
                )
                # Every currently active canonical frame is now covered by this run.
                self._conn.execute(
                    "UPDATE telemetry_records SET incorporated_run_id = ? WHERE record_state = 'active'",
                    (run_id,),
                )
                if correction_id is not None:
                    self._conn.execute(
                        "UPDATE correction_batches SET status = 'applied', applied_run_id = ?, updated_at_ms = ? "
                        "WHERE correction_id = ?",
                        (run_id, now_ms, correction_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE correction_batches SET status = 'applied', applied_run_id = ?, updated_at_ms = ? "
                        "WHERE status = 'received'",
                        (run_id, now_ms),
                    )
                if verdict is not None:
                    self._insert_judgment_locked(
                        verdict_id=f"authoritative:{run_id}",
                        commit_id=run_id,
                        calib_version=calib_version,
                        station_ids=clean_stations,
                        shard_ids=clean_shards,
                        verdict=verdict,
                        epoch=new_rev,
                        now_ms=now_ms,
                        enabled=True,
                        status="active",
                        reason="authoritative correction reconciliation",
                    )
                self._conn.execute("COMMIT")
                return ReconciliationReceipt(
                    run_id=run_id, correction_id=correction_id, calib_version=calib_version,
                    lock_rev=new_rev, record_count=int(record_count), active_count=int(active_count),
                    shard_ids=clean_shards, weights_flat=tuple(new_weights), deduplicated=False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_latest_reconciliation(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM reconciliation_runs ORDER BY lock_rev_after DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row["run_id"]),
            "correction_id": row["correction_id"],
            "status": str(row["status"]),
            "calib_version": str(row["calib_version"]),
            "record_count": int(row["record_count"]),
            "active_count": int(row["active_count"]),
            "shard_ids": json.loads(str(row["shard_ids_json"])),
            "ratios": json.loads(str(row["ratios_json"])),
            "weights_flat": [float(x) for x in json.loads(str(row["weights_json"]))],
            "lock_rev_after": int(row["lock_rev_after"]),
            "created_at_ms": int(row["created_at_ms"]),
            "detail": json.loads(str(row["detail_json"])),
        }
