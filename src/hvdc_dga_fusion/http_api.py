"""Standard-library ThreadingHTTPServer API for HVDC DGA shard fusion."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib.parse import urlparse

from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator
from hvdc_dga_fusion.gas_outlier_arbiter.contracts import ArbiterFenceError
from hvdc_dga_fusion.grid_ckpt_ledger.contracts import (
    LedgerStateError,
    OptimisticLockConflict,
    VersionNotFoundError,
)
from hvdc_dga_fusion.substation_gas_feed.contracts import FeedValidationError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service readiness and active calibration version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/snapshots", "summary": "Inspect calibration ledger and commits"},
    {"method": "GET", "path": "/api/v1/replay/parity", "summary": "Run five-mode numerical parity check"},
    {"method": "POST", "path": "/api/v1/dga/fuse", "summary": "Fuse station DGA records and commit snapshot"},
    {"method": "POST", "path": "/api/v1/snapshots/publish", "summary": "Publish new calibration version"},
    {"method": "POST", "path": "/api/v1/snapshots/rollback", "summary": "Roll back calibration snapshot version"},
    {"method": "POST", "path": "/api/v1/shards/retract", "summary": "Retract late or corrupted station shard"},
)


class DgaRouter:
    """Thread-safe HTTP route dispatcher wrapping HvdcDgaCoordinator."""

    def __init__(self, coordinator: HvdcDgaCoordinator) -> None:
        self._coord = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()
        body = payload or {}

        try:
            if verb == "GET" and path == "/healthz":
                snap = self._coord.get_active_snapshot()
                return 200, {
                    "status": "ok",
                    "calib_version": snap.calib_version,
                    "lock_rev": snap.lock_rev,
                }
            if verb == "GET" and path == "/routes":
                return 200, {"routes": list(ROUTE_TABLE)}
            if verb == "GET" and path == "/api/v1/snapshots":
                return 200, self._coord.get_snapshot_status()
            if verb == "GET" and path == "/api/v1/replay/parity":
                return 200, self._coord.run_parity_check(count=30)

            if verb == "POST" and path == "/api/v1/dga/fuse":
                records = body.get("records")
                commit_id = str(body.get("commit_id", "")).strip()
                if not isinstance(records, list) or not commit_id:
                    return 400, {"error": "records (list) and commit_id (str) are required"}
                res = self._coord.fuse_station_records(
                    records=records,
                    commit_id=commit_id,
                    expected_lock_rev=body.get("expected_lock_rev"),
                    cutoff_ts_ms=body.get("cutoff_ts_ms"),
                    micro_batch_size=int(body.get("micro_batch_size", 8)),
                )
                return 200, res

            if verb == "POST" and path == "/api/v1/snapshots/publish":
                calib_version = str(body.get("calib_version", "")).strip()
                if not calib_version:
                    return 400, {"error": "calib_version is required"}
                res = self._coord.publish_calibration(
                    calib_version=calib_version,
                    baselines_ppm=body.get("baselines_ppm"),
                    scales_ppm=body.get("scales_ppm"),
                    decay_factor=float(body.get("decay_factor", 0.92)),
                    clip_norm=float(body.get("clip_norm", 4.5)),
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return 200, res

            if verb == "POST" and path == "/api/v1/snapshots/rollback":
                target_version = str(body.get("target_version", "")).strip()
                if not target_version:
                    return 400, {"error": "target_version is required"}
                res = self._coord.rollback_calibration(
                    target_version=target_version,
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return 200, res

            if verb == "POST" and path == "/api/v1/shards/retract":
                shard_id = str(body.get("shard_id", "")).strip()
                if not shard_id:
                    return 400, {"error": "shard_id is required"}
                res = self._coord.retract_station_shard(
                    shard_id=shard_id,
                    reason=str(body.get("reason", "late_sensor_fault")),
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return 200, res

            return 404, {"error": "route not found", "method": verb, "path": path}

        except OptimisticLockConflict as exc:
            return 409, {
                "error": str(exc),
                "expected_lock_rev": exc.expected_rev,
                "actual_lock_rev": exc.actual_rev,
            }
        except VersionNotFoundError as exc:
            return 404, {"error": str(exc)}
        except (FeedValidationError, ArbiterFenceError, LedgerStateError, ValueError) as exc:
            return 422, {"error": str(exc)}


def make_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, HvdcDgaCoordinator]:
    """Create a ThreadingHTTPServer bound to a coordinator and SQLite WAL ledger."""
    coordinator = HvdcDgaCoordinator(db_path=db_path)
    router = DgaRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    self._send_json(400, {"error": "JSON body must be an object"})
                    return
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid JSON payload: {exc}"})
                return
            status, data = router.dispatch("POST", self.path, parsed)
            self._send_json(status, data)

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, coordinator
